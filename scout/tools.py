"""The jobs API, exposed to the model as a LangChain tool.

`search_jobs` is what the LLM sees (name, docstring, typed args). The model
decides *how* to call it - which titles, where, how many pages - and the fetch
node executes the calls it asks for.

Failures never raise out of the tool: rate limits, timeouts and 5xx are
retried with exponential backoff, and anything left is returned as an
`error` string so the graph can carry on and report it in the run notes.
"""

import random
import time
from typing import Optional

import httpx
from langchain_core.tools import tool

from scout import config

COUNTRY_CURRENCY = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL",
    "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "in": "INR",
    "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD",
    "za": "ZAR",
}


class JobsAPIError(Exception):
    pass


def _get_page(country: str, page: int, params: dict) -> dict:
    """GET one results page with retries on 429 / 5xx / network errors."""
    url = f"{config.ADZUNA_BASE_URL}/{country}/search/{page}"
    last_error = "unknown error"
    for attempt in range(config.HTTP_MAX_ATTEMPTS):
        try:
            resp = httpx.get(url, params=params, timeout=config.HTTP_TIMEOUT_SECONDS)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = f"network error: {type(exc).__name__}"
        else:
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (401, 403):
                raise JobsAPIError(f"Adzuna rejected the credentials (HTTP {resp.status_code}). Check ADZUNA_APP_ID/KEY.")
            if resp.status_code == 400:
                raise JobsAPIError(f"Adzuna rejected the query (HTTP 400): {resp.text[:150]}")
            last_error = f"HTTP {resp.status_code}"
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    time.sleep(min(int(retry_after), 30))
                    continue
        # exponential backoff with jitter: ~1s, 2s, 4s ...
        time.sleep((2 ** attempt) + random.random())
    raise JobsAPIError(f"gave up after {config.HTTP_MAX_ATTEMPTS} attempts ({last_error})")


def _normalise(raw: dict, query: str) -> dict:
    """Keep only the fields we use, with stable types."""
    return {
        "id": str(raw.get("id", "")),
        "title": (raw.get("title") or "").strip(),
        "company": ((raw.get("company") or {}).get("display_name") or "Unknown").strip(),
        "location": ((raw.get("location") or {}).get("display_name") or "").strip(),
        "created": raw.get("created") or "",
        "description": (raw.get("description") or "").strip(),
        # strip the query string: Adzuna puts our app id in utm_source
        "url": (raw.get("redirect_url") or "").split("?")[0],
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        # Adzuna estimates salary for ads that don't state one. Those are NOT
        # disclosed pay, so we keep the flag and exclude them from pay stats.
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "contract_time": raw.get("contract_time"),
        "source_query": query,
    }


def fetch_postings(what: str, where: str, country: str, max_days_old: int,
                   pages: int, title_only: bool) -> dict:
    """Plain function behind the tool (also handy for tests)."""
    country = country.lower()
    if country not in COUNTRY_CURRENCY:
        return {"query": what, "total_count": None, "postings": [],
                "error": f"country '{country}' is not covered by Adzuna"}
    if not (config.ADZUNA_APP_ID and config.ADZUNA_APP_KEY):
        return {"query": what, "total_count": None, "postings": [],
                "error": "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set"}

    pages = max(1, min(int(pages), config.MAX_PAGES_PER_CALL))
    params = {
        "app_id": config.ADZUNA_APP_ID,
        "app_key": config.ADZUNA_APP_KEY,
        "results_per_page": config.RESULTS_PER_PAGE,
        "max_days_old": max_days_old,
        # default (relevance) order: sorting by date would make every sample look "fresh"
        "content-type": "application/json",
    }
    if title_only:
        params["title_only"] = what
    else:
        params["what"] = what
    if where:
        params["where"] = where

    label = f"{what!r} in {where or country.upper()} ({country}, {max_days_old}d{', title' if title_only else ''})"
    postings: list[dict] = []
    total: Optional[int] = None
    error: Optional[str] = None
    for page in range(1, pages + 1):
        try:
            data = _get_page(country, page, params)
        except JobsAPIError as exc:
            error = str(exc)
            break
        if total is None:
            total = data.get("count")
        results = data.get("results") or []
        postings.extend(_normalise(r, what) for r in results)
        if len(results) < config.RESULTS_PER_PAGE:
            break  # no more pages
    return {"query": label, "total_count": total, "postings": postings, "error": error}


@tool
def search_jobs(what: str, where: str = "", country: str = "in", max_days_old: int = 30,
                pages: int = 2, title_only: bool = True) -> dict:
    """Search live job postings on Adzuna.

    Args:
        what: Job title or keywords, e.g. "data analyst".
        where: City or region, e.g. "Bangalore" or "Texas". Empty string = whole country.
        country: Adzuna country code (in, us, gb, de, au, ca, sg, ...).
        max_days_old: Only postings created within this many days.
        pages: Result pages to fetch, 50 postings each (1-5).
        title_only: True = the words must appear in the job title (precise);
            False = anywhere in the ad (broader, noisier).
    """
    return fetch_postings(what, where, country, max_days_old, pages, title_only)
