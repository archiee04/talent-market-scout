"""Deterministic analysis: every number in the brief is computed here, in
Python, from the postings - never by the LLM. The LLM only extracts skills
per posting (which we verify against the posting text) and writes prose.
"""

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from scout import config

# ----------------------------------------------------------------- salary ----

HOURS_PER_YEAR = 2080
_PERIOD_CUES = {
    "hour": re.compile(r"(per\s*hour|/\s*h(ou)?r\b|hourly|an hour|p\.?h\.?\b)", re.I),
    "day": re.compile(r"(per\s*day|/\s*day|daily rate|a day\b|p\.?d\.?\b)", re.I),
    "month": re.compile(r"(per\s*month|/\s*month|monthly|p\.?m\.?\b|a month\b)", re.I),
}
_MULTIPLIER = {"hour": HOURS_PER_YEAR, "day": 260, "month": 12, "year": 1}

# Below these annual-equivalent amounts a figure is almost certainly not annual.
# (Used only when the ad text gives no period cue.)
_HOURLY_CEILING = {"INR": 3000, "default": 300}
_MONTHLY_CEILING = {"INR": 250_000, "default": 15_000}
# Largest raw figure that can plausibly be a pay rate for that period.
_RAW_CEILING = {
    "hour": _HOURLY_CEILING,
    "day": {"INR": 30_000, "default": 2_500},
    "month": _MONTHLY_CEILING,
}

# Approximate static FX (units per 1 USD). Only used when the user asks for a
# currency different from the market's. Clearly flagged as an approximation.
FX_PER_USD = {
    "USD": 1.0, "INR": 86.0, "GBP": 0.79, "EUR": 0.92, "AUD": 1.52, "CAD": 1.38,
    "SGD": 1.34, "NZD": 1.66, "CHF": 0.88, "ZAR": 18.0, "BRL": 5.6, "MXN": 18.5, "PLN": 3.95,
}


# Plausible annual pay range per currency. A text cue ("per day") is only
# trusted if applying it lands inside this range - ads often say "day-to-day"
# or "daily stand-ups" next to an annual salary.
_PLAUSIBLE_ANNUAL = {"INR": (60_000, 30_000_000), "default": (5_000, 1_500_000)}


def _plausible(annual: float, currency: str) -> bool:
    lo, hi = _PLAUSIBLE_ANNUAL.get(currency, _PLAUSIBLE_ANNUAL["default"])
    return lo <= annual <= hi


def infer_period(amount: float, text: str, currency: str) -> str:
    """Hour / day / month / year for a raw salary figure.

    1. a period cue in the ad text, if it gives a plausible annual figure;
    2. otherwise the magnitude (50 USD is hourly, 5,000 USD monthly, 90,000 yearly).
    """
    for period, pattern in _PERIOD_CUES.items():
        # A cue only counts if the raw figure could be that period's pay:
        # "monthly reports" next to 1,600,000 INR is still an annual salary.
        raw_ok = amount < _RAW_CEILING[period].get(currency, _RAW_CEILING[period]["default"])
        if raw_ok and pattern.search(text) and _plausible(amount * _MULTIPLIER[period], currency):
            return period
    if amount < _HOURLY_CEILING.get(currency, _HOURLY_CEILING["default"]):
        return "hour"
    if amount < _MONTHLY_CEILING.get(currency, _MONTHLY_CEILING["default"]):
        return "month"
    return "year"


def annual_salary(posting: dict, currency: str) -> Optional[tuple[float, str]]:
    """Annualised midpoint of a *disclosed* salary, or None.

    Returns (amount, original_period).
    """
    if posting.get("salary_is_predicted"):
        return None
    lo, hi = posting.get("salary_min"), posting.get("salary_max")
    values = [float(v) for v in (lo, hi) if isinstance(v, (int, float)) and v > 0]
    if not values:
        return None
    mid = sum(values) / len(values)
    period = infer_period(mid, posting.get("description", "") + " " + posting.get("title", ""), currency)
    annual = mid * _MULTIPLIER[period]
    if not _plausible(annual, currency):
        return None  # garbage figure (e.g. "1" or a typo) - treat as undisclosed
    return annual, period


def convert(amount: float, from_cur: str, to_cur: str) -> float:
    return amount / FX_PER_USD[from_cur] * FX_PER_USD[to_cur]


def salary_stats(postings: list[dict], market_currency: str, report_currency: str) -> dict:
    annual: list[tuple[float, str]] = []
    ids: list[str] = []
    for p in postings:
        res = annual_salary(p, market_currency)
        if res:
            annual.append(res)
            ids.append(p["id"])

    period_counts = Counter(period for _, period in annual)
    amounts = sorted(a for a, _ in annual)

    # Drop extreme outliers (Tukey fences) - usually mis-parsed periods.
    removed = 0
    if len(amounts) >= 8:
        q1, _, q3 = statistics.quantiles(amounts, n=4, method="inclusive")
        iqr = q3 - q1
        lo_f, hi_f = q1 - 3 * iqr, q3 + 3 * iqr
        kept = [a for a in amounts if lo_f <= a <= hi_f]
        removed = len(amounts) - len(kept)
        amounts = kept

    convert_note = ""
    if report_currency != market_currency and report_currency in FX_PER_USD and market_currency in FX_PER_USD:
        amounts = [convert(a, market_currency, report_currency) for a in amounts]
        convert_note = f"Converted from {market_currency} at approximate static rates."
    else:
        report_currency = market_currency

    out = {
        "currency": report_currency,
        "period": "year",
        "n_postings": len(postings),
        "n_disclosed": len(amounts),
        "disclosure_share": round(len(annual) / len(postings), 3) if postings else 0.0,
        "n_predicted_excluded": sum(1 for p in postings if p.get("salary_is_predicted")),
        "original_periods": dict(period_counts),
        "outliers_removed": removed,
        "median": None, "p25": None, "p75": None, "min": None, "max": None,
        "convert_note": convert_note,
        "sample_ids": ids[:5],
    }
    if amounts:
        out["median"] = round(statistics.median(amounts))
        out["min"], out["max"] = round(amounts[0]), round(amounts[-1])
        if len(amounts) >= 2:
            q1, _, q3 = statistics.quantiles(amounts, n=4, method="inclusive")
            out["p25"], out["p75"] = round(q1), round(q3)
        else:
            out["p25"] = out["p75"] = out["median"]
    return out


# ---------------------------------------------------------------- demand -----

def _parse_date(value: str) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def demand_stats(postings: list[dict], market_total: Optional[int], now: Optional[datetime] = None) -> dict:
    now = now or datetime.now(timezone.utc)
    ages = []
    for p in postings:
        d = _parse_date(p.get("created", ""))
        if d:
            if d.tzinfo is None:
                d = d.replace(tzinfo=timezone.utc)
            ages.append(max(0, (now - d).days))
    employers = Counter(p["company"] for p in postings if p.get("company") and p["company"] != "Unknown")
    n = len(postings)
    top = employers.most_common(5)
    return {
        "n_postings": n,
        "market_total": market_total,
        "n_dated": len(ages),
        "median_age_days": round(statistics.median(ages)) if ages else None,
        "share_last_7d": round(sum(a <= 7 for a in ages) / len(ages), 3) if ages else None,
        "share_last_14d": round(sum(a <= 14 for a in ages) / len(ages), 3) if ages else None,
        "n_employers": len(employers),
        "top_employers": [{"company": c, "postings": k} for c, k in top],
        "top5_employer_share": round(sum(k for _, k in top) / n, 3) if n else 0.0,
    }


# ---------------------------------------------------------------- skills -----

# Spelling variants that should count as one skill. Key = canonical name.
SKILL_ALIASES = {
    "PostgreSQL": ["postgres", "postgresql", "psql"],
    "JavaScript": ["javascript", "js", "ecmascript"],
    "TypeScript": ["typescript", "ts"],
    "Node.js": ["node", "nodejs", "node.js"],
    "React": ["react", "reactjs", "react.js"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Machine Learning": ["machine learning", "ml"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi"],
    "Google Cloud": ["gcp", "google cloud", "google cloud platform"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "C#": ["c#", "csharp", "c sharp"],
    "C++": ["c++", "cpp"],
    "Go": ["golang", "go"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "CI/CD": ["ci/cd", "cicd", "ci cd", "continuous integration"],
    "AutoCAD": ["autocad", "auto cad"],
    "SQL": ["sql"],
    "Python": ["python"],
    "Tableau": ["tableau"],
    "Communication": ["communication", "communication skills"],
}


def skill_key(name: str) -> str:
    """Spelling-insensitive key: lower-case, keep letters/digits/+/#."""
    return re.sub(r"[^a-z0-9+#]", "", name.lower())


_ALIAS_TO_CANON = {skill_key(a): canon for canon, aliases in SKILL_ALIASES.items() for a in aliases + [canon]}


def canonical_skill(name: str) -> str:
    key = skill_key(name)
    return _ALIAS_TO_CANON.get(key, name.strip())


def _skill_in_text(skill: str, text_lower: str, text_key: str) -> bool:
    """True if the skill (or a known alias) is literally present in the ad."""
    canon = canonical_skill(skill)
    variants = set(SKILL_ALIASES.get(canon, [])) | {canon.lower(), skill.lower()}
    for v in variants:
        v = v.strip()
        if not v:
            continue
        if len(skill_key(v)) <= 3:
            # short tokens (js, ml, go, sql, c#) need a word-boundary match
            if re.search(rf"(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])", text_lower):
                return True
        elif skill_key(v) in text_key:
            return True
    return False


def skill_stats(postings: list[dict], batch_results: list[dict]) -> dict:
    """Merge per-batch LLM extractions into counts, once per posting.

    A skill only counts for a posting if it is actually present in that
    posting's title/description - this drops hallucinated skills.
    """
    by_id = {p["id"]: p for p in postings}
    per_posting: dict[str, set[str]] = {}
    dropped = 0
    for batch in batch_results:
        for item in batch.get("postings", []):
            pid = str(item.get("posting_id", ""))
            p = by_id.get(pid)
            if not p:
                continue  # id the model invented
            text = f"{p['title']} {p['description']}"
            tl, tk = text.lower(), skill_key(text)
            for raw in item.get("skills", []):
                if not raw or not raw.strip():
                    continue
                if _skill_in_text(raw, tl, tk):
                    per_posting.setdefault(pid, set()).add(canonical_skill(raw))
                else:
                    dropped += 1

    counts: Counter = Counter()
    examples: dict[str, list[str]] = {}
    # Merge case variants not in the alias table ("Data analysis" / "data analysis")
    display: dict[str, Counter] = {}
    for pid, skills in per_posting.items():
        seen_keys = set()
        for s in skills:
            k = skill_key(s)
            if k in seen_keys:
                continue
            seen_keys.add(k)
            counts[k] += 1
            display.setdefault(k, Counter())[s] += 1
            examples.setdefault(k, []).append(pid)

    n = len(postings)
    top = []
    for k, c in counts.most_common(15):
        name = display[k].most_common(1)[0][0]
        top.append({"skill": name, "postings": c, "share": round(c / n, 3) if n else 0.0,
                    "sample_ids": examples[k][:5]})
    return {
        "n_postings": n,
        "n_with_skills": len(per_posting),
        "skills_dropped_unverified": dropped,
        "top_skills": top,
    }


# Vocabulary for the no-LLM fallback extractor (used only if skill extraction
# by the model fails for a batch). Deliberately small and generic.
FALLBACK_VOCAB = list(SKILL_ALIASES) + [
    "Java", "R", "Spark", "Hadoop", "Snowflake", "Databricks", "Airflow", "dbt", "Looker", "SAS",
    "Statistics", "Data Visualization", "ETL", "Docker", "Terraform", "Linux", "Git", "Agile",
    "Scrum", "REST", "GraphQL", "Django", "Flask", "Spring", "Angular", "Vue", "HTML", "CSS",
    "Salesforce", "SAP", "Jira", "Figma", "SolidWorks", "MATLAB", "Revit", "Stakeholder Management",
    "Project Management", "Leadership", "Problem Solving", "Deep Learning", "NLP", "TensorFlow", "PyTorch",
]


def keyword_skills(posting: dict) -> list[str]:
    text = f"{posting['title']} {posting['description']}"
    tl, tk = text.lower(), skill_key(text)
    return [s for s in FALLBACK_VOCAB if _skill_in_text(s, tl, tk)]


def top_titles(postings: list[dict], k: int = 5) -> list[dict]:
    c = Counter(re.sub(r"\s+", " ", p["title"]).strip().title() for p in postings if p.get("title"))
    return [{"title": t, "postings": n} for t, n in c.most_common(k)]


# ------------------------------------------------------------- confidence ----

def confidence_for(n: int) -> str:
    """Confidence is driven by how many postings back a finding."""
    if n >= config.CONFIDENCE_HIGH_MIN:
        return "High"
    if n >= config.CONFIDENCE_MEDIUM_MIN:
        return "Medium"
    return "Low"


def pct(x) -> str | None:
    return None if x is None else f"{x:.0%}"


def money(x) -> str | None:
    return None if x is None else f"{x:,.0f}"


def build_evidence(demand: dict, salary: dict, skills: dict, titles: list[dict], shortfall: bool) -> dict[str, dict]:
    """Evidence items the LLM may cite. Each carries its own `n` and confidence."""
    ev: dict[str, dict] = {}

    def add(key, n, facts, sample_ids=None):
        conf = confidence_for(n)
        if shortfall and conf == "High":
            conf = "Medium"  # sample below target even after broadening
        ev[key] = {"n": n, "confidence": conf, "facts": facts, "sample_ids": (sample_ids or [])[:5]}

    n = demand["n_postings"]
    add("demand.volume", n, {
        "postings_analysed": n,
        "adzuna_total_matching_ads": demand["market_total"],
        "distinct_employers": demand["n_employers"],
    })
    if demand["n_dated"]:
        add("demand.recency", demand["n_dated"], {
            "median_age_days": demand["median_age_days"],
            "share_posted_last_7_days": pct(demand["share_last_7d"]),
            "share_posted_last_14_days": pct(demand["share_last_14d"]),
        })
    if demand["top_employers"]:
        add("demand.top_employers", n, {
            "top_employers": demand["top_employers"],
            "top5_share_of_postings": pct(demand["top5_employer_share"]),
        })
    add("pay.disclosure", n, {
        "share_disclosing_pay": pct(salary["disclosure_share"]),
        "postings_with_estimated_pay_excluded": salary["n_predicted_excluded"],
    })
    if salary["n_disclosed"]:
        add("pay.range", salary["n_disclosed"], {
            "currency": salary["currency"], "period": "year",
            "median": money(salary["median"]), "p25": money(salary["p25"]), "p75": money(salary["p75"]),
            "postings_with_pay": salary["n_disclosed"],
            "original_periods": salary["original_periods"],
        }, salary["sample_ids"])
    for s in skills["top_skills"][:10]:
        add(f"skills.{skill_key(s['skill'])}", s["postings"], {
            "skill": s["skill"], "postings_mentioning": s["postings"], "share_of_postings": pct(s["share"]),
        }, s["sample_ids"])
    if titles:
        add("titles.common", n, {"most_common_titles": titles})
    return ev
