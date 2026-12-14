"""Graph nodes. Each takes the state and returns only the keys it changes.

Routing functions (route_*) hold the two decisions the graph makes:
  * route_after_intake - request clear? -> plan, else pause and ask
  * route_after_fetch  - enough postings? -> analyse, else broaden (max 2x)
"""

import json
import logging
import re
from datetime import date, datetime, timezone

from langgraph.config import get_config, get_store
from langgraph.types import Send, interrupt
from pydantic import ValidationError

from scout import analytics, config, prompts
from scout.llm import structured, with_tools
from scout.render import render_markdown
from scout.schemas import (BatchSkills, BriefDraft, DraftInsight, DraftOutlook, DraftRecommendations,
                           HiringRequest, Insight, IntakeAssessment, MarketBrief, QA, Recommendations,
                           RunNotes, SalaryBand, SearchPlan)
from scout.state import ScoutState
from scout.tools import COUNTRY_CURRENCY, search_jobs

log = logging.getLogger("scout")

FATAL_FETCH_MARKERS = ("credentials", "are not set", "not covered by Adzuna")


# --------------------------------------------------------------- helpers ----

def _user_id() -> str:
    try:
        return get_config().get("configurable", {}).get("user_id", "default")
    except Exception:
        return "default"


def _load_prefs() -> dict:
    try:
        item = get_store().get(("prefs", _user_id()), "settings")
        return dict(item.value) if item else {}
    except Exception:
        return {}


def _save_prefs(**updates) -> None:
    try:
        prefs = _load_prefs()
        prefs.update({k: v for k, v in updates.items() if v})
        get_store().put(("prefs", _user_id()), "settings", prefs)
    except Exception as exc:  # memory is a nice-to-have; never fail the run on it
        log.warning("could not save preferences: %s", exc)


def _new_items(existing: list[str] | None, new: list[str]) -> list[str]:
    seen = set(existing or [])
    return [x for x in new if x and x not in seen]


# ------------------------------------------------------- 1. intake --------

def intake(state: ScoutState) -> dict:
    """Parse the request and decide whether it is clear enough to search."""
    rounds = state.get("clarify_rounds", 0)
    prefs = _load_prefs()
    qa_text = "\n".join(
        f"- Q: {' | '.join(q['questions'])}\n  A: {q['answer']}" for q in state.get("qa_log", [])
    ) or "(none)"
    result: IntakeAssessment = structured(IntakeAssessment).invoke(prompts.INTAKE.format(
        today=date.today().isoformat(),
        raw_request=state["raw_request"],
        qa_log=qa_text,
        prefs=json.dumps(prefs) if prefs else "(none)",
        rounds=rounds,
        max_rounds=config.MAX_CLARIFY_ROUNDS,
    ))

    is_clear = result.is_clear and bool(result.request.role.strip())
    assumptions = list(result.assumptions)
    questions = [q for q in result.questions if q.strip()][:3]
    if not is_clear and not questions:
        questions = [f"Could you be more specific about the role and location in '{state['raw_request']}'?"]
    if not is_clear and rounds >= config.MAX_CLARIFY_ROUNDS:
        # Hard stop on asking: proceed with the best interpretation and say so.
        is_clear = True
        assumptions.append(
            f"Request stayed ambiguous after {rounds} clarification rounds; "
            f"proceeding with '{result.request.role}' in '{result.request.location or result.request.country.upper()}'."
        )

    req = result.request
    if req.currency:
        req.currency = req.currency.upper()
        _save_prefs(currency=req.currency)
    elif prefs.get("currency"):
        req.currency = prefs["currency"]
        assumptions.append(f"Reporting pay in {req.currency} (remembered preference).")

    return {
        "request": req.model_dump(),
        "is_clear": is_clear,
        "pending_questions": [] if is_clear else questions,
        "assumptions": _new_items(state.get("assumptions"), assumptions),
    }


def route_after_intake(state: ScoutState) -> str:
    return "plan" if state.get("is_clear") else "clarify"


# --------------------------------------------- 2. clarify (human pause) ----

def clarify(state: ScoutState) -> dict:
    """Pause the graph and wait for the user's answers.

    interrupt() saves the state via the checkpointer and returns control to
    the caller. When the caller invokes the graph again with
    Command(resume=answer) on the same thread_id, this node re-runs and
    interrupt() returns `answer` instead of pausing.
    """
    questions = state.get("pending_questions", [])
    answer = interrupt({"kind": "clarify", "questions": questions})
    if isinstance(answer, dict):
        answer = answer.get("answer", "")
    answer = str(answer or "").strip() or "(no answer given)"
    return {
        "qa_log": [{"questions": questions, "answer": answer}],
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
        "pending_questions": [],
    }


# --------------------------------------------------------- 3. plan --------

def _fallback_plan(req: HiringRequest) -> SearchPlan:
    words = [w for w in re.findall(r"[a-z]+", req.role.lower()) if len(w) > 2]
    return SearchPlan(
        title_variants=[req.role], location=req.location, broader_location="",
        country=req.country, max_days_old=30, target_postings=config.DEFAULT_TARGET_POSTINGS,
        relevance_keywords=words[-1:] or [req.role.lower()],
    )


def plan(state: ScoutState) -> dict:
    req = HiringRequest(**state["request"])
    warnings = []
    try:
        p: SearchPlan = structured(SearchPlan).invoke(prompts.PLAN.format(
            request=req.model_dump_json(), today=date.today().isoformat()))
        p.country = req.country  # intake already resolved the country
    except Exception as exc:
        warnings.append(f"Search planning by the LLM failed ({type(exc).__name__}); used a simple default plan.")
        p = _fallback_plan(req)
    return {"plan": p.model_dump(), "fetch_attempts": 0, "warnings": warnings}


def review_plan(state: ScoutState) -> dict:
    """Optional second pause: the user approves or edits the plan before any API call."""
    if not state.get("review_plan"):
        return {}
    decision = interrupt({"kind": "plan_review", "plan": state["plan"]})
    edits = decision.get("plan") if isinstance(decision, dict) else None
    if not edits:
        return {}
    try:
        new_plan = SearchPlan(**{**state["plan"], **edits})
    except ValidationError as exc:
        return {"warnings": [f"Plan edits were invalid and ignored: {exc.errors()[0]['msg']}"]}
    return {"plan": new_plan.model_dump(), "assumptions": ["User edited the search plan before fetching."]}


# -------------------------------------------------------- 4. fetch --------

def _planned_calls(p: SearchPlan) -> list[dict]:
    """Deterministic tool calls, used if the model does not issue any."""
    per_call = max(1, min(config.MAX_PAGES_PER_CALL, -(-p.target_postings // (50 * len(p.title_variants)))))
    return [{"what": t, "where": p.location, "country": p.country, "max_days_old": p.max_days_old,
             "pages": per_call, "title_only": True} for t in p.title_variants]


def _dedupe_key(p: dict) -> str:
    norm = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
    return f"{norm(p['title'])}|{norm(p['company'])}|{norm(p['location'])}"


def fetch(state: ScoutState) -> dict:
    """Let the model decide the search_jobs calls, run them, merge and dedupe."""
    p = SearchPlan(**state["plan"])
    attempt = state.get("fetch_attempts", 0) + 1
    broaden_note = state.get("broaden_note", "")
    warnings: list[str] = []

    calls: list[dict] = []
    try:
        msg = with_tools([search_jobs]).invoke(prompts.FETCH.format(
            plan=p.model_dump_json(indent=1), attempt=attempt,
            max_attempts=1 + config.MAX_BROADEN_RETRIES, broaden_note=broaden_note,
            max_calls=config.MAX_TOOL_CALLS_PER_FETCH, target=p.target_postings))
        calls = [tc["args"] for tc in (msg.tool_calls or []) if tc["name"] == "search_jobs"]
    except Exception as exc:
        warnings.append(f"Model could not plan tool calls ({type(exc).__name__}); ran the search plan directly.")
    if not calls:
        calls = _planned_calls(p)
    calls = calls[: config.MAX_TOOL_CALLS_PER_FETCH]
    # Guard rail: the model picks queries, but the main (first) query must
    # request enough pages to be able to reach the target sample.
    needed = min(config.MAX_PAGES_PER_CALL, -(-p.target_postings // config.RESULTS_PER_PAGE))
    calls[0] = {**calls[0], "pages": max(int(calls[0].get("pages", 1) or 1), needed)}

    existing = state.get("postings", []) or []
    seen_ids = {x["id"] for x in existing}
    seen_keys = {_dedupe_key(x) for x in existing}
    merged = list(existing)
    queries, fatal, raw_count, dupes, irrelevant = [], False, 0, 0, 0
    market_total = state.get("market_total")

    for args in calls:
        args = {**args, "country": str(args.get("country") or p.country).lower()}
        if args["country"] not in COUNTRY_CURRENCY:
            args["country"] = p.country
        result = search_jobs.invoke(args)
        queries.append(f"[attempt {attempt}] {result['query']}: {len(result['postings'])} returned"
                       + (f", error: {result['error']}" if result["error"] else ""))
        if result["error"]:
            warnings.append(f"Jobs API: {result['error']}")
            fatal = fatal or any(m in result["error"] for m in FATAL_FETCH_MARKERS)
        if market_total is None and result["total_count"] is not None:
            market_total = result["total_count"]  # first (most specific) query of the first attempt
        for post in result["postings"]:
            raw_count += 1
            key = _dedupe_key(post)
            if not post["id"] or post["id"] in seen_ids or key in seen_keys:
                dupes += 1
                continue
            title = post["title"].lower()
            if p.relevance_keywords and not any(k in title for k in p.relevance_keywords):
                irrelevant += 1
                continue
            seen_ids.add(post["id"])
            seen_keys.add(key)
            merged.append(post)

    if len(merged) > config.MAX_TARGET_POSTINGS:
        merged.sort(key=lambda x: x.get("created", ""), reverse=True)
        warnings.append(f"Kept the {config.MAX_TARGET_POSTINGS} most recent of {len(merged)} postings to bound cost.")
        merged = merged[: config.MAX_TARGET_POSTINGS]

    queries.append(f"[attempt {attempt}] {raw_count} raw -> {dupes} duplicates, {irrelevant} off-target titles removed -> {len(merged)} total kept")
    return {"postings": merged, "fetch_attempts": attempt, "queries_run": queries,
            "warnings": warnings, "market_total": market_total, "fetch_fatal": fatal}


def route_after_fetch(state: ScoutState):
    n = len(state.get("postings", []))
    retries_used = state.get("fetch_attempts", 1) - 1
    if n < config.MIN_POSTINGS and retries_used < config.MAX_BROADEN_RETRIES and not state.get("fetch_fatal"):
        return "broaden"
    if n == 0:
        return "aggregate"
    # Fan out: one analyse_batch task per BATCH_SIZE postings, run in parallel.
    posts = state["postings"]
    batches = [posts[i:i + config.BATCH_SIZE] for i in range(0, len(posts), config.BATCH_SIZE)]
    return [Send("analyse_batch", {"batch": b, "batch_index": i}) for i, b in enumerate(batches)]


def broaden(state: ScoutState) -> dict:
    """Widen the plan (location, date range, titles) before fetching again."""
    p = SearchPlan(**state["plan"])
    level = state.get("fetch_attempts", 1)  # 1 -> first broadening, 2 -> second
    n = len(state.get("postings", []))
    if p.generic_title and p.generic_title.lower() not in [t.lower() for t in p.title_variants]:
        p.title_variants = p.title_variants[:4] + [p.generic_title]
        p.relevance_keywords = list(dict.fromkeys(p.relevance_keywords + p.generic_title.lower().split()[-1:]))
    if level == 1:
        old = p.location
        p.location = p.broader_location
        p.max_days_old = min(180, max(60, p.max_days_old * 2))
        what = f"location '{old or 'country'}' -> '{p.location or 'whole country'}', postings up to {p.max_days_old} days old"
    else:
        p.location = ""
        p.max_days_old = 180
        what = f"whole country, up to {p.max_days_old} days old, keyword (not title-only) search"
    note = prompts.BROADEN_NOTES[min(level, 2)].format(broader_location=p.location, days=p.max_days_old)
    return {
        "plan": p.model_dump(),
        "broaden_note": note,
        "assumptions": [f"Only {n} relevant postings after attempt {level}; broadened search ({what})."],
    }


# ---------------------------------------------- 5. analyse (parallel) -----

def _extract_skills(batch: list[dict]) -> list[dict]:
    text = "\n\n".join(
        f"posting_id: {p['id']}\ntitle: {p['title']}\ndescription: {p['description'][:900]}" for p in batch)
    out: BatchSkills = structured(BatchSkills).invoke(prompts.SKILLS.format(postings=text))
    return out.model_dump()["postings"]


def analyse_batch(payload: dict) -> dict:
    """One parallel worker: extract skills for up to BATCH_SIZE postings.

    Degrades in steps instead of failing: whole batch -> two halves ->
    keyword matching against a fixed vocabulary (flagged in run notes).
    """
    batch, idx = payload["batch"], payload["batch_index"]
    try:
        return {"batch_results": [{"batch_index": idx, "postings": _extract_skills(batch)}]}
    except Exception as first_exc:
        results, fallback_n = [], 0
        mid = max(1, len(batch) // 2)
        for half in (batch[:mid], batch[mid:]):
            if not half:
                continue
            try:
                results += _extract_skills(half)
            except Exception:
                fallback_n += len(half)
                results += [{"posting_id": p["id"], "skills": analytics.keyword_skills(p)} for p in half]
        warn = []
        if fallback_n:
            warn.append(f"LLM skill extraction failed for {fallback_n} postings in batch {idx + 1} "
                        f"({type(first_exc).__name__}); used keyword matching against a fixed vocabulary for those.")
        return {"batch_results": [{"batch_index": idx, "postings": results}], "warnings": warn}


def aggregate(state: ScoutState) -> dict:
    """Merge batch results and compute every number in Python."""
    posts = state.get("postings", [])
    req = HiringRequest(**state["request"])
    market_cur = COUNTRY_CURRENCY.get(SearchPlan(**state["plan"]).country, "USD")
    report_cur = req.currency or market_cur

    demand = analytics.demand_stats(posts, state.get("market_total"))
    salary = analytics.salary_stats(posts, market_cur, report_cur)
    skills = analytics.skill_stats(posts, state.get("batch_results", []))
    titles = analytics.top_titles(posts)
    shortfall = len(posts) < config.MIN_POSTINGS

    warnings = []
    if shortfall:
        warnings.append(f"Only {len(posts)} relevant postings found after {state.get('fetch_attempts', 1)} search attempt(s) "
                        f"(target minimum {config.MIN_POSTINGS}); findings are directional.")
    if report_cur != market_cur and not salary["convert_note"]:
        warnings.append(f"Could not convert pay to {report_cur}; reported in {market_cur}.")
    if salary["original_periods"].keys() - {"year"}:
        warnings.append(f"Some pay figures were hourly/daily/monthly and were annualised: {salary['original_periods']}.")
    if salary["convert_note"]:
        warnings.append(salary["convert_note"])
    if skills["skills_dropped_unverified"]:
        warnings.append(f"{skills['skills_dropped_unverified']} extracted skill mentions were dropped because they did not appear in the posting text.")

    stats = {"demand": demand, "salary": salary, "skills": skills, "titles": titles, "shortfall": shortfall}
    return {"stats": stats, "evidence": analytics.build_evidence(demand, salary, skills, titles, shortfall),
            "warnings": warnings}


# --------------------------------------------------------- 6. brief -------

def _fallback_draft(req: HiringRequest, stats: dict, evidence: dict) -> BriefDraft:
    """Template brief used when the LLM is unavailable - numbers still from code."""
    d, s, k = stats["demand"], stats["salary"], stats["skills"]
    insights = [DraftInsight(evidence_key="demand.volume",
                             finding=f"{d['n_postings']} relevant postings analysed from {d['n_employers']} employers.")]
    if "pay.range" in evidence:
        insights.append(DraftInsight(evidence_key="pay.range",
                                     finding=f"Disclosed pay median {s['median']:,} {s['currency']}/year (middle 50%: {s['p25']:,}-{s['p75']:,})."))
    insights.append(DraftInsight(evidence_key="pay.disclosure",
                                 finding=f"{s['disclosure_share']:.0%} of postings disclose pay."))
    for sk in k["top_skills"][:3]:
        insights.append(DraftInsight(evidence_key=f"skills.{analytics.skill_key(sk['skill'])}",
                                     finding=f"{sk['skill']} is requested in {sk['postings']} postings ({sk['share']:.0%})."))
    title = stats["titles"][0]["title"] if stats["titles"] else req.role
    return BriefDraft(
        summary=f"{d['n_postings']} recent {req.role} postings were found for {req.location or req.country.upper()}. "
                "This brief was generated from templates because the language model was unavailable.",
        insights=insights[:8] if len(insights) >= 3 else insights + insights[:3 - len(insights)],
        recommendations=DraftRecommendations(
            job_title=title, lead_skills=[x["skill"] for x in k["top_skills"][:5]] or [req.role],
            rationale="Most common title and most-requested skills in the postings."),
        hiring_outlook=DraftOutlook(rating="Competitive", reason="Default rating - the language model was unavailable to judge."),
    )


def write_brief(state: ScoutState) -> dict:
    req = HiringRequest(**state["request"])
    stats, evidence = state.get("stats", {}), state.get("evidence", {})
    warnings = list(state.get("warnings", []))
    posts = state.get("postings", [])

    if not posts:
        draft = BriefDraft(
            summary=f"No usable postings were found for {req.role} in {req.location or req.country.upper()}, "
                    "so no market figures can be given.",
            insights=[DraftInsight(evidence_key="none", finding="No postings found - see run notes.")] * 3,
            recommendations=DraftRecommendations(job_title=req.role, lead_skills=[req.role], rationale="Not enough data."),
            hiring_outlook=DraftOutlook(
                rating="Hard to fill",
                reason=("The jobs API could not be queried (see warnings), so there is no evidence to judge the market."
                        if state.get("fetch_fatal") else
                        "No live postings were found even after broadening the search - a very thin market, or the title is uncommon.")),
        )
    else:
        compact = {k: {"n": v["n"], **v["facts"]} for k, v in evidence.items()}
        try:
            draft = structured(BriefDraft).invoke(prompts.BRIEF.format(
                role=req.role, location=req.location or req.country.upper(), seniority=req.seniority or "none given",
                evidence=json.dumps(compact, indent=1, default=str),
                shortfall=stats.get("shortfall"), assumptions=state.get("assumptions") or "none"))
        except Exception as exc:
            warnings.append(f"Brief writing by the LLM failed ({type(exc).__name__}); used a template brief.")
            draft = _fallback_draft(req, stats, evidence)

    # Re-attach confidence and posting counts from the evidence - never from the LLM.
    insights = []
    for di in draft.insights:
        ev = evidence.get(di.evidence_key)
        if not ev:
            continue  # cites evidence that doesn't exist -> drop
        insights.append(Insight(finding=di.finding, confidence=ev["confidence"], postings_count=ev["n"],
                                evidence_key=di.evidence_key, sample_posting_ids=ev["sample_ids"]))
    if posts and len(insights) < len(draft.insights):
        warnings.append(f"{len(draft.insights) - len(insights)} drafted insight(s) cited unknown evidence and were removed.")

    known_skills = {analytics.skill_key(s["skill"]): s["skill"] for s in stats.get("skills", {}).get("top_skills", [])}
    lead = [known_skills[analytics.skill_key(s)] for s in draft.recommendations.lead_skills if analytics.skill_key(s) in known_skills]
    lead = list(dict.fromkeys(lead)) or list(known_skills.values())[:5]

    sal = stats.get("salary") or {}
    band = SalaryBand(currency=sal.get("currency") or req.currency or COUNTRY_CURRENCY.get(req.country, "USD"),
                      low=sal.get("p25"), median=sal.get("median"), high=sal.get("p75"),
                      based_on_postings=sal.get("n_disclosed", 0),
                      note=(f"Middle 50% of disclosed, annualised pay ({analytics.confidence_for(sal['n_disclosed'])} confidence"
                            + (" - directional only, very few postings disclose pay" if sal["n_disclosed"] < config.CONFIDENCE_MEDIUM_MIN else "")
                            + ").") if sal.get("n_disclosed") else "No disclosed pay in the sample.")

    brief = MarketBrief(
        role=req.role,
        location=req.location or req.country.upper(),
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=draft.summary,
        insights=insights,
        recommendations=Recommendations(job_title=draft.recommendations.job_title, salary_band=band,
                                        lead_skills=lead, rationale=draft.recommendations.rationale),
        hiring_outlook=draft.hiring_outlook,
        run_notes=RunNotes(
            questions_asked=[QA(**q) for q in state.get("qa_log", [])],
            postings_analysed=len(posts),
            fetch_attempts=state.get("fetch_attempts", 0),
            queries_run=state.get("queries_run", []),
            assumptions=state.get("assumptions", []),
            warnings=list(dict.fromkeys(warnings)),
        ),
    )
    data = brief.model_dump()
    return {"brief": data, "brief_markdown": render_markdown(data)}
