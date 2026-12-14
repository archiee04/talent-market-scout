"""Offline tests for the deterministic parts (no API keys needed).

Run:  python -m pytest -q
"""

from datetime import datetime, timezone

from scout import analytics, config
from scout.nodes import route_after_fetch, route_after_intake


def post(i, title="Data Analyst", company="Acme", desc="", smin=None, smax=None, predicted=False, created="2026-12-10T00:00:00Z"):
    return {"id": str(i), "title": title, "company": company, "location": "Bangalore", "created": created,
            "description": desc, "url": "", "salary_min": smin, "salary_max": smax,
            "salary_is_predicted": predicted, "source_query": "x"}


def test_predicted_salaries_are_not_disclosed_pay():
    posts = [post(1, smin=600000, smax=800000), post(2, smin=900000, smax=900000, predicted=True)]
    s = analytics.salary_stats(posts, "INR", "INR")
    assert s["n_disclosed"] == 1 and s["median"] == 700000
    assert s["disclosure_share"] == 0.5 and s["n_predicted_excluded"] == 1


def test_hourly_and_monthly_are_annualised():
    assert analytics.annual_salary(post(1, smin=50, smax=50), "USD") == (50 * 2080, "hour")
    assert analytics.annual_salary(post(2, smin=5000, smax=5000, desc="paid per month"), "USD") == (60000, "month")
    assert analytics.annual_salary(post(3, smin=90000, smax=110000), "USD") == (100000, "year")
    assert analytics.annual_salary(post(4), "USD") is None  # no salary at all


def test_skill_variants_merge_and_count_once_per_posting():
    posts = [post(1, desc="We use Postgres and PostgreSQL daily"), post(2, desc="Strong postgresql + python")]
    batches = [{"postings": [{"posting_id": "1", "skills": ["Postgres", "PostgreSQL"]},
                             {"posting_id": "2", "skills": ["PostgreSQL", "Python"]}]}]
    top = {s["skill"]: s["postings"] for s in analytics.skill_stats(posts, batches)["top_skills"]}
    assert top["PostgreSQL"] == 2 and top["Python"] == 1


def test_hallucinated_skills_and_ids_are_dropped():
    posts = [post(1, desc="Excel and SQL")]
    batches = [{"postings": [{"posting_id": "1", "skills": ["Excel", "Kubernetes"]},
                             {"posting_id": "999", "skills": ["SQL"]}]}]
    s = analytics.skill_stats(posts, batches)
    assert [x["skill"] for x in s["top_skills"]] == ["Excel"]
    assert s["skills_dropped_unverified"] == 1


def test_confidence_thresholds():
    assert analytics.confidence_for(config.CONFIDENCE_HIGH_MIN) == "High"
    assert analytics.confidence_for(config.CONFIDENCE_MEDIUM_MIN) == "Medium"
    assert analytics.confidence_for(3) == "Low"


def test_demand_recency_and_employers():
    now = datetime(2026, 12, 14, tzinfo=timezone.utc)
    posts = [post(1, company="A", created="2026-12-13T00:00:00Z"), post(2, company="A", created="2026-11-01T00:00:00Z"),
             post(3, company="B", created="bad-date")]
    d = analytics.demand_stats(posts, 1234, now)
    assert d["n_dated"] == 2 and d["share_last_7d"] == 0.5
    assert d["top_employers"][0] == {"company": "A", "postings": 2}


def test_routing_decisions():
    assert route_after_intake({"is_clear": False}) == "clarify"
    assert route_after_intake({"is_clear": True}) == "plan"
    few = [post(i) for i in range(5)]
    assert route_after_fetch({"postings": few, "fetch_attempts": 1}) == "broaden"
    assert route_after_fetch({"postings": few, "fetch_attempts": 1, "fetch_fatal": True}) != "broaden"
    sends = route_after_fetch({"postings": few, "fetch_attempts": 3})  # retries used up -> analyse anyway
    assert len(sends) == 1 and sends[0].node == "analyse_batch"
    many = [post(i) for i in range(230)]
    assert len(route_after_fetch({"postings": many, "fetch_attempts": 1})) == 5  # >200 -> 5 parallel batches
    assert route_after_fetch({"postings": [], "fetch_attempts": 3}) == "aggregate"


def test_misleading_period_cue_is_ignored_when_implausible():
    # "day-to-day" next to an annual INR salary must not be read as a daily rate
    p = post(1, smin=1_500_000, smax=1_900_000, desc="Handle day-to-day reporting; paid 15-19 LPA a day one start")
    assert analytics.annual_salary(p, "INR") == (1_700_000, "year")
    assert analytics.annual_salary(post(2, smin=1, smax=1), "USD") is None  # junk figure


def test_period_cue_ignored_when_raw_figure_is_clearly_annual():
    # regression: "monthly" in the ad text next to a 12-20 LPA salary was read as per-month (1.92 crore/yr)
    p = post(1, smin=1_200_000, smax=2_000_000, desc="Prepare monthly MIS reports")
    assert analytics.annual_salary(p, "INR") == (1_600_000, "year")
    assert analytics.annual_salary(post(2, smin=40_000, smax=40_000, desc="Rs 40,000 per month"), "INR") == (480_000, "month")
