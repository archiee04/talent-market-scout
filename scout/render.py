"""Render a MarketBrief (as a dict) to readable Markdown."""

_BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}
_OUTLOOK = {"Favourable": "🟢 Favourable", "Competitive": "🟠 Competitive", "Hard to fill": "🔴 Hard to fill"}


def _money(v, cur):
    return f"{v:,.0f} {cur}" if isinstance(v, (int, float)) else "n/a"


def render_markdown(b: dict) -> str:
    r, band, notes = b["recommendations"], b["recommendations"]["salary_band"], b["run_notes"]
    out = [
        f"# Talent Market Brief: {b['role']} — {b['location']}",
        f"_Generated {b['generated_at']} from {notes['postings_analysed']} live postings (Adzuna)._",
        "",
        "## Summary",
        b["summary"],
        "",
        f"## Hiring outlook: {_OUTLOOK.get(b['hiring_outlook']['rating'], b['hiring_outlook']['rating'])}",
        b["hiring_outlook"]["reason"],
        "",
        "## Insights",
        "| # | Finding | Confidence | Postings |",
        "|---|---|---|---|",
    ]
    for i, ins in enumerate(b["insights"], 1):
        out.append(f"| {i} | {ins['finding'].replace('|', '/')} | {_BADGE[ins['confidence']]} | {ins['postings_count']} |")
    out += [
        "",
        "_Confidence = postings behind the finding: High ≥ 30, Medium 10–29, Low < 10 "
        "(capped at Medium when the search fell short of the minimum sample)._",
        "",
        "## Recommendations",
        f"- **Job title:** {r['job_title']}",
        f"- **Salary band ({band['currency']}/{band['period']}):** "
        f"{_money(band['low'], band['currency'])} – {_money(band['high'], band['currency'])}"
        f" (median {_money(band['median'], band['currency'])}; {band['based_on_postings']} postings with disclosed pay). {band['note']}",
        f"- **Lead the JD with:** {', '.join(r['lead_skills'])}",
        f"- **Why:** {r['rationale']}",
        "",
        "## Run notes",
        f"- Postings analysed: {notes['postings_analysed']} (fetch attempts: {notes['fetch_attempts']})",
    ]
    if notes["questions_asked"]:
        out.append("- Clarifying questions:")
        for qa in notes["questions_asked"]:
            for q in qa["questions"]:
                out.append(f"  - Q: {q}")
            out.append(f"  - **A:** {qa['answer']}")
    else:
        out.append("- Clarifying questions: none (request was clear)")
    if notes["assumptions"]:
        out.append("- Assumptions:")
        out += [f"  - {a}" for a in notes["assumptions"]]
    if notes["warnings"]:
        out.append("- Warnings:")
        out += [f"  - {w}" for w in notes["warnings"]]
    if notes["queries_run"]:
        out.append("- Queries:")
        out += [f"  - {q}" for q in notes["queries_run"]]
    return "\n".join(out) + "\n"
