"""Minimal Streamlit UI that handles both pauses.

Run:  streamlit run app.py

The graph and its checkpointer live for the whole server process
(st.cache_resource), and each browser session has its own thread_id, so a
paused run is resumed with Command(resume=...) on the same thread.
"""

import json
import uuid

import streamlit as st
from langgraph.types import Command

from scout.graph import build_graph, make_store

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="centered")


@st.cache_resource
def get_graph():
    return build_graph(store=make_store())


graph = get_graph()
ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("result", None)
ss.setdefault("user_id", "default")


def run(payload):
    cfg = {"configurable": {"thread_id": ss.thread_id, "user_id": ss.user_id}}
    with st.spinner("Agent working… (searching postings and analysing can take a minute)"):
        try:
            ss.result = graph.invoke(payload, cfg)
        except Exception as exc:  # surface instead of a blank page
            ss.result = {"error": f"{type(exc).__name__}: {exc}"}


st.title("🔎 Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief from live job postings.")

with st.sidebar:
    ss.user_id = st.text_input("User id (for remembered preferences)", value=ss.user_id)
    review = st.checkbox("Let me review the search plan before fetching", value=False)
    with st.expander("Setup check"):
        # Shows only whether each key is set and its length - never the value.
        from scout import config as _cfg
        for name, value, expected in (("GEMINI_API_KEY", _cfg.GEMINI_API_KEY, None),
                                      ("ADZUNA_APP_ID", _cfg.ADZUNA_APP_ID, 8),
                                      ("ADZUNA_APP_KEY", _cfg.ADZUNA_APP_KEY, 32)):
            ok = bool(value) and (expected is None or len(value) == expected)
            hint = f"{len(value)} chars" + (f" (expected {expected})" if expected else "")
            st.caption(f"{'✅' if ok else '⚠️'} {name}: {'set, ' + hint if value else 'missing'}")
    if st.button("New request"):
        ss.thread_id, ss.result = None, None
        st.rerun()

if ss.thread_id is None:
    with st.form("request"):
        req = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore  ·  Engineer, Texas  ·  Senior Nurse, London, pay in USD")
        if st.form_submit_button("Scout the market", type="primary") and req.strip():
            ss.thread_id = str(uuid.uuid4())
            run({"raw_request": req.strip(), "review_plan": review})
            st.rerun()
    st.stop()

res = ss.result or {}
if "error" in res:
    st.error(res["error"])
    st.stop()

if "__interrupt__" in res:
    pause = res["__interrupt__"][0].value
    if pause["kind"] == "clarify":
        st.info("The agent needs a bit more detail before it searches.")
        with st.form("clarify"):
            for i, q in enumerate(pause["questions"], 1):
                st.markdown(f"**{i}.** {q}")
            ans = st.text_area("Your answer", placeholder="Answer any or all of the questions")
            if st.form_submit_button("Continue", type="primary"):
                run(Command(resume=ans))
                st.rerun()
    else:
        st.info("Review the search plan. Edit anything, then approve.")
        p = pause["plan"]
        with st.form("plan"):
            titles = st.text_input("Title variants (comma-separated)", ", ".join(p["title_variants"]))
            loc = st.text_input("Location ('' = whole country)", p["location"])
            days = st.number_input("Max days old", 1, 180, int(p["max_days_old"]))
            target = st.number_input("Target postings", 20, 400, int(p["target_postings"]))
            if st.form_submit_button("Approve & fetch", type="primary"):
                edits = {"title_variants": [t.strip() for t in titles.split(",") if t.strip()],
                         "location": loc.strip(), "max_days_old": int(days), "target_postings": int(target)}
                run(Command(resume={"plan": edits}))
                st.rerun()
    st.stop()

if "brief" in res:
    st.markdown(res["brief_markdown"])
    c1, c2 = st.columns(2)
    c1.download_button("Download JSON", json.dumps(res["brief"], indent=2, ensure_ascii=False), "brief.json", "application/json")
    c2.download_button("Download Markdown", res["brief_markdown"], "brief.md", "text/markdown")
    with st.expander(f"Postings behind this brief ({len(res.get('postings', []))})"):
        for p in res.get("postings", [])[:300]:
            st.markdown(f"- `{p['id']}` [{p['title']}]({p['url']}) — {p['company']}, {p['location']} · {p['created'][:10]}")
