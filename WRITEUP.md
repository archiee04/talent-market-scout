# Talent Market Scout: Write-up

## Architecture
The agent is a LangGraph `StateGraph` over a typed `ScoutState`. It runs `intake → (clarify) → plan → (review_plan) → fetch → (broaden) → analyse_batch ×N → aggregate → write_brief`. Both decisions from the spec are conditional edges:

- **`route_after_intake`:** goes to `clarify` if the request is unclear.
- **`route_after_fetch`:** goes to `broaden` if there are fewer than 30 relevant postings. That happens at most twice, and is skipped on fatal errors such as a bad API key. Otherwise it fans out one `Send` per 50 postings so the batches are analysed in parallel.

Keys with several writers (`qa_log`, `assumptions`, `warnings`, `batch_results`) use an `operator.add` reducer. Every other key belongs to one node.

The core choice is **"the LLM writes, the code counts."** Through Pydantic schemas, the LLM:
- parses the request,
- plans the search,
- chooses the `search_jobs` tool calls,
- extracts skills per posting,
- and drafts the brief, where every insight must cite an `evidence_key`.

Every number (salary median and IQR, disclosure share, recency, employers, skill counts) is computed in Python. Code then attaches the posting count and confidence to each insight, drops insights that cite unknown evidence, and takes the salary band from the stats. An LLM averaging 200 salaries cannot be traced back to postings; this can.

Confidence comes from how many postings back an insight: **High** at 30 or more, **Medium** at 10–29, **Low** under 10. It is capped at Medium if the search fell short.

Each fallback is a guard I added after it broke in testing:
- Skills are counted only if they literally appear in the posting text.
- Adzuna's *estimated* salaries are excluded.
- Gemini failures go through retry, then a fallback model, then batch splitting, then a template brief.

## Human-in-the-loop
- **Clarify (pause 1).** `clarify` calls `interrupt({"questions": [...]})`, and the `MemorySaver` checkpointer saves the state under the run's `thread_id`. The UI or CLI shows the questions and resumes with `graph.invoke(Command(resume=answer), same_config)`. The node re-runs, `interrupt()` returns the answer, the answer goes into `qa_log`, and the graph loops back to `intake` to re-assess.
- **Vague answers.** A vague answer becomes a recorded assumption. After 2 rounds the agent stops asking.
- **Plan review (pause 2, optional).** The user approves or edits the search plan before any API call. Edits are validated by Pydantic.
- **Long-term memory.** A `SqliteStore` remembers each user's preferred currency across runs.

## Failure modes
- **Skills undercount.** Adzuna truncates descriptions to about 500 characters, so SQL appears in only 6 of 60 Bangalore Data Analyst postings. Skill shares are a lower bound.
- **Thin pay data.** Only 7% of Bangalore postings disclose pay, so the ₹12.4–16.9 L band rests on 4 postings. It is tagged Low confidence, but a reader may still quote it.
- **Period parsing is heuristic, and I got it wrong twice.** "Day-to-day" was read as a daily rate, giving a 10-crore p75. While checking this write-up, I found "monthly reports" next to a ₹12–20 L salary read as monthly pay, giving ₹1.92 crore. Both are fixed with regression tests, but rules like these will still miss edge cases.
- **Messy source data.** A recruiter listed welder jobs at ₹12–48 L across cities. Those figures are plausible, so they pass, and reworded reposts are not caught as duplicates.
- **The outlook is an LLM judgement on demand-side signals only.** There is no talent-supply data, so it leans towards "Competitive".
- **Ambiguity detection depends on the LLM.** It sometimes accepts "Texas" without asking, and it sometimes restates the user's answer as an assumption.
- **Gemini 503s were frequent.** The run survives them, but the quality of a degraded brief drops.

## What's next
1. Full job descriptions (where the terms allow) for reliable skill counts, plus a second jobs source with cross-source dedupe.
2. A persistent checkpointer (SQLite or Postgres), so paused runs survive restarts, and a deployed app.
3. An evaluation set of about 20 role and location pairs, with automatic checks that every brief number matches `postings.json`.
4. Near-duplicate detection with embeddings, and a scored outlook rubric that includes a talent-supply proxy.
