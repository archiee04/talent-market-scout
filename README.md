# Talent Market Scout Agent

**Live demo:** https://talent-market-scout-vfjl.onrender.com  
**Demo video (part 1):** https://www.loom.com/share/4d2a6526c3134dc8906d7779a7dfbde1  
**Demo video (part 2):** https://www.loom.com/share/0a35ef9a98af45ee8cb3a9ea23803efa  
_Free Render instance: the first load after idling can take about a minute._

A human-in-the-loop agent, built with **LangGraph** and **LangChain**, that turns a hiring request
("Data Analyst, Bangalore") into an evidence-backed market brief: how many jobs are open, what they
pay, which skills employers want, and how hard the role will be to hire. Data comes from live
postings on the [Adzuna API](https://developer.adzuna.com/); the LLM is Google Gemini.

**Design rule:** *the LLM writes, the code counts.* Every number in a brief (posting counts, salary
median and middle 50%, disclosure share, recency, skill counts) is computed in Python from the
fetched postings. The LLM parses the request, plans the search, chooses the tool calls, extracts
skills per posting, and writes prose that has to cite an evidence item. Code then re-attaches the
confidence tag and posting count to each insight.

## The graph

```
START → intake ──clear?──► plan → review_plan* → fetch ──enough?──► analyse_batch ×N (Send) → aggregate → write_brief → END
          ▲   └─no─► clarify (interrupt)            ▲   └─too few & retries left─► broaden ─┘
          └──────────────┘                          └──────── (max 2 broadenings) ───────────
                                                    (no postings at all → aggregate)
* optional second pause: approve or edit the search plan
```

| Node | What it does |
|---|---|
| `intake` | LLM → `IntakeAssessment` (structured): normalised `HiringRequest` plus `is_clear` and 1–3 questions. Loads and saves the user's currency preference in the long-term Store. After `MAX_CLARIFY_ROUNDS` (2) it stops asking and proceeds with recorded assumptions. |
| `clarify` | `interrupt({"kind": "clarify", "questions": [...]})`. Resumed with `Command(resume=answer)`, then loops back to `intake` to re-assess. |
| `plan` | LLM → `SearchPlan`: title variants, location, broader location, generic title, date range, target size, relevance keywords. Falls back to a simple default plan if the LLM fails. |
| `review_plan` | Optional `interrupt` so the user can approve or edit the plan before any API call. Edits are validated by Pydantic. |
| `fetch` | Gemini with the `@tool search_jobs` bound decides the calls (titles, where, pages, title-only or keyword). The node executes them, then dedupes by id and by title+company+location, and filters off-target titles. |
| `broaden` | Level 1: broader location, older postings, generic title. Level 2: whole country, keyword search. |
| `analyse_batch` | One parallel worker per 50 postings, via the `Send` API. LLM → `BatchSkills` per posting id. If a batch fails it splits in half and retries, then falls back to keyword matching (flagged in run notes). |
| `aggregate` | Pure Python: salary normalisation and stats, demand stats, skill merging, evidence items with confidence. |
| `write_brief` | LLM → `BriefDraft`, then code assembles the final `MarketBrief`, drops insights that cite unknown evidence, and takes the salary band from the stats. Uses a template brief if the LLM is down. |

**Routing decisions** (conditional edges, in `scout/nodes.py`):
* `route_after_intake`: `is_clear` → `plan`, else `clarify`.
* `route_after_fetch`: if fewer than `MIN_POSTINGS` (30) and fewer than 2 broadenings used (and the error isn't fatal, e.g. a bad API key), go to `broaden`. Otherwise fan out one `Send("analyse_batch")` per batch, or go straight to `aggregate` if there are no postings.

The state schema is `ScoutState` in [`scout/state.py`](scout/state.py), with every field commented.
`qa_log`, `assumptions`, `warnings`, `queries_run` and `batch_results` use an `operator.add`
reducer, so parallel batch workers can append to them safely.

### Making the numbers trustworthy
* **Salary:** Adzuna fills in an *estimated* salary for ads that don't state one (`salary_is_predicted`). These are excluded, so the disclosure share reflects real disclosure. Hourly, daily and monthly figures are annualised. A text cue like "per day" is trusted only if the resulting annual figure is plausible, because ads say "day-to-day". Implausible figures and extreme outliers (3×IQR) are dropped. Everything is reported per year in one currency.
* **Skills:** counted once per posting, with spelling variants merged (Postgres = PostgreSQL, k8s = Kubernetes, ...). A skill only counts for a posting if it literally appears in that posting's text; hallucinated skills and invented posting ids are dropped and counted in run notes.
* **Confidence:** based on the number of postings behind an insight. **High** is ≥ 30 (the usual minimum for a stable median or share). **Medium** is 10–29. **Low** is < 10, where one employer can swing the result. It is capped at Medium when the search fell short of the minimum sample even after broadening.
* **Traceability:** each insight carries `evidence_key`, `postings_count` and sample posting ids. `postings.json` in each sample holds the exact postings used.

## Requirements coverage

| Requirement | Where |
|---|---|
| `StateGraph` + typed state | `scout/graph.py`, `scout/state.py` |
| `interrupt()` + `Command(resume=...)` | `nodes.clarify`, `nodes.review_plan`; resumed in `run_cli.py` and `app.py` |
| Checkpointer | `MemorySaver` (each run gets its own `thread_id`) |
| Conditional edges for both decisions | `route_after_intake`, `route_after_fetch` |
| `@tool` bound to the model | `scout/tools.py::search_jobs`, bound in `nodes.fetch` |
| Pydantic structured output | `scout/schemas.py` via `with_structured_output` |
| Good to have: web UI handling the pause | `app.py` (Streamlit) |
| Good to have: second pause (plan approval or edit) | `review_plan` |
| Good to have: parallel batches with `Send` | `route_after_fetch` → `analyse_batch` |
| Good to have: retries and a fallback model | `scout/llm.py` (retry with backoff → fallback Gemini model), plus template fallbacks |
| Stretch: long-term memory with a Store | `SqliteStore` remembers the preferred currency per `user_id` across runs |

## Setup

Requires Python 3.11+ (developed on 3.14).

```bash
git clone <this repo> && cd talent-market-scout
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
cp .env.example .env              # then fill in the keys
```

* `GEMINI_API_KEY`: free at https://aistudio.google.com/apikey
* `ADZUNA_APP_ID` / `ADZUNA_APP_KEY`: free at https://developer.adzuna.com/

## Run

**Web UI**
```bash
streamlit run app.py
```

**CLI**
```bash
python run_cli.py "Data Analyst, Bangalore"
python run_cli.py "Engineer, Texas"                                  # asks clarifying questions
python run_cli.py "Engineer, Texas" --review-plan                    # also pauses to approve the plan
python run_cli.py "Engineer, Texas" --answers "Software engineer" --save samples/my_run
python run_cli.py "Nurse, London, pay in USD" --user alice           # remembers alice prefers USD
```

**Tests** (offline, no keys needed)
```bash
python -m pytest -q
```

## Samples

| Folder | Request | What it shows |
|---|---|---|
| `samples/1_clear_data_analyst_bangalore` | Data Analyst, Bangalore | Goes straight through, with no pause |
| `samples/2_ambiguous_engineer_texas` | Engineer, Texas | Clarifying pause ("which discipline?"), then resume |

Each folder has `brief.json`, `brief.md`, `transcript.json` (questions asked and answers) and `postings.json` (the evidence).

## Known limitations
See also [WRITEUP.md](WRITEUP.md), which covers the architecture rationale, human-in-the-loop, honest failure modes and next steps.

* **Adzuna descriptions are truncated to about 500 characters**, so skill counts undercount. A skill listed further down the full ad is invisible. Skill shares should be read as a lower bound.
* **Pay disclosure is low in some markets** (around 7% for Data Analyst in Bangalore), so the salary band can rest on a handful of postings. It is tagged Low confidence and marked directional.
* **Recruiter and aggregator ads are messy:** duplicates across cities, and implausible pay (for example welder ads listing 12–48 LPA). Exact and near-exact duplicates are removed, but a recruiter reposting with different wording is not.
* **Hiring outlook is an LLM judgement** over computed signals (volume, employer spread, recency, pay), not a calibrated model. There is no candidate-supply data, so "talent scarcity" is inferred only from the demand side.
* **Currency conversion** uses approximate static rates, which are flagged in run notes when used.
* **Relevance filtering** is keyword-based on titles, so it can drop relevant postings with unusual titles.
* The `MemorySaver` checkpointer is in-memory, so a paused run does not survive a server restart. The preference Store is persistent (SQLite).
