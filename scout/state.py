"""The typed graph state.

LangGraph passes this dict between nodes. Each node returns only the keys it
changes. Keys annotated with a reducer (operator.add) are *appended to*
instead of overwritten; that is what lets several parallel batch workers
write their results into the same list.
"""

import operator
from typing import Annotated, Any, Optional, TypedDict


class ScoutState(TypedDict, total=False):
    # ---- input -------------------------------------------------------------
    raw_request: str                 # what the user typed, e.g. "Engineer, Texas"
    review_plan: bool                # True -> pause so the user can approve/edit the plan

    # ---- intake & clarification (decision 1) --------------------------------
    request: dict                    # HiringRequest.model_dump()
    is_clear: bool                   # intake verdict used by the router
    pending_questions: list[str]     # questions to show at the pause
    clarify_rounds: int              # how many times we've paused to ask
    qa_log: Annotated[list[dict], operator.add]     # [{questions, answer}] for run notes
    assumptions: Annotated[list[str], operator.add]  # interpretations made without asking

    # ---- plan & fetch (decision 2) -------------------------------------------
    plan: dict                       # SearchPlan.model_dump()
    postings: list[dict]             # de-duplicated, relevant postings (replaced each fetch)
    market_total: Optional[int]      # Adzuna's total ad count for the main query
    fetch_attempts: int              # 1 = first fetch, max 1 + MAX_BROADEN_RETRIES
    fetch_fatal: bool                # bad key / unsupported country: broadening won't help
    broaden_note: str                # instruction passed to the model on a broadened fetch
    queries_run: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]     # API errors, retries exhausted, ...

    # ---- analysis -------------------------------------------------------------
    batch_results: Annotated[list[dict], operator.add]  # one entry per parallel batch
    stats: dict[str, Any]            # numbers computed in Python (salary, demand, skills)
    evidence: dict[str, dict]        # evidence items keyed for insights

    # ---- output -----------------------------------------------------------------
    brief: dict                      # MarketBrief.model_dump()
    brief_markdown: str
