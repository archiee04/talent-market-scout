"""Wire the nodes into a LangGraph StateGraph.

    START -> intake --(clear?)--> plan -> review_plan -> fetch --(enough?)--> analyse_batch x N (Send) -> aggregate -> write_brief -> END
               ^   \\--no--> clarify (interrupt)                 |  \\--too few, retries left--> broaden --> fetch
               \\__________________/                              \\--no postings at all--> aggregate
"""

import sqlite3
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

from scout import nodes
from scout.state import ScoutState

DEFAULT_STORE_PATH = Path(__file__).resolve().parent.parent / ".scout_memory.sqlite"


def make_store(path: Path | str = DEFAULT_STORE_PATH) -> BaseStore:
    """Long-term memory (user preferences) that survives across runs and restarts."""
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()
    return store


def build_graph(checkpointer=None, store: BaseStore | None = None):
    g = StateGraph(ScoutState)

    g.add_node("intake", nodes.intake)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan", nodes.plan)
    g.add_node("review_plan", nodes.review_plan)
    g.add_node("fetch", nodes.fetch)
    g.add_node("broaden", nodes.broaden)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("aggregate", nodes.aggregate)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    # Decision 1: request clear? -> plan, otherwise pause and ask.
    g.add_conditional_edges("intake", nodes.route_after_intake, ["clarify", "plan"])
    g.add_edge("clarify", "intake")          # re-assess with the answers
    g.add_edge("plan", "review_plan")
    g.add_edge("review_plan", "fetch")
    # Decision 2: enough postings? -> parallel analysis, else broaden (max 2x).
    g.add_conditional_edges("fetch", nodes.route_after_fetch, ["broaden", "analyse_batch", "aggregate"])
    g.add_edge("broaden", "fetch")
    g.add_edge("analyse_batch", "aggregate")  # waits for all parallel batches
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store)
