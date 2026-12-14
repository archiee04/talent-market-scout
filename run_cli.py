"""Command-line runner.

    python run_cli.py "Data Analyst, Bangalore"
    python run_cli.py "Engineer, Texas" --review-plan
    python run_cli.py "Engineer, Texas" --answers "Software engineer" "Austin" --save samples/engineer_texas

It invokes the graph, and every time the graph pauses (interrupt) it shows
the questions, collects an answer, and resumes with Command(resume=answer)
on the same thread_id.
"""

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_graph, make_store

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--review-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--answers", nargs="*", default=None, help="pre-supplied answers to clarifying questions (non-interactive)")
    ap.add_argument("--user", default="default", help="user id for remembered preferences")
    ap.add_argument("--save", default=None, help="folder to write brief.json, brief.md, transcript.json, postings.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    graph = build_graph(store=make_store())
    config = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": args.user}}
    answers = list(args.answers) if args.answers is not None else None
    transcript = {"request": args.request, "pauses": []}

    result = graph.invoke({"raw_request": args.request, "review_plan": args.review_plan}, config)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        if payload["kind"] == "clarify":
            print("\nThe agent needs a bit more detail:")
            for i, q in enumerate(payload["questions"], 1):
                print(f"  {i}. {q}")
            if answers is not None:
                reply = answers.pop(0) if answers else "not sure"
                print(f"> {reply}")
            else:
                reply = input("> ")
            transcript["pauses"].append({"kind": "clarify", "questions": payload["questions"], "answer": reply})
        else:  # plan_review
            print("\nProposed search plan:\n" + json.dumps(payload["plan"], indent=2))
            raw = input("Press Enter to approve, or type JSON edits (e.g. {\"max_days_old\": 60}): ").strip()
            reply = {"plan": json.loads(raw)} if raw else {"approved": True}
            transcript["pauses"].append({"kind": "plan_review", "plan": payload["plan"], "answer": reply})
        result = graph.invoke(Command(resume=reply), config)

    print("\n" + result["brief_markdown"])
    if args.save:
        out = Path(args.save)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(json.dumps(result["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
        (out / "brief.md").write_text(result["brief_markdown"], encoding="utf-8")
        (out / "transcript.json").write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
        (out / "postings.json").write_text(json.dumps(result.get("postings", []), indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
