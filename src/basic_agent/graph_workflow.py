from __future__ import annotations

import argparse
import asyncio
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from basic_agent.pacing import (
    invoke_with_retry, reset_pacer, reset_usage, track, _USAGE,
)
from basic_agent.research import search_web

load_dotenv()

FRAMEWORKS = ["langgraph", "crewai", "autogen", "smolagents", "openai-agents-sdk"]
TASK = "Compare three open-source agent frameworks for a student project."


class State(TypedDict):
    task: str
    plan: str
    draft: str
    feedback: str
    ok: bool
    attempts: int


def check_draft(draft: str, min_words: int = 100, max_words: int = 500) -> tuple[bool, str]:
    """A checker the model cannot talk its way past: plain rules, specific feedback."""
    low = draft.lower()
    words = len(draft.split())
    mentioned = [f for f in FRAMEWORKS if f in low or f.replace("-", " ") in low]
    cited = [f for f in FRAMEWORKS if f"{f}.md" in low]
    problems = []
    if words < min_words:
        problems.append(f"too short ({words} words; need {min_words}-{max_words})")
    if words > max_words:
        problems.append(f"too long ({words} words; need {min_words}-{max_words})")
    if len(mentioned) < 3:
        problems.append(f"mentions only {len(mentioned)} framework(s); compare at least three")
    if len(cited) < 3:
        problems.append("add the source file after each framework name, e.g. LangGraph (langgraph.md)")
    return (not problems), "; ".join(problems)


def build_graph(model, force_fail: bool = False):
    async def plan_step(s: State) -> dict:
        r = await model.ainvoke([
            ("system", "Write a plan of 3-5 short numbered steps for the task. Steps only."),
            ("user", s["task"]),
        ])
        track([r])
        return {"plan": r.content}

    async def execute_step(s: State) -> dict:
        notes = search_web.invoke({"query": "compare agent frameworks"})
        r = await model.ainvoke([
            ("system",
             "Write the final answer using ONLY the notes. Compare exactly three "
             "frameworks in a table, 100-300 words. After each framework name "
             "write its source file in parentheses, e.g. LangGraph (langgraph.md)."),
            ("user",
             f"Task: {s['task']}\n\nPlan:\n{s['plan']}\n\nNotes:\n{notes}\n\n"
             f"Fix this from the last attempt: {s['feedback'] or 'nothing yet'}"),
        ])
        track([r])
        return {"draft": r.content, "attempts": s["attempts"] + 1}

    async def check_step(s: State) -> dict:
        if force_fail:   # impossible on purpose: shows the bounded retry
            ok, feedback = check_draft(s["draft"], min_words=5000, max_words=10000)
        else:
            ok, feedback = check_draft(s["draft"])
        return {"ok": ok, "feedback": feedback}

    def route(s: State) -> str:
        if s["ok"] or s["attempts"] >= 3:
            return END
        return "execute"

    g = StateGraph(State)
    g.add_node("plan", plan_step)
    g.add_node("execute", execute_step)
    g.add_node("check", check_step)
    g.add_edge(START, "plan")
    g.add_edge("plan", "execute")
    g.add_edge("execute", "check")
    g.add_conditional_edges("check", route)
    return g.compile()


def initial_state(task: str = TASK) -> State:
    return {"task": task, "plan": "", "draft": "", "feedback": "", "ok": False, "attempts": 0}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-fail", action="store_true",
                    help="make the checker impossible to satisfy, to see the bounded retry")
    args = ap.parse_args()

    reset_pacer()
    reset_usage()
    model = ChatOpenAI(
        model=os.environ["MODEL"], timeout=60, max_retries=0, max_tokens=1024,
        temperature=0.3,
        extra_body={"reasoning_effort": "low", "include_reasoning": False},
    )
    app = build_graph(model, force_fail=args.force_fail)
    out = await invoke_with_retry(app, initial_state(), {"recursion_limit": 25})
    print(f"ok={out['ok']} attempts={out['attempts']} words={len(out['draft'].split())}")
    print("feedback:", out["feedback"] or "(none)")
    print("--- draft ---")
    print(out["draft"][:800])
    print(f"in={_USAGE['in']:,}  out={_USAGE['out']:,}  calls={_USAGE['calls']}")


if __name__ == "__main__":
    asyncio.run(main())
