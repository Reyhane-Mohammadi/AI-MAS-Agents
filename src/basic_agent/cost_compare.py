from __future__ import annotations

import argparse
import asyncio
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from basic_agent.lead_agent import LEAD_PROMPT
from basic_agent.pacing import (
    invoke_with_retry, reset_pacer, reset_usage, track, _USAGE,
)
from basic_agent.plan_tools import write_todos
from basic_agent.research import delegate_research, final_text, search_web

load_dotenv()

FRAMEWORKS = ["langgraph", "crewai", "autogen", "smolagents", "openai-agents-sdk"]
OUT_DIR = Path(__file__).resolve().parents[2] / "outputs"


def _make_model() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.environ["MODEL"],
        timeout=60, max_retries=0,
        max_tokens=2048,
        temperature=0.3,
        extra_body={
            "reasoning_effort": "low",
            "include_reasoning": False,
        },
    )


def rubric_hints(answer: str) -> dict:
    """Mechanical part of the rubric. The comparison axes are still a human judgement."""
    low = answer.lower()
    return {
        "frameworks": sum(1 for f in FRAMEWORKS if f in low or f.replace("-", " ") in low),
        "cited_md_files": sum(1 for f in FRAMEWORKS if f"{f}.md" in low),
        "words": len(answer.split()),
    }


async def run_setup(setup: int, task: str) -> dict:
    reset_pacer()
    reset_usage()
    model = _make_model()

    if setup == 1:
        agent = create_agent(
            model, tools=[search_web],
            system_prompt=(
                "Answer the task directly. Pick exactly three frameworks "
                "from: langgraph, crewai, autogen, smolagents, openai-agents-sdk. "
                "Call search_web once per framework. Produce a 100-300 word "
                "comparison table. After each framework name cite its note file "
                "exactly as it appears in square brackets in the search result, "
                "e.g. LangGraph (langgraph.md). "
                "No planning, no extra tool calls."
            ),
        )
        limit = 12
    elif setup == 2:
        agent = create_agent(
            model, tools=[write_todos, search_web],
            system_prompt=(
                "First call write_todos with exactly 3 steps. Then for each of "
                "langgraph, crewai, autogen call search_web once. Compose a "
                "100-300 word comparison table. Cite each framework's note as "
                "exactly langgraph.md, crewai.md or autogen.md (no slashes, no .py). "
                "Stop after 8 tool calls."
            ),
        )
        limit = 20
    elif setup == 3:
        agent = create_agent(
            model, tools=[write_todos, delegate_research],
            system_prompt=LEAD_PROMPT,
        )
        limit = 30
    else:
        raise SystemExit("setup must be 1, 2, or 3")

    t0 = time.monotonic()
    result = await invoke_with_retry(
        agent,
        {"messages": [("user", task)]},
        {"recursion_limit": limit},
    )
    elapsed = time.monotonic() - t0
    track(result["messages"])
    return {
        "setup": setup,
        "answer": final_text(result["messages"]),
        "in": _USAGE["in"], "out": _USAGE["out"],
        "calls": _USAGE["calls"], "elapsed": elapsed,
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--task", default=(
        "Compare three open-source agent frameworks for a student project."
    ))
    args = ap.parse_args()

    r = await run_setup(args.setup, args.task)
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / f"cost_setup{r['setup']}.txt").write_text(r["answer"], encoding="utf-8")
    print(f"--- setup {r['setup']} ---")
    print(f"in={r['in']:,}  out={r['out']:,}  calls={r['calls']}  "
          f"elapsed={r['elapsed']:.1f}s")
    print("rubric hints:", rubric_hints(r["answer"]))
    print("--- answer ---")
    print(r["answer"][:1200])
    print(f"(full answer saved in outputs/cost_setup{r['setup']}.txt)")


if __name__ == "__main__":
    asyncio.run(main())
