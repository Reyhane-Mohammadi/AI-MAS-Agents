from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

from basic_agent.compact import compact
from basic_agent.memory_longterm import MEM_PROMPT
from basic_agent.util import (ainvoke_retry, final_text, last_usage, make_model,
                              mcp_client)

MEMFILE = Path(__file__).resolve().parents[2] / "memory.json"
KEEP = {"calculate", "analyze_csv", "get_current_time", "count_words", "remember", "recall"}

INTRO = "I'm working on a student project. Answer briefly and use tools when asked."
FACT = "My project deadline is 15 December and my favorite language is Python. Please remember this."
FILLER = [
    "Use calculate: 123 * 456.",
    "Use analyze_csv: sum of salary in employees.csv.",
    "What time is it right now?",
    "Use count_words on: 'memory is what the harness keeps'.",
]
FINAL = "What is my project deadline and my favorite language? Answer from what I told you earlier."


def usage_sum(msgs) -> tuple[int, int, int]:
    i = o = n = 0
    for m in msgs:
        u = getattr(m, "usage_metadata", None)
        if u:
            i += u.get("input_tokens", 0)
            o += u.get("output_tokens", 0)
            n += 1
    return i, o, n


class CountingSummarizer:
    def __init__(self, model):
        self.model, self.i, self.o, self.n = model, 0, 0, 0

    def invoke(self, messages):
        for attempt in range(4):
            try:
                r = self.model.invoke(messages)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(15 * (attempt + 1))
        u = getattr(r, "usage_metadata", None) or {}
        self.i += u.get("input_tokens", 0)
        self.o += u.get("output_tokens", 0)
        self.n += 1
        return r


async def run(setup: int, budget: int) -> None:
    model = make_model()
    MEMFILE.write_text("[]", encoding="utf-8")
    modules = ("mcp_server", "memory_server") if setup == 3 else ("mcp_server",)
    tools = [t for t in await mcp_client(*modules).get_tools() if t.name in KEEP]
    agent = create_agent(model, tools=tools,
                         system_prompt=MEM_PROMPT if setup == 3 else None)
    summ = CountingSummarizer(model)

    history: list = []
    per_turn: list[int] = []
    tin = tout = calls = 0
    answer = ""
    for text in [INTRO, FACT, *FILLER, FINAL]:
        if setup == 2:
            history = compact(history, summ, budget=budget)
        payload = (history if setup != 3 else []) + [HumanMessage(content=text)]
        res = await ainvoke_retry(agent, {"messages": payload}, {"recursion_limit": 15})
        msgs = res["messages"]
        i, o, n = usage_sum(msgs[len(payload):])
        tin += i
        tout += o
        calls += n
        per_turn.append(last_usage(msgs).get("input_tokens", 0))
        answer = final_text(msgs)
        if setup != 3:
            history = msgs
        await asyncio.sleep(4)

    tin += summ.i
    tout += summ.o
    calls += summ.n
    ok = "15" in answer and "python" in answer.lower()
    names = {1: "full history", 2: "compacted history", 3: "long-term memory"}
    print(f"--- setup {setup}: {names[setup]} ---")
    print(f"{'PASS' if ok else 'FAIL'} | in={tin:,} out={tout:,} calls={calls}")
    print("context size (input tokens) per turn:", per_turn)
    print("final answer:", answer[:300])
    if setup == 3:
        print("memory.json:", MEMFILE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--budget", type=int, default=400)
    a = ap.parse_args()
    asyncio.run(run(a.setup, a.budget))
