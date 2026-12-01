from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from langchain.agents import create_agent

from basic_agent.util import ainvoke_retry, final_text, make_model, mcp_client

MEMFILE = Path(__file__).resolve().parents[2] / "memory.json"

MEM_PROMPT = (
    "You have long-term memory tools.\n"
    "- When the user shares a lasting fact or says 'remember', call remember "
    "once per fact, then confirm briefly.\n"
    "- Before answering any question about the user or their project, call recall first.\n"
    "- For unrelated questions, answer directly without memory tools."
)
FACT = "My project deadline is 15 December and my favorite language is Python. Please remember this."
FINAL = "What is my project deadline and my favorite language? Answer from what I told you earlier."


async def main(mode: str) -> None:
    tools = await mcp_client("mcp_server", "memory_server").get_tools()
    agent = create_agent(make_model(), tools=tools, system_prompt=MEM_PROMPT)
    cfg = {"recursion_limit": 12}
    if mode == "save":
        MEMFILE.write_text("[]", encoding="utf-8")
        r = await ainvoke_retry(agent, {"messages": [("user", FACT)]}, cfg)
        print(final_text(r["messages"]))
        print("--- memory.json ---")
        print(MEMFILE.read_text(encoding="utf-8"))
    elif mode == "recall":
        r = await ainvoke_retry(agent, {"messages": [("user", FINAL)]}, cfg)
        ans = final_text(r["messages"])
        print(ans)
        print("PASS" if "15" in ans and "python" in ans.lower() else "FAIL")
    else:
        print("usage: python -m basic_agent.memory_longterm save | recall")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else ""))
