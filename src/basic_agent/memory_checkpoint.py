from __future__ import annotations

import asyncio

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from basic_agent.util import ainvoke_retry, final_text, make_model, mcp_client


def cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}, "recursion_limit": 12}


async def main() -> None:
    tools = await mcp_client("mcp_server").get_tools()
    agent = create_agent(make_model(), tools=tools, checkpointer=InMemorySaver())

    await ainvoke_retry(agent, {"messages": [("user", "My name is Sara. Just say OK.")]}, cfg("student-42"))
    r = await ainvoke_retry(agent, {"messages": [("user", "What is my name?")]}, cfg("student-42"))
    print("PASS" if "sara" in final_text(r["messages"]).lower() else "FAIL", "| same thread remembers")

    r = await ainvoke_retry(agent, {"messages": [("user", "What is my name?")]}, cfg("other-thread"))
    print("PASS" if "sara" not in final_text(r["messages"]).lower() else "FAIL", "| a different thread does not")


if __name__ == "__main__":
    asyncio.run(main())
