from __future__ import annotations

import asyncio

from langchain.agents import create_agent

from basic_agent.util import ainvoke_retry, last_usage, make_model, mcp_client

TURNS = [
    "Use calculate: 123 * 456.",
    "Use analyze_csv: sum of salary in employees.csv.",
    "What time is it right now?",
    "Use count_words on: 'memory is what the harness keeps'.",
    "Use analyze_csv: max salary for Sales in employees.csv.",
    "Use calculate: 5650 * 12.",
    "Use analyze_csv: count rows in employees.csv, column name.",
    "What is the weather in Paris?",
]


async def main() -> None:
    tools = await mcp_client("mcp_server").get_tools()
    agent = create_agent(make_model(), tools=tools)
    history: list = []
    for turn, text in enumerate(TURNS, 1):
        history.append(("user", text))
        result = await ainvoke_retry(agent, {"messages": history},
                                     {"recursion_limit": 12})
        history = result["messages"]
        u = last_usage(history)
        print(f"turn {turn:2} in={u.get('input_tokens', 0):>7,} "
              f"out={u.get('output_tokens', 0):>5,} msgs={len(history)}")
        await asyncio.sleep(4)


if __name__ == "__main__":
    asyncio.run(main())
