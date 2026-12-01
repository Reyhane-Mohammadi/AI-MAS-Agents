from __future__ import annotations

import asyncio

from langchain.agents import create_agent

from basic_agent.util import ainvoke_retry, final_text, make_model, mcp_client

# (question, expected tool set, text that must appear in the final answer)
CASES = [
    ("Use analyze_csv on employees.csv: what is the mean salary of the Engineering department?",
     {"analyze_csv"}, "5650"),
    ("Use analyze_csv to get the mean salary in employees.csv for Engineering, "
     "then use calculate to multiply it by 12.",
     {"analyze_csv", "calculate"}, "67800"),
    ("Use the calculate tool: (3 + 4) * sqrt(16) ** 2",
     {"calculate"}, "112"),
    ("Use analyze_csv: what is the mean of the bonus column in employees.csv?",
     {"analyze_csv"}, "bonus"),
    ("Use read_text_file on long_log.txt. Was the output truncated?",
     {"read_text_file"}, "truncated"),
    ("Tell me a joke.", set(), ""),
]


async def main() -> None:
    tools = await mcp_client("mcp_server").get_tools()
    print("Tools:", [t.name for t in tools])
    agent = create_agent(make_model(), tools=tools)

    for query, expected, must in CASES:
        r = await ainvoke_retry(agent, {"messages": [("user", query)]},
                                {"recursion_limit": 15})
        called = {tc["name"] for m in r["messages"]
                  for tc in (getattr(m, "tool_calls", None) or [])}
        ans = final_text(r["messages"]).replace(",", "").lower()
        ok = called == expected and must.lower() in ans
        print(f"{'PASS' if ok else 'FAIL'} | {query[:45]:45} | tools={sorted(called)} | has '{must}': {must.lower() in ans}")
        await asyncio.sleep(5)


if __name__ == "__main__":
    asyncio.run(main())
