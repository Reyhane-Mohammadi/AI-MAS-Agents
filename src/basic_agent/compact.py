from __future__ import annotations

import sys

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

SUMMARY_PROMPT = (
    "Summarize the work so far for your future self.\n"
    "Copy word for word: the goal and every constraint.\n"
    "List: decisions made, files changed, what failed and why.\n"
    "End with: the next step you were about to take."
)


def count_tokens(messages) -> int:
    chars = 0
    for m in messages:
        chars += len(str(getattr(m, "content", "")))
        for tc in getattr(m, "tool_calls", None) or []:
            chars += len(tc.get("name", "")) + len(str(tc.get("args", "")))
    return chars // 4


def render(messages) -> str:
    lines = []
    for m in messages:
        lines.append(f"[{getattr(m, 'type', '?')}] {str(getattr(m, 'content', ''))[:500]}")
        for tc in getattr(m, "tool_calls", None) or []:
            lines.append(f"  -> {tc.get('name')}({tc.get('args')})")
    return "\n".join(lines)


def compact(messages, summarizer, budget: int = 300, keep_last: int = 4):
    if count_tokens(messages) < budget:
        return messages
    first_human = next((i for i, m in enumerate(messages)
                        if getattr(m, "type", None) == "human"), None)
    if first_human is None:
        return messages
    anchors = messages[:first_human + 1]          # the task, verbatim
    rest = messages[first_human + 1:]
    if len(rest) <= keep_last:
        return messages
    old, recent = rest[:-keep_last], rest[-keep_last:]
    while recent and getattr(recent[0], "type", None) == "tool":
        old.append(recent.pop(0))                 # keep tool result with its call
    summary = summarizer.invoke([("system", SUMMARY_PROMPT),
                                 ("user", render(old))]).content
    note = HumanMessage(content=f"[Summary of earlier steps]\n{summary}")
    return [*anchors, note, *recent]


class FakeSummarizer:
    def invoke(self, messages):
        return AIMessage(content="Decisions: server port 8123. Next step: start the server.")


def _history() -> list:
    msgs = [HumanMessage(content="Goal: set up the demo server. "
                                 "Constraint: use CUDA 12.4 and never change the database schema.")]
    for i in range(6):
        msgs.append(AIMessage(content="", tool_calls=[
            {"name": "calculate", "args": {"expression": f"{i}+1"}, "id": f"c{i}"}]))
        msgs.append(ToolMessage(content=f"result {i + 1} " + "x" * 200, tool_call_id=f"c{i}"))
    msgs.insert(5, AIMessage(content="Decision: we will use port 8123 for the server."))
    return msgs


if __name__ == "__main__":
    h = _history()
    out = compact(h, FakeSummarizer())
    print("PASS" if len(out) < len(h) else "FAIL", f"| shorter: {len(h)} -> {len(out)} messages")
    print("PASS" if out[0] is h[0] and "CUDA 12.4" in out[0].content else "FAIL", "| anchor kept word for word")
    print("PASS" if out[1].content.startswith("[Summary of earlier steps]") else "FAIL", "| summary note added")
    print("PASS" if out[2].type != "tool" else "FAIL", "| no orphan tool result at the tail")
    print("PASS" if compact(h[:3], FakeSummarizer()) == h[:3] else "FAIL", "| small history untouched")

    if "--live" in sys.argv:   # real summary from the model (one call)
        from basic_agent.util import make_model
        summary = compact(h, make_model(max_tokens=1024))[1].content
        print("PASS" if "8123" in summary else "FAIL", "| live summary keeps the decision (port 8123)")
        print(summary[:400])
