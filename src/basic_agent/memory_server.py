from __future__ import annotations

import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("memory")
MEMORY = Path(__file__).resolve().parents[2] / "memory.json"


def _load() -> list:
    return json.loads(MEMORY.read_text(encoding="utf-8")) if MEMORY.exists() else []


@mcp.tool()
def remember(fact: str) -> str:
    """Save ONE lasting fact about the user or project (a deadline, a preference,
    a constraint). Call once per fact when the user shares a durable fact or says 'remember'."""
    facts = _load()
    facts.append(fact)
    MEMORY.write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    return f"saved ({len(facts)} facts)"


@mcp.tool()
def recall() -> str:
    """Call BEFORE answering questions about the user or project. Returns all saved facts."""
    return json.dumps(_load(), ensure_ascii=False)


if __name__ == "__main__":
    mcp.run()
