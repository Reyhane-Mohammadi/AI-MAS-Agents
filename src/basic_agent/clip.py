from __future__ import annotations

from pathlib import Path
from uuid import uuid4

OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"


def clip(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    OUTPUTS.mkdir(exist_ok=True)
    path = OUTPUTS / f"{uuid4().hex}.txt"
    path.write_text(text, encoding="utf-8")
    return text[:limit] + f"\n... [truncated: full output in outputs/{path.name}]"


if __name__ == "__main__":
    out = clip("x" * 50_001)
    print("PASS" if len(out) < 4200 and "truncated" in out else "FAIL",
          f"| 50,001 chars -> {len(out)} returned chars")
    print("PASS" if clip("hello") == "hello" else "FAIL", "| short text unchanged")
