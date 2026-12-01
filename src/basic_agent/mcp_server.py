from __future__ import annotations

import ast
import csv
import math
import operator as op
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from basic_agent.clip import clip

mcp = FastMCP("basic-agent-tools")
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


# ---------------- Exercise 2 tools ----------------

@mcp.tool()
def add(
    a: Annotated[int, Field(description="First integer to add")],
    b: Annotated[int, Field(description="Second integer to add")],
) -> int:
    """Add two integers exactly. Use this for arithmetic instead of estimating."""
    return a + b


@mcp.tool()
def get_weather(
    city: Annotated[str, Field(description="City name, e.g. Paris")]
) -> str:
    """Get the current weather for a city. This is a stub for class use."""
    return "sunny, 22°C"


@mcp.tool()
def get_current_time() -> str:
    """Get the current local date and time of the computer running this server.
    Use for questions like 'what time is it?' or 'what is today's date?'.
    Do NOT use for weather or arithmetic."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@mcp.tool()
def count_words(
    text: Annotated[str, Field(description="The exact text to analyze")]
) -> str:
    """Count the words and characters in a given text exactly.
    ALWAYS use this tool when asked to count words or characters;
    never count them yourself.
    Do NOT use for arithmetic; use the add tool for that."""
    return f"words={len(text.split())}, characters={len(text)}"


# ---------------- Session 3: more complex tools ----------------

_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.Mod: op.mod, ast.USub: op.neg, ast.UAdd: op.pos}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round}


def _ev(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) \
            and not isinstance(n.value, bool):
        return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        left, right = _ev(n.left), _ev(n.right)
        if isinstance(n.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(n.op)](left, right)
    if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
        return _OPS[type(n.op)](_ev(n.operand))
    if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id in _FUNCS and not n.keywords):
        return _FUNCS[n.func.id](*[_ev(a) for a in n.args])
    raise ValueError("unsupported expression")


@mcp.tool()
def calculate(
    expression: Annotated[str, Field(description="Math expression, e.g. (3 + 4) * sqrt(16) ** 2")]
) -> str:
    """Evaluate a math expression exactly. Supports + - * / % **, parentheses,
    sqrt(), abs() and round(). Use it for multi-step arithmetic or to compute
    with numbers returned by other tools. Returns the result or a message
    starting with ERROR. Do NOT use for CSV statistics; use analyze_csv."""
    try:
        return str(_ev(ast.parse(expression.strip(), mode="eval").body))
    except ZeroDivisionError:
        return "ERROR: division by zero"
    except (ValueError, SyntaxError, TypeError, OverflowError) as e:
        return f"ERROR: {e}"


@mcp.tool()
def analyze_csv(
    filename: Annotated[str, Field(description="CSV file name inside the data folder, e.g. employees.csv")],
    column: Annotated[str, Field(description="Exact column name to analyze")],
    operation: Annotated[Literal["sum", "mean", "min", "max", "count"], Field(description="Statistic to compute")],
    where_column: Annotated[str | None, Field(description="Optional column to filter rows by")] = None,
    where_value: Annotated[str | None, Field(description="Value the filter column must equal")] = None,
) -> str:
    """Compute a statistic over one numeric column of a CSV file in the data
    folder, optionally keeping only rows where where_column equals where_value.
    Use for questions about table data: averages, totals, minimums, maximums.
    On error it returns a message starting with ERROR that lists valid options.
    Do NOT use for plain arithmetic; use calculate for that."""
    path = DATA_DIR / Path(filename).name
    if not path.is_file():
        avail = ", ".join(p.name for p in DATA_DIR.glob("*.csv")) if DATA_DIR.exists() else ""
        return f"ERROR: file {filename!r} not found. Available files: {avail}"
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0].keys()) if rows else []
    for c in (column, where_column):
        if c is not None and c not in cols:
            return f"ERROR: column {c!r} not found. Available columns: {', '.join(cols)}"
    if where_column is not None:
        rows = [r for r in rows
                if r[where_column].strip().lower() == str(where_value).strip().lower()]
    if operation == "count":
        return f"count={len(rows)}"
    try:
        vals = [float(r[column]) for r in rows]
    except ValueError:
        return f"ERROR: column {column!r} is not numeric."
    if not vals:
        return "ERROR: no rows match the filter."
    result = {"sum": sum(vals), "mean": sum(vals) / len(vals),
              "min": min(vals), "max": max(vals)}[operation]
    return f"{operation}({column})={round(result, 2)} over {len(vals)} rows"


@mcp.tool()
def read_text_file(
    filename: Annotated[str, Field(description="Text file name inside the data folder, e.g. long_log.txt")]
) -> str:
    """Read a text file from the data folder. Long files are clipped to about
    4000 characters with a pointer to the full copy on disk. Use when the user
    asks what a text file contains. Do NOT use for CSV statistics; use analyze_csv."""
    path = DATA_DIR / Path(filename).name
    if not path.is_file():
        return f"ERROR: file {filename!r} not found."
    return clip(path.read_text(encoding="utf-8", errors="replace"))


if __name__ == "__main__":
    mcp.run()  # stdio transport
