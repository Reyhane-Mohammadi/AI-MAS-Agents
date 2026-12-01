from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import openai
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

load_dotenv()
SRC_DIR = str(Path(__file__).resolve().parents[1])


def make_model(max_tokens: int = 2048) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.environ["MODEL"], timeout=60, max_retries=0,
        max_tokens=max_tokens, temperature=0.3,
        extra_body={"reasoning_effort": "low", "include_reasoning": False},
    )


def mcp_client(*modules: str) -> MultiServerMCPClient:
    """mcp_client('mcp_server', 'memory_server') -> one client for several servers."""
    return MultiServerMCPClient({
        m.split("_")[0]: {
            "transport": "stdio", "command": sys.executable,
            "args": ["-m", f"basic_agent.{m}"],
            "env": {"PYTHONPATH": SRC_DIR},
        } for m in modules
    })


async def ainvoke_retry(agent, payload, config=None, tries: int = 5):
    for i in range(tries):
        try:
            return await agent.ainvoke(payload, config=config)
        except openai.RateLimitError:
            wait = 15 * (i + 1)
            print(f"  [429] waiting {wait}s")
            await asyncio.sleep(wait)
    raise RuntimeError("rate limit: try again in a minute")


def final_text(messages) -> str:
    for m in reversed(messages):
        c = getattr(m, "content", None)
        if isinstance(c, str) and c.strip():
            return c
    return ""


def last_usage(messages) -> dict:
    for m in reversed(messages):
        u = getattr(m, "usage_metadata", None)
        if u:
            return u
    return {}
