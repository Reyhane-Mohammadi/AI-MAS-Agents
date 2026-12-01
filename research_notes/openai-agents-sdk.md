# OpenAI Agents SDK (openai-agents-sdk.md)
- Lightweight SDK from OpenAI with a few primitives: agents, handoffs, guardrails and sessions.
- A handoff lets one agent pass the task to another; guardrails validate inputs and outputs.
- Built-in tracing helps with debugging runs.
- Strength: small API surface and clear patterns for delegation between agents.
- Weakness: designed around OpenAI-style APIs, so other providers need a compatible endpoint.
- Good fit: projects that want simple delegation and tracing with little code.
