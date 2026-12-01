# LangGraph (langgraph.md)
- Library from the LangChain team for building stateful agents as a graph of nodes and edges.
- A shared state object moves between nodes; the graph can branch, loop and retry.
- Built-in support for checkpointing (saved state) and human-in-the-loop pauses.
- Strength: fine-grained control over the workflow and easy debugging of each step.
- Weakness: steeper learning curve (state schema, nodes, edges) before the first result.
- Good fit: workflows with explicit steps, checks and bounded retries. This course uses it under create_agent.
