# AI-MAS-Agents: Tool-Calling, MCP, Memory and Planning Agents

This repository collects my work for the agents part of the course. Starting from a minimal
tool-calling agent, each step adds one idea: MCP tools, more complex tools, context and memory
management, and planning with sub-agents. Every part has a runnable script and an automatic test,
and the measured numbers are reported below.

| # | Topic | Main files |
|---|-------|-----------|
| 1 | Basic tool-calling agent (ReAct) | `tools.py`, `main.py`, `smoke_test.py` |
| 2 | MCP server with two new tools | `mcp_server.py`, `mcp_main.py`, `routing_smoke.py` |
| 3 | More complex tools | `mcp_server.py`, `complex_smoke.py`, `data/` |
| 4 | Context and memory (session 3) | `measure.py`, `clip.py`, `compact.py`, `memory_*.py` |
| 5 | Planning and sub-agents (session 4) | `plan_tools.py`, `research.py`, `lead_agent.py`, `graph_workflow.py`, `cost_compare.py` |

**Stack:** Python 3.12, [uv](https://docs.astral.sh/uv/), LangChain / LangGraph, MCP (`mcp`,
`langchain-mcp-adapters`), and `openai/gpt-oss-20b` served by Groq (free tier).

---

## Results at a glance

| Part | Test | Result |
|------|------|--------|
| 1 | `smoke_test.py` (4 routing cases) | all PASS |
| 2 | `routing_smoke.py` (6 routing cases) | all PASS |
| 3 | `complex_smoke.py` (6 cases: chained tools, error handling, clipping) | all PASS |
| 4 | `clip`, `compact` (5 checks), `compact --live`, `memory_checkpoint`, `memory_longterm save/recall` | all PASS |
| 4 | `memory_compare` (3 strategies) | 3 PASS, 1 FAIL (compaction forgot the fact, see below) |
| 5 | `graph_workflow` (normal and `--force-fail`) | `attempts=1` and `attempts=3` as designed |
| 5 | `cost_compare` (3 setups) | all three met the rubric; cost grew 1.6x and 2.3x |

---

## Project structure

```
.
├── data/
│   ├── employees.csv          # sample table for analyze_csv
│   └── long_log.txt           # long text to test output clipping
├── research_notes/            # 5 short notes searched by the research sub-agent
│   ├── langgraph.md  crewai.md  autogen.md  smolagents.md  openai-agents-sdk.md
├── smoke_test.py              # Part 1 test
├── pyproject.toml, uv.lock
└── src/basic_agent/
    ├── tools.py               # Part 1: add, get_weather (LangChain @tool)
    ├── main.py                # Part 1: agent
    ├── mcp_server.py          # Parts 2-3: MCP server with 7 tools
    ├── mcp_main.py            # Part 2: agent connected to the MCP server
    ├── routing_smoke.py       # Part 2 test
    ├── complex_smoke.py       # Part 3 test
    ├── util.py                # shared helpers (model, MCP client, retry)
    ├── measure.py             # Part 4: token growth per turn
    ├── clip.py                # Part 4: clip long tool output
    ├── compact.py             # Part 4: history compaction (+ tests)
    ├── memory_checkpoint.py   # Part 4: in-process memory (checkpointer)
    ├── memory_server.py       # Part 4: long-term memory MCP server
    ├── memory_longterm.py     # Part 4: save / recall in separate processes
    ├── memory_compare.py      # Part 4: 3-strategy comparison
    ├── pacing.py              # Part 5: rate-limit pacing and retry
    ├── plan_tools.py          # Part 5: write_todos
    ├── research.py            # Part 5: search_web + researcher sub-agent
    ├── lead_agent.py          # Part 5: lead agent that delegates
    ├── graph_workflow.py      # Part 5: plan -> execute -> check graph
    └── cost_compare.py        # Part 5: 3-setup comparison
```

---

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and get a free API key at <https://console.groq.com>.
2. Install the dependencies:
   ```
   uv sync
   ```
3. Create a `.env` file in the project root (it is listed in `.gitignore`, so the key is never committed):
   ```
   OPENAI_API_KEY=<your Groq key>
   OPENAI_BASE_URL=https://api.groq.com/openai/v1
   MODEL=openai/gpt-oss-20b
   ```
4. Tell Python where the source folder is. On Windows (cmd), once per terminal:
   ```
   set PYTHONPATH=src
   ```
   On macOS / Linux use `export PYTHONPATH=src`.

All commands below are run from the project root.

Free-tier limits apply (tokens per minute and per day). The scripts retry on HTTP 429, and the
Part 5 scripts pace their calls. The limits can be overridden with the environment variables
`GROQ_TPM`, `GROQ_RPM`, `GROQ_TPD` and `GROQ_RPD`. Run the comparison scripts one at a time,
with about a minute between runs.

---

## Part 1: Basic tool-calling agent

A ReAct agent: the model decides whether to call a tool, the program runs the tool, and the result
goes back to the model until it can answer. The model never runs a tool itself; it only requests it.

- Tools (`tools.py`): `add(a, b)` and `get_weather(city)` (returns fixed mock data).
- Each tool is a Python function with `@tool`. The type hints and the docstring become the tool
  schema, so the docstring is what the model reads to choose a tool.

```
uv run python -m basic_agent.main        # example run
uv run python smoke_test.py              # routing test
```

`smoke_test.py` checks which tools are called for four questions (`add`, `get_weather`, both, and a
joke that needs no tool). **Result: 4/4 PASS.**

---

## Part 2: MCP server with two new tools

The tools move into an MCP server (`mcp_server.py`, stdio transport). The agent discovers them at
run time through `MultiServerMCPClient`, so the agent code does not list the tools.

Tools exposed: `add`, `get_weather`, and two new ones:

- `get_current_time`: current local date and time.
- `count_words`: exact word and character count of a text.

```
uv run python -m basic_agent.mcp_main
uv run python -m basic_agent.routing_smoke
```

`routing_smoke.py` has six cases (`add`, weather, time, word count, `add` + time, and no tool).
**Result: 6/6 PASS.**

Notes:

- The MCP server must never `print()`: stdout carries the protocol.
- The server is a separate process, so `PYTHONPATH` is not inherited. `mcp_main.py` passes it
  explicitly through the `env` key of the client configuration.
- The `run_python` Docker sandbox from the class example was **not** implemented (no Docker on my
  Windows setup).

---

## Part 3: More complex tools

Three tools were added to the MCP server. "Complex" here means several parameters, input
validation, readable error messages for the model, and the possibility to chain tools.

| Tool | What it does |
|------|--------------|
| `calculate(expression)` | Safe math evaluator built on `ast` (no `eval`). Supports `+ - * / % **`, parentheses, `sqrt`, `abs`, `round`. Rejects anything else with `ERROR: ...`. |
| `analyze_csv(filename, column, operation, where_column?, where_value?)` | `sum / mean / min / max / count` over one column of a CSV in `data/`, with an optional equality filter. Errors list the valid files or columns. |
| `read_text_file(filename)` | Reads a text file in `data/`; long output is clipped (see Part 4). |

```
uv run python -m basic_agent.complex_smoke
```

The test checks both the tools that were called and the content of the final answer:

| Case | Expected tools | Must appear in the answer |
|------|----------------|---------------------------|
| Mean salary of Engineering | `analyze_csv` | `5650` |
| Mean salary of Engineering, then multiply by 12 (chain) | `analyze_csv`, `calculate` | `67800` |
| `(3 + 4) * sqrt(16) ** 2` | `calculate` | `112` |
| Mean of a column that does not exist (`bonus`) | `analyze_csv` | `bonus` (the error is reported, no crash) |
| Read a long file | `read_text_file` | `truncated` |
| "Tell me a joke." | none | n/a |

**Result: 6/6 PASS, 7 tools loaded.**

---

## Part 4: Context and memory (session 3)

The context window is the agent's working space, not its memory. Every step re-reads the whole
history, so the cost grows as the conversation grows.

### 4.1 Measure (`measure.py`)

Eight tool-using turns with the full history re-sent each time.

- Input tokens per turn grew from **687 to 1,285** (+87%).
- The number of messages grew from 4 to 34.

This is the baseline for the strategies below.

### 4.2 Clip tool output (`clip.py`)

Long tool output is cut to about 4,000 characters and the full text is written to `outputs/`, with
a pointer left in the context. A 50,001-character input became **4,077** returned characters.
Short text is returned unchanged. Both checks PASS (`uv run python -m basic_agent.clip`).

### 4.3 Compact the history (`compact.py`)

`compact()` replaces the middle of the history with a summary while keeping:

- the original task (the first human message), copied word for word;
- the last few messages as they are;
- every tool result next to its tool call (no orphan results).

Tests (`uv run python -m basic_agent.compact`): history shortened from 14 to 6 messages, the task was
kept verbatim, a summary note was added, no orphan tool result, and a short history stays
untouched. All 5 PASS. With `--live`, a real model summary also kept the decision "port 8123" (PASS).

Observation: in the live summary the model invented a goal ("a calculator service") that was
not the real task. The summarizer only sees the middle of the history and guesses the goal from the
tool calls. This is why the task is kept verbatim outside the summary.

### 4.4 Memory across turns and across runs

- **Checkpointer** (`memory_checkpoint.py`): `InMemorySaver` with a `thread_id`. The same thread
  remembered a name; a different thread did not. Both PASS. It lives in RAM and disappears when the
  program exits.
- **Long-term memory** (`memory_server.py`, `memory_longterm.py`): a separate MCP server with two
  tools, `remember(fact)` and `recall()`, backed by `memory.json`. The agent has both MCP servers.
  `save` and `recall` run in **two separate processes** with no shared history. The second process
  answered correctly from the file (PASS).

```
uv run python -m basic_agent.memory_longterm save
uv run python -m basic_agent.memory_longterm recall
```

### 4.5 Trade-off: three ways to remember (`memory_compare.py`)

One scenario with 7 turns: an intro, a turn that states a fact (deadline 15 December, favorite
language Python), four unrelated tool questions, and a final question about the fact.

```
uv run python -m basic_agent.memory_compare --setup 1     # full history
uv run python -m basic_agent.memory_compare --setup 2     # compacted history (--budget N)
uv run python -m basic_agent.memory_compare --setup 3     # long-term memory
```

| Strategy | Result | Tokens in + out | Calls | Context size per turn (input tokens) |
|----------|--------|-----------------|-------|--------------------------------------|
| 1. Full history | PASS | 7,637 + 328 = 7,965 | 11 | 496 -> 891 |
| 2a. Compacted, budget 400 | PASS | 7,670 + 326 = 7,996 | 11 | 496 -> 898 |
| 2b. Compacted, budget 150 | **FAIL** | 8,884 + 1,088 = 9,972 | 14 | 496 -> 851 |
| 3. Long-term memory | PASS | 9,756 + 511 = 10,267 | 15 | 653 -> 672 |

What the numbers show:

- **Full history** is the cheapest here and correct, but its context grows every turn.
- **Compaction at budget 400** behaved almost exactly like the full history (same calls, almost the
  same tokens). The history probably never reached the budget, so no summary was made (this is my
  inference, the script does not print it).
- **Compaction at budget 150** really ran (3 extra summarizer calls). It used the most tokens of the
  history-based strategies and **forgot the deadline**: the final answer was "I don't have that
  information". The fact was in the middle of the history, so it was summarized away. This is the
  "summaries of summaries forget" problem. The summary text was not printed, so the cause is a
  hypothesis.
- **Long-term memory** kept the context nearly flat (653 -> 672) and survives restarts. From the 4th
  turn on its context was smaller than the full-history one (672 vs 891 at the last turn, 25% smaller).
  But it used about 29% more tokens in total and 15 calls instead of 11, because the extra tools make
  the fixed prefix bigger and `remember` / `recall` are extra calls. It also depends on the model
  actually calling those tools.

Limits of this experiment: each strategy was run once, with only 7 turns, and the model output is
not deterministic (temperature 0.3). In a short conversation full history wins on cost; the
advantage of memory should appear in longer conversations, but this run does not prove that.

---

## Part 5: Planning and sub-agents (session 4)

Long tasks need structure: a plan, an external check, and helpers with a fresh context.

### Building blocks

- **`write_todos`** (`plan_tools.py`): the plan is a tool. Calling it returns the current plan with
  `[x]` / `[ ]` marks, which puts the plan at the end of the context.
- **`search_web` and the researcher** (`research.py`): `search_web` searches the notes in
  `research_notes/` and puts the source file name (`[langgraph.md]`) at the top of each block, so the
  model copies a real file name instead of inventing one. The researcher is a small agent that makes
  one search and answers in at most five cited bullets.
- **`delegate_research`**: wraps the researcher as a tool. The lead receives only the short answer,
  not the helper's tool-call history.
- **Lead agent** (`lead_agent.py`): its first action must be `write_todos` with three sub-questions,
  each naming one framework; it delegates each question and composes the final table. It has no
  search tool, so it cannot answer by itself.
- **Pacing** (`pacing.py`): a sliding-window limiter for tokens and requests, attached as a callback
  to every model call (lead and sub-agent share one budget), plus retry with back-off on HTTP 429.

```
uv run python -m basic_agent.lead_agent
```

Run result: three-framework comparison with a source file after each name (`langgraph.md`,
`crewai.md`, `autogen.md`); 4,844 input + 1,178 output tokens, 11 calls.

### Explicit workflow: plan -> execute -> check (`graph_workflow.py`)

A LangGraph `StateGraph` where the steps are fixed in code. The checker is plain code, so the model
cannot talk its way past it: it checks the word range, that at least three frameworks are named and
that at least three source files are cited, and it returns specific feedback. The retry is bounded
to three attempts, and the feedback is passed back to `execute`.

```
uv run python -m basic_agent.graph_workflow
uv run python -m basic_agent.graph_workflow --force-fail   # impossible rule, shows the bound
```

| Run | Result | Tokens (in / out) | Calls |
|-----|--------|-------------------|-------|
| Normal | `ok=True attempts=1`, 330 words | 961 / 660 | 2 |
| `--force-fail` (needs 5,000 words) | `ok=False attempts=3`, 284 words | 2,587 / 1,464 | 4 |

In the forced run the graph stopped after three attempts, and the feedback named the real problems
(too short, missing source files). The model did not obey an impossible rule; the external check
is what stopped the run.

### Cost comparison: same task, three setups (`cost_compare.py`)

Task: "Compare three open-source agent frameworks for a student project."

```
uv run python -m basic_agent.cost_compare --setup 1
uv run python -m basic_agent.cost_compare --setup 2
uv run python -m basic_agent.cost_compare --setup 3
```

Each setup ran in its own process with a pause between runs. The full answers are saved to
`outputs/cost_setupN.txt` (not committed).

| Setup | Tokens in + out | Total | Time | Calls | Frameworks / cited `.md` files / words | Quality (rubric) |
|-------|-----------------|-------|------|-------|----------------------------------------|------------------|
| 1. One agent, no plan | 1,881 + 766 | 2,647 | 3.0 s | 4 | 3 / 3 / 425 | 5 / 5 |
| 2. + `write_todos` | 3,551 + 609 | 4,160 | 4.4 s | 6 | 3 / 3 / 217 | 5 / 5 |
| 3. Lead + sub-agents | 4,884 + 1,243 | 6,127 | 6.8 s | 11 | 3 / 3 / 371 | 5 / 5 |

Rubric: 5 = three frameworks + at least two comparison axes + a cited source file for each +
100 to 500 words. The counts in the table come from the script; the comparison axes were judged by me
(self-scored).

Findings:

- Planning and sub-agents did **not** improve quality on this task. All three setups already reached
  the top score, but setup 2 cost about **1.6x** the tokens of setup 1 and setup 3 about **2.3x**
  (with 2.75x the calls and 2.3x the time).
- Likely reasons (not proven): the task is small, the notes are short enough to be read in one call,
  and `search_web` returns the file name with the text, so even setup 1 cited correctly. The rubric
  also has a ceiling, so it cannot show small differences.
- This matches the course advice: use sub-agents when the pieces are really independent or the
  context is large, not just to look clever. For a small task a single agent is the better choice.
- Small defects seen: setups 1 and 3 used `<br>` tags inside table cells, and setup 1 wrote 425 words
  although 100 to 300 was requested (still inside the rubric range).
- Each setup ran once and the output is not deterministic, so the numbers are indicative.

---

## Issues I ran into, and fixes

| Problem | Cause | Fix |
|---------|-------|-----|
| HTTP 404 for `llama-3.1-8b-instant` | The model was not available to my key | Listed the models of my key and used `openai/gpt-oss-20b`, which supports tool calling |
| `No module named 'basic_agent'` | Python did not see the `src` folder | `PYTHONPATH=src`; for the MCP subprocess, pass it through the client `env` key |
| `ValueError: Function must have a docstring` | A `@tool` function had no docstring | Added a docstring (the model reads it to choose the tool) |
| Empty answer from the model | `gpt-oss` spends the `max_tokens` budget on hidden reasoning | `max_tokens=2048`, `reasoning_effort="low"`, `include_reasoning=False` |
| `count_words` was not called | The model counted the words itself | More explicit request and a stronger tool description |
| HTTP 429 rate limits | Free-tier limits on tokens per minute and per day | Retry with back-off (`util.py`) and the pacer (`pacing.py`) |
| Summary invented a goal | The summarizer sees only the middle of the history | Keep the task verbatim outside the summary |
| Compaction lost a fact (budget 150) | The fact was summarized away | Reported as a finding; long-term memory stores facts explicitly |
| Model invents source file names | Told to "cite the file", it makes up plausible paths | `search_web` returns the real file name in each block; prompts name the exact files |

---

## Limitations

- Every experiment was run once on a small model with sampling enabled, so exact numbers will vary.
- The `get_weather` tool returns fixed mock data.
- The notes in `research_notes/` are short summaries I wrote for the exercise; they are not official documentation.
- The `run_python` Docker tool from the class example is not included.
- Token counts come from the provider's usage metadata; the character-based estimate in `compact.py`
  is only a rough count.

## Security

The API key lives only in `.env`, which is excluded by `.gitignore`. `memory.json` and `outputs/`
are also excluded. The `calculate` tool never uses `eval`, and file tools only read files inside `data/`.
