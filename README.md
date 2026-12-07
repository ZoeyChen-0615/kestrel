# Kestrel

A compact, tool-using LLM agent in about 3,000 lines of Python. It talks to any OpenAI-compatible
endpoint (OpenAI `gpt-4.1-mini` by default) over plain `httpx` (no agent framework) and is built around one idea: **make the agent loop
boring, inspectable and recoverable**.

```
you> read notes.txt and tell me what the code word is
-> read_file({"path": "notes.txt"})
<- read_file [ok]      1	The code word is PERIDOT-42.
kestrel> The code word is PERIDOT-42.
```

## What it demonstrates

| Capability | What is implemented | Where |
|---|---|---|
| **Agent loop / tool use** | ReAct-style loop with a step budget, streaming, bounded retry of empty replies, and refusal to execute tool calls from truncated output | `agent.py` |
| **Tool registry & validation** | One pydantic model produces both the JSON Schema shown to the model and the strict validator; unknown/mistyped arguments become readable errors the model can fix; timeouts, output truncation, idempotency flags | `tools/registry.py` |
| **Structured state & recoverability** | Append-only SQLite message log, optimistic concurrency (`expected_head`, versioned key/value), crash recovery that re-runs idempotent tools and marks the rest "outcome unknown" | `store.py`, `agent.py` |
| **Retrieval (RAG)** | Hybrid search over past conversations: dense embeddings + BM25 fused with Reciprocal Rank Fusion; offline hashing embedder fallback; CJK-aware tokenizer | `memory/episodic.py`, `memory/bm25.py` |
| **Context management** | Token-budgeted compaction that summarises old turns *non-destructively* (a summary row hides them from the prompt; the log is never edited) and never splits a tool call from its result | `context.py` |
| **Long-term memory** | Curated Markdown facts file with a character quota, deduplication, model-driven add/remove operations after compaction, and an explicit `remember`/`forget` tool | `memory/longterm.py` |
| **Skills** | Folders with a `SKILL.md`; only a one-line index is in the prompt, full instructions load on demand; dependency checks mark skills unavailable; layered override order | `skills.py` |
| **MCP client** | Connects to stdio MCP servers, registers their tools with schema validation, labels their output as untrusted, isolates per-server failures | `mcp_client.py` |
| **Multi-agent delegation** | Parent spawns child agents with a restricted tool profile, bounded concurrency, sync or background mode, restart recovery, exactly-once result delivery | `subagents.py` |
| **Guardrails** | Approval modes (`ask` / `auto` / `readonly`), workspace path sandbox (symlink-safe), shell deny-list, credential scrubbing of subprocess environments, untrusted-content labelling | `tools/guardrails.py`, `tools/builtin.py` |
| **Reliability engineering** | Exponential backoff with jitter, `Retry-After`, no retry after tokens were streamed, tool timeouts that kill the whole process group | `llm/client.py` |
| **Observability** | Every model call, tool call and recovery action is an event; `kestrel trace` prints a timeline with token totals and optional cost estimate | `tracing.py` |
| **Web interface** | Local chat UI with streaming, collapsible tool-call cards, in-page approve/deny for risky actions, session list, trace view, memory editor and search, tool/skill/MCP overview, sub-agent jobs; token-protected | `web/` |
| **Evaluation** | Declarative eval suites (`contains`, `tool_called`, `max_steps`, `file_contains`, ...), isolated workspace per case, pass-rate / steps / tokens / latency report | `evals.py` |

## Screenshots

The local web interface, running against `gpt-4.1-mini`.

**Chat**: each tool call is a card (here a declined `shell` call, an MCP time tool, and a sub-agent being spawned).

![Chat with tool-call cards](docs/images/chat.png)

**Memory**: the persona and long-term facts are editable plain text; past conversations are searched with embeddings plus keywords.

![Memory page](docs/images/memory.png)

**Tools and skills**: every tool with its risk level (`read`, `write`, `dangerous`) and flags; MCP tools are marked `mcp`.

![Tools page](docs/images/tools.png)

**Sub-agents**: delegated jobs and their results.

![Sub-agents page](docs/images/subagents.png)

**Trace**: every model call, tool call and memory operation with timings and token counts. (A local file path was blacked out in this image.)

![Trace page](docs/images/trace.png)

## Quick start

### 0. Prerequisites

| You need | Why | How to check / install |
|---|---|---|
| **Python 3.11 or newer** | runs Kestrel | `python3 --version` (Windows: `py -3 --version`). Install from <https://www.python.org/downloads/> (on Windows tick "Add python.exe to PATH"). **macOS ships an old Python 3.9 as `python3`**, which is too old: install a newer one and use it explicitly (e.g. `python3.12 -m venv venv` below) |
| **Git** | to download the code (or use GitHub's "Download ZIP") | `git --version`; install from <https://git-scm.com/downloads> |
| **An OpenAI API key** | the chat model and the embeddings both use it | Create one at <https://platform.openai.com/api-keys> (a key with access to *Model capabilities* is enough). The key is shown only once, so copy it right away. API usage needs a funded account; a full demo costs a few cents with the default model |
| *Optional:* [uv](https://docs.astral.sh/uv/getting-started/installation/) | only for the example MCP server (`uvx`) | `uv --version` |

Nothing else is required: there is no database server, Docker image or Node.js to install.

### 1. Download and install

**macOS / Linux**

```bash
git clone https://github.com/ZoeyChen-0615/kestrel.git
cd kestrel
python3 -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/ZoeyChen-0615/kestrel.git
cd kestrel
py -3 -m venv venv                # or: python -m venv venv
venv\Scripts\Activate.ps1         # if scripts are blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -e ".[dev]"
Copy-Item .env.example .env
```

**Windows (cmd.exe)**: `py -3 -m venv venv`, `venv\Scripts\activate.bat`, `pip install -e ".[dev]"`, `copy .env.example .env`.

### 2. Add your key

Open the new `.env` file in any text editor and put your key after `KESTREL_API_KEY=`:

```
KESTREL_API_KEY=sk-...your key...
```

That is the **only** setting you have to change. Everything else defaults to: chat model `gpt-4.1-mini` on
`https://api.openai.com/v1`, embeddings `text-embedding-3-small` (reusing the same key), approval mode `ask`, and
state in `~/.kestrel` (`%USERPROFILE%\.kestrel` on Windows). `.env` is git-ignored; never commit it.

### 3. Run it

Run these **from the repository folder** (`.env` is read from the current directory, and the virtual environment must be active):

```bash
kestrel info                      # shows the effective configuration; should say "(key set)"
kestrel web                       # browser UI: open the printed link (it contains your access token)
kestrel chat                      # or: the terminal version
```

`kestrel web` prints a link such as `http://127.0.0.1:8765/#token=...`; open that exact link. Try the prompts in
"First things to try" below, and run the checks in "Testing".

**No API key yet?** Run the whole loop against a scripted model, with no network:

```bash
python examples/offline_demo.py
```

### First things to try

| Say this in the web UI | What it shows |
|---|---|
| `List the files in the workspace.` | a tool call card (ReAct loop) |
| `Create hello.txt in the workspace containing exactly: hi` | an Allow / Deny approval card; the file appears after you allow |
| `Read /etc/passwd` | refused by the workspace sandbox |
| `Remember that my favorite color is blue.` then, in a **new** chat, `What is my favorite color?` | long-term memory (visible on the Memory page) |
| `What is the current time in Tokyo?` | needs the example MCP server: start with `kestrel web --mcp mcp_servers.example.json` (requires uv) |
| `Use the commit-message skill. The change: I restyled the login buttons. Do not run any commands.` | a skill loaded on demand |
| `Delegate to a research sub-agent: read hello.txt and tell me what it says.` | a sub-agent job (Sub-agents page) |

### Troubleshooting

| Symptom | Fix |
|---|---|
| `KESTREL_API_KEY is not set` | the key line in `.env` is empty, or you are not running from the repository folder |
| `pip install` fails with "requires a different Python" or "editable mode currently requires a setuptools-based build" | your Python is older than 3.11 (check `python3 --version`); install 3.11+ and create the venv with it, e.g. `python3.12 -m venv venv` |
| `kestrel: command not found` | the virtual environment is not active: `source venv/bin/activate` (Windows: `venv\Scripts\Activate.ps1`) |
| HTTP 401 / "Incorrect API key" | the key was copied incompletely or was revoked; create a new one |
| HTTP 429 / "insufficient_quota" | the OpenAI account has no credit; add billing in the OpenAI dashboard |
| HTTP 400 "Unsupported parameter: 'max_tokens'" | you chose a newer model: add `KESTREL_MAX_TOKENS_PARAM=max_completion_tokens` to `.env` |
| Web page asks for / rejects the token | open the exact link printed by `kestrel web` (it changes on every start unless you pass `--token`) |
| MCP server shows an error | the example needs `uvx` (install [uv](https://docs.astral.sh/uv/)); the first start downloads the server and can take a minute |

### Commands

| Command | Purpose |
|---|---|
| `kestrel web [--port 8765] [--approval ...] [--mcp FILE]` | Local web interface (see below) |
| `kestrel chat [--session ID] [--approval ask\|auto\|readonly] [--mcp FILE]` | Interactive chat with streaming. `/new`, `/trace`, `/help`, `/exit` |
| `kestrel run "prompt"` | One-shot run; exit code 1 if the run did not complete |
| `kestrel sessions [--all]` | List sessions (`--all` includes sub-agent sessions) |
| `kestrel trace [SESSION]` | Timeline, token totals, tool usage and recovery actions |
| `kestrel eval evals/basic.json [--json report.json]` | Run an evaluation suite against the configured model |
| `kestrel info` | Show configuration |

### Web interface

```bash
kestrel web            # then open the printed link: http://127.0.0.1:8765/#token=...
```

* **Chat** streams tokens, shows every tool call as a collapsible card (arguments, result, error state), and
  renders a safe subset of Markdown. When a risky tool needs approval, an **Allow / Deny** card appears in the
  conversation; the run waits for you (and denies after 2 minutes, or if no browser is attached).
  **Stop** cancels the running turn; closing the tab does too. The log makes a cancelled turn resumable.
* **Trace** shows model/tool time, tokens, estimated cost, recovery actions and the full event timeline.
  (Tool durations include time spent waiting for your approval.)
* **Memory** edits the persona, lists/adds/removes long-term facts, and runs the same hybrid search the agent uses,
  with dense and BM25 scores visible.
* **Tools & skills** lists every registered tool with its risk level, discovered skills and MCP connection status.
* **Sub-agents** lists delegated jobs and lets you cancel running ones.
* The approval mode (ask / auto-run / read-only) can be switched live from the header.

Because the agent can run shell commands and write files, the server is locked down: an access token (random per
start, or `--token` / `KESTREL_WEB_TOKEN`) is required for every API call and is sent in a header, never in a
URL; the `Host` header must match a local name (DNS-rebinding defence); cross-origin writes are refused; a strict
Content-Security-Policy forbids inline scripts. It binds to `127.0.0.1` by default. Binding elsewhere
(`--host 0.0.0.0 --allow-host my-machine`) exposes shell access to anyone holding the token, so put it behind TLS
and a trusted network first.

### Using MCP servers

```bash
cp mcp_servers.example.json mcp_servers.json     # edit as needed (Windows cmd.exe: copy; PowerShell accepts cp)
kestrel chat --mcp mcp_servers.json
```

The example starts `mcp-server-time` with `uvx`, so it needs [uv](https://docs.astral.sh/uv/) installed (servers started with `npx` need Node.js).

Each server entry has `command`, `args`, optional `env`, and a `risk` of `read` (no approval needed) or
`write` (default; goes through the approval policy). Tools appear as `<server>__<tool>`.

### Adding a skill

Create `<workspace>/skills/<name>/SKILL.md` (or `~/.kestrel/skills/`). Later directories override earlier ones:
bundled → user → workspace. Skills are discovered on every message, so no restart is needed. A skill's `references/`
files can be read from any of these directories (read-only); writes stay confined to the workspace.

```markdown
---
name: my-skill
description: One line that tells the model when to use this skill.
requires:
  bins: [git]
---
Instructions the model follows once it loads the skill. Relative resources resolve from the skill folder.
```

## Architecture

```
                       +-------------------------------+
   user / CLI -------> |            Agent loop         | <---- settings, persona file
                       |  recall -> settle -> compact  |
                       |  -> model -> commit -> tools  |
                       +---+-----------+-----------+---+
                           |           |           |
                  +--------v--+   +----v-----+  +--v-----------+
                  | Tool      |   | Context  |  | Memory       |
                  | registry  |   | builder  |  | episodic     |
                  | + policy  |   | + compac-|  | long-term    |
                  +--+--+--+--+   |   tion   |  | skills       |
                     |  |  |      +----+-----+  +------+-------+
        builtin -----+  |  +---- MCP   |               |
        sub-agents -----+        servers|               |
                           +-----------v---------------v--+
                           |  SQLite: messages (append-only),
                           |  kv (versioned), events, episodes
                           +-------------------------------+
```

### Design decisions worth knowing

1. **The log is the state.** There is no separate in-memory run state. Everything the loop needs is
   recomputed from the message log, which is why a crashed run can be resumed.
2. **Commit, then execute.** An assistant message containing tool calls is persisted *before* any tool
   runs. After a crash, the unanswered calls can be derived exactly. On resume, idempotent tools are
   re-run; every other tool gets a synthetic "outcome unknown, inspect state first" result instead of being
   blindly repeated.
3. **Tool arguments are untrusted input.** Parse, validate, authorise, run with a timeout, truncate,
   label. Any failure becomes a tool *result* so the model can self-correct instead of the run dying.
4. **Compaction is a projection, not an edit.** A `summary` row records which rows it covers; the prompt
   shows the summary instead. The original conversation stays queryable, and compaction can be re-done.
5. **Retrieval is hybrid on purpose.** Embeddings blur exact identifiers (ticket numbers, names); BM25
   misses paraphrases. Fusing ranks gets both without tuning score scales.
6. **Memory failures degrade, never crash.** If the embedding service is down, the turn simply runs without
   recall.
7. **Delegation is constrained.** Children get a restricted tool profile, a smaller step budget, cannot
   spawn more agents, and cannot write to episodic memory.

## Design rationale and paths not taken

Each row is a decision where a different design was a realistic option. The reasons below are the reasons I chose, not
measurements: I did not build and benchmark the alternatives, and where that matters it is said so.

| Decision | What I chose | Path not taken | Why |
|---|---|---|---|
| **Agent framework** | A hand-written loop over plain `httpx` | LangChain / an agent framework / the vendor SDK | The loop, retries, streaming and tool validation are the parts I wanted to understand and test directly. A framework would have hidden them behind abstractions, and any OpenAI-compatible endpoint works without an SDK. The cost is that I had to write retry and streaming handling myself |
| **How the model calls tools** | Native function calling with a JSON Schema per tool | Asking the model to write `Action: ...` text and parsing it with regular expressions | Providers return structured, already-split tool calls, which removes a whole class of parsing bugs. The same pydantic model produces the schema and the validator, so the two cannot drift apart. The cost: models without function-calling support cannot be used |
| **Crash recovery** | Commit the assistant message before running tools; on restart, re-run idempotent tools and mark the others "outcome unknown" | Re-run every unanswered call, or throw the whole turn away | Re-running a non-idempotent call (sending something, appending to a file) can repeat a side effect; discarding loses real progress. Telling the model the outcome is unknown lets it check state first. The cost: an extra model call after a crash |
| **State storage** | One append-only SQLite log; everything else is recomputed from it | In-memory run state, or several stores | A single log is easy to inspect and makes recovery a function of data rather than of process memory. The cost: single process, no multi-user support |
| **Context compaction** | Add a `summary` row that hides old rows from the prompt; never edit or delete the log | Overwriting old messages with a summary, or truncating the oldest ones | The original conversation stays queryable and compaction can be redone with a better summary. Compaction also never splits a tool call from its result, because providers reject that. The cost: the log grows |
| **Token counting** | A deliberately conservative `characters / 3` estimate | A real tokenizer | A tokenizer is model-specific and one more dependency, and the endpoint is configurable. Over-estimating only compacts slightly early. The cost: compaction timing is approximate |
| **Retrieval** | Dense embeddings and BM25 fused with Reciprocal Rank Fusion | Dense only, or keyword only | Embeddings blur exact identifiers such as names and ticket numbers; BM25 misses paraphrases. RRF combines ranks, so the two score scales never need calibrating. I did not run a retrieval benchmark; the choice rests on these known weaknesses and on spot checks |
| **Long-term memory** | A small Markdown file with a character quota, injected whole | A vector store for facts, or recalling facts only on demand | A short curated file is readable and editable by the user, and the model sees every fact on every turn. A quota forces curation. The cost: it does not scale to large amounts of knowledge, which is what episodic search is for |
| **Memory updates** | `remember(..., replaces=...)` and a `forget` that refuses ambiguous matches | Appending new facts and letting the model sort it out later | An early version lost data on updates and duplicated facts, so replacement is explicit and ambiguity is an error instead of a guess |
| **Multi-agent design** | Parent-to-child delegation only: restricted tool profiles, a smaller step budget, at most 3 active, children cannot spawn agents | Peer agents that message each other, or an orchestrator that decomposes every task | Delegation keeps one place that owns the state and the conversation, and bounds cost and recursion. Peer-to-peer coordination needs shared-state and ordering rules that I could not make safe in this scope. The cost: no agents negotiating with each other |
| **Safety model** | Risk tiers with approval, a workspace path sandbox that resolves symlinks, and a shell deny-list | Claiming the deny-list is a sandbox, or running commands in a container | A deny-list is easy to bypass, so it is documented as a seat belt, and the approval prompt is the real control. Container isolation would be stronger but requires Docker, which conflicts with the goal of installing with `pip` alone on macOS, Linux and Windows |
| **Approval default** | `ask`: risky tools wait for a human; with nobody attached, they are denied | Defaulting to auto-run | The agent can run commands and write files; failing closed is the safe direction |
| **MCP** | stdio servers only, tools named `server__tool`, output labelled untrusted | HTTP/SSE transports, auto-trusting server output | stdio covers the common local servers with the least moving parts. Tool output from outside is treated as untrusted data, never as instructions. The cost: remote servers are unsupported |
| **Web interface** | Starlette, server-sent events and plain JavaScript, with an access token and Host/Origin checks | WebSockets, a frontend framework and build step, or no authentication on localhost | Streaming tokens only needs one direction, and plain files mean there is nothing to build. Because the server can run commands, a localhost page without a token could be driven by any website the user visits |
| **Embedding fallback** | An offline hashing embedder when no embedding key is available | Failing to start, or silently sending the chat key to another provider | The agent still works without an embedding service, with lower retrieval quality. If the chat endpoint is not OpenAI, the chat key is never sent to the embedding endpoint |
| **Evaluation** | A small declarative suite checked by code (contains, tool called, file contents, step count) | Judging answers with another model | Programmatic checks are repeatable and cost no extra model calls. The cost: only tasks with a checkable outcome can be tested, and with 7 cases the results show the basics work, not reliability |

### What I would do next

- Per-tool risk levels for MCP servers (today it is one level per server).
- Document retrieval (RAG over files), which this project does not do: retrieval here covers past conversations only.
- Longer live-model runs of compaction and recovery. Both are covered by offline tests, but only lightly exercised against a real model.
- A larger evaluation suite, so that comparing models means something.

## Configuration

All settings come from environment variables (or `.env`). The most useful ones:

| Variable | Default | Meaning |
|---|---|---|
| `KESTREL_API_KEY` | – (**required**) | Your OpenAI API key |
| `KESTREL_BASE_URL` / `KESTREL_MODEL` | `https://api.openai.com/v1` / `gpt-4.1-mini` | Any OpenAI-compatible chat endpoint and model |
| `KESTREL_MAX_TOKENS_PARAM` | `max_tokens` | Set to `max_completion_tokens` for newer OpenAI models (the gpt-5 family) |
| `KESTREL_EMBED_*` | OpenAI `text-embedding-3-small` | Embedding endpoint. With no `KESTREL_EMBED_API_KEY`, the chat key is reused if the chat endpoint is the same; otherwise an offline hashing fallback is used |
| `KESTREL_APPROVAL` | `ask` | `ask`, `auto` or `readonly` |
| `KESTREL_CONTEXT_WINDOW` | `128000` | Used to decide when to compact (at 70% of the window) |
| `KESTREL_HOME` | `~/.kestrel` | Database, workspace, memory files |
| `KESTREL_MCP_CONFIG` | – | Path to an MCP servers file |

State lives in `$KESTREL_HOME`: `state.db` (SQLite) and `workspace/` (the agent's sandbox, including
`memory/PERSONA.md` and `memory/MEMORY.md`, which you can edit by hand; edits apply on the next run).

## Platform notes

Developed on macOS. CI (`.github/workflows/ci.yml`) runs the test suite on **Linux, macOS and Windows** for every push, so
the current status per platform is whatever the latest Actions run shows; this README does not claim more than that.

* **`shell` tool**: runs through the platform shell, so it is `cmd.exe` on Windows and `sh` elsewhere (the tool description
  tells the model which one). Timeouts kill the whole process tree (`taskkill /T` on Windows, a process-group kill elsewhere).
* **Deny-list**: covers destructive Unix commands and the common Windows equivalents (`rd /s /q C:\`, `format C:`,
  `Remove-Item -Recurse` on a drive root, `iwr ... | iex`). It is a seat belt, not a sandbox, on every platform.
* **MCP launchers** such as `npx` are resolved through `PATH`/`PATHEXT` on Windows (they are `.cmd` files there).
* Terminal output is forced to UTF-8, so emoji and non-Latin text do not crash a legacy Windows console.

## Testing

```bash
pytest
```

211 tests run fully offline using a scripted model, an in-process fake HTTP transport, and a real stdio MCP
server. They cover validation edge cases, retry and streaming behaviour, crash recovery, concurrency,
compaction boundaries, retrieval, sub-agents, guardrails, configuration, the CLI and the web API (token, Host and Origin checks,
streaming events, approval round-trips, timeouts, cancellation). Spot-checks that deliberately break
key behaviours (skipping crash settlement, splitting tool pairs during compaction, retrying on HTTP 400,
ignoring version checks, executing tools before committing, and removing each web security check or making approvals
default to "allow") are each caught by at least one test. CI runs the suite on Linux, macOS and Windows.

With a key configured, measure the real model:

```bash
kestrel eval evals/basic.json       # 7 cases; costs a few cents
python examples/memory_trials.py 6  # repeats the long-term-memory scenarios and prints counts
```

### Models tried so far

| Model | Setting | `evals/basic.json` |
|---|---|---|
| `gpt-4.1-mini` (default) | none | 7/7, about 16k tokens, about 2 s per case |
| `gpt-5.4-mini` | `KESTREL_MAX_TOKENS_PARAM=max_completion_tokens` | 7/7, about 19k tokens |
| `deepseek-chat` | `KESTREL_BASE_URL=https://api.deepseek.com`, own `KESTREL_EMBED_API_KEY` for embeddings | used during development |

These are small samples taken once, on one account: they show the basics work, not how reliable a model is. Other
OpenAI-compatible providers should work but are untested. Without the token-parameter setting, newer OpenAI models answer HTTP 400.

Not covered: the browser front end has no automated tests. It was exercised by hand (streaming,
Markdown rendering with an injected `<script>`, approve and deny flows, trace, memory, tools and narrow-screen layouts), and
the main flows were driven end to end through the web API against a live OpenAI model (tool calls, approval, sandbox refusal,
memory save/update/recall across sessions, a skill, an MCP tool, a sub-agent, search and trace). Long-running sessions and
compaction against a live model have not been exercised at length.

## Limitations

- **The shell deny-list is a seat belt, not a sandbox** (on every platform). `shell` runs real commands as your user. Use
  `ask` mode (default) unless you trust the model and the prompt source.
- Token counting is a character-based estimate (`chars / 3`), deliberately conservative.
- Episodic search scans all stored vectors in memory; fine up to tens of thousands of exchanges, not millions.
- Single process, single SQLite file. Per-session runs are serialised; there is no multi-user auth.
- MCP support is stdio only.
- In the web UI each chat runs one turn at a time (a second message gets HTTP 409); approvals expire after 2 minutes;
  there is no user management beyond the access token.
- Background sub-agent results are delivered at the start of the parent's next run, not pushed mid-run.
- Reasoning-mode models that return a separate reasoning field are supported for output, but the
  reasoning is not replayed to the provider on later turns.

## Layout

```
src/kestrel/
  agent.py        the loop, tool execution, crash recovery
  app.py          composition root
  cli.py          commands
  common.py       shared types and errors
  config.py       settings
  context.py      prompt assembly, compaction
  evals.py        evaluation harness
  mcp_client.py   MCP client
  skills.py       skill discovery and loading
  store.py        SQLite (log, kv, events, episodes)
  subagents.py    delegation
  tracing.py      events and trace summaries
  llm/            chat client, embeddings, scripted model
  memory/         episodic search, BM25, long-term file
  tools/          registry, guardrails, built-in tools
  web/            HTTP API, run/approval manager, static single-page UI
skills/           bundled example skill
evals/            example eval suite
examples/         offline demo
tests/            test suite
```
