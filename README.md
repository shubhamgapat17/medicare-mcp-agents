# Medicare Multi-Agent Assistant over MCP (Proof of Concept)

A proof-of-concept **multi-agent system for Medicare use cases**. An **Orchestrator agent** routes each question
to **specialist agents** (Eligibility, Plan Comparison, Provider Lookup, Claims & Coverage). The specialists get
every fact from a **Model Context Protocol (MCP) server** that exposes Medicare tools and data: eligibility rules,
plan data, formulary / drug coverage, the provider directory and claims.

> ⚠️ **All data is synthetic.** Plan IDs, prices, providers, beneficiaries and claims are fictional. Program
> figures (premiums, deductibles, caps) are labelled in `src/medicare_mcp/data/rules.json` and must be checked
> against Medicare.gov before any real use. This is not an official Medicare tool and does not give medical,
> legal or enrollment advice.

---

## Architecture

```mermaid
flowchart TD
    U([User / CLI / Gradio UI]) --> GI[🛡️ Input guardrail<br/>PII redaction · action limits]
    GI --> O[🤖 Orchestrator agent<br/>Claude · routes & synthesizes]
    O -- ask_eligibility_agent --> E[🤖 Eligibility Agent]
    O -- ask_plan_comparison_agent --> P[🤖 Plan Comparison Agent]
    O -- ask_provider_agent --> R[🤖 Provider Agent]
    O -- ask_claims_coverage_agent --> C[🤖 Claims & Coverage Agent]
    E & P & R & C -- "MCP tools/call (stdio | HTTP)" --> M[(🔌 Medicare MCP server)]
    M --- D1[eligibility & enrollment rules]
    M --- D2[plans]
    M --- D3[formulary]
    M --- D4[provider directory]
    M --- D5[claims]
    O --> GO[🛡️ Output guardrail<br/>redaction · disclaimer]
    GO --> U
    T[[📈 Tracer: agent / LLM / tool spans → traces/*.jsonl]] -.-> O & E & P & R & C
```

| Layer | Where | What it does |
|---|---|---|
| **MCP server** | `src/medicare_mcp/server.py` | 15 read-only tools, 2 resources (`medicare://glossary`, `medicare://rules/{plan_year}`), 1 prompt. Runs over stdio or streamable HTTP. Validates inputs with JSON Schema (for example, ZIP codes must have 5 digits). |
| **Domain logic** | `src/medicare_mcp/tools.py` | Plain Python functions (eligibility, IEP dates, penalties, plan cost estimates with the Part D OOP cap and the $35 insulin cap, network checks, claim lookups). They can be unit tested without MCP or an LLM. |
| **MCP client** | `src/medicare_agents/mcp_toolbox.py` | Connects to the server, converts MCP tool schemas into Claude tool definitions, forwards calls. |
| **Agent loop** | `src/medicare_agents/agents.py` | Claude tool-use loop: parallel tool execution, adaptive thinking, prompt caching, refusal handling, turn limit. |
| **Specialists** | `SPECIALISTS` in `agents.py` | Each one has its own instructions and an **allow-list of MCP tools** (least privilege). |
| **Orchestrator** | `src/medicare_agents/orchestrator.py` | Each specialist is a tool for the orchestrator (*agents as tools*). It splits multi-part questions, calls specialists in parallel and writes the final answer. It keeps the conversation history so follow-up questions work. |
| **Guardrails** | `src/medicare_agents/guardrails.py` | Redacts SSNs, Medicare card numbers (MBI), card numbers, emails and phone numbers *before* text reaches the LLM. Flags requests the assistant can't carry out (enrolling, filing appeals). Adds a disclaimer to every answer. |
| **Tracing** | `src/medicare_agents/tracing.py` | Nested spans for agents, LLM calls (with token usage) and MCP tool calls. Prints as a tree and saves to `traces/<id>.jsonl`. |
| **Offline mode** | `src/medicare_agents/offline.py` | A rule-based router and templated specialists that still use the **real MCP server**. You can demo, test and run CI with no API key. |

### Agentic patterns used

| Pattern | Implementation |
|---|---|
| Tool use / function calling | MCP tools converted to Claude tool definitions (`MCPToolbox.claude_tools`) |
| Routing | The orchestrator picks specialists from their tool descriptions |
| Orchestrator-workers / agents as tools | `ask_<specialist>` delegate tools with strict JSON schemas |
| Parallelization | Several `tool_use` blocks in one turn run with `asyncio.gather`; all results go back in one message |
| MCP server and client | `MCPServer` (mcp 2.x) with tools, resources and a prompt; stdio, HTTP and in-process transports |
| Guardrails | Input and output guardrails, PII redaction, scope limits |
| Least privilege | Each specialist can call only the tools on its allow-list, and the check runs again when a tool is executed |
| Tracing and observability | Span tree with token accounting |
| Reliability | Turn limits, tool errors returned as `is_error` results, server-side model fallback on refusals |

You can see the code that uses each pattern in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Quick start

```bash
git clone https://github.com/<you>/medicare-mcp-agents.git
cd medicare-mcp-agents
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 1. Try it with no API key (offline mode)

```bash
medicare-agents --offline --examples
medicare-agents --offline --trace "Compare plans in ZIP 10001 for Eliquis, metformin and Lantus"
```

### 2. Run with Claude (LLM mode)

Sign in with `ant auth login` (Anthropic CLI, no key to manage), **or** copy `.env.example` to `.env` and set
`ANTHROPIC_API_KEY`. Then:

```bash
medicare-agents --trace "I turn 65 on 1961-06-15, live in 94103, take Ozempic and lisinopril, and want to keep Dr. Grace Kim. What should I do?"
medicare-agents            # interactive chat with conversation memory ('reset' / 'quit')
```

The default model is `claude-opus-5-5`, with `medium` effort for the orchestrator and `low` effort for the
specialists. You can change these with `MEDICARE_AGENTS_MODEL`, `MEDICARE_ORCHESTRATOR_EFFORT` and
`MEDICARE_SPECIALIST_EFFORT` (see `.env.example`).

### 3. Web UI (optional)

```bash
pip install -e ".[ui]"
python app.py              # Gradio chat at http://127.0.0.1:7860
```

### 4. Use the MCP server from other clients

The server is a standard MCP server, so any MCP client can use it:

```bash
medicare-mcp-server                 # stdio
medicare-mcp-server --http          # streamable HTTP at http://localhost:8000/mcp
```

**Claude Desktop** (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "medicare": { "command": "/absolute/path/to/.venv/bin/medicare-mcp-server" }
  }
}
```

**Claude Code:** `claude mcp add medicare -- /absolute/path/to/.venv/bin/medicare-mcp-server`

To point the agents at a remote server, run `MEDICARE_MCP_TRANSPORT=http://localhost:8000/mcp medicare-agents ...`.

---

## MCP tools

| Domain | Tools |
|---|---|
| Eligibility & enrollment | `check_medicare_eligibility`, `get_enrollment_periods`, `calculate_late_enrollment_penalty`, `check_extra_help_eligibility` |
| Plans | `search_plans`, `get_plan_details`, `compare_plans` |
| Formulary | `check_drug_coverage`, `find_drug_alternatives` |
| Providers | `find_providers`, `check_provider_network` |
| Claims & coverage | `get_claim_status`, `list_claims`, `check_service_coverage`, `explain_denial_code` |

Synthetic test data covers ZIP codes **10001–10003** (NY), **60601–60603** (Chicago) and **94103/94107/94110**
(San Francisco). Beneficiaries **B-1001 to B-1003**, claims **CLM-24001 to CLM-24006**, and NPIs
**1000000001 to 1000000010**.

## Example questions

- "I turn 65 on 1961-06-15 and still work with employer coverage. When should I enroll?"
- "Compare plans in ZIP 10001 for Eliquis, metformin and Lantus."
- "Is NPI 1000000002 in network for H1001-001?"
- "Why was claim CLM-24002 denied for beneficiary B-1001 and what can I do?"
- "I was 14 months without drug coverage. What's my Part D penalty?"
- "Does Medicare cover hearing aids? I'm on plan H3003-001."

## Tests

```bash
pytest -q          # unit tests and end-to-end tests over MCP (in-process and stdio), no API key needed
ruff check .
```

GitHub Actions (`.github/workflows/ci.yml`) runs lint, the tests and the offline demo on Python 3.10, 3.12 and 3.13.

## Project layout

```
├── src/
│   ├── medicare_mcp/            # MCP server
│   │   ├── server.py            # tool / resource / prompt definitions
│   │   ├── tools.py             # domain logic
│   │   └── data/                # synthetic JSON data + glossary
│   └── medicare_agents/         # multi-agent system
│       ├── orchestrator.py      # orchestrator + MedicareAssistant entry point
│       ├── agents.py            # LLM agent loop + specialist definitions
│       ├── mcp_toolbox.py       # MCP client wrapper
│       ├── guardrails.py        # input/output guardrails
│       ├── tracing.py           # span tracing
│       ├── offline.py           # no-LLM deterministic mode
│       ├── config.py            # settings from env vars
│       └── cli.py               # `medicare-agents` command
├── app.py                       # optional Gradio UI
├── tests/
├── docs/ARCHITECTURE.md
└── .github/workflows/ci.yml
```

## Ideas for extending it

- Replace the synthetic JSON with real sources, such as CMS plan benefit and formulary public use files, the NPPES NPI registry API, or a payer's claims API through FHIR (Blue Button 2.0). Each would be an MCP server of its own.
- Add authentication (OAuth) to the HTTP MCP server and map beneficiary IDs to the signed-in user.
- Add an evaluation set of question → expected tool calls / facts, and grade the answers with an LLM judge.
- Export traces to OpenTelemetry.
- Add human-in-the-loop approval for any future write actions, such as starting an enrollment.

## License

MIT. See [LICENSE](LICENSE).
# medicare-mcp-agents
