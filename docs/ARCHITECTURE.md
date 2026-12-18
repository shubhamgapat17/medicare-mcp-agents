# Architecture notes

## Request lifecycle (LLM mode)

```mermaid
sequenceDiagram
    participant U as User
    participant G as Guardrails
    participant O as Orchestrator (Claude)
    participant S1 as Plan Comparison Agent (Claude)
    participant S2 as Provider Agent (Claude)
    participant M as Medicare MCP server

    U->>G: "I live in 94103, take Ozempic… keep Dr. Kim?"
    G->>O: redacted question (PII removed)
    O->>S1: ask_plan_comparison_agent(question)  (in parallel)
    O->>S2: ask_provider_agent(question)
    S1->>M: tools/call search_plans {zip_code: 94103}
    S1->>M: tools/call compare_plans {plan_ids, drugs}
    S2->>M: tools/call find_providers {specialty: Endocrinology}
    S2->>M: tools/call check_provider_network {npi, plan_id}
    M-->>S1: JSON results
    M-->>S2: JSON results
    S1-->>O: report
    S2-->>O: report
    O->>G: final answer
    G-->>U: answer + disclaimer
```

## Design decisions

**MCP as the only data path.** Agents never import the data or the domain logic. Every fact comes from an MCP
`tools/call`. You could replace the server with a real one (CMS files, NPPES, FHIR) without changing the agents,
and other MCP clients (Claude Desktop, Claude Code, IDEs) can use the same tools.

**Agents as tools (orchestrator-workers).** The orchestrator sees four tools, `ask_eligibility_agent`,
`ask_plan_comparison_agent`, `ask_provider_agent` and `ask_claims_coverage_agent`, each with a strict
`{question: string}` schema. This approach has three advantages:

- The specialists' tool lists stay out of the orchestrator's context. It sees 4 tools instead of 15, which helps routing.
- Specialists start with a clean context, so a long chat doesn't fill up a specialist's window.
- Multi-intent questions run in parallel: Claude puts several `tool_use` blocks in one turn, and
  `LLMAgent._run_tool` runs them together with `asyncio.gather`.

The cost is that the orchestrator has to write *self-contained* questions. Its system prompt requires this.

**Least privilege.** `AgentSpec.tool_names` controls which MCP tools each specialist sees. The executor in
`build_specialist` checks the allow-list again when a tool is called. All MCP tools are annotated `readOnlyHint`.

**Model settings** (`agents.py: LLMAgent._create`):
- `thinking: {type: "adaptive"}`: the model decides how much to reason.
- `output_config.effort`: `medium` for the orchestrator, which reasons about routing and writes the answer,
  and `low` for the specialists, which mostly call tools and summarize. You can change both with environment variables.
- `cache_control: {type: "ephemeral"}`: the system prompt and tools are the same on every request, so they are cached.
- `fallbacks: "default"` with the `server-side-fallback-2026-07-01` beta: if a safety classifier refuses a
  request, the API re-runs it on a fallback model. A `stop_reason` of `refusal` is still handled.
- The full `response.content` (including thinking and fallback blocks) is appended back to the history on each turn.

**Guardrails.**
- Input: regex redaction of SSNs, Medicare card numbers (MBI format), payment card numbers, emails and phone
  numbers *before* any text reaches the model, the tools or the trace files. NPIs, ZIP codes and claim IDs are
  kept. Requests to enroll someone, file an appeal or cancel coverage are flagged.
- Output: redaction runs again, and a disclaimer is added.
- Tool layer: `get_claim_status` doesn't reveal whether a claim exists for a different beneficiary.

**Offline mode.** It has the same `MedicareAssistant.ask()` interface and uses the same MCP server and tracing. A
keyword router stands in for the LLM orchestrator, and regex entity extraction stands in for the specialists'
reasoning. Use it for demos without a key, for tests and for CI. Its answers are templated, so use LLM mode to see
real reasoning.

## Adding a specialist

1. Add any new tools to `src/medicare_mcp/tools.py` and register them in `server.py`.
2. Add an `AgentSpec` to `SPECIALISTS` in `agents.py` with a good `description`. The orchestrator routes on it.
3. (Optional) Add keywords and a handler in `offline.py`.
4. Add tests.

## Production gaps (by design for a POC)

- Synthetic data and simplified cost math. For example, `compare_plans` ignores Part D coverage phases other
  than the deductible and the out-of-pocket cap, and it excludes medical costs.
- No authentication or authorization on the HTTP MCP transport.
- No persistent session store. Conversation history is kept in memory.
- Regex-based PII detection. Use a dedicated PHI detection service in production.
- No evaluation harness yet. See "Ideas for extending it" in the README.
