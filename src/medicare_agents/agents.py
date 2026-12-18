"""LLM agent loop and the specialist agent definitions.

Each agent is a Claude tool-use loop:

    while True:
        response = claude(system, tools, messages)
        if no tool calls: return text
        run every tool call (in parallel) and send all results back in one message

Specialists get tools from the MCP server (filtered to their domain). The
orchestrator (see orchestrator.py) gets one "delegate" tool per specialist:
the *agents-as-tools* pattern.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import anthropic

from .config import Settings
from .mcp_toolbox import MCPToolbox
from .tracing import Tracer

ToolExecutor = Callable[[str, dict[str, Any]], Awaitable[tuple[str, bool]]]

FALLBACK_BETA = "server-side-fallback-2026-07-01"

COMMON_RULES = """
Ground rules:
- Use your tools for every plan, drug, provider, claim, cost or rule fact. Never invent plan IDs, prices or rules.
- All data comes from a synthetic proof-of-concept dataset; say so when you give numbers.
- Never ask for or repeat a Social Security number or Medicare card number (MBI). Beneficiary IDs like B-1001 are fine.
- You explain options; you cannot enroll anyone, file appeals or change coverage. Say how the person can do it.
- No medical advice: for medication changes, tell the person to talk with their prescriber.
- If information you need is missing (for example a ZIP code), say exactly what is missing instead of guessing.
- Reply in concise Markdown for the orchestrator that called you: key facts, numbers, and caveats.
""".strip()


@dataclass(frozen=True)
class AgentSpec:
    name: str
    description: str  # shown to the orchestrator as the delegate tool description
    instructions: str
    tool_names: tuple[str, ...]


SPECIALISTS: dict[str, AgentSpec] = {
    "eligibility_agent": AgentSpec(
        name="eligibility_agent",
        description=(
            "Medicare eligibility & enrollment specialist. Use for: who qualifies for Part A/B, premium-free Part A, "
            "enrollment windows (IEP, AEP, OEP, GEP, SEPs), delaying Part B with employer coverage, late enrollment "
            "penalties, Extra Help / LIS and dual eligibility."
        ),
        instructions=(
            "You are the Eligibility Agent for a Medicare assistant. You determine eligibility, enrollment timing "
            "and penalties using the eligibility and enrollment tools."
        ),
        tool_names=("check_medicare_eligibility", "get_enrollment_periods", "calculate_late_enrollment_penalty",
                    "check_extra_help_eligibility"),
    ),
    "plan_comparison_agent": AgentSpec(
        name="plan_comparison_agent",
        description=(
            "Plan shopping & comparison specialist. Use for: finding Medicare Advantage / Part D / SNP plans in a ZIP "
            "code, plan details, side-by-side comparison, estimated annual cost for a list of drugs, and whether a "
            "plan covers specific drugs."
        ),
        instructions=(
            "You are the Plan Comparison Agent. Search plans for the person's ZIP code, then compare the best "
            "candidates with their drug list. Explain trade-offs (premium vs. MOOP, HMO vs. PPO, star ratings, "
            "drug restrictions) and state clearly which plan has the lowest estimated cost and why."
        ),
        tool_names=("search_plans", "get_plan_details", "compare_plans", "check_drug_coverage", "find_drug_alternatives"),
    ),
    "provider_agent": AgentSpec(
        name="provider_agent",
        description=(
            "Provider lookup specialist. Use for: finding doctors by specialty/area, checking whether a doctor (NPI) "
            "is in a plan's network, and whether providers accept Medicare assignment."
        ),
        instructions=(
            "You are the Provider Lookup Agent. Find providers and check network status. Always mention whether the "
            "provider accepts Medicare assignment and is accepting new patients, and what HMO vs. PPO means for "
            "out-of-network care."
        ),
        tool_names=("find_providers", "check_provider_network", "get_plan_details"),
    ),
    "claims_coverage_agent": AgentSpec(
        name="claims_coverage_agent",
        description=(
            "Claims & coverage specialist. Use for: claim status and denials for a beneficiary ID, denial codes and "
            "appeals, whether Medicare or a plan covers a service (MRI, dental, hearing aids, SNF...), and Part D "
            "drug coverage restrictions such as prior authorization."
        ),
        instructions=(
            "You are the Claims & Coverage Agent. Look up claims, explain denials in plain language with concrete "
            "next steps and deadlines, and explain coverage rules for services and drugs."
        ),
        tool_names=("get_claim_status", "list_claims", "explain_denial_code", "check_service_coverage",
                    "check_drug_coverage", "find_drug_alternatives"),
    ),
}


class LLMAgent:
    """A Claude tool-use loop with tracing, parallel tool execution and refusal handling."""

    def __init__(self, name: str, system: str, tools: list[dict[str, Any]], execute: ToolExecutor,
                 settings: Settings, client: anthropic.AsyncAnthropic, tracer: Tracer, effort: str) -> None:
        self.name, self.system, self.tools, self.execute = name, system, tools, execute
        self.settings, self.client, self.tracer, self.effort = settings, client, tracer, effort

    async def _create(self, messages: list[dict[str, Any]]) -> Any:
        return await self.client.beta.messages.create(
            model=self.settings.model,
            max_tokens=self.settings.max_tokens,
            system=self.system,
            tools=self.tools,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},  # system + tools are stable -> cache them
            # On a safety-classifier refusal, re-run the request on a fallback model chosen by the API.
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )

    async def run(self, messages: list[dict[str, Any]]) -> str:
        """Run the loop. ``messages`` is mutated in place (full content is appended each turn)."""
        with self.tracer.span("agent", self.name):
            for _ in range(self.settings.max_agent_turns):
                with self.tracer.span("llm", self.settings.model) as s:
                    resp = await self._create(messages)
                    s.attributes.update(
                        stop_reason=resp.stop_reason,
                        input_tokens=resp.usage.input_tokens,
                        output_tokens=resp.usage.output_tokens,
                        cache_read_input_tokens=getattr(resp.usage, "cache_read_input_tokens", 0) or 0,
                    )
                # Keep every block (thinking, fallback, tool_use) so the conversation stays valid.
                messages.append({"role": "assistant", "content": resp.content})

                if resp.stop_reason == "refusal":
                    return "I'm not able to help with that request."
                if resp.stop_reason == "pause_turn":
                    continue
                tool_uses = [b for b in resp.content if b.type == "tool_use"]
                if resp.stop_reason != "tool_use" or not tool_uses:
                    text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
                    if resp.stop_reason == "max_tokens":
                        text += "\n\n(Response truncated.)"
                    return text

                results = await asyncio.gather(*(self._run_tool(b) for b in tool_uses))
                messages.append({"role": "user", "content": list(results)})
            return "Stopped: the agent reached its maximum number of turns."

    async def _run_tool(self, block: Any) -> dict[str, Any]:
        args = block.input if isinstance(block.input, dict) else {}
        with self.tracer.span("tool", block.name, arguments=args) as s:
            try:
                text, is_error = await self.execute(block.name, args)
            except Exception as e:  # noqa: BLE001 - never let one tool crash the loop
                text, is_error = f"Tool error: {e}", True
            s.attributes.update(is_error=is_error, result_chars=len(text))
        return {"type": "tool_result", "tool_use_id": block.id, "content": text, "is_error": is_error}


def build_specialist(spec: AgentSpec, toolbox: MCPToolbox, settings: Settings,
                     client: anthropic.AsyncAnthropic, tracer: Tracer) -> LLMAgent:
    tools = toolbox.claude_tools(allow=list(spec.tool_names))
    allowed = {t["name"] for t in tools}

    async def execute(name: str, args: dict[str, Any]) -> tuple[str, bool]:
        if name not in allowed:  # least privilege: a specialist can only call its own tools
            return json.dumps({"error": f"{spec.name} may not call {name}"}), True
        return await toolbox.call(name, args)

    system = f"{spec.instructions}\n\n{COMMON_RULES}"
    return LLMAgent(spec.name, system, tools, execute, settings, client, tracer, settings.specialist_effort)
