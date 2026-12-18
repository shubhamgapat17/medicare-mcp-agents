"""Orchestrator agent: routes a user's question to one or more specialist agents.

Pattern: *orchestrator-workers* / *agents-as-tools*. Each specialist is exposed
to the orchestrator as a tool (``ask_<specialist>``). Claude decides which to
call; independent calls are made in parallel; the orchestrator then writes the
final answer from the specialists' reports.
"""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from .agents import SPECIALISTS, LLMAgent, build_specialist
from .config import Settings
from .guardrails import check_input, check_output
from .mcp_toolbox import MCPToolbox
from .tracing import Tracer

ORCHESTRATOR_SYSTEM = """
You are the Orchestrator of a Medicare help desk built from specialist agents. You never look up data
yourself: you delegate to specialists through your tools, then write the final answer.

How to work:
1. Work out what the person needs. Split multi-part questions (for example: eligibility + plan choice + a doctor).
2. Call every specialist that is needed. When the sub-questions are independent, call them in the same turn so
   they run in parallel. Each specialist starts with no memory, so give it a self-contained question that
   includes every relevant fact from the conversation (age, ZIP code, drugs, plan IDs, beneficiary ID, dates).
3. If a specialist says information is missing, ask the person for exactly that, briefly.
4. Write the final answer for a Medicare beneficiary or caregiver: plain language, short sections or a table,
   concrete numbers from the specialists, and clear next steps. Do not add facts the specialists did not give you.
5. Mention that figures come from a synthetic proof-of-concept dataset.

Never ask for or repeat a Social Security number or Medicare card number (MBI). You cannot enroll people, file
appeals, or change coverage; explain how they can do it. Do not give medical advice.
Off-topic requests: say you can only help with Medicare questions.
""".strip()


@dataclass
class AssistantReply:
    answer: str
    routed_to: list[str] = field(default_factory=list)
    guardrail_message: str | None = None
    trace: Tracer | None = None
    mode: str = "llm"


def _delegate_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": f"ask_{spec.name}",
            "description": spec.description,
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "A self-contained question including all relevant facts (age, ZIP, drugs, plan IDs...).",
                    }
                },
                "required": ["question"],
                "additionalProperties": False,
            },
        }
        for spec in SPECIALISTS.values()
    ]


class MedicareAssistant:
    """Entry point. Use as an async context manager; call :meth:`ask` per user turn.

    Conversation history is kept for the orchestrator so follow-up questions work.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.mode = self.settings.resolved_mode()
        self._stack = AsyncExitStack()
        self.toolbox: MCPToolbox | None = None
        self.client: Any = None
        self.history: list[dict[str, Any]] = []

    async def __aenter__(self) -> MedicareAssistant:
        self.toolbox = await self._stack.enter_async_context(MCPToolbox(self.settings.mcp_transport))
        if self.mode == "llm":
            import anthropic

            self.client = anthropic.AsyncAnthropic()
            self._stack.push_async_callback(self.client.close)
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._stack.aclose()

    def reset(self) -> None:
        self.history.clear()

    async def ask(self, question: str) -> AssistantReply:
        assert self.toolbox is not None, "use 'async with MedicareAssistant() as a:'"
        tracer = Tracer()
        with tracer.span("guardrail", "input") as s:
            g = check_input(question)
            s.attributes["redactions"] = g.redactions

        if self.mode == "offline":
            from .offline import OfflineOrchestrator

            answer, routed = await OfflineOrchestrator(self.toolbox, tracer).answer(g.text)
        else:
            answer, routed = await self._ask_llm(g.text, tracer)

        with tracer.span("guardrail", "output"):
            answer = check_output(answer)
        if self.settings.trace_dir:
            tracer.save(self.settings.trace_dir)
        return AssistantReply(answer, routed, g.message, tracer, self.mode)

    async def _ask_llm(self, question: str, tracer: Tracer) -> tuple[str, list[str]]:
        assert self.toolbox is not None
        routed: list[str] = []
        specialists = {
            f"ask_{name}": build_specialist(spec, self.toolbox, self.settings, self.client, tracer)
            for name, spec in SPECIALISTS.items()
        }

        async def delegate(tool_name: str, args: dict[str, Any]) -> tuple[str, bool]:
            agent: LLMAgent | None = specialists.get(tool_name)
            if agent is None:
                return f"Unknown specialist {tool_name}", True
            routed.append(agent.name)
            report = await agent.run([{"role": "user", "content": str(args.get("question", ""))}])
            return report, False

        orchestrator = LLMAgent("orchestrator", ORCHESTRATOR_SYSTEM, _delegate_tools(), delegate,
                                self.settings, self.client, tracer, self.settings.orchestrator_effort)
        self.history.append({"role": "user", "content": question})
        answer = await orchestrator.run(self.history)  # appends assistant/tool turns to history
        return answer, routed
