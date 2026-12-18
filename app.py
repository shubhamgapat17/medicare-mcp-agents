"""Optional Gradio chat UI:  pip install -e ".[ui]"  then  python app.py"""

from __future__ import annotations

import asyncio

import gradio as gr

from medicare_agents.config import Settings
from medicare_agents.orchestrator import MedicareAssistant

settings = Settings()
settings.mcp_transport = "inprocess"  # one process: simpler for a demo UI
_assistant: MedicareAssistant | None = None
_lock = asyncio.Lock()


async def _get() -> MedicareAssistant:
    global _assistant
    if _assistant is None:
        _assistant = await MedicareAssistant(settings).__aenter__()
    return _assistant


async def respond(message: str, history: list) -> str:
    async with _lock:
        a = await _get()
        if not history:
            a.reset()
        reply = await a.ask(message)
    prefix = f"🛡️ {reply.guardrail_message}\n\n" if reply.guardrail_message else ""
    route = f"\n\n<sub>mode: {reply.mode} · routed to: {', '.join(reply.routed_to) or '—'} · trace: {reply.trace.trace_id if reply.trace else '—'}</sub>"
    return prefix + reply.answer + route


demo = gr.ChatInterface(
    respond,
    title="Medicare Multi-Agent Assistant (POC)",
    description="Orchestrator → Eligibility / Plan Comparison / Provider / Claims & Coverage agents, all data via MCP. Synthetic data only.",
    examples=[
        "I turn 65 on 1961-06-15 and still work with employer coverage. When should I enroll?",
        "Compare plans in ZIP 10001 for Eliquis, metformin and Lantus.",
        "Why was claim CLM-24002 denied for beneficiary B-1001?",
        "Does Medicare cover hearing aids? I'm on plan H3003-001.",
    ],
)

if __name__ == "__main__":
    demo.launch()
