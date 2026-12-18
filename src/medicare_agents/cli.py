"""Command-line interface.

    medicare-agents "Compare plans in 10001 for Eliquis and metformin"
    medicare-agents --chat              # interactive, keeps conversation history
    medicare-agents --offline --trace "Is an MRI covered?"
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from .config import Settings
from .orchestrator import MedicareAssistant

EXAMPLES = [
    "I turn 65 on 1961-06-15 and still work with employer coverage. When should I enroll?",
    "Compare plans in ZIP 10001 for Eliquis, metformin and Lantus.",
    "Is NPI 1000000002 in network for H1001-001?",
    "Why was claim CLM-24002 denied for beneficiary B-1001 and what can I do?",
    "Does Medicare cover hearing aids? I'm on plan H3003-001.",
]


async def _run(args: argparse.Namespace) -> int:
    settings = Settings()
    if args.offline:
        settings.mode = "offline"
    if args.model:
        settings.model = args.model
    if args.mcp:
        settings.mcp_transport = args.mcp

    async with MedicareAssistant(settings) as assistant:
        print(f"[mode: {assistant.mode} | model: {settings.model if assistant.mode == 'llm' else 'n/a'} | "
              f"MCP tools: {len(assistant.toolbox.tool_names)} via {settings.mcp_transport}]", file=sys.stderr)
        if assistant.mode == "offline" and not args.offline:
            print("[no Anthropic credentials found: running offline. Run `ant auth login` or set ANTHROPIC_API_KEY for LLM mode]",
                  file=sys.stderr)

        async def one(q: str) -> None:
            reply = await assistant.ask(q)
            if reply.guardrail_message:
                print(f"🛡️  {reply.guardrail_message}\n")
            print(reply.answer)
            if args.trace and reply.trace:
                print("\n" + reply.trace.render(), file=sys.stderr)
                if reply.mode == "llm":
                    print(f"tokens: {reply.trace.usage_totals()}", file=sys.stderr)

        if args.examples:
            for q in EXAMPLES:
                print(f"\n{'=' * 80}\n❓ {q}\n{'=' * 80}")
                assistant.reset()
                await one(q)
            return 0
        if args.question:
            await one(" ".join(args.question))
            return 0
        print("Medicare assistant. Type a question, 'reset' to clear history, or 'quit'.")
        while True:
            try:
                q = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                return 0
            if q.lower() in {"quit", "exit"}:
                return 0
            if q.lower() == "reset":
                assistant.reset()
                continue
            if q:
                await one(q)


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-agent Medicare assistant over MCP (proof of concept)")
    p.add_argument("question", nargs="*", help="question to ask (omit for interactive chat)")
    p.add_argument("--chat", action="store_true", help="interactive mode (default when no question is given)")
    p.add_argument("--examples", action="store_true", help="run the built-in example questions")
    p.add_argument("--offline", action="store_true", help="deterministic rule-based agents, no LLM calls")
    p.add_argument("--trace", action="store_true", help="print the agent/tool trace tree")
    p.add_argument("--model", help="override the Claude model ID")
    p.add_argument("--mcp", help="MCP transport: stdio (default), inprocess, or an http(s) URL")
    sys.exit(asyncio.run(_run(p.parse_args())))


if __name__ == "__main__":
    main()
