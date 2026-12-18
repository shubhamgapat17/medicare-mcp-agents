"""Exercises the LLM orchestration path with a scripted fake Claude client (no network, no API key).

Checks: delegate routing, parallel specialist calls, MCP tool execution, least-privilege enforcement,
request parameters, and that conversation history is kept across turns.
"""

import json
from types import SimpleNamespace as NS

from medicare_agents.config import Settings
from medicare_agents.orchestrator import MedicareAssistant


def _usage():
    return NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0)


def _tool_use(id_, name, inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


def _text(t):
    return NS(type="text", text=t)


class FakeMessages:
    def __init__(self):
        self.calls = []

    async def create(self, **kw):
        self.calls.append(kw)
        system, msgs = kw["system"], kw["messages"]
        last = msgs[-1]["content"]
        is_tool_result = isinstance(last, list) and last and last[0].get("type") == "tool_result"

        if system.startswith("You are the Orchestrator"):
            if not is_tool_result:
                return NS(stop_reason="tool_use", usage=_usage(), content=[
                    _tool_use("o1", "ask_plan_comparison_agent", {"question": "Plans in 10001 for Eliquis?"}),
                    _tool_use("o2", "ask_provider_agent", {"question": "Cardiologists in 10001?"}),
                ])
            reports = " | ".join(r["content"] for r in last)
            return NS(stop_reason="end_turn", usage=_usage(), content=[_text(f"FINAL: {reports}")])

        if system.startswith("You are the Plan Comparison Agent"):
            if not is_tool_result:
                return NS(stop_reason="tool_use", usage=_usage(), content=[
                    _tool_use("p1", "compare_plans", {"plan_ids": ["H1001-001", "S5001-001"], "drugs": ["Eliquis"]}),
                    _tool_use("p2", "list_claims", {"beneficiary_id": "B-1001"}),  # not allowed for this agent
                ])
            data = json.loads(last[0]["content"])
            assert last[1]["is_error"] is True  # least privilege enforced
            return NS(stop_reason="end_turn", usage=_usage(), content=[_text(f"cheapest={data['lowest_estimated_cost_plan']}")])

        if system.startswith("You are the Provider Lookup Agent"):
            if not is_tool_result:
                return NS(stop_reason="tool_use", usage=_usage(), content=[
                    _tool_use("r1", "find_providers", {"zip_code": "10001", "specialty": "Cardiology"})])
            data = json.loads(last[0]["content"])
            return NS(stop_reason="end_turn", usage=_usage(), content=[_text(f"providers={data['count']}")])

        raise AssertionError(f"unexpected system prompt: {system[:40]}")


async def test_llm_orchestration_with_fake_client(tmp_path):
    settings = Settings(mode="llm", mcp_transport="inprocess", trace_dir=str(tmp_path))
    async with MedicareAssistant(settings) as a:
        fake = FakeMessages()
        a.client = NS(beta=NS(messages=fake))
        reply = await a.ask("Which plan in 10001 is cheapest for Eliquis, and is there a cardiologist?")

    assert "cheapest=H1001-001" in reply.answer and "providers=1" in reply.answer
    assert sorted(reply.routed_to) == ["plan_comparison_agent", "provider_agent"]
    first = fake.calls[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["thinking"] == {"type": "adaptive"} and first["output_config"]["effort"] == "medium"
    assert {t["name"] for t in first["tools"]} >= {"ask_eligibility_agent", "ask_claims_coverage_agent"}
    spec_call = next(c for c in fake.calls if c["system"].startswith("You are the Plan Comparison Agent"))
    assert spec_call["output_config"]["effort"] == "low"
    assert {t["name"] for t in spec_call["tools"]} == {"search_plans", "get_plan_details", "compare_plans",
                                                      "check_drug_coverage", "find_drug_alternatives"}
    # history: user, assistant(tool_use), user(tool_results), assistant(final)
    assert [m["role"] for m in a.history] == ["user", "assistant", "user", "assistant"]
    assert any(s.kind == "tool" and s.name == "compare_plans" for s in reply.trace.spans)
    assert list(tmp_path.glob("*.jsonl"))
