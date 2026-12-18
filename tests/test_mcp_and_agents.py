"""End-to-end tests through the real MCP protocol (in-process and stdio) using offline agents."""

import json

import pytest

from medicare_agents.agents import SPECIALISTS
from medicare_agents.config import Settings
from medicare_agents.mcp_toolbox import MCPToolbox
from medicare_agents.offline import extract, route
from medicare_agents.orchestrator import MedicareAssistant, _delegate_tools


async def test_mcp_lists_all_specialist_tools():
    async with MCPToolbox("inprocess") as tb:
        names = set(tb.tool_names)
        for spec in SPECIALISTS.values():
            assert set(spec.tool_names) <= names, spec.name
        tools = tb.claude_tools(allow=["search_plans"])
        assert tools[0]["input_schema"]["properties"]["zip_code"]["pattern"]


async def test_mcp_validation_error_is_reported():
    async with MCPToolbox("inprocess") as tb:
        _, is_error = await tb.call("search_plans", {"zip_code": "abc"})
        assert is_error


async def test_mcp_stdio_transport():
    async with MCPToolbox("stdio") as tb:
        text, is_error = await tb.call("get_plan_details", {"plan_id": "H3003-001"})
        assert not is_error and json.loads(text)["star_rating"] == 5.0


def test_delegate_tools_are_strict():
    tools = _delegate_tools()
    assert len(tools) == len(SPECIALISTS)
    assert all(t["strict"] and t["input_schema"]["additionalProperties"] is False for t in tools)


@pytest.mark.parametrize(
    "q, expected",
    [
        ("When should I enroll? I turn 65 on 1961-06-15", "eligibility_agent"),
        ("Compare plans in 10001 for Eliquis", "plan_comparison_agent"),
        ("Is NPI 1000000002 in network for H1001-001?", "provider_agent"),
        ("Why was claim CLM-24002 denied for B-1001?", "claims_coverage_agent"),
    ],
)
def test_router(q, expected):
    assert route(q)[0] == expected


def test_entity_extraction():
    e = extract("I'm 64, live in 94103, take Ozempic and lisinopril; compare H3003-001 and S5001-002")
    assert e.age == 64 and e.zip_code == "94103"
    assert set(e.plan_ids) == {"H3003-001", "S5001-002"}
    assert {d.lower() for d in e.drugs} == {"ozempic", "lisinopril"}


@pytest.fixture
def offline_settings(tmp_path):
    return Settings(mode="offline", mcp_transport="inprocess", trace_dir=str(tmp_path))


async def test_offline_assistant_end_to_end(offline_settings):
    async with MedicareAssistant(offline_settings) as a:
        r = await a.ask("Compare plans in ZIP 10001 for Eliquis and metformin. My SSN is 123-45-6789")
        assert "plan_comparison_agent" in r.routed_to
        assert "H1001-001" in r.answer and "123-45-6789" not in r.answer
        assert "SSN" in (r.guardrail_message or "")
        assert any(s.kind == "tool" and s.name == "compare_plans" for s in r.trace.spans)

        r = await a.ask("Why was claim CLM-24002 denied for beneficiary B-1001?")
        assert "DENIED" in r.answer and "CO-197" in r.answer


async def test_offline_multi_intent(offline_settings):
    async with MedicareAssistant(offline_settings) as a:
        r = await a.ask("I'm 65 in 60601 — am I eligible, and which plans cover Jardiance? Also find a cardiologist.")
        assert {"eligibility_agent", "plan_comparison_agent", "provider_agent"} <= set(r.routed_to)
