"""Medicare MCP server.

Exposes Medicare tools (eligibility rules, plan data, formulary, provider
directory, claims) and resources over the Model Context Protocol so that any
MCP-capable agent or client (this project's agents, Claude Desktop, Claude Code,
MCP Inspector, ...) can use them.

Run it:
    python -m medicare_mcp.server                 # stdio (default)
    python -m medicare_mcp.server --http          # streamable HTTP on :8000/mcp
"""

from __future__ import annotations

import argparse
import json
from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field

from medicare_mcp import tools as t

mcp = MCPServer(
    name="medicare-mcp",
    version="0.1.0",
    log_level="WARNING",
    instructions=(
        "Medicare proof-of-concept data server. All data is synthetic. Tools cover eligibility and "
        "enrollment rules, plan search/comparison, Part D formulary lookups, provider directory, and "
        "claims/coverage. Never request or echo Social Security numbers or Medicare card numbers (MBI)."
    ),
)

ZIP = Annotated[str, Field(description="5-digit US ZIP code, e.g. '10001'", pattern=r"^\d{5}$")]
PLAN_ID = Annotated[str, Field(description="Plan ID such as 'H1001-001' (MA/MAPD) or 'S5001-001' (PDP)")]

# ----------------------------------------------------------------------------- eligibility


@mcp.tool(annotations={"readOnlyHint": True})
def check_medicare_eligibility(
    age: Annotated[int, Field(ge=0, le=120, description="Age in years")],
    is_us_citizen_or_permanent_resident_5_years: bool = True,
    work_quarters: Annotated[int, Field(ge=0, description="Medicare-covered work quarters (40 = 10 years)")] = 40,
    months_receiving_ssdi: Annotated[int, Field(ge=0)] = 0,
    has_esrd: bool = False,
    has_als: bool = False,
    has_medicaid: bool = False,
) -> dict[str, Any]:
    """Determine Medicare Part A/B eligibility and whether Part A is premium-free."""
    return t.check_medicare_eligibility(age, is_us_citizen_or_permanent_resident_5_years, work_quarters,
                                        months_receiving_ssdi, has_esrd, has_als, has_medicaid)


@mcp.tool(annotations={"readOnlyHint": True})
def get_enrollment_periods(
    birth_date: Annotated[str | None, Field(description="ISO date YYYY-MM-DD, to compute the Initial Enrollment Period")] = None,
    has_employer_coverage: Annotated[bool, Field(description="Currently covered by an employer group plan through active employment")] = False,
) -> dict[str, Any]:
    """Explain Medicare enrollment windows (IEP, AEP, MA OEP, GEP, employer SEP)."""
    return t.get_enrollment_periods(birth_date, has_employer_coverage)


@mcp.tool(annotations={"readOnlyHint": True})
def calculate_late_enrollment_penalty(
    part: Annotated[str, Field(description="'B' or 'D'")],
    months_without_coverage: Annotated[int, Field(ge=0, description="Months late / without creditable coverage")],
) -> dict[str, Any]:
    """Estimate the Part B or Part D late enrollment penalty."""
    return t.calculate_late_enrollment_penalty(part, months_without_coverage)


@mcp.tool(annotations={"readOnlyHint": True})
def check_extra_help_eligibility(
    annual_income: Annotated[float, Field(ge=0)],
    resources_total: Annotated[float, Field(ge=0, description="Countable resources (savings, investments; excludes home and one car)")],
    married: bool = False,
    has_medicaid: bool = False,
) -> dict[str, Any]:
    """Screen for Part D Extra Help (Low-Income Subsidy) using illustrative limits."""
    return t.check_extra_help_eligibility(annual_income, resources_total, married, has_medicaid)


# ----------------------------------------------------------------------------- plans


@mcp.tool(annotations={"readOnlyHint": True})
def search_plans(
    zip_code: ZIP,
    plan_type: Annotated[str | None, Field(description="One of MA, MAPD, PDP, D-SNP")] = None,
    max_monthly_premium: float | None = None,
    min_star_rating: Annotated[float | None, Field(ge=1, le=5)] = None,
    needs_drug_coverage: bool | None = None,
) -> dict[str, Any]:
    """Search Medicare Advantage, Part D and SNP plans available in a ZIP code."""
    return t.search_plans(zip_code, plan_type, max_monthly_premium, min_star_rating, needs_drug_coverage)


@mcp.tool(annotations={"readOnlyHint": True})
def get_plan_details(plan_id: PLAN_ID) -> dict[str, Any]:
    """Full benefit details for one plan: premiums, deductibles, MOOP, copays, drug tiers, extras."""
    return t.get_plan_details(plan_id)


@mcp.tool(annotations={"readOnlyHint": True})
def compare_plans(
    plan_ids: Annotated[list[str], Field(min_length=1, max_length=6, description="Plan IDs to compare")],
    drugs: Annotated[list[str] | None, Field(description="Drug names (generic or brand) the person takes")] = None,
) -> dict[str, Any]:
    """Compare plans side by side and estimate annual premium + drug costs."""
    return t.compare_plans(plan_ids, drugs)


# ----------------------------------------------------------------------------- formulary


@mcp.tool(annotations={"readOnlyHint": True})
def check_drug_coverage(
    drug_name: Annotated[str, Field(description="Generic or brand name, e.g. 'Eliquis' or 'apixaban'")],
    plan_id: Annotated[str | None, Field(description="Limit to one plan; omit to check every plan with Part D")] = None,
) -> dict[str, Any]:
    """Check formulary tier, estimated cost and restrictions (PA/ST/QL) for a drug."""
    return t.check_drug_coverage(drug_name, plan_id)


@mcp.tool(annotations={"readOnlyHint": True})
def find_drug_alternatives(drug_name: str, plan_id: str | None = None) -> dict[str, Any]:
    """List therapeutic alternatives for a drug (for discussion with a prescriber)."""
    return t.find_drug_alternatives(drug_name, plan_id)


# ----------------------------------------------------------------------------- providers


@mcp.tool(annotations={"readOnlyHint": True})
def find_providers(
    zip_code: ZIP | None = None,
    specialty: Annotated[str | None, Field(description="e.g. 'Primary Care', 'Cardiology', 'Endocrinology'")] = None,
    plan_id: Annotated[str | None, Field(description="Only providers in this plan's network")] = None,
    accepting_new_patients: bool | None = None,
) -> dict[str, Any]:
    """Find providers by area, specialty and plan network."""
    return t.find_providers(zip_code, specialty, plan_id, accepting_new_patients)


@mcp.tool(annotations={"readOnlyHint": True})
def check_provider_network(
    npi: Annotated[str, Field(description="10-digit National Provider Identifier")],
    plan_id: PLAN_ID,
) -> dict[str, Any]:
    """Check whether a provider is in a plan's network."""
    return t.check_provider_network(npi, plan_id)


# ----------------------------------------------------------------------------- claims & coverage


@mcp.tool(annotations={"readOnlyHint": True})
def get_claim_status(
    claim_id: Annotated[str, Field(description="Claim ID, e.g. 'CLM-24002'")],
    beneficiary_id: Annotated[str, Field(description="Internal POC beneficiary ID, e.g. 'B-1001' (never an MBI/SSN)")],
) -> dict[str, Any]:
    """Look up a claim's status, payment and denial reason for a beneficiary."""
    return t.get_claim_status(claim_id, beneficiary_id)


@mcp.tool(annotations={"readOnlyHint": True})
def list_claims(
    beneficiary_id: Annotated[str, Field(description="Internal POC beneficiary ID, e.g. 'B-1001'")],
    status: Annotated[str | None, Field(description="PAID, DENIED or PENDING")] = None,
) -> dict[str, Any]:
    """List a beneficiary's claims."""
    return t.list_claims(beneficiary_id, status)


@mcp.tool(annotations={"readOnlyHint": True})
def check_service_coverage(
    service: Annotated[str, Field(description="Service in plain words, e.g. 'MRI', 'colonoscopy', 'dental cleaning'")],
    plan_id: Annotated[str | None, Field(description="Optional plan to add plan-specific cost sharing")] = None,
) -> dict[str, Any]:
    """Explain whether Medicare covers a service, the cost sharing, and plan-specific rules."""
    return t.check_service_coverage(service, plan_id)


@mcp.tool(annotations={"readOnlyHint": True})
def explain_denial_code(code: Annotated[str, Field(description="Claim adjustment / denial code, e.g. 'CO-197'")]) -> dict[str, Any]:
    """Explain a claim denial code and the Medicare appeal levels."""
    return t.explain_denial_code(code)


# ----------------------------------------------------------------------------- resources & prompts


@mcp.resource("medicare://glossary", name="glossary", mime_type="text/markdown",
              description="Plain-language glossary of Medicare terms")
def glossary_resource() -> str:
    return t.glossary()


@mcp.resource("medicare://rules/{plan_year}", name="program-rules", mime_type="application/json",
              description="Program parameters (premiums, deductibles, caps) for a plan year")
def rules_resource(plan_year: str) -> str:
    r = t.rules()
    if str(r["plan_year"]) != plan_year:
        return json.dumps({"error": f"Only plan year {r['plan_year']} is loaded"})
    return json.dumps({k: v for k, v in r.items() if k != "services"}, indent=2)


@mcp.prompt(name="plan-shopping-checklist", description="Checklist of questions to ask before choosing a plan")
def plan_shopping_checklist(zip_code: str) -> str:
    return (
        f"Help a Medicare beneficiary in ZIP {zip_code} choose a plan. Ask, in order: which doctors they want to keep, "
        "which drugs they take (name, dose, frequency), preferred pharmacies, budget for premiums vs. out-of-pocket risk, "
        "travel needs, and whether they have Medicaid or employer/retiree coverage. Then search and compare plans."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Medicare MCP server")
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.http:
        mcp.run(transport="streamable-http", port=args.port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
