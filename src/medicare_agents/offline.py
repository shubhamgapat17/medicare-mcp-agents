"""Deterministic offline mode: no LLM, no API key.

A keyword router stands in for the orchestrator and regex extraction stands in
for the specialists' reasoning. The specialists still get every fact from the
**MCP server**, so this mode demonstrates the MCP layer and the routing
architecture end to end, and makes the tests and CI runs free and repeatable.
Answers are templated and far less flexible than LLM mode.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from medicare_mcp.tools import known_drug_names

from .mcp_toolbox import MCPToolbox
from .tracing import Tracer

ROUTES: dict[str, list[str]] = {
    "eligibility_agent": ["eligib", "qualify", "turning 65", "turn 65", "enroll", "sign up", "iep", "initial enrollment",
                          "penalty", "late", "extra help", "lis", "low income", "medicaid", "ssdi", "disability",
                          "premium-free", "part a", "when can i", "employer coverage", "cobra", "als", "esrd"],
    "plan_comparison_agent": ["plan", "compare", "cheapest", "lowest cost", "advantage", "part d", "pdp", "mapd",
                              "premium", "star rating", "switch", "formulary", "drug", "copay", "cost"],
    "provider_agent": ["doctor", "provider", "physician", "npi", "specialist near", "cardiolog", "endocrinolog",
                       "dermatolog", "orthoped", "primary care", "pcp", "in network", "in-network", "network"],
    "claims_coverage_agent": ["claim", "denied", "denial", "appeal", "eob", "bill", "covered", "cover ", "covers",
                              "does medicare pay", "prior auth", "mri", "dental", "hearing", "vision", "colonoscopy",
                              "ambulance", "skilled nursing", "hospice", "wheelchair", "physical therapy", "clm-"],
}

SPECIALTIES = ["primary care", "cardiology", "endocrinology", "dermatology", "orthopedics"]
SPECIALTY_ALIASES = {"cardiolog": "Cardiology", "heart": "Cardiology", "endocrin": "Endocrinology", "diabet": "Endocrinology",
                     "dermatolog": "Dermatology", "skin": "Dermatology", "orthop": "Orthopedics", "primary care": "Primary Care",
                     "pcp": "Primary Care", "family doctor": "Primary Care"}


@dataclass
class Entities:
    zip_code: str | None = None
    age: int | None = None
    birth_date: str | None = None
    plan_ids: list[str] = field(default_factory=list)
    drugs: list[str] = field(default_factory=list)
    claim_id: str | None = None
    beneficiary_id: str | None = None
    npi: str | None = None
    specialty: str | None = None
    months: int | None = None


def extract(text: str) -> Entities:
    t = text.lower()
    e = Entities()
    e.plan_ids = [p.upper() for p in re.findall(r"\b[hs]\d{4}-\d{3}\b", t)]
    if m := re.search(r"\bclm-\d+\b", t):
        e.claim_id = m.group().upper()
    if m := re.search(r"\bb-\d{4}\b", t):
        e.beneficiary_id = m.group().upper()
    if m := re.search(r"\b\d{10}\b", t):
        e.npi = m.group()
    if m := re.search(r"\b(19|20)\d{2}-\d{2}-\d{2}\b", t):
        e.birth_date = m.group()
    stripped = re.sub(r"\b[hs]\d{4}-\d{3}\b|\bclm-\d+\b|\b\d{10}\b|\b\d{4}-\d{2}-\d{2}\b", " ", t)
    if m := re.search(r"\b(?:zip(?: code)?|in|near|live in)\D{0,6}(\d{5})\b", stripped) or re.search(r"\b(\d{5})\b", stripped):
        e.zip_code = m.group(1)
    if m := re.search(r"\b(?:i'?m|i am|age[d]?|turn(?:ing|ed)?)\s*(\d{2})\b|\b(\d{2})\s*(?:years? old|yo\b)", t):
        e.age = int(m.group(1) or m.group(2))
    if m := re.search(r"\b(\d{1,3})\s*months?\b", t):
        e.months = int(m.group(1))
    elif m := re.search(r"\b(\d{1,2})\s*years?\s*(?:late|without)", t):
        e.months = int(m.group(1)) * 12
    seen = set()
    for name in sorted(known_drug_names(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(name.lower())}\b", t) and name.lower() not in seen:
            e.drugs.append(name)
            seen.add(name.lower())
    for k, v in SPECIALTY_ALIASES.items():
        if k in t:
            e.specialty = v
            break
    return e


def _has(t: str, kw: str) -> bool:
    """Keyword match: whole word for short keywords (so 'lis' != 'lisinopril'), prefix otherwise."""
    kw = kw.strip()
    return re.search(rf"\b{re.escape(kw)}\b" if len(kw) <= 4 else rf"\b{re.escape(kw)}", t) is not None


def route(text: str) -> list[str]:
    t = text.lower()
    scores = {agent: sum(1 for kw in kws if _has(t, kw)) for agent, kws in ROUTES.items()}
    e = extract(text)
    if e.claim_id or e.beneficiary_id:
        scores["claims_coverage_agent"] += 3
    if e.npi:
        scores["provider_agent"] += 3
    if len(e.plan_ids) >= 2 or (e.drugs and e.zip_code):
        scores["plan_comparison_agent"] += 2
    # Every specialist with a signal is consulted (multi-intent questions), strongest first.
    return [a for a, s in sorted(scores.items(), key=lambda kv: -kv[1]) if s > 0]


def _money(x: Any) -> str:
    return f"${x:,.2f}" if isinstance(x, (int, float)) else str(x)


class OfflineOrchestrator:
    def __init__(self, toolbox: MCPToolbox, tracer: Tracer) -> None:
        self.tb, self.tracer = toolbox, tracer

    async def _tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        with self.tracer.span("tool", name, arguments=args) as s:
            out = await self.tb.call_json(name, args)
            s.attributes["is_error"] = "error" in out
        return out

    async def answer(self, text: str) -> tuple[str, list[str]]:
        with self.tracer.span("agent", "orchestrator(offline)"):
            agents = route(text)
            if not agents:
                return ("I can help with Medicare eligibility, plans, drug coverage, doctors, and claims. "
                        "Try: *Compare plans in 10001 for Eliquis and metformin*."), []
            e = extract(text)
            handlers = {"eligibility_agent": self.eligibility, "plan_comparison_agent": self.plans,
                        "provider_agent": self.providers, "claims_coverage_agent": self.claims}

            async def run(name: str) -> str:
                with self.tracer.span("agent", f"{name}(offline)"):
                    return await handlers[name](text, e)

            sections = await asyncio.gather(*(run(a) for a in agents))
            body = "\n\n".join(s for s in sections if s)
            return f"*Offline mode – routed to: {', '.join(agents)}*\n\n{body}", agents

    # ------------------------------------------------------------------ specialists

    async def eligibility(self, text: str, e: Entities) -> str:
        t = text.lower()
        out = ["### Eligibility & enrollment"]
        if "penalty" in t or "late" in t:
            part = "D" if re.search(r"part d|drug", t) else "B"
            r = await self._tool("calculate_late_enrollment_penalty", {"part": part, "months_without_coverage": e.months or 12})
            out.append(f"- Part {part} late penalty for {e.months or 12} months: **{r.get('penalty_percent')}%** "
                       f"≈ **{_money(r.get('added_monthly_premium'))}/month** extra. {r.get('duration', '')}")
        if _has(t, "extra help") or _has(t, "lis") or _has(t, "low income"):
            out.append("- Extra Help: share your yearly income and savings to screen (thresholds are illustrative). "
                       "Apply at ssa.gov/extrahelp. Medicaid recipients qualify automatically.")
        if e.age is None and e.birth_date:
            bd = date.fromisoformat(e.birth_date)
            today = date.today()
            e.age = today.year - bd.year - ((today.month, today.day) < (bd.month, bd.day))
        if e.age is not None or "eligib" in t or "qualify" in t:
            args: dict[str, Any] = {"age": e.age if e.age is not None else 65, "has_medicaid": "medicaid" in t, "has_als": _has(t, "als"),
                                    "has_esrd": "esrd" in t or "dialysis" in t}
            if "ssdi" in t or "disability" in t:
                args["months_receiving_ssdi"] = e.months or 0
            r = await self._tool("check_medicare_eligibility", args)
            status = "eligible" if r.get("eligible") else "not yet eligible"
            out.append(f"- At age {args['age']} you are **{status}**" + (f" (basis: {r['basis']})." if r.get("basis") else "."))
            out += [f"  - {x}" for x in r.get("reasons", [])]
            if r.get("part_b"):
                out.append(f"  - Part B standard premium: {_money(r['part_b']['standard_monthly_premium'])}/month.")
        r = await self._tool("get_enrollment_periods", {"birth_date": e.birth_date,
                                                         "has_employer_coverage": "employer" in t or "work" in t})
        if iep := r.get("initial_enrollment_period"):
            out.append(f"- Initial Enrollment Period: **{iep['starts']} to {iep['ends']}** (turn 65 in {iep['turns_65_month']}). {iep['tip']}")
        out.append(f"- Annual Enrollment Period: {r['annual_enrollment_period']}.")
        if r.get("employer_note"):
            out.append(f"- Employer coverage: {r['employer_note']}")
        return "\n".join(out)

    async def plans(self, text: str, e: Entities) -> str:
        out = ["### Plans & drug costs"]
        plan_ids = e.plan_ids
        if not plan_ids:
            if not e.zip_code:
                return "### Plans & drug costs\nPlease share your 5-digit ZIP code so I can search plans."
            s = await self._tool("search_plans", {"zip_code": e.zip_code, "needs_drug_coverage": bool(e.drugs) or None})
            if not s.get("plans"):
                return f"### Plans & drug costs\nNo plans found for ZIP {e.zip_code} in the POC dataset (try 10001, 60601 or 94103)."
            out.append(f"Found **{s['count']}** plans in {e.zip_code}:")
            out.append("| Plan | Type | Stars | Premium | MOOP |\n|---|---|---|---|---|")
            for p in s["plans"]:
                out.append(f"| {p['name']} ({p['plan_id']}) | {p['plan_type']} | {p['star_rating']} | {_money(p['monthly_premium'])} | {_money(p['moop_in_network']) if p['moop_in_network'] else '—'} |")
            plan_ids = [p["plan_id"] for p in s["plans"]][:5]
        if e.drugs or len(plan_ids) > 1:
            c = await self._tool("compare_plans", {"plan_ids": plan_ids, "drugs": e.drugs or None})
            out.append("\n**Estimated annual cost** (premiums + drugs" + (f": {', '.join(e.drugs)}" if e.drugs else "") + ")")
            out.append("| Plan | Annual premium | Annual drugs | Est. total | Notes |\n|---|---|---|---|---|")
            for row in c["comparison"]:
                if "error" in row:
                    continue
                notes = []
                for d in row["drugs"]:
                    flags = [f for f, k in (("PA", "prior_authorization"), ("ST", "step_therapy")) if d.get(k)]
                    if d.get("quantity_limit"):
                        flags.append("QL")
                    if flags:
                        notes.append(f"{d['drug']}: {'/'.join(flags)}")
                if row["drugs_not_covered"]:
                    notes.append("not covered: " + ", ".join(row["drugs_not_covered"]))
                out.append(f"| {row['plan_id']} | {_money(row['est_annual_premium'])} | {_money(row['est_annual_drug_cost'])} | **{_money(row['est_annual_total'])}** | {'; '.join(notes) or '—'} |")
            if c.get("lowest_estimated_cost_plan"):
                out.append(f"\nLowest estimated cost: **{c['lowest_estimated_cost_plan']}**. {c['method']}")
        elif plan_ids:
            d = await self._tool("get_plan_details", {"plan_id": plan_ids[0]})
            copays = ", ".join(f"{k.replace('_', ' ')} {_money(v)}" for k, v in (d.get("copays") or {}).items())
            out.append(f"**{d.get('name')}** ({d.get('plan_type')}, {d.get('star_rating')}★) – premium {_money(d.get('monthly_premium'))}/mo, "
                       f"MOOP {_money(d.get('moop_in_network'))}.")
            if copays:
                out.append(f"- Copays: {copays}")
            if d.get("extras"):
                out.append(f"- Extras: {', '.join(d['extras'])}")
        return "\n".join(out)

    async def providers(self, text: str, e: Entities) -> str:
        out = ["### Providers"]
        if e.npi and e.plan_ids:
            r = await self._tool("check_provider_network", {"npi": e.npi, "plan_id": e.plan_ids[0]})
            if "error" in r:
                return out[0] + "\n" + r["error"]
            out.append(f"- {r['provider']} is **{'in' if r['in_network'] else 'NOT in'}** network for {r['plan_id']}."
                       + (f" {r['note']}" if r.get("note") else ""))
            return "\n".join(out)
        args = {k: v for k, v in {"zip_code": e.zip_code, "specialty": e.specialty,
                                   "plan_id": e.plan_ids[0] if e.plan_ids else None}.items() if v}
        if not args:
            return out[0] + "\nTell me your ZIP code and the kind of doctor you need."
        r = await self._tool("find_providers", args)
        if not r.get("providers"):
            out.append("No matching providers in the POC directory.")
        for p in r.get("providers", []):
            out.append(f"- **{p['name']}** ({p['specialty']}, {p['city']}, NPI {p['npi']}) – networks: {', '.join(p['networks']) or 'none'}; "
                       f"accepts assignment: {'yes' if p['accepts_medicare_assignment'] else 'no'}; "
                       f"new patients: {'yes' if p['accepting_new_patients'] else 'no'}")
        return "\n".join(out)

    async def claims(self, text: str, e: Entities) -> str:
        out = ["### Claims & coverage"]
        if e.claim_id and e.beneficiary_id:
            c = await self._tool("get_claim_status", {"claim_id": e.claim_id, "beneficiary_id": e.beneficiary_id})
            if not c.get("found"):
                out.append(c.get("message", "Claim not found."))
            else:
                out.append(f"- **{c['claim_id']}** ({c['service']}, {c['date_of_service']}): **{c['status']}**. "
                           f"You owe {_money(c['member_responsibility'])}.")
                if c["status"] == "DENIED":
                    out.append(f"- Reason ({c['denial_code']}): {c['denial_reason']}")
                    out += [f"  {i}. {s}" for i, s in enumerate(c.get("next_steps", []), 1)]
                if c.get("pending_reason"):
                    out.append(f"- {c['pending_reason']}")
        elif e.beneficiary_id:
            c = await self._tool("list_claims", {"beneficiary_id": e.beneficiary_id})
            out += [f"- {x['claim_id']} {x['date_of_service']} {x['service']}: **{x['status']}**" for x in c.get("claims", [])] or [c.get("message", "")]
        elif e.claim_id:
            out.append("Please also give your beneficiary ID (e.g. B-1001) so I can look up that claim.")
        else:
            svc = re.sub(r"\b(does|do|is|are|medicare|cover|covered|pay|for|my|plan|h\d{4}-\d{3})\b|\?", " ", text.lower())
            r = await self._tool("check_service_coverage", {"service": " ".join(svc.split()) or text,
                                                            "plan_id": e.plan_ids[0] if e.plan_ids else None})
            if r.get("found"):
                om = r["original_medicare"]
                part = f" (Part {om['part']})" if om["part"] != "none" else ""
                svc_name = r["service"].upper() if len(r["service"]) <= 3 else r["service"].capitalize()
                out.append(f"- **{svc_name}**: {'covered' if om['covered'] else 'NOT covered'} by Original Medicare"
                           f"{part}. Cost: {om['cost_original_medicare']}.")
                if om.get("frequency"):
                    out.append(f"- Frequency/conditions: {om['frequency']}")
                if om.get("ma_note"):
                    out.append(f"- {om['ma_note']}")
                if pl := r.get("plan"):
                    bits = [f"referrals {'required' if pl['requires_referrals'] else 'not required'}"]
                    if "copay" in pl:
                        bits.append(f"copay {_money(pl['copay'])}")
                    if pl.get("prior_authorization_likely"):
                        bits.append("prior authorization likely")
                    if isinstance(pl.get("supplemental_benefits"), list):
                        bits.append("plan extras: " + ", ".join(pl["supplemental_benefits"]))
                    out.append(f"- {pl['plan_name']} ({pl['plan_id']}): " + "; ".join(bits) + ".")
            elif e.drugs:
                pass
            else:
                out.append("I couldn't match that service. Try terms like MRI, colonoscopy, dental, hearing aids.")
        for drug in e.drugs[:3] if not e.claim_id else []:
            d = await self._tool("check_drug_coverage", {"drug_name": drug, "plan_id": e.plan_ids[0] if e.plan_ids else None})
            if d.get("found"):
                rows = [f"{c['plan_id']}: tier {c.get('tier', '—')}{' (PA)' if c.get('prior_authorization') else ''}" for c in d["coverage"]]
                out.append(f"- **{d['drug']}** coverage: " + "; ".join(rows) + (f". {d['coverage_note']}" if d.get("coverage_note") else ""))
        return "\n".join(out)
