"""Pure-Python implementations of the Medicare tools.

These functions hold all of the domain logic and return plain dicts. They are
deliberately free of any MCP or LLM dependency so they can be unit tested on
their own; ``server.py`` exposes them over the Model Context Protocol.

All data is SYNTHETIC (see ``data/``). Program figures are labelled in
``data/rules.json`` and must be verified against medicare.gov before real use.
"""

from __future__ import annotations

import json
import re
from datetime import date
from functools import cache
from importlib import resources
from typing import Any

# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #


@cache
def _load(name: str) -> dict[str, Any]:
    text = resources.files("medicare_mcp.data").joinpath(name).read_text(encoding="utf-8")
    return json.loads(text)


def plans() -> list[dict[str, Any]]:
    return _load("plans.json")["plans"]


def formulary() -> dict[str, Any]:
    return _load("formulary.json")


def providers() -> list[dict[str, Any]]:
    return _load("providers.json")["providers"]


def claims_db() -> dict[str, Any]:
    return _load("claims.json")


def rules() -> dict[str, Any]:
    return _load("rules.json")


def glossary() -> str:
    return resources.files("medicare_mcp.data").joinpath("glossary.md").read_text(encoding="utf-8")


DISCLAIMER = (
    "Proof-of-concept using synthetic data. Not an official Medicare source; "
    "verify with Medicare.gov, 1-800-MEDICARE, or a licensed SHIP counselor."
)


def _plan(plan_id: str) -> dict[str, Any] | None:
    pid = plan_id.strip().upper()
    return next((p for p in plans() if p["plan_id"] == pid), None)


def _resolve_drug(name: str) -> tuple[str, dict[str, Any]] | None:
    """Match a generic or brand drug name (case-insensitive) to a formulary entry."""
    needle = name.strip().lower()
    drugs = formulary()["drugs"]
    if needle in drugs:
        return needle, drugs[needle]
    for key, d in drugs.items():
        if needle in (b.lower() for b in d["brand_names"]):
            return key, d
    for key, d in drugs.items():  # loose contains match, e.g. "eliquis 5mg"
        if key in needle or any(b.lower() in needle for b in d["brand_names"]):
            return key, d
    return None


def known_drug_names() -> list[str]:
    names: list[str] = []
    for key, d in formulary()["drugs"].items():
        names.append(key)
        names.extend(d["brand_names"])
    return names


# --------------------------------------------------------------------------- #
# Eligibility & enrollment
# --------------------------------------------------------------------------- #


def check_medicare_eligibility(
    age: int,
    is_us_citizen_or_permanent_resident_5_years: bool = True,
    work_quarters: int = 40,
    months_receiving_ssdi: int = 0,
    has_esrd: bool = False,
    has_als: bool = False,
    has_medicaid: bool = False,
) -> dict[str, Any]:
    r = rules()
    reasons: list[str] = []
    eligible = False
    basis = None

    if not is_us_citizen_or_permanent_resident_5_years:
        return {
            "eligible": False,
            "basis": None,
            "reasons": ["Must be a U.S. citizen, or a lawful permanent resident for 5 continuous years."],
            "disclaimer": DISCLAIMER,
        }

    if age >= 65:
        eligible, basis = True, "Age 65+"
        reasons.append("Age 65 or older with citizenship/residency requirement met.")
    elif has_als and months_receiving_ssdi > 0:
        eligible, basis = True, "ALS"
        reasons.append("People with ALS get Medicare the month their SSDI benefits begin (no 24-month wait).")
    elif has_esrd:
        eligible, basis = True, "ESRD"
        reasons.append("End-Stage Renal Disease qualifies at any age with sufficient work credits (self, spouse or parent); coverage timing depends on dialysis/transplant start.")
    elif months_receiving_ssdi >= 24:
        eligible, basis = True, "Disability (24 months SSDI)"
        reasons.append("Under 65 and received SSDI for 24 months.")
    else:
        remaining = max(0, 24 - months_receiving_ssdi)
        reasons.append(
            "Under 65 without a qualifying condition. "
            + (f"Eligible after {remaining} more month(s) of SSDI." if months_receiving_ssdi else "Not currently eligible.")
        )

    if work_quarters >= 40:
        part_a = {"premium_free": True, "monthly_premium": 0}
    elif work_quarters >= 30:
        part_a = {"premium_free": False, "monthly_premium": r["part_a"]["premium_reduced_30_39_quarters"]}
    else:
        part_a = {"premium_free": False, "monthly_premium": r["part_a"]["premium_full"]}
    if work_quarters < 40:
        reasons.append("Fewer than 40 work quarters: Part A carries a premium unless a spouse's record qualifies.")

    result: dict[str, Any] = {
        "eligible": eligible,
        "basis": basis,
        "part_a": part_a if eligible else None,
        "part_b": {"standard_monthly_premium": r["part_b"]["standard_premium"], "note": "Higher incomes pay IRMAA surcharges."} if eligible else None,
        "dual_eligible": bool(eligible and has_medicaid),
        "reasons": reasons,
        "disclaimer": DISCLAIMER,
    }
    if eligible and has_medicaid:
        result["notes"] = ["Dual eligible: may qualify for a D-SNP and automatically qualifies for Extra Help."]
    return result


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    return date(d.year + y, m + 1, 1)


def get_enrollment_periods(birth_date: str | None = None, has_employer_coverage: bool = False) -> dict[str, Any]:
    r = rules()["enrollment_periods"]
    out: dict[str, Any] = {
        "annual_enrollment_period": r["annual_enrollment_period"],
        "medicare_advantage_open_enrollment": r["ma_open_enrollment_period"],
        "general_enrollment_period": r["general_enrollment_period"],
    }
    if birth_date:
        try:
            bd = date.fromisoformat(birth_date)
        except ValueError:
            return {"error": "birth_date must be ISO format YYYY-MM-DD"}
        # SSA rule: someone born on the 1st is treated as turning 65 the prior month.
        month65 = date(bd.year + 65, bd.month, 1)
        if bd.day == 1:
            month65 = _add_months(month65, -1)
        start = _add_months(month65, -3)
        end_month = _add_months(month65, 3)
        end = _add_months(end_month, 1)
        out["initial_enrollment_period"] = {
            "turns_65_month": month65.strftime("%B %Y"),
            "starts": start.isoformat(),
            "ends": date.fromordinal(end.toordinal() - 1).isoformat(),
            "tip": "Enroll in the 3 months before your 65th-birthday month so coverage starts that month.",
        }
    if has_employer_coverage:
        out["special_enrollment_period"] = r["special_enrollment_period_employer"]
        out["employer_note"] = (
            "If the employer has 20+ employees, delaying Part B while on active-employment coverage avoids the late penalty. "
            "COBRA and retiree coverage do NOT count as active-employment coverage."
        )
    out["disclaimer"] = DISCLAIMER
    return out


def calculate_late_enrollment_penalty(part: str, months_without_coverage: int) -> dict[str, Any]:
    r = rules()
    part = part.strip().upper().replace("PART ", "")
    if part == "B":
        periods = months_without_coverage // 12
        pct = periods * r["part_b"]["late_penalty_pct_per_12_months"]
        monthly = round(r["part_b"]["standard_premium"] * pct / 100, 2)
        return {
            "part": "B", "full_12_month_periods_late": periods, "penalty_percent": pct,
            "added_monthly_premium": monthly, "duration": "Usually for as long as you have Part B.",
            "disclaimer": DISCLAIMER,
        }
    if part == "D":
        pct = months_without_coverage * r["part_d"]["late_penalty_pct_per_month"]
        base = r["part_d"]["national_base_beneficiary_premium"]
        monthly = round(round(base * pct / 100 / 0.1) * 0.1, 2)  # rounded to nearest $0.10
        return {
            "part": "D", "months_without_creditable_coverage": months_without_coverage, "penalty_percent": pct,
            "national_base_premium": base, "added_monthly_premium": monthly,
            "duration": "For as long as you have Part D coverage (recalculated yearly from the base premium).",
            "disclaimer": DISCLAIMER,
        }
    return {"error": "part must be 'B' or 'D'"}


def check_extra_help_eligibility(annual_income: float, resources_total: float, married: bool = False, has_medicaid: bool = False) -> dict[str, Any]:
    lim = rules()["extra_help_illustrative"]
    if has_medicaid:
        return {"likely_eligible": True, "reason": "Medicaid recipients automatically qualify for Extra Help.", "disclaimer": DISCLAIMER}
    inc_lim = lim["income_limit_couple"] if married else lim["income_limit_individual"]
    res_lim = lim["resource_limit_couple"] if married else lim["resource_limit_individual"]
    ok = annual_income <= inc_lim and resources_total <= res_lim
    return {
        "likely_eligible": ok,
        "income_limit": inc_lim, "resource_limit": res_lim,
        "income_ok": annual_income <= inc_lim, "resources_ok": resources_total <= res_lim,
        "how_to_apply": "Apply at ssa.gov/extrahelp or call Social Security.",
        "note": lim["note"],
        "disclaimer": DISCLAIMER,
    }


# --------------------------------------------------------------------------- #
# Plans
# --------------------------------------------------------------------------- #


def _plan_summary(p: dict[str, Any]) -> dict[str, Any]:
    return {
        "plan_id": p["plan_id"], "name": p["name"], "plan_type": p["plan_type"], "network_type": p["network_type"],
        "star_rating": p["star_rating"], "monthly_premium": p["monthly_premium"],
        "moop_in_network": p["moop_in_network"], "drug_deductible": p["drug_deductible"],
        "part_b_giveback": p["part_b_giveback"], "extras": p["extras"],
    }


def search_plans(
    zip_code: str,
    plan_type: str | None = None,
    max_monthly_premium: float | None = None,
    min_star_rating: float | None = None,
    needs_drug_coverage: bool | None = None,
) -> dict[str, Any]:
    results = []
    for p in plans():
        if "*" not in p["service_zips"] and zip_code not in p["service_zips"]:
            continue
        if plan_type and p["plan_type"].upper() != plan_type.upper():
            continue
        if max_monthly_premium is not None and p["monthly_premium"] > max_monthly_premium:
            continue
        if min_star_rating is not None and p["star_rating"] < min_star_rating:
            continue
        if needs_drug_coverage and p["drug_tier_copays"] is None:
            continue
        results.append(_plan_summary(p))
    results.sort(key=lambda x: (-x["star_rating"], x["monthly_premium"]))
    return {"zip_code": zip_code, "count": len(results), "plans": results, "disclaimer": DISCLAIMER}


def get_plan_details(plan_id: str) -> dict[str, Any]:
    p = _plan(plan_id)
    if not p:
        return {"error": f"Plan {plan_id} not found"}
    return {**p, "disclaimer": DISCLAIMER}


def _monthly_drug_cost(p: dict[str, Any], drug_key: str, drug: dict[str, Any]) -> tuple[float | None, dict[str, Any]]:
    """Return (estimated member cost per 30-day fill, coverage info) for one drug on one plan."""
    cov = drug["plans"].get(p["plan_id"])
    if p["drug_tier_copays"] is None:
        return None, {"covered": False, "reason": "Plan has no Part D coverage"}
    if not cov:
        return None, {"covered": False, "reason": "Not on formulary"}
    share = p["drug_tier_copays"][str(cov["tier"])]
    if isinstance(share, str) and share.endswith("%"):
        cost = drug["est_monthly_retail"] * float(share[:-1]) / 100
    else:
        cost = float(share)
    if drug.get("insulin"):
        cost = min(cost, rules()["part_d"]["insulin_monthly_cap"])
    info = {"covered": True, "tier": cov["tier"], "member_share": share,
            "prior_authorization": cov.get("PA", False), "step_therapy": cov.get("ST", False),
            "quantity_limit": cov.get("QL")}
    return round(cost, 2), info


def compare_plans(plan_ids: list[str], drugs: list[str] | None = None) -> dict[str, Any]:
    """Compare plans side by side, estimating annual premium + drug costs (capped at the Part D OOP max)."""
    r = rules()
    drugs = drugs or []
    resolved = []
    unknown = []
    for d in drugs:
        m = _resolve_drug(d)
        (resolved.append(m) if m else unknown.append(d))

    rows = []
    for pid in plan_ids:
        p = _plan(pid)
        if not p:
            rows.append({"plan_id": pid, "error": "not found"})
            continue
        annual_premium = p["monthly_premium"] * 12
        drug_rows = []
        covered_annual = 0.0
        uncovered_annual = 0.0
        uncovered = []
        for key, d in resolved:
            cost, info = _monthly_drug_cost(p, key, d)
            if cost is None:
                uncovered.append(key)
                uncovered_annual += d["est_monthly_retail"] * 12  # member pays full retail
            else:
                covered_annual += cost * 12
            drug_rows.append({"drug": key, "est_monthly_cost": cost, **info})
        # Crude: the drug deductible applies when any covered drug is tier 3+.
        if any(i.get("covered") and i.get("tier", 1) >= 3 for i in drug_rows):
            covered_annual += p["drug_deductible"] or 0
        covered_annual = min(covered_annual, r["part_d"]["out_of_pocket_cap"])
        annual_drug = covered_annual + uncovered_annual
        rows.append({
            "plan_id": p["plan_id"], "name": p["name"], "plan_type": p["plan_type"], "star_rating": p["star_rating"],
            "monthly_premium": p["monthly_premium"], "moop_in_network": p["moop_in_network"],
            "drug_deductible": p["drug_deductible"],
            "drugs": drug_rows, "drugs_not_covered": uncovered,
            "est_annual_premium": round(annual_premium, 2),
            "est_annual_drug_cost": round(annual_drug, 2),
            "est_annual_total": round(annual_premium + annual_drug - p["part_b_giveback"] * 12, 2),
            "part_b_giveback_annual": p["part_b_giveback"] * 12,
        })
    ranked = sorted([r_ for r_ in rows if "error" not in r_], key=lambda x: x["est_annual_total"])
    return {
        "comparison": rows,
        "lowest_estimated_cost_plan": ranked[0]["plan_id"] if ranked else None,
        "unrecognized_drugs": unknown,
        "method": "Estimate = 12 x premium + 12 x per-fill drug cost (+ drug deductible if tier 3+), drug spend capped at the Part D OOP cap; minus Part B giveback. Excludes medical costs.",
        "disclaimer": DISCLAIMER,
    }


# --------------------------------------------------------------------------- #
# Formulary
# --------------------------------------------------------------------------- #


def check_drug_coverage(drug_name: str, plan_id: str | None = None) -> dict[str, Any]:
    m = _resolve_drug(drug_name)
    if not m:
        return {"drug": drug_name, "found": False, "message": "Drug not found in the POC formulary.",
                "known_drugs": sorted(formulary()["drugs"].keys())}
    key, d = m
    target = [_plan(plan_id)] if plan_id else [p for p in plans() if p["drug_tier_copays"] is not None]
    if plan_id and target[0] is None:
        return {"error": f"Plan {plan_id} not found"}
    coverage = []
    for p in target:
        cost, info = _monthly_drug_cost(p, key, d)
        coverage.append({"plan_id": p["plan_id"], "plan_name": p["name"], "est_monthly_cost": cost, **info})
    return {
        "drug": key, "brand_names": d["brand_names"], "class": d["class"], "found": True,
        "coverage_note": d.get("coverage_note"), "coverage": coverage, "disclaimer": DISCLAIMER,
    }


def find_drug_alternatives(drug_name: str, plan_id: str | None = None) -> dict[str, Any]:
    m = _resolve_drug(drug_name)
    if not m:
        return {"drug": drug_name, "found": False}
    key, _ = m
    alts = formulary()["therapeutic_alternatives"].get(key, [])
    out = []
    for a in alts:
        am = _resolve_drug(a)
        if am and plan_id:
            p = _plan(plan_id)
            cost, info = _monthly_drug_cost(p, am[0], am[1]) if p else (None, {"covered": False})
            out.append({"drug": a, "est_monthly_cost": cost, **info})
        else:
            out.append({"drug": a, "on_poc_formulary": bool(am)})
    return {
        "drug": key, "alternatives": out,
        "note": "Alternatives are for discussion with the prescriber only; never switch medications without medical advice.",
        "disclaimer": DISCLAIMER,
    }


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #


def find_providers(zip_code: str | None = None, specialty: str | None = None, plan_id: str | None = None,
                   accepting_new_patients: bool | None = None) -> dict[str, Any]:
    out = []
    for pr in providers():
        if zip_code and pr["zip"][:3] != zip_code[:3]:  # same 3-digit ZIP area
            continue
        if specialty and specialty.lower() not in pr["specialty"].lower():
            continue
        if plan_id and plan_id.upper() not in pr["networks"]:
            continue
        if accepting_new_patients is not None and pr["accepting_new_patients"] != accepting_new_patients:
            continue
        out.append(pr)
    return {"count": len(out), "providers": out, "disclaimer": DISCLAIMER}


def check_provider_network(npi: str, plan_id: str) -> dict[str, Any]:
    pr = next((p for p in providers() if p["npi"] == npi.strip()), None)
    if not pr:
        return {"error": f"Provider NPI {npi} not found"}
    p = _plan(plan_id)
    if not p:
        return {"error": f"Plan {plan_id} not found"}
    in_net = p["plan_id"] in pr["networks"]
    note = None
    if not in_net:
        note = ("PPO: out-of-network care is covered at higher cost." if p["network_type"] == "PPO"
                else "HMO: out-of-network care generally is not covered except emergencies/urgent care.")
    return {"provider": pr["name"], "npi": pr["npi"], "plan_id": p["plan_id"], "in_network": in_net,
            "accepts_medicare_assignment": pr["accepts_medicare_assignment"], "note": note, "disclaimer": DISCLAIMER}


# --------------------------------------------------------------------------- #
# Claims & coverage
# --------------------------------------------------------------------------- #


def get_claim_status(claim_id: str, beneficiary_id: str) -> dict[str, Any]:
    db = claims_db()
    c = next((c for c in db["claims"] if c["claim_id"] == claim_id.strip().upper()), None)
    # Never reveal whether a claim exists for someone else.
    if not c or c["beneficiary_id"] != beneficiary_id.strip().upper():
        return {"found": False, "message": "No claim with that ID for this beneficiary."}
    return {"found": True, **c, "disclaimer": DISCLAIMER}


def list_claims(beneficiary_id: str, status: str | None = None) -> dict[str, Any]:
    db = claims_db()
    bid = beneficiary_id.strip().upper()
    if bid not in db["beneficiaries"]:
        return {"found": False, "message": "Beneficiary not found."}
    cs = [c for c in db["claims"] if c["beneficiary_id"] == bid and (not status or c["status"] == status.upper())]
    ben = db["beneficiaries"][bid]
    return {"beneficiary_id": bid, "coverage": ben["coverage"], "plan_id": ben["plan_id"], "count": len(cs),
            "claims": [{k: c[k] for k in ("claim_id", "date_of_service", "service", "status", "member_responsibility")} for c in cs],
            "disclaimer": DISCLAIMER}


def check_service_coverage(service: str, plan_id: str | None = None) -> dict[str, Any]:
    svc_rules = rules()["services"]
    q = service.lower().strip()
    match = svc_rules.get(q)
    name = q
    if not match:
        for k, v in svc_rules.items():
            if k in q or any(re.search(rf"\b{re.escape(kw)}\b", q) for kw in v["keywords"]):
                match, name = v, k
                break
    if not match:
        return {"service": service, "found": False, "known_services": sorted(svc_rules.keys())}
    out: dict[str, Any] = {"service": name, "found": True, "original_medicare": {k: v for k, v in match.items() if k != "keywords"}}
    if plan_id:
        p = _plan(plan_id)
        if not p:
            out["plan_error"] = f"Plan {plan_id} not found"
        elif p["plan_type"] == "PDP":
            out["plan_note"] = f"{p['name']} is a drug-only plan; medical services fall under Original Medicare."
        else:
            plan_info: dict[str, Any] = {"plan_id": p["plan_id"], "plan_name": p["name"],
                                         "requires_referrals": p["requires_referrals"]}
            copays = p.get("copays") or {}
            mapping = {"mri": "mri", "inpatient hospital stay": "inpatient_per_day_days_1_5", "ambulance": "er"}
            if name in mapping and mapping[name] in copays:
                plan_info["copay"] = copays[mapping[name]]
            if match.get("prior_auth_ma"):
                plan_info["prior_authorization_likely"] = True
            if not match["covered"]:
                related = [e for e in p["extras"] if any(w in e.lower() for w in name.split()[:2] + match["keywords"])]
                plan_info["supplemental_benefits"] = related or "None listed"
            out["plan"] = plan_info
    out["disclaimer"] = DISCLAIMER
    return out


def explain_denial_code(code: str) -> dict[str, Any]:
    codes = {
        "CO-197": "Precertification/authorization/notification absent. Often a missing referral (HMO) or missing prior authorization.",
        "CO-50": "Not deemed medically necessary by the payer.",
        "CO-96": "Non-covered charge (service is excluded from the benefit).",
        "CO-151": "Payment adjusted: frequency exceeds what is allowed (e.g., preventive service too soon).",
        "PR-1": "Deductible amount owed by the patient.",
        "PR-2": "Coinsurance amount owed by the patient.",
        "PA-REQ": "Part D: prior authorization required. Prescriber must request a coverage determination.",
    }
    c = code.strip().upper()
    return {
        "code": c, "meaning": codes.get(c, "Unknown code in POC dictionary."),
        "appeal_levels": [
            "1. Redetermination (Original Medicare) / Reconsideration (Medicare Advantage) - within 120 / 65 days",
            "2. Reconsideration by a Qualified Independent Contractor / Independent Review Entity",
            "3. Administrative Law Judge hearing", "4. Medicare Appeals Council", "5. Federal district court",
        ],
        "disclaimer": DISCLAIMER,
    }
