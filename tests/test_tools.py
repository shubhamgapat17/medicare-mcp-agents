"""Unit tests for the domain logic behind the MCP tools."""

from medicare_mcp import tools as t


def test_eligibility_age_65():
    r = t.check_medicare_eligibility(age=65)
    assert r["eligible"] and r["part_a"]["premium_free"]


def test_eligibility_under_65_ssdi_wait():
    r = t.check_medicare_eligibility(age=50, months_receiving_ssdi=10)
    assert not r["eligible"]
    assert "14 more month" in r["reasons"][0]


def test_eligibility_als_no_wait():
    assert t.check_medicare_eligibility(age=50, months_receiving_ssdi=1, has_als=True)["basis"] == "ALS"


def test_part_a_premium_with_few_quarters():
    r = t.check_medicare_eligibility(age=70, work_quarters=32)
    assert r["part_a"]["premium_free"] is False and r["part_a"]["monthly_premium"] > 0


def test_iep_window():
    r = t.get_enrollment_periods(birth_date="1961-06-15")
    iep = r["initial_enrollment_period"]
    assert iep["starts"] == "2026-03-01" and iep["ends"] == "2026-09-30"


def test_iep_born_on_first_of_month():
    # Born on the 1st -> treated as turning 65 the previous month.
    iep = t.get_enrollment_periods(birth_date="1961-07-01")["initial_enrollment_period"]
    assert iep["turns_65_month"] == "June 2026"


def test_part_b_penalty():
    r = t.calculate_late_enrollment_penalty("B", 26)
    assert r["penalty_percent"] == 20


def test_part_d_penalty():
    r = t.calculate_late_enrollment_penalty("D", 14)
    assert r["penalty_percent"] == 14 and r["added_monthly_premium"] == 5.5


def test_search_plans_zip_and_pdp_everywhere():
    r = t.search_plans("94103")
    ids = {p["plan_id"] for p in r["plans"]}
    assert {"H3003-001", "S5001-001"} <= ids and "H1001-001" not in ids


def test_search_plans_drug_filter_excludes_ma_only():
    ids = {p["plan_id"] for p in t.search_plans("60601", needs_drug_coverage=True)["plans"]}
    assert "H2002-001" not in ids


def test_compare_plans_caps_and_insulin():
    r = t.compare_plans(["H1001-001", "S5001-001", "H2002-001"], ["Eliquis", "Lantus", "metformin"])
    rows = {x["plan_id"]: x for x in r["comparison"]}
    lantus = next(d for d in rows["S5001-001"]["drugs"] if d["drug"] == "insulin glargine")
    assert lantus["est_monthly_cost"] <= 35  # insulin cap
    assert rows["H2002-001"]["drugs_not_covered"]  # MA-only plan: no Part D
    assert r["lowest_estimated_cost_plan"] == "H1001-001"
    for row in rows.values():
        if not row["drugs_not_covered"]:
            assert row["est_annual_drug_cost"] <= 2100  # Part D OOP cap


def test_drug_brand_lookup_and_pa():
    r = t.check_drug_coverage("Ozempic", "H1001-001")
    assert r["drug"] == "semaglutide" and r["coverage"][0]["prior_authorization"]


def test_unknown_drug():
    assert t.check_drug_coverage("unobtainium")["found"] is False


def test_provider_network():
    assert t.check_provider_network("1000000002", "H1001-001")["in_network"] is False
    assert t.check_provider_network("1000000002", "H1001-002")["in_network"] is True


def test_claim_privacy():
    assert t.get_claim_status("CLM-24002", "B-1002")["found"] is False  # wrong beneficiary
    assert t.get_claim_status("clm-24002", "b-1001")["status"] == "DENIED"


def test_service_coverage_keywords():
    r = t.check_service_coverage("dental cleaning", "H1001-001")
    assert r["original_medicare"]["covered"] is False
    assert r["plan"]["supplemental_benefits"] != "None listed"
    assert t.check_service_coverage("MRI")["original_medicare"]["covered"] is True
