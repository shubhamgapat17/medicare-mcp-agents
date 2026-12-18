from medicare_agents.guardrails import check_input, check_output


def test_redacts_ssn_mbi_phone():
    r = check_input("SSN 123-45-6789, MBI 1EG4-TE5-MK73, phone (212) 555-0199")
    assert set(r.redactions) == {"SSN", "MBI", "PHONE"}
    assert "6789" not in r.text and "MK73" not in r.text and r.message


def test_keeps_domain_identifiers():
    q = "Is NPI 1000000001 in plan H1001-001 for ZIP 10001? Claim CLM-24002, beneficiary B-1001"
    r = check_input(q)
    assert r.text == q and not r.redactions


def test_flags_actions_we_cannot_take():
    assert "cannot enroll" in check_input("Please enroll me in H1001-001").message


def test_output_disclaimer_and_redaction():
    out = check_output("Your SSN 123-45-6789 is on file.")
    assert "REDACTED_SSN" in out and "proof of concept" in out.lower()
