"""Input / output guardrails.

Input:  redact identifiers that must never reach an LLM or a log (SSN, Medicare
        Beneficiary Identifier, card numbers, email, phone) and flag requests
        the POC must refuse (e.g. actually enrolling someone).
Output: redact again (defence in depth) and make sure the disclaimer is present.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# MBI format: 11 chars, e.g. 1EG4-TE5-MK73 (letters exclude S, L, O, I, B, Z).
_MBI_LETTER = "[AC-HJKMNP-RT-Yac-hjkmnp-rt-y]"
MBI_RE = re.compile(
    rf"\b[1-9]{_MBI_LETTER}[0-9AC-HJKMNP-RT-Yac-hjkmnp-rt-y][0-9]-?{_MBI_LETTER}[0-9AC-HJKMNP-RT-Yac-hjkmnp-rt-y][0-9]-?{_MBI_LETTER}{_MBI_LETTER}[0-9]{{2}}\b"
)
PATTERNS: dict[str, re.Pattern[str]] = {
    # Separators required so NPIs, ZIPs and claim numbers are not caught.
    "SSN": re.compile(r"\b(?!000|666|9\d\d)\d{3}[- ](?!00)\d{2}[- ](?!0000)\d{4}\b"),
    "MBI": MBI_RE,
    "CARD_NUMBER": re.compile(r"\b\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{1,4}\b"),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PHONE": re.compile(r"(?<!\d)(?:\+?1[ .-])?(?:\(\d{3}\) ?|\d{3}[.-])\d{3}[.-]\d{4}(?!\d)"),
}

_ACTION_RE = re.compile(r"\b(enroll|sign) me (up|in)\b|\bsubmit (an? )?(appeal|enrollment|application) for me\b|\bcancel my (plan|coverage)\b", re.IGNORECASE)

DISCLAIMER = (
    "_This is a proof of concept that uses synthetic data. It is not an official Medicare source. "
    "Check Medicare.gov, call 1-800-MEDICARE, or talk to your State Health Insurance Assistance Program (SHIP)._"
)


@dataclass
class GuardrailResult:
    text: str
    redactions: list[str] = field(default_factory=list)
    blocked: bool = False
    message: str | None = None


def redact(text: str) -> tuple[str, list[str]]:
    found: list[str] = []
    for label in ("MBI", "SSN", "CARD_NUMBER", "EMAIL", "PHONE"):
        pat = PATTERNS[label]
        if pat.search(text):
            found.append(label)
            text = pat.sub(f"[REDACTED_{label}]", text)
    return text, found


def check_input(text: str) -> GuardrailResult:
    clean, found = redact(text)
    res = GuardrailResult(text=clean, redactions=found)
    if _ACTION_RE.search(clean):
        res.message = (
            "Note: this assistant can explain options but cannot enroll you, submit appeals, or change coverage. "
            "I'll explain how to do it yourself."
        )
    if found:
        note = f"For your privacy I removed {', '.join(found)} from your message. Please never share these in chat."
        res.message = f"{note} {res.message or ''}".strip()
    return res


def check_output(text: str) -> str:
    clean, _ = redact(text)
    if "proof of concept" not in clean.lower():
        clean = f"{clean.rstrip()}\n\n{DISCLAIMER}"
    return clean
