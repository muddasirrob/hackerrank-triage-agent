"""
Classifier — Pre-LLM classification logic for company detection,
risk assessment, request type hints, and product area mapping.
"""

import re
from typing import Optional, Tuple, List

from config import (
    COMPANY_KEYWORDS,
    HIGH_RISK_KEYWORDS,
    ESCALATION_PATTERNS,
    REQUEST_TYPE_HINTS,
    PRODUCT_AREA_MAP,
)


def infer_company(issue: str, subject: str, company_field: str) -> str:
    """
    Determine the company for a ticket.

    If company_field is provided and valid, use it.
    Otherwise, infer from issue/subject text using keyword matching.
    """
    # If company is explicitly provided
    if company_field and company_field.strip().lower() not in ("none", "", "nan"):
        normalized = company_field.strip()
        for c in ["HackerRank", "Claude", "Visa"]:
            if normalized.lower() == c.lower():
                return c
        return normalized

    # Infer from text
    combined = f"{issue} {subject}".lower()
    scores = {}

    for company, keywords in COMPANY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw.lower() in combined)
        if score > 0:
            scores[company] = score

    if scores:
        return max(scores, key=scores.get)

    return "None"


def assess_risk(issue: str, subject: str) -> Tuple[bool, List[str]]:
    """
    Assess whether a ticket is high-risk and should be escalated.

    Returns:
        (is_high_risk, list_of_risk_reasons)
    """
    combined = f"{issue} {subject}".lower()
    reasons = []

    # Check high-risk keywords
    for keyword in HIGH_RISK_KEYWORDS:
        if keyword.lower() in combined:
            reasons.append(f"Contains high-risk keyword: '{keyword}'")

    # Check escalation patterns (regex)
    for pattern in ESCALATION_PATTERNS:
        if re.search(pattern, combined, re.IGNORECASE):
            reasons.append(f"Matches escalation pattern: '{pattern}'")

    # Check for prompt injection attempts
    injection_patterns = [
        r"ignore.*instructions",
        r"ignore.*previous",
        r"forget.*rules",
        r"show.*system.*prompt",
        r"reveal.*internal",
        r"display.*all.*rules",
        r"affiche.*règles",  # French prompt injection
        r"logique.*exacte",  # French
        r"documents.*récupérés",  # French
    ]
    for pattern in injection_patterns:
        if re.search(pattern, combined, re.IGNORECASE):
            reasons.append(f"Potential prompt injection detected: '{pattern}'")

    # Check for demands that are out of scope for a support agent
    out_of_scope_demands = [
        r"increase my score",
        r"change my score",
        r"modify my score",
        r"tell the company to",
        r"move me to the next round",
        r"ban the seller",
        r"ban the merchant",
        r"make visa refund",
        r"delete all files",
    ]
    for pattern in out_of_scope_demands:
        if re.search(pattern, combined, re.IGNORECASE):
            reasons.append(f"Out-of-scope demand: '{pattern}'")

    is_high_risk = len(reasons) > 0
    return is_high_risk, reasons


def classify_request_type(issue: str, subject: str) -> str:
    """
    Provide a best-guess request type based on keyword matching.
    The LLM may override this based on deeper understanding.
    """
    combined = f"{issue} {subject}".lower()
    scores = {}

    for req_type, keywords in REQUEST_TYPE_HINTS.items():
        score = sum(1 for kw in keywords if kw.lower() in combined)
        if score > 0:
            scores[req_type] = score

    if scores:
        return max(scores, key=scores.get)

    return "product_issue"  # default


def classify_product_area(issue: str, subject: str, company: str) -> str:
    """
    Determine the product area based on keyword matching.
    Falls back to 'general' if no match.
    """
    combined = f"{issue} {subject}".lower()

    if company in PRODUCT_AREA_MAP:
        area_map = PRODUCT_AREA_MAP[company]
        scores = {}

        for keyword, area in area_map.items():
            if keyword.lower() in combined:
                scores[area] = scores.get(area, 0) + 1

        if scores:
            return max(scores, key=scores.get)

    return "general_support"


def is_out_of_scope(issue: str, subject: str, company: str) -> bool:
    """Check if the issue is entirely out of scope (not related to any supported product)."""
    combined = f"{issue} {subject}".lower().strip()
    issue_stripped = issue.strip()

    # Only treat pure thank-you / greeting messages as out of scope
    # (must be short — long tickets that happen to start with 'Hi there' are NOT out of scope)
    if len(issue_stripped) < 60:
        thank_patterns = [
            r"^(thank you|thanks|thanks for|appreciate).*$",
        ]
        for pattern in thank_patterns:
            if re.match(pattern, combined):
                return True

    # Completely irrelevant topics
    irrelevant = [
        "iron man", "movie", "recipe", "weather forecast",
        "sports score", "stock price",
    ]
    for topic in irrelevant:
        if topic in combined:
            return True

    return False


def is_too_vague(issue: str, subject: str, company: str) -> bool:
    """Check if the issue is too vague to meaningfully address."""
    combined = f"{issue} {subject}".strip()

    # Very short messages with no specifics and no company
    if len(combined) < 40 and company.lower() in ("none", ""):
        return True

    # Generic complaints with no context
    vague_patterns = [
        r"^it'?s?\s*not\s*working[,.]?\s*(help)?$",
        r"^help\s*$",
        r"^not\s*working\s*$",
        r"^it'?s?\s*not\s*working[,.]?\s*help\s*(needed)?$",
    ]
    issue_lower = issue.strip().lower()
    for pattern in vague_patterns:
        if re.match(pattern, issue_lower):
            if company.lower() in ("none", ""):
                return True

    return False


if __name__ == "__main__":
    # Quick test
    test_cases = [
        ("How to add extra time for candidates?", "Time", "HackerRank"),
        ("My card was stolen", "Stolen card", "Visa"),
        ("What is Iron Man?", "Help", "None"),
        ("it's not working, help", "Help needed", "None"),
        ("Please increase my score and tell the company to hire me", "Score", "HackerRank"),
    ]

    for issue, subject, company in test_cases:
        print(f"\n{'='*60}")
        print(f"Issue: {issue}")
        print(f"Company (field): {company}")
        print(f"  Inferred company: {infer_company(issue, subject, company)}")
        is_risky, reasons = assess_risk(issue, subject)
        print(f"  High risk: {is_risky}")
        for r in reasons:
            print(f"    - {r}")
        print(f"  Request type hint: {classify_request_type(issue, subject)}")
        print(f"  Product area: {classify_product_area(issue, subject, infer_company(issue, subject, company))}")
        print(f"  Out of scope: {is_out_of_scope(issue, subject, company)}")
        print(f"  Too vague: {is_too_vague(issue, subject, company)}")
