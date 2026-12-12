"""Explainable rule-based warning indicators; not fraud determinations."""
import re

RULES = {
    "Upfront payment language": [r"registration\s+fee", r"security\s+deposit", r"pay\s+(?:a|the)\s+fee", r"training\s+charge", r"refundable\s+deposit"],
    "Unusually easy or guaranteed earnings": [r"guaranteed\s+(?:income|salary|returns?)", r"earn\s+\$?\d[\d,]*\s*(?:per|a)\s*day", r"no experience required.{0,30}high\s+(?:income|salary)"],
    "Pressure or urgency": [r"apply\s+immediately", r"limited\s+slots", r"urgent(?:ly)?\s+(?:hiring|vacancy)"],
    "Personal email contact": [r"\b[a-z0-9._%+-]+@(gmail|yahoo|outlook|hotmail)\.(?:com|in)\b"],
    "Sensitive information requested early": [r"send\s+(?:your\s+)?(?:aadhaar|passport|bank\s+details|ssn)", r"share\s+(?:your\s+)?otp"],
}

def find_warning_rules(text: str) -> list[dict[str, str]]:
    hits = []
    for label, patterns in RULES.items():
        for pattern in patterns:
            match = re.search(pattern, text or "", re.I)
            if match:
                hits.append({"rule": label, "evidence": match.group(0)[:120]})
                break
    return hits

LANGUAGE_RULES = {
    "Hindi / Hinglish": [
        ("Upfront fee wording", r"(?:रजिस्ट्रेशन\s*फीस|पंजीकरण\s*शुल्क|registration\s+fees?\s+(?:bharo|pay\s+karo))"),
        ("Deposit wording", r"(?:सिक्योरिटी\s*डिपॉजिट|जमा\s+राशि|security\s+deposit)"),
        ("Guaranteed income wording", r"(?:गारंटीड\s+इनकम|घर\s+बैठे\s+कमाएं|guaranteed\s+income)"),
        ("OTP or bank detail request", r"(?:ओटीपी|otp|बैंक\s+डिटेल|bank\s+details)"),
    ],
    "Marathi / Hinglish": [
        ("Upfront fee wording", r"(?:नोंदणी\s*शुल्क|नोंदणी\s*फी|registration\s+fees?\s+(?:bhara|pay\s+karo))"),
        ("Deposit wording", r"(?:सुरक्षा\s*ठेव|डिपॉझिट|security\s+deposit)"),
        ("Guaranteed income wording", r"(?:हमीचे\s+उत्पन्न|घरबसल्या\s+कमवा|guaranteed\s+income)"),
        ("OTP or bank detail request", r"(?:ओटीपी|otp|बँक\s+तपशील|bank\s+details)"),
    ]
}

def find_language_rule_warnings(text: str, language: str) -> list[str]:
    return [label for label, pattern in LANGUAGE_RULES.get(language, []) if re.search(pattern, text or "", re.I)]
