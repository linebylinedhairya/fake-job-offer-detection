"""Explicit phrase checks for physical-safety warning language.

These rules are awareness cues only. They do not assess a real location,
employer, or the probability/severity of physical harm.
"""
from __future__ import annotations

import re


PHYSICAL_SAFETY_RULES: dict[str, list[str]] = {
    "Self-harm or coercive threat wording": [
        r"\b(?:kill|hurt|harm)\s+(?:yourself|urself|ur\s+self|u)\b",
        r"\b(?:make|makes|made|will\s+make)\s+(?:you|u)\s+(?:kill|hurt|harm)\s+(?:yourself|urself|ur\s+self|u)\b",
    ],
    "Threats or forced work": [
        r"\b(?:threaten(?:ed|ing)?|force(?:d)?\s+(?:you\s+)?to work|work against your will)\b",
        r"\b(?:harm(?:ed)?|hurt you)\b.{0,40}\b(?:if you refuse|if you leave|if you quit)\b",
        r"\b(?:not allowed|won't allow|will not allow)\s+you\s+to\s+leave\b",
    ],
    "Movement or documents controlled": [
        r"\b(?:passport|identity card|id|phone)\b.{0,35}\b(?:confiscat\w*|keep|hold|surrender|hand over|take away)\b",
        r"\b(?:confiscat\w*|keep|hold|withhold|take away)\s+(?:your\s+)?(?:passport|identity card|id|phone)\b",
        r"\b(?:locked in|locked inside|not allowed to leave|cannot leave|can't leave)\b",
    ],
    "Isolated or unsafe meeting": [
        r"\b(?:meet|interview)\b.{0,45}\b(?:hotel room|private apartment|isolated location|remote site|secluded place)\b",
        r"\b(?:come alone|meet alone)\b.{0,35}\b(?:private|isolated|late at night)\b",
    ],
    "Unsafe work without protection": [
        r"\b(?:without|no)\s+(?:any\s+)?(?:protective equipment|safety equipment|ppe|safety gear|harness|respirator)\b",
        r"\b(?:operate|use)\s+(?:heavy machinery|industrial equipment)\b.{0,40}\bwithout training\b",
        r"\b(?:handle|work with)\s+(?:hazardous chemicals|toxic chemicals)\b.{0,40}\bwithout\s+(?:protection|ppe)\b",
    ],
    "Controlled transport or accommodation": [
        r"\b(?:we keep|we hold|we take)\s+your\s+(?:passport|phone|id)\b",
        r"\b(?:you cannot|you can't|you will not be able to)\s+(?:leave|return home)\b",
    ],
}


def find_physical_safety_warnings(text: str) -> list[dict[str, str]]:
    """Return at most one matched example for each configured cue category."""
    source = text or ""
    hits: list[dict[str, str]] = []
    for category, patterns in PHYSICAL_SAFETY_RULES.items():
        for pattern in patterns:
            match = re.search(pattern, source, re.I)
            if match:
                start, end = match.span()
                evidence = source[max(0, start - 55):min(len(source), end + 55)].strip()
                hits.append({"category": category, "evidence": re.sub(r"\s+", " ", evidence)[:180]})
                break
    return hits

