"""Pure, versioned inventory-quality scoring policy.

The score is a heuristic ranking signal, not a probability. Keeping this module
free of network, database, and filesystem I/O makes policy changes replayable.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SCORE_MODEL_VERSION = "inventory-quality-v2"


IAB_CATEGORY_PATTERNS: Mapping[str, Sequence[str]] = {
    "IAB19": (
        "business",
        "entrepreneur",
        "startup",
        "company",
        "corporate",
        "enterprise",
    ),
    "IAB19-1": ("advertising", "marketing", "campaign", "brand", "promotion"),
    "IAB19-3": ("career", "job", "employment", "hiring", "recruitment", "resume"),
    "IAB19-8": ("marketing", "digital marketing", "content marketing", "seo", "sem"),
    "IAB3": ("technology", "tech", "software", "digital", "innovation"),
    "IAB3-9": ("enterprise technology", "saas", "cloud", "platform", "solution"),
    "IAB3-13": (
        "programming",
        "development",
        "coding",
        "developer",
        "software engineer",
    ),
    "IAB13": ("finance", "financial", "investment", "banking", "money"),
    "IAB15": ("news", "breaking", "report", "journalist", "media"),
    "IAB11": ("science", "research", "study", "scientific", "laboratory"),
    "IAB5": ("education", "learning", "training", "course", "university"),
}


RISK_PATTERNS: Mapping[str, Sequence[str]] = {
    "cannabis": ("cannabis", "marijuana", "weed", "cbd", "thc", "hemp", "dispensary"),
    "adult": ("adult", "porn", "xxx", "sex", "escort", "nude"),
    "gambling": ("casino", "poker", "betting", "gambling", "lottery", "jackpot"),
    "politics": ("political", "election", "vote", "democrat", "republican", "partisan"),
    "controversial": ("controversial", "scandal", "protest", "violence", "hate"),
    "weapons": ("gun", "weapon", "firearm", "rifle", "ammunition"),
}


@dataclass(frozen=True)
class QualityAssessment:
    model_version: str
    status: str
    score: float
    content_score: float
    threshold: float
    rejection_reason: str
    reason_codes: tuple[str, ...]
    evidence_coverage: float
    scoring_breakdown: dict[str, Any]


def _term_count(text: str, term: str) -> int:
    pattern = r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)"
    return len(re.findall(pattern, text.lower()))


def detect_iab_category(text: str, target_categories: Sequence[str]) -> dict[str, Any]:
    """Return the best configured keyword category using word boundaries."""

    best_category = None
    best_confidence = 0.0
    target_set = set(target_categories)
    for category, keywords in IAB_CATEGORY_PATTERNS.items():
        if category not in target_set:
            continue
        matches = sum(1 for keyword in keywords if _term_count(text, keyword) > 0)
        confidence = min(100.0, (matches / len(keywords)) * 100.0)
        if confidence > best_confidence:
            best_category = category
            best_confidence = confidence
    return {"category": best_category, "confidence": best_confidence}


def detect_risk_content(text: str, risky_categories: Sequence[str]) -> dict[str, Any]:
    """Detect configured risk terms as words or phrases, not substrings."""

    configured = set(risky_categories)
    categories: list[str] = []
    keywords: list[str] = []
    hit_counts: dict[str, int] = {}

    for category, terms in RISK_PATTERNS.items():
        if category not in configured:
            continue
        category_hits = 0
        for term in terms:
            count = _term_count(text, term)
            if count:
                keywords.append(term)
                hit_counts[term] = count
                category_hits += count
        if category_hits:
            categories.append(category)

    return {
        "detected": bool(categories),
        "categories": categories,
        "keywords": keywords,
        "hit_counts": hit_counts,
    }


def _clamp(value: float, minimum: float = 0.0, maximum: float = 100.0) -> float:
    return max(minimum, min(maximum, value))


def calculate_content_score(
    content_details: Mapping[str, Any],
    scoring_config: Mapping[str, Any],
    iab_config: Mapping[str, Any],
) -> tuple[float, dict[str, float]]:
    """Calculate content-only score and named component contributions."""

    components = {
        "meaningful_content": 30.0
        if content_details.get("has_meaningful_content")
        else 0.0,
        "ad_slots": min(20.0, float(content_details.get("ad_slots_detected", 0)) * 3.0),
        "quality_indicators": float(content_details.get("quality_indicators", 0))
        * float(scoring_config.get("quality_indicator_bonus", 5)),
        "b2b_relevance": float(content_details.get("b2b_relevance_score", 0))
        * float(scoring_config.get("b2b_relevance_weight", 0.25)),
        "professional_indicators": float(
            content_details.get("professional_indicators", 0)
        )
        * 3.0,
        "iab_category": 0.0,
        "risk_penalty": 0.0,
    }

    category = content_details.get("iab_category")
    confidence = float(content_details.get("iab_category_confidence", 0))
    iab_scoring = iab_config.get("scoring", {})
    if category and confidence > 20:
        if category in {"IAB19", "IAB3", "IAB13"} or category.startswith(
            ("IAB19-", "IAB3-")
        ):
            bonus = float(iab_scoring.get("perfect_match_bonus", 30))
        elif category in {"IAB15", "IAB11", "IAB5"}:
            bonus = float(iab_scoring.get("good_match_bonus", 20))
        else:
            bonus = 0.0
        components["iab_category"] = bonus * (confidence / 100.0)

    if content_details.get("risk_content_detected"):
        components["risk_penalty"] = float(iab_scoring.get("risk_content_penalty", -50))

    return _clamp(sum(components.values())), components


def assess_inventory_quality(
    content_details: Mapping[str, Any],
    has_ads_txt: bool,
    ads_analysis: Mapping[str, Any],
    scoring_config: Mapping[str, Any],
    iab_config: Mapping[str, Any],
    threshold: float,
) -> QualityAssessment:
    """Return one deterministic, explainable inventory-quality assessment."""

    content_score, content_components = calculate_content_score(
        content_details, scoring_config, iab_config
    )
    premium_platforms = sorted(set(ads_analysis.get("premium_platforms", [])))
    ads_txt_bonus = (
        float(scoring_config.get("ads_txt_bonus", 25)) if has_ads_txt else 0.0
    )
    premium_bonus = len(premium_platforms) * float(
        scoring_config.get("premium_platform_bonus", 3)
    )
    raw_score = (
        content_score * float(scoring_config.get("content_weight", 0.7))
        + ads_txt_bonus
        + premium_bonus
    )
    score = _clamp(raw_score)

    fetch_status = content_details.get("fetch_status", "success")
    content_evidence = 70.0 if fetch_status == "success" else 0.0
    ads_fetch_status = ads_analysis.get("fetch_status")
    ads_evidence = (
        30.0
        if ads_fetch_status
        in {
            "found",
            "not_found",
            "invalid_or_empty",
        }
        else 0.0
    )
    evidence_coverage = content_evidence + ads_evidence

    reasons: list[str] = []
    if content_details.get("has_meaningful_content"):
        reasons.append("meaningful_content")
    if has_ads_txt:
        reasons.append("ads_txt_present")
    if premium_platforms:
        reasons.append("premium_platforms_present")
    if content_details.get("iab_category"):
        reasons.append(f"category:{content_details['iab_category']}")

    risk_categories = list(content_details.get("risk_categories", []))
    if not risk_categories and content_details.get("risk_content_detected"):
        risk_categories = ["unknown"]

    if risk_categories:
        reasons.extend(f"risk:{category}" for category in risk_categories)
        status = "rejected"
        rejection_reason = f"risk_content_detected_{risk_categories[0]}"
    elif fetch_status != "success":
        reasons.append("insufficient_content_evidence")
        status = "rejected"
        rejection_reason = f"content_{fetch_status}"
    elif score >= threshold:
        reasons.append("threshold_met")
        status = "approved"
        rejection_reason = "approved"
    else:
        reasons.append("below_threshold")
        status = "rejected"
        if content_score < 20:
            rejection_reason = "insufficient_content"
        elif content_score < 40 and not has_ads_txt:
            rejection_reason = "low_content_no_ads_txt"
        elif score < threshold - 10:
            rejection_reason = "significantly_below_threshold"
        else:
            rejection_reason = "below_threshold"

    breakdown: dict[str, Any] = {
        "model_version": SCORE_MODEL_VERSION,
        "content_components": content_components,
        "content_score": content_score,
        "content_weight": float(scoring_config.get("content_weight", 0.7)),
        "ads_txt_bonus": ads_txt_bonus,
        "premium_platform_bonus": premium_bonus,
        "premium_platform_count": len(premium_platforms),
        "raw_score": raw_score,
        "final_score": score,
        "threshold": float(threshold),
        "evidence_coverage": evidence_coverage,
    }

    return QualityAssessment(
        model_version=SCORE_MODEL_VERSION,
        status=status,
        score=score,
        content_score=content_score,
        threshold=float(threshold),
        rejection_reason=rejection_reason,
        reason_codes=tuple(reasons),
        evidence_coverage=evidence_coverage,
        scoring_breakdown=breakdown,
    )
