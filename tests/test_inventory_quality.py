import unittest

from inventory_quality import (
    SCORE_MODEL_VERSION,
    assess_inventory_quality,
    calculate_content_score,
    detect_iab_category,
    detect_risk_content,
)

SCORING = {
    "approval_threshold": 35,
    "content_weight": 0.7,
    "ads_txt_bonus": 25,
    "premium_platform_bonus": 3,
    "b2b_relevance_weight": 0.25,
    "quality_indicator_bonus": 5,
}
IAB = {
    "target_categories": ["IAB19", "IAB3", "IAB13"],
    "risky_categories": ["adult", "gambling", "weapons"],
    "scoring": {
        "perfect_match_bonus": 30,
        "good_match_bonus": 20,
        "risk_content_penalty": -50,
    },
}


def content(**overrides):
    values = {
        "fetch_status": "success",
        "has_meaningful_content": False,
        "ad_slots_detected": 0,
        "quality_indicators": 0,
        "b2b_relevance_score": 0,
        "professional_indicators": 0,
        "iab_category": None,
        "iab_category_confidence": 0,
        "risk_content_detected": False,
        "risk_categories": [],
    }
    values.update(overrides)
    return values


class DetectionTests(unittest.TestCase):
    def test_risk_terms_use_word_boundaries(self):
        result = detect_risk_content(
            "The Essex business association published its annual report.",
            IAB["risky_categories"],
        )
        self.assertFalse(result["detected"])

        result = detect_risk_content(
            "The report reviews adult gambling policy and gambling enforcement.",
            IAB["risky_categories"],
        )
        self.assertEqual(result["categories"], ["adult", "gambling"])
        self.assertEqual(result["hit_counts"]["gambling"], 2)

    def test_category_terms_use_word_boundaries(self):
        result = detect_iab_category(
            "Enterprise software and technology for business teams.",
            IAB["target_categories"],
        )
        self.assertEqual(result["category"], "IAB3")
        self.assertGreater(result["confidence"], 20)


class ScoringTests(unittest.TestCase):
    def test_approval_is_explainable_and_versioned(self):
        assessment = assess_inventory_quality(
            content(
                has_meaningful_content=True,
                quality_indicators=4,
                professional_indicators=2,
                iab_category="IAB19",
                iab_category_confidence=50,
            ),
            True,
            {"premium_platforms": ["google.com"], "fetch_status": "found"},
            SCORING,
            IAB,
            threshold=35,
        )
        self.assertEqual(assessment.status, "approved")
        self.assertEqual(assessment.model_version, SCORE_MODEL_VERSION)
        self.assertIn("threshold_met", assessment.reason_codes)
        self.assertEqual(assessment.evidence_coverage, 100)
        self.assertEqual(assessment.scoring_breakdown["premium_platform_count"], 1)

    def test_risk_veto_is_separate_from_score(self):
        assessment = assess_inventory_quality(
            content(
                has_meaningful_content=True,
                quality_indicators=10,
                professional_indicators=5,
                risk_content_detected=True,
                risk_categories=["weapons"],
            ),
            True,
            {"premium_platforms": ["google.com"], "fetch_status": "found"},
            SCORING,
            IAB,
            threshold=35,
        )
        self.assertEqual(assessment.status, "rejected")
        self.assertEqual(assessment.rejection_reason, "risk_content_detected_weapons")
        self.assertIn("risk:weapons", assessment.reason_codes)

    def test_content_score_has_a_lower_bound(self):
        score, components = calculate_content_score(
            content(risk_content_detected=True, risk_categories=["adult"]),
            SCORING,
            IAB,
        )
        self.assertEqual(score, 0)
        self.assertEqual(components["risk_penalty"], -50)

    def test_fetch_failure_is_missing_evidence_not_low_quality(self):
        assessment = assess_inventory_quality(
            content(fetch_status="fetch_error"),
            False,
            {"fetch_status": "fetch_error"},
            SCORING,
            IAB,
            threshold=35,
        )
        self.assertEqual(assessment.rejection_reason, "content_fetch_error")
        self.assertIn("insufficient_content_evidence", assessment.reason_codes)
        self.assertEqual(assessment.evidence_coverage, 0)

    def test_duplicate_platform_entries_do_not_multiply_bonus(self):
        assessment = assess_inventory_quality(
            content(has_meaningful_content=True),
            False,
            {
                "premium_platforms": ["google.com", "google.com"],
                "fetch_status": "not_found",
            },
            SCORING,
            IAB,
            threshold=35,
        )
        self.assertEqual(assessment.scoring_breakdown["premium_platform_count"], 1)
        self.assertEqual(assessment.scoring_breakdown["premium_platform_bonus"], 3)


if __name__ == "__main__":
    unittest.main()
