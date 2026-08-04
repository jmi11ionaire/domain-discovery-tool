import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from domain_scanner import OptimizedDomainScanner, ScanResult
from inventory_quality import SCORE_MODEL_VERSION


class AssessmentPersistenceTests(unittest.TestCase):
    def test_current_view_and_immutable_events_are_both_written(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "test.db"
            scanner = OptimizedDomainScanner(db_path=str(db_path))
            content = {
                "fetch_status": "success",
                "has_meaningful_content": True,
                "ad_slots_detected": 1,
                "quality_indicators": 2,
                "b2b_relevance_score": 5,
            }
            ads = {"fetch_status": "not_found", "total_entries": 0}

            for score in (20.0, 25.0):
                result = ScanResult(
                    domain="example.com",
                    strategy="test",
                    status="rejected",
                    score=score,
                    rejection_reason="below_threshold",
                    scoring_breakdown={
                        "content_score": score,
                        "model_version": SCORE_MODEL_VERSION,
                    },
                    validation_time=0.1,
                    analysis_duration=0.2,
                    discovery_source="unit_test",
                    config_snapshot=scanner.config.get_config_snapshot(),
                    evidence_coverage=100,
                    reason_codes=("below_threshold",),
                )
                scanner._save_enhanced_result(result, content, ads)

            with sqlite3.connect(db_path) as connection:
                current = connection.execute(
                    """
                    SELECT current_score, analysis_count, score_model_version,
                           evidence_coverage, reason_codes
                    FROM domains_analyzed WHERE domain = ?
                    """,
                    ("example.com",),
                ).fetchone()
                event_count = connection.execute(
                    "SELECT COUNT(*) FROM assessment_events WHERE domain = ?",
                    ("example.com",),
                ).fetchone()[0]

            self.assertEqual(current[0], 25.0)
            self.assertEqual(current[1], 2)
            self.assertEqual(current[2], SCORE_MODEL_VERSION)
            self.assertEqual(current[3], 100)
            self.assertEqual(json.loads(current[4]), ["below_threshold"])
            self.assertEqual(event_count, 2)


if __name__ == "__main__":
    unittest.main()
