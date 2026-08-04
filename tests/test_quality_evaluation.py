import unittest

from analysis_tools.evaluate_quality_model import evaluate_predictions


class QualityEvaluationTests(unittest.TestCase):
    def test_independent_labels_produce_confusion_metrics(self):
        labels = {
            "true-positive.com": "approve",
            "false-positive.com": "reject",
            "true-negative.com": "reject",
            "false-negative.com": "approve",
            "manual-review.com": "review",
            "missing.com": "approve",
        }
        assessments = {
            "true-positive.com": {"status": "approved", "score": 80},
            "false-positive.com": {"status": "approved", "score": 70},
            "true-negative.com": {"status": "rejected", "score": 10},
            "false-negative.com": {"status": "rejected", "score": 20},
        }

        result = evaluate_predictions(labels, assessments)

        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["tn"], 1)
        self.assertEqual(result["fn"], 1)
        self.assertEqual(result["evaluated"], 4)
        self.assertEqual(result["review_labels"], 1)
        self.assertEqual(result["missing"], ["missing.com"])
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
