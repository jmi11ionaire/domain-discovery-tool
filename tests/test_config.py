import tempfile
import unittest
from pathlib import Path

from domain_scanner import ConfigManager


class ConfigValidationTests(unittest.TestCase):
    def test_rejects_unsupported_risk_category(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "scanner.yaml"
            config_path.write_text(
                "iab_categories:\n  risky_categories:\n    - not-implemented\n"
            )

            with self.assertRaisesRegex(RuntimeError, "invalid scanner configuration"):
                ConfigManager(str(config_path))

    def test_rejects_unsafe_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "scanner.yaml"
            config_path.write_text("scoring:\n  approval_threshold: 101\n")

            with self.assertRaisesRegex(RuntimeError, "invalid scanner configuration"):
                ConfigManager(str(config_path))


if __name__ == "__main__":
    unittest.main()
