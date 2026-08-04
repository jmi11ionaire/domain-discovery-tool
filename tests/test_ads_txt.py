import unittest

from domain_scanner import OptimizedDomainScanner


class AdsTxtParsingTests(unittest.TestCase):
    def test_counts_only_structurally_valid_entries(self):
        scanner = OptimizedDomainScanner.__new__(OptimizedDomainScanner)
        scanner.premium_platforms = {"google.com", "openx.com"}

        result = scanner._parse_ads_txt(
            "\n".join(
                [
                    "google.com, pub-123, DIRECT",
                    "openx.com, account-1, RESELLER # inline comment",
                    "not a domain, account-2, DIRECT",
                    "google.com, , DIRECT",
                    "google.com, account-3, UNKNOWN",
                    "comment-only",
                ]
            )
        )

        self.assertEqual(result["total_entries"], 2)
        self.assertEqual(result["direct_deals"], 1)
        self.assertEqual(result["reseller_deals"], 1)
        self.assertEqual(result["premium_platforms"], ["google.com", "openx.com"])


if __name__ == "__main__":
    unittest.main()
