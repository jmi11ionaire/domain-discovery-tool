import unittest

from domain_utils import (
    DomainValidationError,
    UnsafeNetworkTargetError,
    is_global_address,
    normalize_domain,
    validate_public_url,
)


class NormalizeDomainTests(unittest.TestCase):
    def test_normalizes_case_www_and_trailing_dot(self):
        self.assertEqual(normalize_domain("  WWW.Example.COM.\n"), "example.com")

    def test_rejects_urls_paths_ports_and_ip_literals(self):
        invalid = [
            "https://example.com",
            "example.com/path",
            "example.com:443",
            "user@example.com",
            "127.0.0.1",
            "singlelabel",
        ]
        for candidate in invalid:
            with (
                self.subTest(candidate=candidate),
                self.assertRaises(DomainValidationError),
            ):
                normalize_domain(candidate)

    def test_rejects_invalid_labels(self):
        for candidate in ["-example.com", "example-.com", "exam_ple.com", "example.1"]:
            with (
                self.subTest(candidate=candidate),
                self.assertRaises(DomainValidationError),
            ):
                normalize_domain(candidate)


class PublicNetworkBoundaryTests(unittest.TestCase):
    def test_classifies_non_public_addresses(self):
        for address in ["127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "fc00::1"]:
            with self.subTest(address=address):
                self.assertFalse(is_global_address(address))
        self.assertTrue(is_global_address("8.8.8.8"))

    def test_rejects_private_ip_redirect_targets(self):
        with self.assertRaises(UnsafeNetworkTargetError):
            validate_public_url("http://127.0.0.1/admin")

    def test_rejects_credentials_and_non_http_schemes(self):
        for url in ["file:///etc/passwd", "https://user:password@example.com/"]:
            with self.subTest(url=url), self.assertRaises(UnsafeNetworkTargetError):
                validate_public_url(url)


if __name__ == "__main__":
    unittest.main()
