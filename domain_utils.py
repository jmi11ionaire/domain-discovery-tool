"""Domain normalization and public-network boundary checks."""

from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urlsplit


class DomainValidationError(ValueError):
    """Raised when a candidate is not a canonical registrable-style hostname."""


class UnsafeNetworkTargetError(ValueError):
    """Raised when a hostname or URL can reach a non-public address."""


_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def normalize_domain(value: str, *, strip_www: bool = True) -> str:
    """Return a lowercase ASCII hostname or raise ``DomainValidationError``.

    Candidate inputs are hostnames, not URLs. This keeps paths, credentials,
    ports, and schemes out of the fetch boundary.
    """

    if not isinstance(value, str):
        raise DomainValidationError("domain must be a string")

    domain = value.strip().rstrip(".").lower()
    if not domain:
        raise DomainValidationError("domain is empty")
    if any(character in domain for character in "/?#@:"):
        raise DomainValidationError(
            "domain must not contain a URL scheme, path, port, or credentials"
        )
    if strip_www and domain.startswith("www."):
        domain = domain[4:]

    try:
        ascii_domain = domain.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise DomainValidationError("domain is not valid IDNA") from exc

    if len(ascii_domain) > 253:
        raise DomainValidationError("domain exceeds 253 characters")

    try:
        ipaddress.ip_address(ascii_domain)
    except ValueError:
        pass
    else:
        raise DomainValidationError("IP literals are not candidate domains")

    labels = ascii_domain.split(".")
    if len(labels) < 2:
        raise DomainValidationError("domain must contain a public suffix-style label")
    if any(not _LABEL_RE.fullmatch(label) for label in labels):
        raise DomainValidationError("domain contains an invalid label")

    tld = labels[-1]
    if not (re.fullmatch(r"[a-z]{2,63}", tld) or tld.startswith("xn--")):
        raise DomainValidationError("domain has an invalid top-level label")

    return ascii_domain


def is_global_address(value: str) -> bool:
    """Return whether an IP address is globally routable."""

    try:
        return ipaddress.ip_address(value).is_global
    except ValueError:
        return False


def resolve_public_addresses(host: str, port: int = 443) -> list[str]:
    """Resolve a host and reject any non-global result.

    Rejecting a mixed public/private answer is intentional. A fetch boundary
    should fail closed when DNS does not identify one consistently public host.
    """

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None

    if literal is not None:
        if not literal.is_global:
            raise UnsafeNetworkTargetError(f"non-public address is not allowed: {host}")
        return [literal.compressed]

    normalized = normalize_domain(host, strip_www=False)
    try:
        answers = socket.getaddrinfo(normalized, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise DomainValidationError(f"domain did not resolve: {normalized}") from exc

    addresses = sorted({answer[4][0] for answer in answers})
    if not addresses:
        raise DomainValidationError(f"domain did not resolve: {normalized}")
    unsafe = [address for address in addresses if not is_global_address(address)]
    if unsafe:
        raise UnsafeNetworkTargetError(
            f"domain resolved to a non-public address: {normalized} ({', '.join(unsafe)})"
        )
    return addresses


def validate_public_url(url: str) -> None:
    """Validate the structural parts of an outbound HTTP URL.

    DNS address classification is enforced by ``PublicNetworkResolver`` at
    connection time. This function also catches literal-IP redirect targets.
    """

    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeNetworkTargetError("only HTTP and HTTPS URLs are allowed")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeNetworkTargetError("URL credentials are not allowed")
    if not parsed.hostname:
        raise UnsafeNetworkTargetError("URL hostname is required")

    try:
        literal = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        normalize_domain(parsed.hostname, strip_www=False)
    else:
        if not literal.is_global:
            raise UnsafeNetworkTargetError(
                f"non-public redirect address is not allowed: {literal}"
            )
