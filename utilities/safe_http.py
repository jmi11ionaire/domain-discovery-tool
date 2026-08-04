"""Authenticated, public-network-only HTTP helpers for publisher probing."""

from __future__ import annotations

import asyncio
import socket
from typing import Any
from urllib.parse import urljoin

import aiohttp
from aiohttp.abc import AbstractResolver

from domain_utils import (
    UnsafeNetworkTargetError,
    is_global_address,
    normalize_domain,
    validate_public_url,
)


class ResponseTooLargeError(ValueError):
    """Raised when a response exceeds the configured decompressed byte limit."""


class PublicNetworkResolver(AbstractResolver):
    """Resolve only hosts whose complete answer set is globally routable."""

    async def resolve(
        self,
        host: str,
        port: int = 0,
        family: socket.AddressFamily = socket.AF_UNSPEC,
    ) -> list[dict[str, Any]]:
        try:
            normalized = normalize_domain(host, strip_www=False)
        except ValueError as exc:
            if not is_global_address(host):
                raise OSError(f"refusing non-public network target: {host}") from exc
            normalized = host

        loop = asyncio.get_running_loop()
        answers = await loop.getaddrinfo(
            normalized,
            port,
            family=family,
            type=socket.SOCK_STREAM,
        )
        if not answers:
            raise OSError(f"no DNS answers for {normalized}")

        resolved = []
        unsafe = []
        seen = set()
        for answer_family, _socktype, protocol, _, sockaddr in answers:
            address = sockaddr[0]
            if not is_global_address(address):
                unsafe.append(address)
                continue
            key = (address, answer_family, protocol)
            if key in seen:
                continue
            seen.add(key)
            resolved.append(
                {
                    "hostname": normalized,
                    "host": address,
                    "port": port,
                    "family": answer_family,
                    "proto": protocol,
                    "flags": socket.AI_NUMERICHOST,
                }
            )

        if unsafe:
            raise OSError(
                f"refusing mixed or non-public DNS answers for {normalized}: {', '.join(sorted(set(unsafe)))}"
            )
        if not resolved:
            raise OSError(f"no public DNS answers for {normalized}")
        return resolved

    async def close(self) -> None:
        return None


async def request_with_safe_redirects(
    session: aiohttp.ClientSession,
    method: str,
    url: str,
    *,
    max_redirects: int = 5,
    **kwargs: Any,
) -> aiohttp.ClientResponse:
    """Issue one request while validating every redirect destination."""

    current_url = url
    for redirect_count in range(max_redirects + 1):
        validate_public_url(current_url)
        response = await session.request(
            method,
            current_url,
            allow_redirects=False,
            **kwargs,
        )
        if response.status not in {301, 302, 303, 307, 308}:
            return response

        location = response.headers.get("Location")
        if not location:
            return response
        if redirect_count >= max_redirects:
            response.release()
            raise aiohttp.TooManyRedirects(response.request_info, response.history)

        next_url = urljoin(str(response.url), location)
        try:
            validate_public_url(next_url)
        except (UnsafeNetworkTargetError, ValueError):
            response.release()
            raise
        response.release()
        current_url = next_url

    raise RuntimeError("redirect loop exhausted unexpectedly")


async def read_limited_text(response: aiohttp.ClientResponse, max_bytes: int) -> str:
    """Read at most ``max_bytes`` of a decompressed text response."""

    content = await response.content.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ResponseTooLargeError(f"response exceeded {max_bytes} bytes")
    encoding = response.charset or "utf-8"
    return content.decode(encoding, errors="replace")
