#!/usr/bin/env python3
"""
Robust Domain Validator with SSL Error Handling
Handles SSL connection errors gracefully during domain validation
"""

import asyncio
import logging
import socket

import aiohttp

from domain_utils import (
    DomainValidationError,
    normalize_domain,
    resolve_public_addresses,
)
from utilities.safe_http import PublicNetworkResolver, request_with_safe_redirects

logger = logging.getLogger(__name__)


class RobustDomainValidator:
    """Domain validator with robust SSL error handling"""

    def __init__(
        self,
        timeout_seconds: float = 15,
        dns_cache_ttl: int = 300,
        max_redirects: int = 5,
    ):
        self.session = None
        self.dns_cache = {}
        self.timeout_seconds = timeout_seconds
        self.dns_cache_ttl = dns_cache_ttl
        self.max_redirects = max_redirects

    async def get_session(self):
        """Get a certificate-verifying, public-network-only session."""
        if self.session is None:
            # Conservative timeout and connection settings
            timeout = aiohttp.ClientTimeout(
                total=self.timeout_seconds,
                connect=min(5, self.timeout_seconds),
                sock_read=min(5, self.timeout_seconds),
            )

            connector = aiohttp.TCPConnector(
                resolver=PublicNetworkResolver(),
                limit=10,
                limit_per_host=3,
                ttl_dns_cache=self.dns_cache_ttl,
                use_dns_cache=True,
                keepalive_timeout=30,
                enable_cleanup_closed=True,
            )

            self.session = aiohttp.ClientSession(
                timeout=timeout,
                connector=connector,
                headers={"User-Agent": "Mozilla/5.0 (compatible; DomainValidator/2.0)"},
            )
        return self.session

    async def close_session(self):
        """Close validation session"""
        if self.session:
            try:
                await self.session.close()
            except Exception as exc:
                logger.debug("Failed to close validation session: %s", exc)
            self.session = None

    def dns_resolves(self, domain: str) -> bool:
        """Resolve a domain and require every address to be public."""
        try:
            domain = normalize_domain(domain)
        except DomainValidationError:
            return False
        if domain in self.dns_cache:
            return self.dns_cache[domain]

        try:
            resolve_public_addresses(domain)
            self.dns_cache[domain] = True
            return True
        except (DomainValidationError, ValueError, socket.gaierror, socket.timeout):
            self.dns_cache[domain] = False
            return False

    async def safe_head_request(self, url: str) -> bool:
        """Make a HEAD request with comprehensive error handling"""
        session = await self.get_session()

        try:
            response = await request_with_safe_redirects(
                session,
                "HEAD",
                url,
                max_redirects=self.max_redirects,
            )
            async with response:
                # Accept any reasonable HTTP status
                return response.status in [200, 301, 302, 403, 401, 405]
        except (
            aiohttp.ClientConnectionError,
            aiohttp.ClientSSLError,
            aiohttp.ServerTimeoutError,
            aiohttp.ClientPayloadError,
            TimeoutError,
            OSError,
        ) as e:
            logger.debug(f"Connection error for {url}: {type(e).__name__}")
            return False
        except Exception as e:
            logger.debug(f"Unexpected error for {url}: {e}")
            return False

    async def is_reachable(self, domain: str) -> bool:
        """Check if domain is reachable with robust error handling"""
        if not self.dns_resolves(domain):
            return False

        # Try both HTTPS and HTTP
        for protocol in ["https", "http"]:
            url = f"{protocol}://{domain}"
            if await self.safe_head_request(url):
                return True

        return False

    async def quick_validate(self, domain: str) -> bool:
        """Fast validation with comprehensive error handling"""
        try:
            domain = normalize_domain(domain)
        except DomainValidationError:
            return False
        logger.debug(f"🔍 Validating: {domain}")

        # DNS + reachability with error handling
        try:
            is_reachable = await self.is_reachable(domain)
            if is_reachable:
                logger.debug(f"✅ {domain} validated")
            else:
                logger.debug(f"❌ {domain} not reachable")
            return is_reachable
        except Exception as e:
            logger.debug(f"❌ {domain} validation error: {e}")
            return False

    async def batch_validate(
        self, domains: list[str], max_concurrent: int = 3
    ) -> list[str]:
        """Validate multiple domains with bounded concurrency."""
        if max_concurrent > 50:
            return await self._turbo_batch_validate(domains, max_concurrent)

        semaphore = asyncio.Semaphore(max_concurrent)

        async def validate_single(domain: str) -> str | None:
            """Validate single domain with complete exception suppression"""
            async with semaphore:
                try:
                    await asyncio.sleep(0.05)
                    normalized = normalize_domain(domain)
                    result = await self.quick_validate(normalized)
                    return normalized if result else None
                except Exception:
                    return None

        # Process all domains with proper task handling
        valid_domains = []
        tasks = [asyncio.create_task(validate_single(domain)) for domain in domains]

        try:
            timeout = (
                60 if max_concurrent <= 15 else 90
            )  # Scale timeout with concurrency

            # Use as_completed to process results as they finish
            for completed_task in asyncio.as_completed(tasks, timeout=timeout):
                try:
                    result = await completed_task
                    if result:
                        valid_domains.append(result)
                except Exception:
                    # Silently ignore individual validation failures
                    pass

        except TimeoutError:
            # Cancel any remaining tasks
            for task in tasks:
                if not task.done():
                    task.cancel()
        except Exception:
            # Cancel all tasks on any other error
            for task in tasks:
                if not task.done():
                    task.cancel()

        logger.info(
            f"📊 Validation: {len(valid_domains)}/{len(domains)} domains reachable"
        )
        return valid_domains

    async def _turbo_batch_validate(
        self, domains: list[str], max_concurrent: int
    ) -> list[str]:
        """Validate high-concurrency input in bounded chunks."""
        logger.info(
            f"🚀 TURBO: Ultra-high concurrency validation with {max_concurrent} concurrent"
        )

        # Process in chunks to avoid overwhelming the system
        chunk_size = 50
        all_valid_domains = []

        for i in range(0, len(domains), chunk_size):
            chunk = domains[i : i + chunk_size]
            semaphore = asyncio.Semaphore(min(max_concurrent, len(chunk)))

            async def validate_turbo(
                domain: str,
                active_semaphore: asyncio.Semaphore = semaphore,
            ) -> str | None:
                async with active_semaphore:
                    try:
                        # TURBO MODE: Minimal delay for maximum speed
                        await asyncio.sleep(0.02)
                        normalized = normalize_domain(domain)
                        result = await self.quick_validate(normalized)
                        return normalized if result else None
                    except Exception:
                        return None

            # Process chunk
            tasks = [asyncio.create_task(validate_turbo(domain)) for domain in chunk]

            try:
                # Aggressive timeout for turbo mode
                for completed_task in asyncio.as_completed(tasks, timeout=45):
                    try:
                        result = await completed_task
                        if result:
                            all_valid_domains.append(result)
                    except Exception:
                        pass
            except asyncio.TimeoutError:
                for task in tasks:
                    if not task.done():
                        task.cancel()

        return all_valid_domains


# Test the robust validator
async def test_validator():
    """Test the robust validator"""
    validator = RobustDomainValidator()

    test_domains = [
        "google.com",
        "nonexistent-domain-12345.com",
        "example.com",
        "badssl-expired.com",  # Domain with SSL issues
        "spotify.com",
    ]

    print("🧪 Testing Robust Domain Validator")
    print("=" * 40)

    valid_domains = await validator.batch_validate(test_domains)

    print(f"✅ Validated domains: {valid_domains}")
    print(f"📊 Success rate: {len(valid_domains)}/{len(test_domains)}")

    await validator.close_session()


if __name__ == "__main__":
    asyncio.run(test_validator())
