#!/usr/bin/env python3
"""Exploratory publisher-domain discovery and evidence collection pipeline."""

import asyncio
import copy
import json
import logging
import os
import random
import re
import sqlite3
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import aiohttp
import yaml
from bs4 import BeautifulSoup

# Anthropic is optional; local fallback discovery remains available.
try:
    import anthropic
    import httpx

    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

# Import validators
from domain_utils import DomainValidationError, normalize_domain
from inventory_quality import (
    IAB_CATEGORY_PATTERNS,
    RISK_PATTERNS,
    SCORE_MODEL_VERSION,
    assess_inventory_quality,
    calculate_content_score,
    detect_iab_category,
    detect_risk_content,
)
from utilities.robust_domain_validator import RobustDomainValidator
from utilities.safe_http import (
    PublicNetworkResolver,
    ResponseTooLargeError,
    read_limited_text,
    request_with_safe_redirects,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_ROOT / "domain_discovery.db"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "scanner_config.yaml"
EXISTING_DOMAINS_PATH = PROJECT_ROOT / "docs" / "existing_domains.txt"
SERVICE_DOMAINS_PATH = PROJECT_ROOT / "service_discovered_domains.txt"


@dataclass
class ScanResult:
    """Enhanced scan result with detailed breakdown"""

    domain: str
    strategy: str
    status: str
    score: float
    rejection_reason: str  # Specific reason, not generic
    scoring_breakdown: Dict
    validation_time: float
    analysis_duration: float
    discovery_source: str
    config_snapshot: Dict
    analyzed_at: Optional[datetime] = None
    model_version: str = SCORE_MODEL_VERSION
    evidence_coverage: float = 0.0
    reason_codes: Tuple[str, ...] = ()

    def __post_init__(self):
        if self.analyzed_at is None:
            self.analyzed_at = datetime.now()


class ConfigManager:
    """Centralized configuration management"""

    def __init__(self, config_file: str = str(DEFAULT_CONFIG_PATH)):
        self.config_file = Path(config_file)
        self.config = self.load_config()

    def load_config(self) -> Dict:
        """Load configuration with intelligent defaults"""
        default_config = {
            "scoring": {
                "approval_threshold": 35,
                "content_weight": 0.7,
                "ads_txt_bonus": 25,
                "premium_platform_bonus": 3,
                "b2b_relevance_weight": 0.25,
                "quality_indicator_bonus": 5,
            },
            "validation": {
                "timeout_seconds": 15,
                "dns_cache_ttl": 3600,
                "max_redirects": 5,
                "max_homepage_bytes": 2_000_000,
                "max_ads_txt_bytes": 1_000_000,
            },
            "discovery": {
                "quality_keywords": [
                    "business",
                    "finance",
                    "technology",
                    "industry",
                    "professional",
                    "enterprise",
                    "news",
                    "media",
                ]
            },
            "analysis": {
                "track_performance": True,
            },
            "llm": {
                "model": "claude-haiku-4-5-20251001",
            },
            "iab_categories": {
                "target_categories": list(IAB_CATEGORY_PATTERNS),
                "risky_categories": list(RISK_PATTERNS),
                "scoring": {
                    "perfect_match_bonus": 30,
                    "good_match_bonus": 20,
                    "risk_content_penalty": -50,
                },
            },
        }

        try:
            if self.config_file.exists():
                with open(self.config_file, "r") as f:
                    loaded_config = yaml.safe_load(f) or {}
                    if not isinstance(loaded_config, Mapping):
                        raise ValueError("configuration root must be a mapping")
                    # Deep merge configurations
                    self._deep_merge(default_config, loaded_config)
            else:
                # Create default config file
                self.save_config(default_config)
                logger.info(f"Created default config: {self.config_file}")
            self._validate_config(default_config)
        except (OSError, yaml.YAMLError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"invalid scanner configuration: {self.config_file}"
            ) from exc

        return default_config

    @staticmethod
    def _validate_config(config: Mapping) -> None:
        """Reject unsupported or unsafe configuration before any network work."""

        scoring = config.get("scoring")
        validation = config.get("validation")
        iab = config.get("iab_categories")
        if not all(
            isinstance(section, Mapping) for section in (scoring, validation, iab)
        ):
            raise ValueError("scoring, validation, and iab_categories must be mappings")

        threshold = float(scoring.get("approval_threshold", -1))
        content_weight = float(scoring.get("content_weight", -1))
        if not 0 <= threshold <= 100:
            raise ValueError("approval_threshold must be between 0 and 100")
        if not 0 <= content_weight <= 1:
            raise ValueError("content_weight must be between 0 and 1")

        for key in ("timeout_seconds", "dns_cache_ttl", "max_redirects"):
            if float(validation.get(key, 0)) <= 0:
                raise ValueError(f"validation.{key} must be positive")
        for key in ("max_homepage_bytes", "max_ads_txt_bytes"):
            if int(validation.get(key, 0)) <= 0:
                raise ValueError(f"validation.{key} must be positive")

        unknown_targets = set(iab.get("target_categories", [])) - set(
            IAB_CATEGORY_PATTERNS
        )
        unknown_risks = set(iab.get("risky_categories", [])) - set(RISK_PATTERNS)
        if unknown_targets:
            raise ValueError(
                f"unsupported target categories: {sorted(unknown_targets)}"
            )
        if unknown_risks:
            raise ValueError(f"unsupported risk categories: {sorted(unknown_risks)}")

    def _deep_merge(self, base: Dict, override: Dict):
        """Deep merge configuration dictionaries"""
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_merge(base[key], value)
            else:
                base[key] = value

    def save_config(self, config: Dict):
        """Save configuration to file"""
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        with self.config_file.open("w") as config_file:
            yaml.safe_dump(
                config,
                config_file,
                default_flow_style=False,
                sort_keys=False,
            )

    def get_threshold(self) -> float:
        """Get current approval threshold"""
        return self.config["scoring"]["approval_threshold"]

    def get_config_snapshot(self) -> Dict:
        """Get configuration snapshot for storage"""
        return {
            "model_version": SCORE_MODEL_VERSION,
            "threshold": self.get_threshold(),
            "scoring": copy.deepcopy(self.config["scoring"]),
            "iab_categories": copy.deepcopy(self.config.get("iab_categories", {})),
            "quality_keywords": copy.deepcopy(
                self.config.get("discovery", {}).get("quality_keywords", [])
            ),
            "llm_model": os.getenv("ANTHROPIC_MODEL")
            or self.config.get("llm", {}).get("model"),
        }


class OptimizedDomainScanner:
    """Coordinate candidate discovery, evidence collection, scoring, and persistence."""

    def __init__(self, db_path: str = str(DEFAULT_DB_PATH)):
        self.db_path = str(Path(db_path))
        self.session = None
        self.config = ConfigManager()
        validation_config = self.config.config["validation"]
        self.validator = RobustDomainValidator(
            timeout_seconds=validation_config["timeout_seconds"],
            dns_cache_ttl=validation_config["dns_cache_ttl"],
            max_redirects=validation_config.get("max_redirects", 5),
        )

        # Setup optimized database
        self.setup_optimized_database()

        # Load existing domains
        self.existing_domains = self.load_existing_domains()

        # Setup LLM client
        self._setup_llm_client()

        # Premium platforms for ads.txt analysis
        self.premium_platforms = {
            "google.com",
            "googlesyndication.com",
            "doubleclick.net",
            "amazon-adsystem.com",
            "rubiconproject.com",
            "openx.com",
            "pubmatic.com",
            "appnexus.com",
            "criteo.com",
            "medianet.com",
            "sovrn.com",
            "indexexchange.com",
            "sharethrough.com",
            "triplelift.com",
            "adsystem.amazon.com",
            "adsync.amazon.com",
        }

        # Performance tracking
        self.session_stats = {
            "discovered": 0,
            "validated": 0,
            "approved": 0,
            "validation_failures": 0,
            "start_time": time.time(),
        }

    def setup_optimized_database(self):
        """Set up the local working database and immutable assessment history."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Main domains table with proper rejection tracking
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS domains_analyzed (
                domain TEXT PRIMARY KEY,
                first_analyzed_at TIMESTAMP,
                last_analyzed_at TIMESTAMP,
                analysis_count INTEGER DEFAULT 1,
                current_status TEXT,
                current_score REAL,
                strategy_used TEXT,
                rejection_reason TEXT,
                discovery_source TEXT,
                
                -- Validation tracking
                validation_successful BOOLEAN DEFAULT FALSE,
                validation_time_seconds REAL DEFAULT 0,
                analysis_duration_seconds REAL DEFAULT 0,
                
                -- Detailed scoring breakdown
                content_score REAL DEFAULT 0,
                has_meaningful_content BOOLEAN DEFAULT FALSE,
                ad_slots_detected INTEGER DEFAULT 0,
                quality_indicators INTEGER DEFAULT 0,
                b2b_relevance_score REAL DEFAULT 0,
                
                -- Ads.txt analysis
                has_ads_txt BOOLEAN DEFAULT FALSE,
                ads_txt_entries_count INTEGER DEFAULT 0,
                premium_platforms_count INTEGER DEFAULT 0,
                direct_deals_count INTEGER DEFAULT 0,
                
                -- Configuration snapshot
                threshold_used REAL DEFAULT 0,
                config_snapshot TEXT DEFAULT '{}',
                
                -- Additional metadata
                final_score_breakdown TEXT DEFAULT '{}'
            )
        """)

        # Analysis sessions tracking
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS analysis_sessions (
                session_id TEXT PRIMARY KEY,
                started_at TIMESTAMP,
                completed_at TIMESTAMP,
                strategy TEXT,
                discovery_source TEXT,
                target_count INTEGER,
                
                -- Results
                domains_discovered INTEGER DEFAULT 0,
                domains_validated INTEGER DEFAULT 0,
                domains_approved INTEGER DEFAULT 0,
                validation_rate REAL DEFAULT 0,
                approval_rate REAL DEFAULT 0,
                
                -- Performance
                avg_validation_time REAL DEFAULT 0,
                avg_analysis_time REAL DEFAULT 0,
                
                -- Configuration used
                threshold_used REAL DEFAULT 0,
                config_snapshot TEXT DEFAULT '{}'
            )
        """)

        # Performance monitoring
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS performance_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metric_name TEXT,
                metric_value REAL,
                session_id TEXT,
                additional_data TEXT DEFAULT '{}'
            )
        """)

        # Discovery quality tracking
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS discovery_quality (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                discovery_source TEXT,
                domains_attempted INTEGER,
                domains_reachable INTEGER,
                reachability_rate REAL,
                recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                quality_score REAL DEFAULT 0
            )
        """)

        # Immutable assessment history supports model comparison and future replay tooling.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS assessment_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT NOT NULL,
                assessed_at TIMESTAMP NOT NULL,
                score_model_version TEXT NOT NULL,
                status TEXT NOT NULL,
                score REAL NOT NULL,
                rejection_reason TEXT NOT NULL,
                reason_codes TEXT NOT NULL DEFAULT '[]',
                evidence_coverage REAL NOT NULL DEFAULT 0,
                evidence_snapshot TEXT NOT NULL DEFAULT '{}',
                score_breakdown TEXT NOT NULL DEFAULT '{}',
                config_snapshot TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_assessment_events_domain_model
            ON assessment_events(domain, score_model_version, assessed_at)
        """)

        # Add versioned scoring metadata to databases created by older builds.
        existing_columns = {
            row[1]
            for row in cursor.execute("PRAGMA table_info(domains_analyzed)").fetchall()
        }
        migrations = {
            "score_model_version": "TEXT NOT NULL DEFAULT 'legacy-unversioned'",
            "evidence_coverage": "REAL NOT NULL DEFAULT 0",
            "reason_codes": "TEXT NOT NULL DEFAULT '[]'",
        }
        for column, definition in migrations.items():
            if column not in existing_columns:
                cursor.execute(
                    f"ALTER TABLE domains_analyzed ADD COLUMN {column} {definition}"
                )

        conn.commit()
        conn.close()
        logger.info("✅ Optimized database schema initialized")

    def _setup_llm_client(self):
        """Setup LLM client for domain discovery"""
        self.llm_client = None

        if not HAS_ANTHROPIC:
            logger.warning("Anthropic not available")
            return

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            logger.warning("ANTHROPIC_API_KEY not set")
            return

        self.llm_model = os.getenv("ANTHROPIC_MODEL") or self.config.config.get(
            "llm", {}
        ).get("model")
        if not self.llm_model:
            logger.warning("ANTHROPIC_MODEL is not configured")
            return

        try:
            httpx_client = httpx.Client(timeout=60.0)
            self.llm_client = anthropic.Anthropic(
                api_key=api_key, http_client=httpx_client, timeout=60.0
            )
            logger.info("✅ LLM client initialized")
        except Exception as e:
            logger.error(f"Failed to setup LLM client: {e}")

    def load_existing_domains(self) -> Set[str]:
        """Load ALL previously attempted domains (smart memory)"""
        attempted_domains = set()

        # Load from docs/existing_domains.txt (original DSP domains)
        try:
            with EXISTING_DOMAINS_PATH.open("r") as f:
                for line in f:
                    if not line.startswith("#"):
                        try:
                            attempted_domains.add(normalize_domain(line))
                        except DomainValidationError:
                            continue
            logger.info(
                f"Loaded {len(attempted_domains)} domains from docs/existing_domains.txt"
            )
        except FileNotFoundError:
            logger.warning("docs/existing_domains.txt not found")

        # Load from service_discovered_domains.txt (service discoveries)
        try:
            with SERVICE_DOMAINS_PATH.open("r") as f:
                service_count = 0
                for line in f:
                    if not line.startswith("#"):
                        try:
                            attempted_domains.add(normalize_domain(line))
                            service_count += 1
                        except DomainValidationError:
                            continue
            logger.info(
                f"Loaded {service_count} service-discovered domains from service_discovered_domains.txt"
            )
        except FileNotFoundError:
            logger.info(
                "service_discovered_domains.txt not found - will create on first approval"
            )

        # Load ALL previously analyzed domains from database (approved AND rejected)
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                "SELECT DISTINCT domain FROM domains_analyzed WHERE score_model_version = ?",
                (SCORE_MODEL_VERSION,),
            )
            db_domains = {row[0] for row in cursor.fetchall()}
            conn.close()

            original_count = len(attempted_domains)
            attempted_domains.update(db_domains)
            logger.info(
                f"Added {len(db_domains)} previously analyzed domains from database"
            )
            logger.info(
                f"Total attempted domains: {len(attempted_domains)} (was {original_count})"
            )

        except Exception as e:
            logger.debug(f"Could not load database domains: {e}")

        return attempted_domains

    async def get_session(self):
        """Get an authenticated, public-network-only aiohttp session."""
        if self.session is None:
            # Conservative timeout and connection settings
            timeout = aiohttp.ClientTimeout(
                total=self.config.config["validation"]["timeout_seconds"]
            )

            connector = aiohttp.TCPConnector(
                resolver=PublicNetworkResolver(),
                limit=5,
                limit_per_host=2,
                ttl_dns_cache=self.config.config["validation"]["dns_cache_ttl"],
                use_dns_cache=True,
                keepalive_timeout=30,
                enable_cleanup_closed=True,
            )

            self.session = aiohttp.ClientSession(
                timeout=timeout,
                connector=connector,
                headers={
                    "User-Agent": "Mozilla/5.0 (compatible; OptimizedDomainScanner/2.0)"
                },
            )
        return self.session

    async def close_session(self):
        """Close sessions"""
        if self.session:
            await self.session.close()
            self.session = None
        await self.validator.close_session()
        if self.llm_client:
            self.llm_client.close()
            self.llm_client = None

    async def improved_domain_discovery(self, count: int = 50) -> List[str]:
        """Generate and normalize candidate domains."""
        turbo_config = self.config.config.get("turbo_mode", {})
        if turbo_config.get("enabled", False):
            llm_discovery_count = turbo_config.get("llm_discovery_count", 150)
            logger.info(
                f"🚀 Higher-throughput discovery: requesting {llm_discovery_count} candidates for {count} targets..."
            )
        else:
            llm_discovery_count = count * 2
            logger.info(f"🧠 Discovering {count} new candidate domains...")

        discovered_domains = []

        if self.llm_client:
            try:
                # Get comprehensive samples from all existing domain sources
                recent_attempts = self._get_recent_attempts_sample(50)
                existing_samples = self._get_existing_domain_samples(100)
                service_samples = self._get_service_domain_samples(50)

                exclusion_context = ""
                all_exclusions = []

                if recent_attempts:
                    all_exclusions.extend(recent_attempts)
                if existing_samples:
                    all_exclusions.extend(existing_samples)
                if service_samples:
                    all_exclusions.extend(service_samples)

                if all_exclusions:
                    # Remove duplicates and limit to most relevant
                    unique_exclusions = list(set(all_exclusions))[
                        :150
                    ]  # Cap for prompt size
                    exclusion_context = f"\n\nDO NOT suggest these domains - they are already in our lists:\n{chr(10).join(unique_exclusions)}\n\nAvoid domains similar to these and find NEW, different sites.\n"

                prompt = f"""As an expert in programmatic advertising, discover {llm_discovery_count} NEW, less-obvious candidate publisher domains for an inventory-quality research project:

🚫 **AVOID OBVIOUS TIER-1 DOMAINS** (these are too well-known):
- Major networks: CNN, ESPN, Fox, NBC, ABC, CBS, etc.
- Big tech: Google, Facebook, Apple, Microsoft, Amazon, etc.  
- Major publications: Time, Newsweek, WSJ, NYT, Washington Post, etc.
- Gaming giants: IGN, GameSpot, Kotaku, etc.
- Entertainment majors: Variety, Entertainment Weekly, TMZ, etc.

🎯 **TARGET: Plausible but less-obvious publisher candidates**:

🗞️ **Regional/Niche News & Media**:
- State/city newspapers (not major metros)
- Industry-specific news sites
- Regional sports coverage
- Local TV station websites
- Niche magazine websites

🏙️ **Local & Regional Business**:
- Chamber of commerce sites
- Regional business journals
- Local event/tourism sites  
- City-specific lifestyle magazines
- State trade organization sites

🎮 **Gaming & Tech (avoid majors)**:
- Gaming hardware review sites
- Esports team/league sites
- Gaming community forums
- Tech review smaller sites
- Industry trade publications

🎬 **Entertainment & Lifestyle (niche)**:
- Independent movie/TV blogs
- Regional entertainment guides
- Hobby/interest communities
- Music scene publications
- Local arts/culture sites

💼 **Professional Services**:
- Industry associations
- Professional development sites
- Trade publication websites
- Certification/training sites
- B2B service company blogs

{exclusion_context}

🔍 **REQUIREMENTS**:
- REAL websites with actual content and traffic
- Professional appearance with ad potential
- NOT personal blogs or tiny sites
- NOT obvious Fortune 500 company sites
- Focus on "hidden gems" with quality content

Return ONLY domain names (like "example.com"), one per line.
Think second-tier quality sites that programmatics teams would want but aren't obvious."""

                response = self.llm_client.messages.create(
                    model=self.llm_model,
                    max_tokens=1500,
                    messages=[{"role": "user", "content": prompt}],
                )

                analysis = (
                    getattr(response.content[0], "text", "") if response.content else ""
                )

                # Parse domains through the same canonical boundary used by fetches.
                for line in analysis.strip().split("\n"):
                    line = line.strip()
                    if line and not line.startswith("#") and "." in line:
                        domain = re.sub(r"^[^a-zA-Z0-9]*", "", line)
                        domain = re.sub(r"[^a-zA-Z0-9\.-]*$", "", domain)
                        try:
                            discovered_domains.append(normalize_domain(domain))
                        except DomainValidationError:
                            continue

                logger.info(
                    f"✅ LLM discovered {len(discovered_domains)} candidate domains"
                )

            except Exception as e:
                logger.warning(f"LLM discovery failed: {e}")

        # Smart fallback with category rotation
        if len(discovered_domains) < count // 2:
            logger.info("🔄 Using smart fallback discovery...")
            fallback_domains = self._get_quality_fallback_domains()
            discovered_domains.extend(fallback_domains)

        # Remove duplicates and ALL previously attempted domains
        unique_domains = []
        seen = set()
        skipped_existing = 0

        for domain in discovered_domains:
            if domain not in seen and domain not in self.existing_domains:
                unique_domains.append(domain)
                seen.add(domain)
            elif domain in self.existing_domains:
                skipped_existing += 1

        if skipped_existing > 0:
            logger.info(
                f"🧠 Smart exclusion: Skipped {skipped_existing} already-attempted domains"
            )

        # Track discovery quality
        self._track_discovery_quality(len(unique_domains), "llm_smart_exclusion")

        return unique_domains[:count]

    def _get_recent_attempts_sample(self, limit: int = 20) -> List[str]:
        """Get sample of recently attempted domains for LLM context"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT domain FROM domains_analyzed 
                ORDER BY last_analyzed_at DESC 
                LIMIT ?
            """,
                (limit,),
            )
            recent = [row[0] for row in cursor.fetchall()]
            conn.close()
            return recent
        except Exception:
            return []

    def _get_existing_domain_samples(self, limit: int = 100) -> List[str]:
        """Get sample of domains from existing_domains.txt"""
        try:
            with EXISTING_DOMAINS_PATH.open("r") as f:
                domains = []
                for line in f:
                    if not line.startswith("#"):
                        try:
                            domains.append(normalize_domain(line))
                        except DomainValidationError:
                            continue
                    if len(domains) >= limit:
                        break
                return domains
        except Exception:
            return []

    def _get_service_domain_samples(self, limit: int = 50) -> List[str]:
        """Get sample of domains from service_discovered_domains.txt"""
        try:
            with SERVICE_DOMAINS_PATH.open("r") as f:
                domains = []
                for line in f:
                    if not line.startswith("#"):
                        try:
                            domains.append(normalize_domain(line))
                        except DomainValidationError:
                            continue
                    if len(domains) >= limit:
                        break
                return domains
        except Exception:
            return []

    async def analyze_direct_domains(
        self, domains: List[str], discovery_source: str = "direct_input"
    ) -> List[ScanResult]:
        """Analyze directly provided domains (future unlock feature)"""
        logger.info(f"🎯 Analyzing {len(domains)} directly provided domains...")

        results = []

        # Validate domains first
        validated_domains = await self.enhanced_validate_domains(domains)
        logger.info(f"⚡ {len(validated_domains)}/{len(domains)} domains are reachable")

        # Analyze each domain
        for i, domain in enumerate(validated_domains, 1):
            result = await self.enhanced_scan_domain(
                domain,
                discovery_source=discovery_source,
                already_validated=True,
                force_reassess=True,
            )
            if result:
                results.append(result)

            if i % 10 == 0:
                approved_count = len([r for r in results if r.status == "approved"])
                logger.info(
                    f"   Progress: {i}/{len(validated_domains)} analyzed, {approved_count} approved"
                )

        approved_results = [r for r in results if r.status == "approved"]
        logger.info(
            f"🎯 Direct analysis complete: {len(approved_results)}/{len(results)} approved"
        )

        return results

    def _get_quality_fallback_domains(self) -> List[str]:
        """High-quality fallback domains based on known publishers"""
        quality_domains = [
            # Business/Finance - Tier 1
            "marketwatch.com",
            "bloomberg.com",
            "reuters.com",
            "wsj.com",
            "financialtimes.com",
            "businessinsider.com",
            "cnbc.com",
            # Technology - Tier 1
            "techcrunch.com",
            "venturebeat.com",
            "ars-technica.com",
            "zdnet.com",
            "computerworld.com",
            "infoworld.com",
            # Industry Trade
            "adweek.com",
            "mediapost.com",
            "digiday.com",
            "marketingland.com",
            "industrydive.com",
            "supplychainbrain.com",
            "manufacturingtalk.com",
            # Regional Business
            "bizjournals.com",
            "crainsnewyork.com",
            "chicagobusiness.com",
            "djournal.com",
            "tampabay.com",
            "denverbusiness.com",
            # B2B/Enterprise
            "firstround.com",
            "techstars.com",
            "crunchbase.com",
            "salesforce.com",
            "hubspot.com",
            "zendesk.com",
        ]

        # Filter out existing and randomize
        available = [d for d in quality_domains if d not in self.existing_domains]
        random.shuffle(available)
        return available

    def _track_discovery_quality(self, domains_found: int, source: str):
        """Track discovery source quality"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO discovery_quality 
            (discovery_source, domains_attempted, domains_reachable, recorded_at)
            VALUES (?, ?, 0, ?)
        """,
            (source, domains_found, datetime.now()),
        )

        conn.commit()
        conn.close()

    async def enhanced_validate_domains(self, domains: List[str]) -> List[str]:
        """Validate candidates with bounded configurable concurrency."""
        logger.info(f"⚡ Validating {len(domains)} domains...")

        turbo_config = self.config.config.get("turbo_mode", {})
        if turbo_config.get("enabled", False):
            max_concurrent = turbo_config.get("concurrent_validation", 75)
        else:
            max_concurrent = 15

        start_time = time.time()

        validated_domains = await self.validator.batch_validate(
            domains,
            max_concurrent=max_concurrent,
        )

        validation_duration = time.time() - start_time

        # Update session stats
        self.session_stats["discovered"] += len(domains)
        self.session_stats["validated"] += len(validated_domains)
        self.session_stats["validation_failures"] += len(domains) - len(
            validated_domains
        )

        # Track validation rate
        validation_rate = len(validated_domains) / len(domains) if domains else 0

        if turbo_config.get("enabled", False):
            logger.info(
                f"🚀 Higher-throughput validation: {len(validated_domains)}/{len(domains)} ({validation_rate:.1%}) in {validation_duration:.1f}s with {max_concurrent} concurrent"
            )
        else:
            logger.info(
                f"📊 Validation: {len(validated_domains)}/{len(domains)} ({validation_rate:.1%}) in {validation_duration:.1f}s"
            )

        # Store performance metrics
        self._store_performance_metric("validation_rate", validation_rate)
        self._store_performance_metric(
            "avg_validation_time", validation_duration / len(domains) if domains else 0
        )

        return validated_domains

    def _store_performance_metric(self, metric_name: str, value: float):
        """Store performance metric for monitoring"""
        if not self.config.config["analysis"]["track_performance"]:
            return

        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute(
                """
                INSERT INTO performance_metrics (metric_name, metric_value, recorded_at)
                VALUES (?, ?, ?)
            """,
                (metric_name, value, datetime.now()),
            )

            conn.commit()
            conn.close()
        except Exception as e:
            logger.debug(f"Failed to store metric {metric_name}: {e}")

    async def check_ads_txt(self, domain: str) -> Tuple[bool, Dict]:
        """Fetch and parse a bounded ads.txt response with structured status."""
        session = await self.get_session()
        max_bytes = self.config.config["validation"].get("max_ads_txt_bytes", 1_000_000)
        max_redirects = self.config.config["validation"].get("max_redirects", 5)
        try:
            response = await request_with_safe_redirects(
                session,
                "GET",
                f"https://{domain}/ads.txt",
                max_redirects=max_redirects,
            )
            async with response:
                if response.status == 200:
                    try:
                        content = await read_limited_text(response, max_bytes)
                    except ResponseTooLargeError as exc:
                        return False, {
                            "fetch_status": "response_too_large",
                            "http_status": response.status,
                            "error_type": type(exc).__name__,
                        }
                    analysis = self._parse_ads_txt(content)
                    has_valid_entries = analysis["total_entries"] > 0
                    analysis.update(
                        {
                            "fetch_status": "found"
                            if has_valid_entries
                            else "invalid_or_empty",
                            "http_status": response.status,
                        }
                    )
                    return has_valid_entries, analysis
                if response.status in {404, 410}:
                    return False, {
                        "fetch_status": "not_found",
                        "http_status": response.status,
                    }
                return False, {
                    "fetch_status": "http_error",
                    "http_status": response.status,
                }
        except Exception as exc:
            logger.debug("ads.txt fetch failed for %s: %s", domain, type(exc).__name__)
            return False, {
                "fetch_status": "fetch_error",
                "error_type": type(exc).__name__,
            }

    def _parse_ads_txt(self, content: str) -> Dict:
        """Enhanced ads.txt parsing"""
        lines = content.splitlines()
        analysis: Dict = {
            "total_entries": 0,
            "direct_deals": 0,
            "reseller_deals": 0,
            "premium_platforms": [],
            "quality_score": 0,
        }
        premium_platforms = set()

        for raw_line in lines:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 3:
                continue

            platform = parts[0].strip().lower()
            account_id = parts[1].strip()
            relationship = parts[2].strip().upper()
            try:
                platform = normalize_domain(platform, strip_www=False)
            except DomainValidationError:
                continue
            if not account_id or relationship not in {"DIRECT", "RESELLER"}:
                continue

            analysis["total_entries"] += 1
            if relationship == "DIRECT":
                analysis["direct_deals"] += 1
            else:
                analysis["reseller_deals"] += 1

            for premium in self.premium_platforms:
                if platform == premium or platform.endswith(f".{premium}"):
                    premium_platforms.add(premium)
                    break

        analysis["premium_platforms"] = sorted(premium_platforms)

        # Calculate quality score
        analysis["quality_score"] = min(
            100,
            (analysis["direct_deals"] * 10)
            + (len(premium_platforms) * 15)
            + (analysis["total_entries"] * 2),
        )

        return analysis

    async def analyze_content(self, domain: str) -> Tuple[float, Dict]:
        """Fetch bounded homepage evidence and extract deterministic signals."""
        session = await self.get_session()
        content_details = {
            "fetch_status": "not_attempted",
            "http_status": None,
            "has_meaningful_content": False,
            "ad_slots_detected": 0,
            "quality_indicators": 0,
            "b2b_relevance_score": 0,
            "content_length": 0,
            "professional_indicators": 0,
            "iab_category": None,
            "iab_category_confidence": 0,
            "risk_content_detected": False,
            "risk_categories": [],
            "risk_keywords_found": [],
            "risk_keyword_hits": {},
        }
        max_bytes = self.config.config["validation"].get(
            "max_homepage_bytes", 2_000_000
        )
        max_redirects = self.config.config["validation"].get("max_redirects", 5)
        try:
            response = await request_with_safe_redirects(
                session,
                "GET",
                f"https://{domain}",
                max_redirects=max_redirects,
            )
            async with response:
                content_details["http_status"] = response.status
                if response.status != 200:
                    content_details["fetch_status"] = "http_error"
                elif response.content_type and response.content_type not in {
                    "text/html",
                    "application/xhtml+xml",
                }:
                    content_details["fetch_status"] = "unsupported_content_type"
                    content_details["content_type"] = response.content_type
                else:
                    html_content = await read_limited_text(response, max_bytes)
                    content_details["fetch_status"] = "success"
                    soup = BeautifulSoup(html_content, "html.parser")

                    for element in soup(["script", "style", "nav", "footer", "header"]):
                        element.decompose()

                    text_content = soup.get_text(" ", strip=True).lower()
                    content_details["content_length"] = len(text_content)
                    content_details["has_meaningful_content"] = len(text_content) > 1000

                    ad_selectors = [
                        {
                            "class_": re.compile(
                                r"(^|[-_\s])(ad|ads|banner|advertisement|sponsor|adsense)([-_\s]|$)",
                                re.I,
                            )
                        },
                        {
                            "id": re.compile(
                                r"(^|[-_])(ad|ads|banner|advertisement|sponsor)([-_]|$)",
                                re.I,
                            )
                        },
                        'iframe[src*="googlesyndication"]',
                        'script[src*="googlesyndication"]',
                        'script[src*="amazon-adsystem"]',
                    ]
                    ad_count = 0
                    for selector in ad_selectors:
                        if isinstance(selector, dict):
                            ad_count += len(soup.find_all("div", **selector))
                        else:
                            ad_count += len(soup.select(selector))
                    content_details["ad_slots_detected"] = min(10, ad_count)

                    quality_terms = [
                        "subscribe",
                        "newsletter",
                        "premium",
                        "insights",
                        "analysis",
                        "whitepaper",
                        "report",
                        "research",
                        "industry",
                        "professional",
                    ]
                    quality_count = sum(
                        1 for term in quality_terms if term in text_content
                    )
                    content_details["quality_indicators"] = min(10, quality_count)

                    b2b_keywords = self.config.config["discovery"]["quality_keywords"]
                    b2b_count = sum(
                        text_content.count(keyword) for keyword in b2b_keywords
                    )
                    content_details["b2b_relevance_score"] = min(
                        100,
                        (b2b_count / max(1, len(b2b_keywords))) * 20,
                    )

                    professional_terms = [
                        "enterprise",
                        "solution",
                        "platform",
                        "service",
                        "technology",
                    ]
                    professional_count = sum(
                        1 for term in professional_terms if term in text_content
                    )
                    content_details["professional_indicators"] = min(
                        5, professional_count
                    )

                    iab_result = self._detect_iab_category(text_content, html_content)
                    content_details["iab_category"] = iab_result["category"]
                    content_details["iab_category_confidence"] = iab_result[
                        "confidence"
                    ]

                    risk_result = self._detect_risk_content(text_content)
                    content_details["risk_content_detected"] = risk_result["detected"]
                    content_details["risk_categories"] = risk_result["categories"]
                    content_details["risk_keywords_found"] = risk_result["keywords"]
                    content_details["risk_keyword_hits"] = risk_result["hit_counts"]
        except ResponseTooLargeError as exc:
            content_details["fetch_status"] = "response_too_large"
            content_details["error_type"] = type(exc).__name__
        except Exception as exc:
            content_details["fetch_status"] = "fetch_error"
            content_details["error_type"] = type(exc).__name__
            logger.debug("content fetch failed for %s: %s", domain, type(exc).__name__)

        score = self._calculate_content_score(content_details)
        return score, content_details

    def _detect_iab_category(self, text_content: str, html_content: str) -> Dict:
        """Detect the best configured keyword category."""
        iab_config = self.config.config.get("iab_categories", {})
        return detect_iab_category(
            text_content, iab_config.get("target_categories", [])
        )

    def _detect_risk_content(self, text_content: str) -> Dict:
        """Detect configured risk words and phrases with boundary matching."""
        iab_config = self.config.config.get("iab_categories", {})
        return detect_risk_content(text_content, iab_config.get("risky_categories", []))

    def _calculate_content_score(self, content_details: Dict) -> float:
        """Calculate content score through the pure versioned policy module."""
        score, _ = calculate_content_score(
            content_details,
            self.config.config["scoring"],
            self.config.config.get("iab_categories", {}),
        )
        return score

    async def enhanced_scan_domain(
        self,
        domain: str,
        strategy: str = "flexible",
        discovery_source: str = "llm_improved",
        already_validated: bool = False,
        force_reassess: bool = False,
    ) -> Optional[ScanResult]:
        """Enhanced domain scanning with proper rejection tracking"""

        try:
            domain = normalize_domain(domain)
        except DomainValidationError:
            return ScanResult(
                domain=str(domain),
                strategy=strategy,
                status="rejected",
                score=0,
                rejection_reason="invalid_domain",
                scoring_breakdown={"model_version": SCORE_MODEL_VERSION},
                validation_time=0,
                analysis_duration=0,
                discovery_source=discovery_source,
                config_snapshot=self.config.get_config_snapshot(),
                reason_codes=("invalid_domain",),
            )

        # Skip existing domains
        if domain in self.existing_domains and not force_reassess:
            logger.debug(f"⏩ Skipping {domain} - already exists")
            return None

        analysis_start = time.time()

        # Validation phase
        validation_start = time.time()
        if not already_validated and not await self.validator.quick_validate(domain):
            validation_time = time.time() - validation_start

            return ScanResult(
                domain=domain,
                strategy=strategy,
                status="rejected",
                score=0,
                rejection_reason="domain_not_reachable",  # Specific reason
                scoring_breakdown={},
                validation_time=validation_time,
                analysis_duration=time.time() - analysis_start,
                discovery_source=discovery_source,
                config_snapshot=self.config.get_config_snapshot(),
                reason_codes=("domain_not_reachable",),
            )

        validation_time = 0.0 if already_validated else time.time() - validation_start

        try:
            # Content analysis
            _, content_details = await self.analyze_content(domain)

            # Ads.txt analysis
            has_ads_txt, ads_analysis = await self.check_ads_txt(domain)

            assessment = assess_inventory_quality(
                content_details=content_details,
                has_ads_txt=has_ads_txt,
                ads_analysis=ads_analysis,
                scoring_config=self.config.config["scoring"],
                iab_config=self.config.config.get("iab_categories", {}),
                threshold=self.config.get_threshold(),
            )

            result = ScanResult(
                domain=domain,
                strategy=strategy,
                status=assessment.status,
                score=assessment.score,
                rejection_reason=assessment.rejection_reason,
                scoring_breakdown=assessment.scoring_breakdown,
                validation_time=validation_time,
                analysis_duration=time.time() - analysis_start,
                discovery_source=discovery_source,
                config_snapshot=self.config.get_config_snapshot(),
                model_version=assessment.model_version,
                evidence_coverage=assessment.evidence_coverage,
                reason_codes=assessment.reason_codes,
            )

            # Save to database
            self._save_enhanced_result(result, content_details, ads_analysis)

            # Log result
            if result.status == "approved":
                logger.info(f"✅ APPROVED: {domain} (Score: {result.score:.1f})")
                self.session_stats["approved"] += 1
            else:
                logger.info(
                    "❌ REJECTED: %s (Score: %.1f, Reason: %s)",
                    domain,
                    result.score,
                    result.rejection_reason,
                )

            return result

        except Exception as e:
            logger.error(f"Enhanced scan failed for {domain}: {e}")
            return ScanResult(
                domain=domain,
                strategy=strategy,
                status="rejected",
                score=0,
                rejection_reason="analysis_error",
                scoring_breakdown={},
                validation_time=validation_time,
                analysis_duration=time.time() - analysis_start,
                discovery_source=discovery_source,
                config_snapshot=self.config.get_config_snapshot(),
                reason_codes=("analysis_error",),
            )

    def _save_approved_domain_live(self, domain: str, score: float):
        """Immediately save approved domain to live service file"""
        if domain in self.existing_domains:
            return
        try:
            with SERVICE_DOMAINS_PATH.open("a") as f:
                f.write(f"{domain}\n")
            self.existing_domains.add(domain)
            logger.info(f"💾 Added {domain} to service_discovered_domains.txt")
        except Exception as e:
            logger.error(f"Failed to save {domain} to live file: {e}")

    def _save_enhanced_result(
        self, result: ScanResult, content_details: Dict, ads_analysis: Dict
    ):
        """Save enhanced result to optimized database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT OR REPLACE INTO domains_analyzed (
                domain, first_analyzed_at, last_analyzed_at, analysis_count,
                current_status, current_score, strategy_used, rejection_reason, discovery_source,
                validation_successful, validation_time_seconds, analysis_duration_seconds,
                content_score, has_meaningful_content, ad_slots_detected, quality_indicators, b2b_relevance_score,
                has_ads_txt, ads_txt_entries_count, premium_platforms_count, direct_deals_count,
                threshold_used, config_snapshot, final_score_breakdown
            ) VALUES (
                ?, 
                COALESCE((SELECT first_analyzed_at FROM domains_analyzed WHERE domain = ?), ?),
                ?, 
                COALESCE((SELECT analysis_count FROM domains_analyzed WHERE domain = ?) + 1, 1),
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?
            )
        """,
            (
                result.domain,
                result.domain,
                result.analyzed_at,
                result.analyzed_at,
                result.domain,
                result.status,
                result.score,
                result.strategy,
                result.rejection_reason,
                result.discovery_source,
                result.status != "rejected"
                or result.rejection_reason != "domain_not_reachable",
                result.validation_time,
                result.analysis_duration,
                result.scoring_breakdown.get("content_score", 0),
                content_details.get("has_meaningful_content", False),
                content_details.get("ad_slots_detected", 0),
                content_details.get("quality_indicators", 0),
                content_details.get("b2b_relevance_score", 0),
                ads_analysis.get("total_entries", 0) > 0,
                ads_analysis.get("total_entries", 0),
                len(ads_analysis.get("premium_platforms", [])),
                ads_analysis.get("direct_deals", 0),
                self.config.get_threshold(),
                json.dumps(result.config_snapshot),
                json.dumps(result.scoring_breakdown),
            ),
        )

        cursor.execute(
            """
            UPDATE domains_analyzed SET
                score_model_version = ?, evidence_coverage = ?, reason_codes = ?
            WHERE domain = ?
        """,
            (
                result.model_version,
                result.evidence_coverage,
                json.dumps(list(result.reason_codes)),
                result.domain,
            ),
        )

        cursor.execute(
            """
            INSERT INTO assessment_events (
                domain, assessed_at, score_model_version, status, score,
                rejection_reason, reason_codes, evidence_coverage,
                evidence_snapshot, score_breakdown, config_snapshot
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                result.domain,
                result.analyzed_at,
                result.model_version,
                result.status,
                result.score,
                result.rejection_reason,
                json.dumps(list(result.reason_codes)),
                result.evidence_coverage,
                json.dumps({"content": content_details, "ads_txt": ads_analysis}),
                json.dumps(result.scoring_breakdown),
                json.dumps(result.config_snapshot),
            ),
        )

        conn.commit()
        conn.close()

        # If domain is approved, immediately save to live file
        if result.status == "approved":
            self._save_approved_domain_live(result.domain, result.score)

    async def run_optimized_discovery_pipeline(self, target_count: int = 30) -> Dict:
        """Run optimized discovery pipeline"""
        session_id = f"session_{int(time.time())}"

        print("🚀 OPTIMIZED DOMAIN DISCOVERY PIPELINE")
        print("=" * 50)
        print(f"Assessment limit: {target_count} reachable domains")
        print(f"Threshold: {self.config.get_threshold()}")
        print(f"Session ID: {session_id}")
        print()

        # Store session start
        self._start_session(session_id, target_count)

        try:
            # Step 1: Improved domain discovery
            discovered_domains = await self.improved_domain_discovery(target_count * 2)
            print(f"🧠 Discovered: {len(discovered_domains)} candidate domains")

            # Step 2: Enhanced validation
            validated_domains = await self.enhanced_validate_domains(discovered_domains)
            print(f"⚡ Validated: {len(validated_domains)} reachable domains")

            # Step 3: Enhanced analysis
            approved_results = []
            for i, domain in enumerate(validated_domains[:target_count], 1):
                result = await self.enhanced_scan_domain(domain, already_validated=True)
                if result and result.status == "approved":
                    approved_results.append(result)

                if i % 5 == 0:
                    print(
                        f"   Progress: {i}/{min(len(validated_domains), target_count)} analyzed, {len(approved_results)} approved"
                    )

            # Update session completion
            self._complete_session(
                session_id, discovered_domains, validated_domains, approved_results
            )

            # Final stats with safe division
            runtime = time.time() - self.session_stats["start_time"]

            # Safe rate calculations to prevent division by zero
            discovery_rate = (
                (len(validated_domains) / max(1, len(discovered_domains)) * 100)
                if discovered_domains
                else 0.0
            )
            approval_rate = (
                (len(approved_results) / max(1, len(validated_domains)) * 100)
                if validated_domains
                else 0.0
            )
            processing_rate = (
                (len(validated_domains) / max(0.1, runtime / 60))
                if runtime > 0
                else 0.0
            )

            print("\n📈 OPTIMIZED PIPELINE COMPLETE")
            print(f"   Discovery rate: {discovery_rate:.1f}%")
            print(f"   Approval rate: {approval_rate:.1f}% (of validated)")
            print(f"   Processing rate: {processing_rate:.1f} domains/minute")
            print(f"   New approvals: {len(approved_results)}")

            return {
                "session_id": session_id,
                "discovered": len(discovered_domains),
                "validated": len(validated_domains),
                "approved": len(approved_results),
                "discovery_rate": len(validated_domains) / len(discovered_domains) * 100
                if discovered_domains
                else 0,
                "approval_rate": len(approved_results) / len(validated_domains) * 100
                if validated_domains
                else 0,
                "runtime_minutes": runtime / 60,
            }

        finally:
            await self.close_session()

    def _start_session(self, session_id: str, target_count: int):
        """Record session start"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO analysis_sessions 
            (session_id, started_at, strategy, discovery_source, target_count, threshold_used, config_snapshot)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
            (
                session_id,
                datetime.now(),
                "flexible",
                "llm_improved",
                target_count,
                self.config.get_threshold(),
                json.dumps(self.config.get_config_snapshot()),
            ),
        )

        conn.commit()
        conn.close()

    def _complete_session(
        self,
        session_id: str,
        discovered: List[str],
        validated: List[str],
        approved: List,
    ):
        """Record session completion"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        validation_rate = len(validated) / len(discovered) if discovered else 0
        approval_rate = len(approved) / len(validated) if validated else 0

        cursor.execute(
            """
            UPDATE analysis_sessions SET
                completed_at = ?,
                domains_discovered = ?,
                domains_validated = ?,
                domains_approved = ?,
                validation_rate = ?,
                approval_rate = ?
            WHERE session_id = ?
        """,
            (
                datetime.now(),
                len(discovered),
                len(validated),
                len(approved),
                validation_rate,
                approval_rate,
                session_id,
            ),
        )

        conn.commit()
        conn.close()


# Pipeline runner function
async def run_optimized_discovery_pipeline(target_count: int = 30) -> Dict:
    """Run the optimized discovery pipeline"""
    scanner = OptimizedDomainScanner()
    return await scanner.run_optimized_discovery_pipeline(target_count)


async def main():
    """Test the optimized system"""
    result = await run_optimized_discovery_pipeline(target_count=20)
    print(f"\n🎉 Optimized pipeline result: {result}")


if __name__ == "__main__":
    print("🚀 Exploratory Domain Discovery Workbench")
    print("Features: versioned scoring, evidence tracking, and configurable discovery")
    print()

    asyncio.run(main())
