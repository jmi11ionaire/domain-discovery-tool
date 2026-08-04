<!-- provenance: begin -->
| Field | Value |
|-------|-------|
| Repository | `https://github.com/jmi11ionaire/domain-discovery-tool.git` |
| Ref | `master` |
| Commit | `03fdb68f5f6976a07c1ea496f191330fe5d0719f` |
| Generated (UTC) | `2026-08-04T21:25:00Z` |
| Skill | `breadcrumb-arc42` v`2026-05-04` |
| Evidence roots | `domain_scanner.py`, `continuous_discovery_service.py`, `run_discovery_and_analysis.py`, `utilities/`, `analysis_tools/`, `config/`, `docs/`, `requirements*.txt` |
<!-- provenance: end -->

> **Snapshot:** Generated from the repository at the commit above. Not reviewed product or customer documentation unless explicitly promoted.

# 1. Introduction and Goals

## 1.1 Purpose

The repository is a local Python tool for finding web domains that may represent useful publisher inventory, checking whether those domains are reachable, collecting content and `ads.txt` signals, and assigning a heuristic approval score. Its primary entry point runs discovery and then attempts a rejection analysis (`run_discovery_and_analysis.py:30-85`). A second entry point repeats discovery batches until a configured count is reached (`continuous_discovery_service.py:146-217`).

The active pipeline is oriented toward exploratory discovery, not production inventory admission. The repository calls itself production ready (`domain_scanner.py:3-4`; `docs/README.md:3`), but no deployment definition, automated test suite, CI workflow, service interface, or independently labeled quality evaluation set was found at this commit.

## 1.2 Observed goals

1. Generate candidate publisher domains, optionally using Anthropic (`domain_scanner.py:291-313`, `domain_scanner.py:398-543`).
2. Avoid repeated work by loading existing and previously analyzed domains (`domain_scanner.py:315-359`).
3. Validate candidate reachability before deeper analysis (`domain_scanner.py:659-701`; `utilities/robust_domain_validator.py:116-147`).
4. Combine page-content, category, risk, advertising, and `ads.txt` signals into an explainable score breakdown (`domain_scanner.py:786-1003`, `domain_scanner.py:1043-1059`).
5. Persist results and batch metrics locally for later analysis (`domain_scanner.py:190-289`, `domain_scanner.py:1142-1190`).

## 1.3 Stakeholders and audience

- **Operator:** runs the CLI locally and supplies an optional Anthropic API key.
- **Inventory-quality reviewer:** inspects approved, rejected, and borderline domains.
- **Engineer or analyst:** changes scoring configuration and analysis logic.

No repository evidence identifies formal ownership, approval authority, or downstream production consumers.

# 2. Architecture Constraints

| Constraint | Evidence | Consequence |
|------------|----------|-------------|
| Python CLI and local files | `run_discovery_and_analysis.py:30-92`; `continuous_discovery_service.py:253-289` | Execution depends on the current working directory and local filesystem. |
| SQLite working store | `domain_scanner.py:190-289` | Simple local operation, but concurrent writers and shared/team use are not designed. |
| Optional Anthropic candidate generation | `domain_scanner.py:291-313` | The pipeline falls back to a hardcoded list when the client is unavailable. |
| Live public-web probing | `domain_scanner.py:722-878`; `utilities/robust_domain_validator.py:80-147` | Results vary with DNS, redirects, TLS, bot defenses, and page changes. |
| Configuration in YAML | `domain_scanner.py:71-152`; `config/scanner_config.yaml:1-126` | Scoring weights are editable without code changes, but schema validation is absent. |
| No deployment artifacts | repository root at this commit | Runtime topology beyond a local process is unknown. |
| No automated tests or CI | repository root at this commit | Scoring and parser changes lack a repeatable regression gate. |

# 3. Context and Scope

```mermaid
flowchart LR
    Operator["Operator or inventory-quality analyst"]
    Tool["Domain discovery CLI"]
    LLM["Anthropic Messages API"]
    DNS["DNS resolvers"]
    Web["Publisher websites and ads.txt"]
    Files["Local seed and export files"]
    DB[("Local SQLite database")]

    Operator -->|"target count and configuration"| Tool
    Tool -->|"candidate prompt, optional"| LLM
    LLM -->|"candidate domain text"| Tool
    Tool -->|"resolve and fetch"| DNS
    Tool -->|"HTTPS or HTTP requests"| Web
    Files -->|"existing and approved domains"| Tool
    Tool -->|"analysis results and metrics"| DB
    Tool -->|"approved domains and reports"| Files
```

## 3.1 In scope

- Candidate generation and fallback selection.
- Domain reachability checks.
- Publisher homepage and `ads.txt` retrieval.
- Heuristic content, category, brand-risk, and monetization scoring.
- Local persistence, exports, and analysis.

## 3.2 Out of scope or not evidenced

- Auction-level bidstream or impression-quality data.
- Supply-path, seller, reseller, or ads.txt authorization verification beyond line counting.
- Traffic, viewability, fraud, MFA, IVT, outcomes, or cost data.
- Production admission controls, account permissions, or multi-user access.
- A versioned human-labeled evaluation set.

# 4. Solution Strategy

The active design uses a three-stage funnel:

1. **Discover:** ask an LLM for less-obvious publisher domains or use a hardcoded fallback list (`domain_scanner.py:398-543`, `domain_scanner.py:616-643`).
2. **Validate:** perform DNS and HTTP reachability checks in batches (`utilities/robust_domain_validator.py:80-149`).
3. **Assess:** fetch the homepage and `ads.txt`, extract heuristic signals, compute a score, apply a risk veto and threshold, then persist the current result (`domain_scanner.py:722-1003`, `domain_scanner.py:1005-1190`).

This shape correctly keeps probabilistic candidate generation upstream of deterministic approval logic. The deterministic logic is still heuristic: no repository evidence ties its weights or threshold to independent labels or downstream inventory outcomes.

# 5. Building Block View

```mermaid
flowchart TB
    Runner["run_discovery_and_analysis.py\nCLI orchestration"]
    Continuous["continuous_discovery_service.py\nrepeated batch orchestration"]
    Scanner["OptimizedDomainScanner\ndiscovery, fetch, score, persist"]
    Config["ConfigManager\nYAML defaults and snapshots"]
    Validator["RobustDomainValidator\nDNS and reachability"]
    Analyzer["analysis_tools\nSQLite reports and charts"]
    Utils["utilities\nexports and diagnostics"]
    SQLite[("domain_discovery.db")]
    DomainFiles["existing and discovered domain files"]

    Runner --> Scanner
    Runner --> Analyzer
    Continuous --> Scanner
    Scanner --> Config
    Scanner --> Validator
    Scanner --> SQLite
    Scanner --> DomainFiles
    Analyzer --> SQLite
    Utils --> SQLite
    Utils --> DomainFiles
```

## 5.1 Active orchestration

`run_discovery_and_analysis.py` parses a target count, runs one discovery pipeline, and then imports the rejection analyzer (`run_discovery_and_analysis.py:30-85`). The continuous service loops over the same pipeline and writes a new progress checkpoint per batch (`continuous_discovery_service.py:125-217`).

## 5.2 Scanner and configuration

`OptimizedDomainScanner` owns configuration, database setup, candidate generation, network sessions, content extraction, category detection, risk detection, scoring, persistence, and session reporting (`domain_scanner.py:154-289`, `domain_scanner.py:291-1313`). This broad ownership is the main separation-of-concerns hotspot.

`ConfigManager` is a narrower building block. It safely parses YAML, merges defaults, and exposes a limited snapshot (`domain_scanner.py:71-152`).

## 5.3 Reachability validator

`RobustDomainValidator` applies a hostname regex, DNS resolution, and HTTP `HEAD` requests over HTTPS and HTTP (`utilities/robust_domain_validator.py:80-147`). Batch methods add concurrency and timeout handling (`utilities/robust_domain_validator.py:149-240`).

## 5.4 Analysis and utility modules

The intended analysis path is not aligned with the active database. The runner announces `domain_discovery.db` (`run_discovery_and_analysis.py:42-45`), while rejection analysis opens `fixed_domain_discovery.db` (`analysis_tools/rejection_analysis.py:13-27`). Other analysis tools and some exports use the same stale database name (`analysis_tools/domain_analysis.py:15-27`; `utilities/export_domains.py:9-14`).

# 6. Runtime View

## 6.1 Single discovery batch

```mermaid
sequenceDiagram
    actor Operator
    participant Runner as "CLI runner"
    participant Scanner as "OptimizedDomainScanner"
    participant LLM as "Anthropic API"
    participant Validator as "Domain validator"
    participant Site as "Publisher site"
    participant DB as "SQLite"

    Operator->>Runner: target count
    Runner->>Scanner: run pipeline
    Scanner->>DB: create session
    opt Anthropic configured
        Scanner->>LLM: request candidate domains
        LLM-->>Scanner: text lines
    end
    Scanner->>Validator: batch validate candidates
    loop each selected reachable candidate
        Scanner->>Validator: validate again
        Scanner->>Site: GET homepage
        Scanner->>Site: GET /ads.txt
        Scanner->>Scanner: extract and score signals
        Scanner->>DB: replace current domain result
        opt approved
            Scanner->>Scanner: append to service_discovered_domains.txt
        end
    end
    Scanner->>DB: complete session
    Scanner-->>Runner: counts and rates
```

The pipeline validates domains in a batch and then calls `enhanced_scan_domain`, which validates each selected domain again (`domain_scanner.py:1207-1223`; `domain_scanner.py:1016-1034`).

## 6.2 Decision flow

The content score adds fixed bonuses for meaningful text, ad slots, keyword indicators, B2B terms, professional terms, and selected hardcoded category matches (`domain_scanner.py:948-995`). A risk keyword match applies a penalty and later causes immediate rejection (`domain_scanner.py:996-1003`, `domain_scanner.py:1061-1091`). Otherwise the final weighted score is compared with the configured threshold.

# 7. Deployment View

```mermaid
flowchart TB
    subgraph Workstation["Operator workstation"]
        Python["Python process"]
        Config["config/scanner_config.yaml"]
        DB[("domain_discovery.db")]
        LocalFiles["domain lists, reports, checkpoints"]
        Python --> Config
        Python --> DB
        Python --> LocalFiles
    end

    Python -->|"HTTPS API call"| Anthropic["Anthropic service"]
    Python -->|"DNS, HTTPS, HTTP"| Internet["Publisher domains"]
```

No Dockerfile, package metadata, CI workflow, scheduler definition, or hosted service configuration was found. The continuous runner is a local long-running process with signal handlers (`continuous_discovery_service.py:21-43`, `continuous_discovery_service.py:62-65`).

# 8. Cross-Cutting Concepts

## 8.1 Configuration

Defaults exist in code and are deep-merged with YAML (`domain_scanner.py:78-131`). Environment-specific blocks exist in YAML, but no code selects or applies an environment block (`config/scanner_config.yaml:110-126`). Several turbo settings are declared but do not affect behavior as named, including `parallel_pipelines` and `high_throughput_scoring` (`config/scanner_config.yaml:56-63`).

## 8.2 Persistence and provenance

The database stores a single current row per domain using `INSERT OR REPLACE`, an incremented analysis count, a partial configuration snapshot, and score breakdown JSON (`domain_scanner.py:1142-1183`). It does not preserve each assessment as an immutable row, store a scoring-model version, or record human labels. Previously analyzed domains are loaded into the exclusion set regardless of status or model age (`domain_scanner.py:343-359`).

## 8.3 Error handling and observability

Network and runtime warnings are globally suppressed (`domain_scanner.py:33-50`; `utilities/robust_domain_validator.py:15-34`). Content analysis swallows every exception and returns default zero-valued signals (`domain_scanner.py:802-878`). This reduces terminal noise but makes fetch failure indistinguishable from genuinely low-quality content in the returned details.

## 8.4 Security boundaries

API keys are read from environment variables (`domain_scanner.py:299-307`), YAML is parsed with `safe_load` (`domain_scanner.py:110-115`), and SQL values use bound parameters (`domain_scanner.py:1147-1183`). However, TLS verification is disabled for both publisher fetches and the active Anthropic client (`domain_scanner.py:305-310`, `domain_scanner.py:361-388`; `utilities/robust_domain_validator.py:43-68`). Domain fetches follow redirects without checking resolved addresses against private or reserved networks (`utilities/robust_domain_validator.py:80-124`; `domain_scanner.py:805-807`).

## 8.5 Scoring semantics

The stored score blends content quality, topical fit, observed ad markup, and monetization partners into one number. It is therefore a ranking heuristic, not a calibrated probability. The existing analysis computes approval and threshold recommendations from statuses produced by the same threshold (`analysis_tools/rejection_analysis.py:31-94`; `analysis_tools/domain_analysis.py:143-168`), so it cannot independently establish precision, recall, or business lift.

# 9. Architecture Decisions

## 9.1 Separate generative discovery from deterministic screening

The LLM proposes candidates, while local code performs reachability checks and produces the approval decision (`domain_scanner.py:398-543`, `domain_scanner.py:1005-1116`). See [ADR 0001](docs/adr/0001-separate-candidate-generation-from-screening.md).

## 9.2 Use SQLite as local working state and flat files for exchange

The active scanner stores current results and sessions in SQLite, reads seed domains from text files, and appends approvals to a text file (`domain_scanner.py:190-289`, `domain_scanner.py:315-359`, `domain_scanner.py:1133-1190`). See [ADR 0002](docs/adr/0002-use-sqlite-and-flat-files-for-local-state.md).

## 9.3 Externalize heuristic weights and apply a hard risk veto

Weights and thresholds live in YAML, while code combines the signals and rejects any detected configured risk keyword regardless of final score (`config/scanner_config.yaml:4-13`, `config/scanner_config.yaml:65-108`; `domain_scanner.py:948-1003`, `domain_scanner.py:1061-1091`). See [ADR 0003](docs/adr/0003-configure-heuristic-scoring-with-risk-veto.md).

## 9.4 Probe domains asynchronously with bounded client sessions

Reachability checks use asynchronous tasks, semaphores, connection limits, and batch timeouts (`utilities/robust_domain_validator.py:43-68`, `utilities/robust_domain_validator.py:149-240`). See [ADR 0004](docs/adr/0004-use-bounded-asynchronous-domain-probing.md).

# 10. Quality Requirements

| Quality | Repository evidence | Current assessment |
|---------|---------------------|--------------------|
| Explainability | Score breakdown JSON and rejection reasons (`domain_scanner.py:1043-1103`) | Partial. Component inputs are stored, but model version and full category/risk details are not first-class columns. |
| Discovery throughput | Configured concurrency and turbo settings (`config/scanner_config.yaml:46-63`) | Configuration intent exists; no reproducible benchmark or load test was found. |
| Repeatability | Config snapshot stored per result (`domain_scanner.py:1147-1183`) | Partial. Snapshot omits several weights and adds a timestamp, and previous assessments are overwritten. |
| Correctness | Compile check passes at this commit | No automated behavior tests or labeled evaluation set was found. |
| Resilience | Timeouts, fallback discovery, and broad exception handling (`domain_scanner.py:516-523`, `utilities/robust_domain_validator.py:93-147`) | Network failures do not usually crash the batch, but failure causes are mostly hidden. |
| Security | Environment-based API key and parameterized SQL | Material TLS and outbound-fetch boundary gaps remain. |

No latency, availability, precision, recall, or inventory-quality target is established by authoritative repository evidence.

# 11. Risks and Technical Debt

| Location | Item | Impact |
|----------|------|--------|
| `domain_scanner.py:291-310`, `domain_scanner.py:361-388`; `utilities/robust_domain_validator.py:43-68` | TLS certificate and hostname verification are disabled. | A network attacker can alter model responses, pages, redirects, or `ads.txt` evidence used for decisions. |
| `utilities/robust_domain_validator.py:80-124`; `domain_scanner.py:591-604` | Outbound requests do not reject private, loopback, link-local, or reserved addresses, including redirects. | A supplied or attacker-controlled domain can make the local process probe internal services. |
| `domain_scanner.py:948-1091`; `analysis_tools/rejection_analysis.py:31-94` | Scoring is evaluated against its own threshold-generated labels. | Threshold changes may increase approvals without demonstrating better inventory quality. |
| `domain_scanner.py:343-359`, `domain_scanner.py:1142-1183` | Results are overwritten and all previously analyzed domains are excluded from future runs. | Weight changes cannot be replayed or compared on the same cohort, and stale failures are permanent unless state is manually removed. |
| `domain_scanner.py:917-945` | Risk detection uses unbounded substring presence and a single hit triggers a hard veto. | Common words, article coverage, or substrings can create false positives without context or frequency evidence. |
| `run_discovery_and_analysis.py:42-70`; `analysis_tools/rejection_analysis.py:13-27` | Integrated discovery and analysis use different database filenames. | The advertised end-to-end command analyzes stale data or fails on a new empty database. |
| `domain_scanner.py:33-50`, `domain_scanner.py:802-878` | Global warning suppression and silent exception swallowing hide fetch failures. | Operators cannot distinguish missing evidence from negative evidence, weakening score trust. |
| `domain_scanner.py:1207-1223`, `domain_scanner.py:1016-1034` | Reachability is checked twice for selected domains. | Adds latency and network load and can yield inconsistent results between phases. |
| `continuous_discovery_service.py:125-143` | Every batch writes a new timestamped checkpoint; 708 tracked files currently exist under `archives/`. | The repository is noisy and runtime artifacts obscure active source and review history. |
| `requirements.txt:1-49`; `requirements_ai.txt:1-27` | Dependency files conflict, duplicate packages, and list standard-library modules as installable dependencies. | Reproducing the environment is unreliable; security and compatibility updates lack a controlled baseline. |
| `analysis_tools/domain_analysis.py:18-27`, `analysis_tools/domain_analysis.py:93-168` | Analysis defaults to a stale database and hardcodes threshold 40 while active config uses 35. | Charts and recommendations can contradict the active scanner. |

# 12. Glossary

| Term | Meaning in this repository |
|------|----------------------------|
| DSP | Demand-side platform. The repository does not define a specific downstream DSP integration. |
| Inventory quality | A broad theme inferred from the signals being collected. The repository does not provide an authoritative metric definition. |
| `ads.txt` | Publisher-hosted authorized digital seller declarations. This tool counts syntactically shaped entries and named platforms; it does not validate seller authorization chains. |
| Approval | A local status assigned when the heuristic score meets the configured threshold and no risk keyword veto fires. |
| B2B relevance | Keyword-frequency-derived score from configured business terms (`domain_scanner.py:845-848`). |
| IAB category | A hardcoded keyword-to-ID mapping described by the code as IAB (`domain_scanner.py:880-915`). No taxonomy version is recorded. |
| Premium platform | A hardcoded seller-domain allowlist used to add score bonuses (`domain_scanner.py:172-179`). The business meaning of “premium” is not evidenced. |
| Validation rate | In the pipeline, the fraction of discovered candidate strings that pass DNS and HTTP reachability checks. |
| Approval rate | The fraction of validated candidates that pass the tool's own heuristic decision rule. It is not independently measured quality precision. |
| Turbo mode | YAML and code paths that increase requested candidates and validation concurrency. Production capacity is not evidenced. |

## Known generation limits

- This is a static repository review at commit `03fdb68f5f6976a07c1ea496f191330fe5d0719f`. No live Anthropic call or broad crawl was run.
- Generated images, historical reports, and all 708 progress files were inventoried but not read individually.
- Legacy and archived scanners were searched for security patterns and database references, but the detailed architecture centers on the active entry points named above.
- No dependency CVE scan, live DNS behavior test, or production outcome validation was performed.
- The Mermaid diagrams assume a renderer with standard Mermaid support.

## Calibration appendix

- **Single-process exploratory data tools:** distinguish local working state from a durable system of record, especially when one row is overwritten per entity.
- **Heuristic scoring systems:** a threshold-generated status is not an independent label. Version the model and preserve a replayable judgment set before treating approval rate as quality evidence.
- **Generated runtime artifacts:** keep them outside the tracked source tree or consolidate them into a bounded, append-only run log.
