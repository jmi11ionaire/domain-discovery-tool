# Architecture Review: Domain Discovery Tool

## 1. Header

| Field | Value |
|-------|-------|
| Date | 2026-08-04 |
| Repository commit | `03fdb68f5f6976a07c1ea496f191330fe5d0719f` |
| Reviewer | `architect-review` |
| Scope | Active scanner, runners, configuration, analysis tools, utilities, and repository organization |
| Out of scope | Product intent, production behavior, DSP ownership, infrastructure not present in the repository, and the internal implementation of external services |

## 2. Provenance contract

`Location` and `Where evidenced` cite the commit above. Observed implementation facts are grounded by those citations. Forecasts about maintenance, scaling, or future change are reviewer judgments marked `[inferred]`. Recommendations are proposals, not descriptions of code that already exists.

## 3. Summary

| # | Severity | Module | Description | Detail |
|---|----------|--------|-------------|--------|
| F1 | Major | `domain_scanner.py` | One class owns discovery, I/O, policy, scoring, and persistence | [F1](#f1-one-class-owns-the-entire-pipeline) |
| F2 | Major | scoring and persistence | The score cannot be replayed or evaluated against independent quality labels | [F2](#f2-scoring-has-no-versioned-replay-or-independent-label-boundary) |
| F3 | Major | runner and analysis tools | The integrated command writes and reads different databases | [F3](#f3-the-integrated-analysis-path-is-not-integrated) |
| F4 | Minor | paths and configuration | Relative paths and duplicated defaults create hidden runtime coupling | [F4](#f4-runtime-paths-and-defaults-are-fragmented) |
| F5 | Minor | validation pipeline | Selected domains are validated twice and several settings are inert | [F5](#f5-pipeline-control-signals-do-not-match-runtime-behavior) |
| F6 | Note | repository layout | Runtime checkpoints dominate the tracked file tree | [F6](#f6-generated-checkpoints-obscure-the-active-system) |
| P1 | Positive | `ConfigManager` | Configuration parsing and merging have a narrow responsibility | [P1](#p1-configmanager-is-a-useful-local-boundary) |
| P2 | Positive | `ScanResult` | The result object is an explicit handoff contract | [P2](#p2-scanresult-makes-the-decision-output-explicit) |

## 4. Findings

### F1: One class owns the entire pipeline

- **Severity:** Major
- **Location:** `domain_scanner.py:154`
- **Where evidenced:**
  - `domain_scanner.py:190-289` creates and migrates persistence tables.
  - `domain_scanner.py:291-313` constructs the external LLM client.
  - `domain_scanner.py:398-543` prompts and parses candidate discovery.
  - `domain_scanner.py:722-878` performs network fetches and HTML extraction.
  - `domain_scanner.py:880-1003` implements classification and scoring policy.
  - `domain_scanner.py:1142-1295` persists assessments and session summaries.
- **Issue:** `OptimizedDomainScanner` does not have one job. It is a coordinator, HTTP client, parser, scoring policy, repository, configuration consumer, exporter, and reporter.
- **Impact:** A scoring experiment requires constructing database, validator, configuration, LLM, and filesystem behavior even when no I/O is relevant. Network, storage, and policy changes can affect the same class and make regression isolation expensive. `[inferred]`
- **Recommendation:** Keep a thin pipeline coordinator, but extract pure `InventoryQualityScorer`, `DomainNormalizer`, `AssessmentRepository`, and publisher-fetch client boundaries. Start with scoring because it can be made deterministic and unit-tested without changing the external workflow.

### F2: Scoring has no versioned replay or independent label boundary

- **Severity:** Major
- **Location:** `domain_scanner.py:948`
- **Where evidenced:**
  - `domain_scanner.py:948-1003` calculates the content score from configured and fixed bonuses.
  - `domain_scanner.py:1043-1091` derives status from the score, threshold, and risk veto.
  - `domain_scanner.py:1147-1183` replaces the current row and stores only a partial config snapshot.
  - `domain_scanner.py:343-359` excludes every previously analyzed domain from later discovery.
  - `analysis_tools/rejection_analysis.py:47-94` treats threshold-derived approvals and rejections as evidence about scoring quality.
  - `analysis_tools/domain_analysis.py:143-168` estimates threshold impact from those same generated statuses.
- **Issue:** The model produces both the score and the “approved” label used to judge the score. Assessments are overwritten rather than versioned, and the repository has no human label, outcome label, stable evaluation cohort, or score-model identifier.
- **Impact:** Raising approval rate can look like an improvement even if inventory quality falls. Weight and threshold changes cannot be compared on exactly the same evidence. A team discussion may converge on tuning arithmetic before agreeing on the quality construct being measured. `[inferred]`
- **Recommendation:** Treat the output as a heuristic ranking, assign a model version, store immutable assessment events, and add a small labeled evaluation CSV with reviewer decision, reason codes, and optional downstream outcomes. Report confusion-matrix and ranking metrics by model version before changing the operating threshold.

### F3: The integrated analysis path is not integrated

- **Severity:** Major
- **Location:** `run_discovery_and_analysis.py:42`
- **Where evidenced:**
  - `run_discovery_and_analysis.py:42-70` runs discovery against `domain_discovery.db` and immediately calls rejection analysis.
  - `domain_scanner.py:157-164` defaults the active scanner to `domain_discovery.db`.
  - `analysis_tools/rejection_analysis.py:13-27` opens `fixed_domain_discovery.db`.
  - `analysis_tools/domain_analysis.py:18-27` also defaults to `fixed_domain_discovery.db`.
  - `analysis_tools/domain_analysis.py:93-168` labels threshold 40 as current, while `config/scanner_config.yaml:4-13` configures 35.
- **Issue:** The advertised end-to-end command produces one dataset and analyzes another. The analysis layer also hardcodes a stale threshold.
- **Impact:** On a clean checkout, SQLite can create an empty wrong-name database and the query then fails because the schema is absent. On an old workstation, reports can silently describe stale results. Team reviewers may see charts that do not correspond to the just-run model. `[inferred]`
- **Recommendation:** Define one path/config object and pass the active database path and threshold into every analyzer and exporter. Fail fast when the expected schema or model version is absent.

### F4: Runtime paths and defaults are fragmented

- **Severity:** Minor
- **Location:** `domain_scanner.py:74`
- **Where evidenced:**
  - `domain_scanner.py:74-152` mixes in-code defaults with a relative YAML path.
  - `domain_scanner.py:319-341` reads seed files relative to the working directory.
  - `domain_scanner.py:561-574` looks for `existing_domains.txt`, while the active loader uses `docs/existing_domains.txt`.
  - `continuous_discovery_service.py:67-77` counts a separate consolidated text file as its completion source.
  - `utilities/export_discovered_domains.py:74-86` refers to a root `existing_domains.txt` that is not tracked.
- **Issue:** There is no canonical application root, state directory, database path, or domain-list contract.
- **Impact:** Running from another directory or invoking a utility independently can produce missing inputs, new empty databases, or counts that disagree. `[inferred]`
- **Recommendation:** Resolve paths from an explicit project/state directory, centralize them in one runtime configuration object, and name each file by role: seed, candidate, assessment, review label, or export.

### F5: Pipeline control signals do not match runtime behavior

- **Severity:** Minor
- **Location:** `domain_scanner.py:1192`
- **Where evidenced:**
  - `domain_scanner.py:1207-1223` batch-validates candidates, then sends each selected domain to `enhanced_scan_domain`.
  - `domain_scanner.py:1016-1034` validates the selected domain again.
  - `domain_scanner.py:663-680` reads a timeout override but never applies it; `original_timeout` is assigned and unused.
  - `config/scanner_config.yaml:56-63` declares parallel pipelines and high-throughput scoring that the active scanner never reads.
  - `domain_scanner.py:1217-1223` analyzes at most `target_count` validated domains rather than continuing until it has `target_count` approvals.
- **Issue:** Configuration names and target semantics imply behavior that the pipeline does not implement.
- **Impact:** Performance tuning and run planning are unreliable. Operators can believe they requested an approval target or a five-second validation timeout when neither is enforced as described. `[inferred]`
- **Recommendation:** Define the pipeline contract in types and CLI help, remove inert settings, pass validated evidence forward to avoid a second request, and distinguish `candidate_limit`, `assessment_limit`, and `approval_target`.

### F6: Generated checkpoints obscure the active system

- **Severity:** Note
- **Location:** `continuous_discovery_service.py:125`
- **Where evidenced:**
  - `continuous_discovery_service.py:125-143` creates a timestamped file for every checkpoint.
  - `continuous_discovery_service.py:193-195` writes a checkpoint after every batch by default.
  - `archives/continuous_progress_1748926883.txt:1-5` is one of 708 tracked checkpoint files present at the reviewed commit.
- **Issue:** High-volume runtime state is committed beside source and archival code.
- **Impact:** Review, search, and onboarding spend attention on generated evidence that is not part of the active design. `[inferred]`
- **Recommendation:** Stop tracking new checkpoints, use one ignored state directory or a bounded run log, and preserve only intentionally selected benchmark fixtures or reports.

## 5. Positive Examples

### P1: `ConfigManager` is a useful local boundary

- **Severity:** Positive
- **Location:** `domain_scanner.py:71`
- **Where evidenced:**
  - `domain_scanner.py:78-123` loads defaults and safely parses the optional YAML file.
  - `domain_scanner.py:125-131` performs the recursive merge in one place.
  - `domain_scanner.py:141-152` exposes threshold and snapshot accessors.
- **Issue:** The class has one coherent job: manage scanner configuration.
- **Impact:** Scoring configuration is already separated enough to evolve toward validation and typed settings without changing callers. `[inferred]`
- **Recommendation:** Preserve this boundary. Add schema validation and complete, stable snapshots rather than moving configuration logic back into the scanner.

### P2: `ScanResult` makes the decision output explicit

- **Severity:** Positive
- **Location:** `domain_scanner.py:52`
- **Where evidenced:**
  - `domain_scanner.py:52-69` defines domain, status, score, rejection reason, breakdown, timing, source, and config snapshot.
  - `domain_scanner.py:1093-1107` constructs the result before persistence.
- **Issue:** The assessment handoff is represented as a named data contract rather than a positional tuple.
- **Impact:** A pure scorer or repository layer can accept a structured result without forcing an all-at-once rewrite. `[inferred]`
- **Recommendation:** Copy this shape for input evidence and scoring output, then add score-model version, evidence coverage, and reason codes.

## 6. Calibration

- **Major:** actively makes future change risky or expensive and should be scheduled.
- **Minor:** a clarity or maintainability cost best handled with related work.
- **Note:** useful context that is not independently urgent.
- **Positive:** a local shape worth preserving and copying.

Grounded facts cite commit `03fdb68f5f6976a07c1ea496f191330fe5d0719f`; forecasts are tagged `[inferred]`. This review did not validate product-market fit, score efficacy on live inventory, external taxonomy correctness, production deployment, or operational ownership. No code changes were made by the architecture-review phase.

## 7. Next-Action Checklist for the Maintainer

- [ ] Decide and document the independent definition of “inventory quality” for the first team evaluation cohort.
- [ ] Approve extracting a pure, versioned scorer and domain-boundary validator from `OptimizedDomainScanner` (F1, F2).
- [ ] Choose an immutable assessment-event schema and a small reviewer-label format (F2).
- [ ] Unify database, threshold, and file paths before trusting the integrated analysis command (F3, F4).
- [ ] Clarify target semantics and remove inert turbo settings (F5).
- [ ] Decide whether historical progress files should remain in git or move to an ignored state/archive location (F6).
