# Audit Remediation Ledger

## Provenance

| Field | Value |
|-------|-------|
| Audit baseline | `03fdb68f5f6976a07c1ea496f191330fe5d0719f` |
| Audit package | `5ca7667` |
| Hardening implementation | `1f52480` |
| Date | 2026-08-04 |

This ledger maps the point-in-time architecture and security findings to the first hardening pass. It does not revise the original reviews. “Fixed” means the cited implementation defect was addressed in the active path. It does not mean the heuristic has been validated as an inventory-quality model.

## Architecture findings

| Finding | Status | Remediation | Remaining work |
|---------|--------|-------------|----------------|
| F1, scanner owns the whole pipeline | Partial | Extracted pure scoring into `inventory_quality.py`, domain and network policy into `domain_utils.py`, and HTTP boundary behavior into `utilities/safe_http.py`. | `OptimizedDomainScanner` still owns orchestration, feature extraction, persistence, and reporting. An assessment repository and explicit evidence model remain useful extractions. |
| F2, no versioned or independent evaluation | Substantially addressed | Added `inventory-quality-v2`, component breakdowns, reason codes, evidence coverage, append-only `assessment_events`, independent reviewer-label CSV, and confusion-matrix evaluation. Direct cohorts can be reassessed under the current version. | No labeled cohort ships with the repository. There is no downstream outcome join, ranking metric, inter-reviewer agreement report, or automatic replay CLI yet. |
| F3, analyzer reads a different database and threshold | Fixed | The integrated runner and active analysis tools use the rooted `domain_discovery.db` and pass the configured threshold explicitly. Pass rate is described as a model output, not proof of quality. | Old databases and historical reports remain as evidence only. |
| F4, fragmented paths and defaults | Partial | Active database, config, seed, service, export, and state paths are rooted from the repository. Configuration snapshots now include scoring and category policy. | A typed runtime settings object and externally selectable state directory would further reduce local-workstation coupling. |
| F5, control signals do not match behavior | Fixed | Batch validation evidence is passed forward, the CLI names an assessment limit, the continuous target counts the union of baseline and new approvals, and unsupported or unused category controls fail or were removed. | Approval-target semantics are intentionally not implemented. Runs stop after the assessment limit. |
| F6, tracked checkpoint volume | Prevented going forward | New runs overwrite one ignored `.state/continuous_progress.json`; generated export patterns are ignored. | The 708 historical checkpoint files remain tracked to avoid an unrelated destructive cleanup. A separate archival decision is still needed. |

## Security findings

| Finding | Status | Remediation | Remaining work |
|---------|--------|-------------|----------------|
| S1, TLS verification disabled | Fixed | Removed insecure Anthropic and publisher-client TLS overrides. Default certificate and hostname verification now applies. | A live Anthropic request was not run because verification did not use a real API key. |
| S2, no public-network boundary | Fixed | Canonical domain parsing rejects URL-shaped candidates and IP literals. A custom resolver rejects mixed or non-global DNS answers, and every redirect destination is checked before connection. | The policy is intentionally fail-closed and may reject unusual but legitimate DNS configurations. That tradeoff should stay explicit. |
| S3, unbounded response bodies | Fixed | Homepage and `ads.txt` bodies have configurable decompressed byte limits. Homepage content types are checked, and oversized responses become structured evidence errors. | HTML parsing remains in-process, so a future untrusted-at-scale deployment may warrant process isolation and stricter parser budgets. |
| S4, inconsistent dependencies | Partial | Consolidated one exact-version manifest, made the AI manifest include it, documented Python 3.11+, and added CI for compilation, tests, and critical lint rules. | The environment is not hash-locked, and no scheduled vulnerability audit is configured. |

## Inventory-quality corrections beyond the review

- The score is documented as a heuristic ranking and triage aid, not a probability or admission decision.
- Risk vetoes, evidence sufficiency, and score threshold are evaluated separately.
- Keyword matches use word and phrase boundaries.
- Empty or malformed `ads.txt` files no longer earn the presence bonus.
- Duplicate premium-platform entries no longer multiply the bonus.
- Missing evidence is represented as fetch status and coverage, not silently converted into low-quality evidence.
- Configuration rejects unsupported category labels and unsafe threshold or network limits.

## Verification performed

- Installed the exact dependency manifest into a clean Python 3.11 virtual environment.
- Ran `python -m compileall` over active Python modules, utilities, analysis tools, and tests.
- Ran 18 offline unit tests covering normalization, private-address rejection, risk boundaries, scoring, `ads.txt` parsing, configuration, immutable persistence, and independent evaluation.
- Ran the repository's CI lint command locally with Ruff 0.16.1.
- Reached `https://example.com` through the public-network-only resolver with certificate verification enabled.
- Confirmed the metadata-service target `169.254.169.254` is rejected before a request.
- Ran `git diff --check` before both commits.

## Recommended team-review sequence

1. Agree on the discovery-stage definition of inventory quality and what the score is allowed to decide.
2. Label one stratified cohort without exposing model scores to reviewers when practical.
3. Review false positives, false negatives, risk-veto disagreements, and missing-evidence cases by reason code.
4. Add DSP evidence only when its provenance and decision role are clear, for example seller authorization, IVT, viewability, supply-path duplication, scale, cost, or outcome signals.
5. Compare a new model version on the same cohort before changing the operating threshold.
