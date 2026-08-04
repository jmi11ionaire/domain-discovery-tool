# Domain Discovery Tool

An exploratory workbench for finding publisher domains and organizing evidence for inventory-quality review.

The tool is useful for candidate discovery, scoring experiments, and reviewer calibration. It is **not** a production inventory-admission control. Its score is a versioned heuristic ranking, not a probability of quality, and it does not yet use auction, traffic, IVT, viewability, supply-path, or outcome data.

## What changed in the 2026 audit

The original build had a sound high-level funnel but weak evidence boundaries. It generated candidates, checked reachability, fetched page and `ads.txt` signals, then applied one configurable score. The audit found that the model's own threshold-generated status was being used as evidence that the model worked.

The hardening pass keeps the discovery workflow and adds:

- certificate and hostname verification for Anthropic and publisher requests;
- public-network-only DNS and redirect enforcement;
- bounded homepage and `ads.txt` response bodies;
- canonical domain normalization;
- a pure scoring module with model version, component breakdown, reason codes, and evidence coverage;
- append-only `assessment_events` for model comparison and future evidence replay;
- an independent reviewer-label schema and confusion-matrix evaluator;
- offline regression tests;
- one active database and threshold path for the integrated analyzer.

The point-in-time audit package is in [architecture.md](architecture.md), [architecture review](docs/reviews/2026-08-04-architect-review.md), [security review](docs/reviews/2026-08-04-security-review.md), and [ADRs](docs/adr/README.md). Those artifacts intentionally cite the pre-hardening commit so the findings remain reproducible. The [remediation ledger](docs/reviews/2026-08-04-remediation.md) maps each finding to this hardening pass and its remaining work.

## Current pipeline

1. **Discover candidates.** Anthropic proposes less-obvious domains when `ANTHROPIC_API_KEY` is set. A local fallback list is available.
2. **Normalize and validate.** Candidate strings become canonical hostnames. DNS answers and redirects must remain on globally routable addresses.
3. **Collect evidence.** The scanner fetches a bounded homepage and `ads.txt` file over authenticated TLS.
4. **Score.** `inventory-quality-v2` combines content, category-fit, ad-slot, and monetization signals. Configured risk categories remain hard vetoes.
5. **Persist.** SQLite stores a current domain view plus immutable versioned assessment events.
6. **Evaluate.** Human review labels are joined to model decisions to calculate precision, recall, specificity, and accuracy.

See [Inventory Quality Model](docs/INVENTORY_QUALITY_MODEL.md) for the exact decision and evaluation contract.

## Quick start

Use Python 3.11 or newer in a dedicated virtual environment with the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Anthropic discovery is optional:

```bash
export ANTHROPIC_API_KEY="your-key"
# Optional when testing a replacement for the configured model:
export ANTHROPIC_MODEL="current-supported-model-id"
python run_discovery_and_analysis.py 20
```

Run the offline regression suite before changing scoring or boundary behavior:

```bash
python -m unittest discover -s tests -v
```

No live crawl or API key is required for the tests.

## Independent quality evaluation

The model's approval rate is not an accuracy metric. Use independent reviewer labels:

1. Copy [examples/inventory_quality_labels.csv](examples/inventory_quality_labels.csv).
2. Add one row per reviewed domain. `review_label` must be `approve`, `reject`, or `review`.
3. Keep the review decision independent of the model score when practical.
4. Evaluate one explicit model version:

```bash
python analysis_tools/evaluate_quality_model.py path/to/labels.csv \
  --model-version inventory-quality-v2
```

The evaluator reports missing assessments and excludes `review` rows from binary metrics. A useful first team exercise is a stratified set of high, low, and near-threshold domains, reviewed with reason codes before anyone tunes the threshold.

## Active files

| Path | Responsibility |
|------|----------------|
| `domain_scanner.py` | Pipeline orchestration, evidence collection, SQLite persistence |
| `domain_utils.py` | Canonical domain and public-network boundary |
| `inventory_quality.py` | Pure, versioned scoring and decision policy |
| `utilities/safe_http.py` | TLS-authenticated requests, checked redirects, bounded reads |
| `analysis_tools/evaluate_quality_model.py` | Independent label evaluation |
| `analysis_tools/rejection_analysis.py` | Descriptive run and threshold analysis |
| `config/scanner_config.yaml` | Runtime, scoring, category, and risk configuration |
| `tests/` | Offline boundary, scoring, and evaluation regression tests |

`legacy_scanners/`, `archives/`, and most documents under `results/` are historical evidence. They are not active entry points.

## Outputs and local state

- `domain_discovery.db` is the active SQLite store and is ignored by git.
- `service_discovered_domains.txt` is the line-oriented approval export used by the continuous workflow.
- `.state/continuous_progress.json` is the latest continuous-run checkpoint and is ignored by git.
- Generated charts remain under `analysis/` when the analysis command runs.

## Boundaries to discuss with the team

The next useful decisions are product and measurement decisions, not more weight tuning:

- What does “inventory quality” mean for this discovery stage?
- Which signals are gates, ranking inputs, reviewer context, or downstream outcomes?
- Which brand-suitability topics should be a hard veto versus a review reason?
- What false-positive cost is acceptable for discovery, where recall may matter more than admission precision?
- Which later signals, such as `sellers.json`, supply-path duplication, IVT, viewability, or spend outcomes, can become independent labels?

Until those questions are answered with a labeled cohort, treat the score as a triage aid.
