# Inventory Quality Model

## Status and intent

`inventory-quality-v2` is a deterministic heuristic for ranking discovered publisher domains. It is designed to make evidence and judgment visible. It is not a calibrated probability, a fraud score, or a complete definition of inventory quality.

The model deliberately separates four concepts:

1. **Evidence collection:** what the fetcher observed.
2. **Feature extraction:** content and `ads.txt` facts derived from that evidence.
3. **Scoring:** weighted component contributions.
4. **Decision:** hard vetoes, evidence sufficiency, then threshold comparison.

## Inputs

### Homepage evidence

- fetch status and HTTP status;
- content length and meaningful-content flag;
- detected ad-slot markup;
- quality-indicator terms;
- configured B2B relevance term frequency;
- professional terms;
- best configured keyword category and confidence;
- risk categories, matched terms, and hit counts.

### `ads.txt` evidence

- fetch status and HTTP status;
- syntactically shaped entry count;
- `DIRECT` and `RESELLER` counts;
- unique matches against the configured premium-platform set.

The parser does not prove that a seller relationship is valid, current, authorized through `sellers.json`, or valuable in an auction.

## Score components

The current formula preserves the original model's broad structure while making every contribution explicit:

| Component | Current calculation |
|-----------|---------------------|
| Meaningful content | 30 points when extracted text exceeds the configured implementation threshold |
| Ad slots | 3 points per detected slot, capped at 20 |
| Quality indicators | count multiplied by `quality_indicator_bonus` |
| B2B relevance | extracted relevance score multiplied by `b2b_relevance_weight` |
| Professional indicators | 3 points per term, capped during extraction |
| Category fit | configured bonus multiplied by keyword confidence |
| Risk penalty | configured negative contribution, then a separate hard veto |
| Content weight | content subtotal multiplied by `content_weight` |
| `ads.txt` | `ads_txt_bonus` when at least one structurally valid seller entry is parsed |
| Premium platforms | unique platform count multiplied by `premium_platform_bonus` |

Both content subtotal and final score are bounded to 0 through 100. Duplicate `ads.txt` entries for the same named platform do not multiply the platform bonus.

## Decision order

1. If a configured risk category matches, reject with `risk_content_detected_<category>`.
2. If the homepage evidence fetch did not succeed, reject as insufficient evidence with a structured fetch reason.
3. If the score meets the configured threshold, approve.
4. Otherwise reject with a below-threshold reason code.

Risk detection uses word and phrase boundaries. This removes substring errors such as matching `sex` inside `Essex`, but it does not solve editorial context. An article reporting on a risky topic can still match. Whether a single contextual match should remain a hard veto is a team policy question that needs labeled review.

## Evidence coverage

Evidence coverage is stored separately from quality score:

- 70 points when homepage evidence was successfully fetched and parsed;
- 30 points when `ads.txt` was found, found empty/invalid, or cleanly observed as absent;
- zero contribution for fetch errors, blocked targets, oversized responses, or unsupported content.

Coverage answers “how much of the intended evidence was observed?” It does not answer “how good is the domain?”

## Versioning and history

Each result stores:

- `score_model_version`;
- stable scoring and category configuration snapshot;
- component score breakdown;
- reason codes;
- evidence coverage;
- content and `ads.txt` evidence snapshots.

`domains_analyzed` remains the convenient current view. `assessment_events` is append-only and is the comparison source for model evaluation. Domains assessed by an older score model are eligible for reassessment under the current version.

## Reviewer label contract

The CSV schema is:

| Field | Required | Meaning |
|-------|----------|---------|
| `domain` | yes | Domain reviewed |
| `review_label` | yes | `approve`, `reject`, or `review` |
| `reason_code` | recommended | Reviewer-owned reason, independent of model codes |
| `reviewer` | recommended | Reviewer identifier or team alias |
| `reviewed_at` | recommended | ISO-8601 timestamp or date |
| `notes` | optional | Context that does not fit the reason code |

The evaluator treats `approve` as the positive class, excludes `review` from binary metrics, and reports labels that do not have a matching assessment event.

## Suggested first evaluation

Build a small stratified cohort rather than a random list dominated by obvious cases:

- high-score approvals;
- low-score rejections;
- domains within 10 points of the threshold;
- risk-veto domains;
- fetch failures and incomplete-evidence domains;
- domains from each discovery source.

Have reviewers label the cohort without relying on the score when possible. Compare versions on the same domains and evidence. Do not change the threshold based only on model pass rate.

## Known missing signals

No current model input covers bidstream availability, traffic scale, IVT, viewability, MFA classification, page-level suitability, seller authorization chains, supply-path duplication, cost, win rate, or downstream outcomes. Those are candidates for later evidence or labels, not facts that can be inferred from the current repository.
