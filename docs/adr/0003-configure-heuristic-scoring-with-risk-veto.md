# ADR 0003: Configure Heuristic Scoring with a Hard Risk Veto

## Title and Metadata

| Field | Value |
|-------|-------|
| Number | 0003 |
| Date | 2026-08-04 |
| Status | Accepted |
| Authors | Recovered from repo evidence (`breadcrumb-arc42`) |
| Reviewers | Current repository maintainers (names not evidenced) |
| Evidence commit | `03fdb68f5f6976a07c1ea496f191330fe5d0719f` |

## Context

The scanner combines heterogeneous signals: meaningful page text, detected ad slots, quality terms, B2B term frequency, professional terms, a hardcoded topical category match, `ads.txt`, and named advertising platforms (`domain_scanner.py:786-1003`, `domain_scanner.py:1043-1059`). YAML contains the approval threshold, weights, bonuses, target category identifiers, risk categories, and risk penalty (`config/scanner_config.yaml:4-13`, `config/scanner_config.yaml:65-108`). Any detected configured risk term causes rejection before the normal threshold decision (`domain_scanner.py:1061-1091`).

## Decision

We will compute an explainable heuristic score from locally extracted content and monetization signals using configuration-controlled weights. We will compare that score with a configured approval threshold, but a configured risk-content match will veto approval regardless of score.

## Alternatives considered

1. **Require every domain to have `ads.txt`.** Rejected because the active flexible strategy treats `ads.txt` as a bonus rather than a mandatory quality condition. `[inferred from domain_scanner.py:1043-1073]`
2. **Use an opaque model-only score.** Rejected because component values and a score breakdown are intentionally stored with each domain. `[inferred]`
3. **Apply risk only as a numeric penalty.** Rejected because the implementation checks risk before the threshold and assigns a specific risk rejection reason. `[inferred from domain_scanner.py:1061-1069]`

## Consequences

- Operators can change weights and thresholds without editing Python (`config/scanner_config.yaml:4-13`).
- Stored results expose a component breakdown (`domain_scanner.py:1043-1103`, `domain_scanner.py:1147-1183`).
- The single score mixes quality, topical fit, and monetization signals, so its numeric value is not a calibrated probability. `[inferred]`
- A one-keyword substring match can veto an otherwise strong domain (`domain_scanner.py:917-945`, `domain_scanner.py:1064-1069`).
- Follow-up: version the scoring model, preserve every assessment, and evaluate changes on independently labeled domains before adjusting the operational threshold. `[inferred]`

## References

- `config/scanner_config.yaml:4-13`
- `config/scanner_config.yaml:65-108`
- `domain_scanner.py:786-1003`
- `domain_scanner.py:1043-1103`
- `domain_scanner.py:1142-1183`
- Related: [ADR 0001](0001-separate-candidate-generation-from-screening.md)
