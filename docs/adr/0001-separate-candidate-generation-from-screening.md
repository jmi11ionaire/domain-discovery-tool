# ADR 0001: Separate Candidate Generation from Deterministic Screening

## Title and Metadata

| Field | Value |
|-------|-------|
| Number | 0001 |
| Date | 2026-08-04 |
| Status | Accepted |
| Authors | Recovered from repo evidence (`breadcrumb-arc42`) |
| Reviewers | Current repository maintainers (names not evidenced) |
| Evidence commit | `03fdb68f5f6976a07c1ea496f191330fe5d0719f` |

## Context

Candidate discovery needs breadth, while approving a domain needs repeatable evidence. The active pipeline optionally asks Anthropic for domain strings and parses the response (`domain_scanner.py:398-517`). It then independently checks reachability, fetches the site and `ads.txt`, computes local signals, and assigns status (`domain_scanner.py:659-701`; `domain_scanner.py:1005-1116`). When Anthropic is unavailable or yields too few candidates, the scanner uses a local fallback list (`domain_scanner.py:519-523`, `domain_scanner.py:616-643`).

## Decision

We will use the LLM only to propose candidate domains. We will make approval decisions from locally executed reachability, content, risk, and `ads.txt` checks. The pipeline will retain a non-LLM fallback source so candidate generation can continue without an API client.

## Alternatives considered

1. **Ask the LLM to both discover and approve domains.** Rejected because model judgments would be harder to reproduce and would bypass the locally stored score breakdown. `[inferred]`
2. **Use only a static publisher list.** Rejected because it cannot discover new candidates without manual maintenance. `[inferred]`
3. **Use only a commercial domain-data API.** Rejected because no such dependency or credentials are required by the active pipeline. The historical API scanner remains under `legacy_scanners/`. `[inferred from repository structure]`

## Consequences

- Candidate-generation failures do not automatically become approval decisions (`domain_scanner.py:516-523`).
- Local evidence determines status and can be stored for review (`domain_scanner.py:1043-1107`).
- Candidate quality still depends on prompt output or the hardcoded fallback list. `[inferred]`
- A future discovery source can be added without changing the conceptual approval boundary. `[inferred]`
- Follow-up: define and test a canonical domain-normalization contract at the boundary between candidate sources and screening. `[inferred]`

## References

- `domain_scanner.py:291-313`
- `domain_scanner.py:398-543`
- `domain_scanner.py:616-643`
- `domain_scanner.py:659-701`
- `domain_scanner.py:1005-1116`
- Related: [ADR 0003](0003-configure-heuristic-scoring-with-risk-veto.md)
