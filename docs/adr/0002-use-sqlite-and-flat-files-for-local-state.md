# ADR 0002: Use SQLite and Flat Files for Local State

## Title and Metadata

| Field | Value |
|-------|-------|
| Number | 0002 |
| Date | 2026-08-04 |
| Status | Accepted |
| Authors | Recovered from repo evidence (`breadcrumb-arc42`) |
| Reviewers | Current repository maintainers (names not evidenced) |
| Evidence commit | `03fdb68f5f6976a07c1ea496f191330fe5d0719f` |

## Context

The tool runs as a local Python process without a database service or deployment manifest. It creates SQLite tables for current domain state, sessions, performance metrics, and discovery-quality counters (`domain_scanner.py:190-289`). It also reads original and service-discovered domains from text files (`domain_scanner.py:315-359`) and appends approvals to a separate text file (`domain_scanner.py:1133-1190`).

## Decision

We will use SQLite as the local working store for structured analysis and run metadata. We will use line-oriented text files for seed inputs and simple approved-domain exchange.

## Alternatives considered

1. **Use only flat files.** Rejected because structured queries, per-domain score details, and session aggregates would require custom parsing. `[inferred]`
2. **Require a hosted relational database.** Rejected because it would add deployment and credential requirements to a local exploratory tool. `[inferred]`
3. **Keep all state in memory.** Rejected because the tool explicitly avoids repeated work across runs and exports historical results. `[inferred]`

## Consequences

- A new operator can run the tool without provisioning database infrastructure. `[inferred from the SQLite implementation]`
- SQL analysis is available over structured results (`domain_scanner.py:343-353`; `analysis_tools/rejection_analysis.py:21-32`).
- Relative filenames couple behavior to the process working directory (`domain_scanner.py:319-341`, `continuous_discovery_service.py:67-77`).
- Multiple database names and text-file names can drift across modules, as observed in the active runner and analyzer (`run_discovery_and_analysis.py:42-45`; `analysis_tools/rejection_analysis.py:19-27`).
- Follow-up: centralize paths and distinguish immutable assessment history from current derived state. `[inferred]`

## References

- `domain_scanner.py:190-289`
- `domain_scanner.py:315-359`
- `domain_scanner.py:1133-1190`
- `run_discovery_and_analysis.py:42-70`
- `analysis_tools/rejection_analysis.py:13-32`
- `continuous_discovery_service.py:67-77`
