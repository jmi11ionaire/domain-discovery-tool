# ADR 0004: Use Bounded Asynchronous Domain Probing

## Title and Metadata

| Field | Value |
|-------|-------|
| Number | 0004 |
| Date | 2026-08-04 |
| Status | Accepted |
| Authors | Recovered from repo evidence (`breadcrumb-arc42`) |
| Reviewers | Current repository maintainers (names not evidenced) |
| Evidence commit | `03fdb68f5f6976a07c1ea496f191330fe5d0719f` |

## Context

Domain reachability is dominated by DNS and network wait time. The validator uses a shared `aiohttp` session with total, connection, and read timeouts plus connection-pool limits (`utilities/robust_domain_validator.py:43-68`). Batch validation uses semaphores, asynchronous tasks, and batch timeouts, with a higher-concurrency chunked path when configured above 15 workers (`utilities/robust_domain_validator.py:149-240`).

## Decision

We will probe candidate domains asynchronously through shared, connection-limited client sessions. We will bound concurrent tasks with semaphores and enforce request and batch timeouts.

## Alternatives considered

1. **Probe domains serially.** Rejected because independent DNS and HTTP waits would make large candidate batches unnecessarily slow. `[inferred]`
2. **Launch an unbounded task per domain.** Rejected because file descriptors, sockets, remote hosts, and the operator's network are finite resources. `[inferred]`
3. **Delegate probing to a distributed worker system.** Rejected because the repository has no deployment or queue infrastructure and is designed as a local tool. `[inferred]`

## Consequences

- Multiple slow domains can be evaluated concurrently (`utilities/robust_domain_validator.py:149-199`).
- Connector limits and semaphores bound active work, although the configured semaphore count can exceed the connector limit (`config/scanner_config.yaml:56-63`; `utilities/robust_domain_validator.py:54-61`).
- Broad exception suppression trades detailed failure diagnosis for batch continuity (`utilities/robust_domain_validator.py:93-114`, `utilities/robust_domain_validator.py:158-198`).
- Follow-up: make concurrency, connector limits, and timeout settings one validated configuration and retain structured failure reasons. `[inferred]`

## References

- `config/scanner_config.yaml:15-19`
- `config/scanner_config.yaml:56-63`
- `utilities/robust_domain_validator.py:43-68`
- `utilities/robust_domain_validator.py:93-147`
- `utilities/robust_domain_validator.py:149-240`
