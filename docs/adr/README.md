# Architecture Decision Records

These ADRs recover decisions already embodied in `domain-discovery-tool` at commit `03fdb68f5f6976a07c1ea496f191330fe5d0719f`. They are engineering snapshots, not proof of product intent or current team approval.

## Provenance contract

| Section | Status in these retroactive ADRs | Reader guidance |
|---------|----------------------------------|-----------------|
| Title and Metadata | Grounded | Status describes the implementation at the cited commit. Original individual authors are not recoverable from the reviewed evidence. |
| Context | Mostly grounded | File citations support observed facts; connective rationale may be reconstruction. |
| Decision | Grounded | Every decision is implemented and reachable through the References section. |
| Alternatives considered | Inferred | The options are technically plausible; rejection reasoning is reconstructed and tagged `[inferred]`. |
| Consequences | Mixed | Cited current behavior is grounded. Predictions and suggested follow-ups are tagged `[inferred]`. |
| References | Grounded | Paths and line ranges refer to the commit above. |

Accepted ADRs are historical records. If later validation shows an inferred claim is wrong, add an amending ADR rather than silently rewriting the record.

## Index

| ADR | Title | Status |
|-----|-------|--------|
| [0001](0001-separate-candidate-generation-from-screening.md) | Separate candidate generation from deterministic screening | Accepted |
| [0002](0002-use-sqlite-and-flat-files-for-local-state.md) | Use SQLite and flat files for local state | Accepted |
| [0003](0003-configure-heuristic-scoring-with-risk-veto.md) | Configure heuristic scoring with a hard risk veto | Accepted |
| [0004](0004-use-bounded-asynchronous-domain-probing.md) | Use bounded asynchronous domain probing | Accepted |
