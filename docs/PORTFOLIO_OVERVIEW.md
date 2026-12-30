# VoiceLoop — technical portfolio at a glance

**A two-minute summary for engineering, AI-safety, and architecture reviewers.**

## The design challenge

Build a local-first AI context layer that preserves three distinctions conventional assistants flatten: **what was observed**, **what is being requested**, and **what is actually permitted to happen**.

![VoiceLoop capability map showing the implemented Windows host alongside professional-practice and interactive-world adapter directions](img/voiceloop-capability-map-en-v1.png)

*Product and adapter direction—the Windows-first core is implemented; professional-practice and interactive-world integrations remain adapter directions governed by the same contracts.*

## Four engineering contributions

### 1. Canonical SQLite memory with generation-fenced Qdrant coupling
SQLite owns content, timestamps, source identity, retention, and tombstones. Qdrant provides derived candidate ranking. A transactional outbox (`context_index_state` + `context_index_outbox`), monotonic generations, lease tokens, model-fingerprint checks, and delete fences prevent stale vectors from re-entering context. Time-first recall and adaptive strategies remain opt-in or shadow where specified.

![Time-first retrieval architecture: SQLite holds canonical content, time and provenance while the bounded cascade selects and verifies Qdrant candidates](img/voiceloop-sqlite-cascade-architecture-en-v1.png)

- Code: [`listener/voiceloop/context/vectorization.py`](../listener/voiceloop/context/vectorization.py) · [`listener/voiceloop/context/retrieval.py`](../listener/voiceloop/context/retrieval.py)
- Tests: [`tests/test_context_index_coupling.py`](../tests/test_context_index_coupling.py) · [`tests/test_context_retrieval_integrity.py`](../tests/test_context_retrieval_integrity.py)

### 2. Fail-closed execution boundary (`INV-01`–`INV-12`)
> **Model proposes. Local code decides. Executor reports success.**

The LLM returns a typed `ProposedPlan` with no shell or tool execution rights. Local code binds against 44 registered `ActionSpec`s (0 `high`, 9 `medium` with mandatory confirmation), raises risk if the model under-declares it, enforces a 300 s confirmation TTL in a single-queue executor, and routes `STOP` deterministically ahead of any LLM call.

- Code: [`listener/voiceloop/actions.py`](../listener/voiceloop/actions.py) · [`listener/voiceloop/executor.py`](../listener/voiceloop/executor.py)
- Tests: [`tests/test_architecture_invariants.py`](../tests/test_architecture_invariants.py)

### 3. Append-only temporal claims & incremental conversation graph
- **`SituationState V1`** separates event time, knowledge time, and recording time in an append-only SQLite ledger (`GET /api/v1/situation`, read-only). Recency alone never overwrites conflicts, and speaker repetition never inflates confidence.
- **Incremental conversation graph** (`/graph`) applies `add / enrich / link / revise` operations while preserving node IDs, positions, and revision history. Concept extraction is heuristic and not benchmarked as deep semantic understanding.

- Code: [`listener/voiceloop/situation/claims.py`](../listener/voiceloop/situation/claims.py) · [`listener/voiceloop/conversation_graph.py`](../listener/voiceloop/conversation_graph.py)
- Tests: [`tests/test_situation_claims_v1.py`](../tests/test_situation_claims_v1.py) · [`tests/test_conversation_graph.py`](../tests/test_conversation_graph.py)

### 4. Auditable, zero-network evidence pack (preserving known misses)
A single offline command runs real SQLite + local Qdrant on a five-record synthetic contract fixture, verifies `handler_calls = 0` at the confirmation gate, and keeps `RRF5`'s `topic:miss` visible instead of cherry-picking results. Synthetic contract checks are explicitly kept separate from private-data quality and target-Windows benchmarks.

- Command & report: [`scripts/run_context_evidence_demo.py`](../scripts/run_context_evidence_demo.py) · [`docs/evaluation/context-evidence-v1/report.md`](evaluation/context-evidence-v1/report.md)

## Honest boundaries

VoiceLoop is a **research prototype**, not a medical device and **not clinically validated**. Its primary remaining gap is empirical evaluation on representative private history outside the repository.

## Continue reading

[Repository home](../README.md) · [Case study](PORTFOLIO_CASE_STUDY.md) · [Current architecture](ARCHITECTURE_CURRENT.md) · [Architecture invariants](ARCHITECTURE_INVARIANTS.md) · [Claims and evidence](CLAIMS_AND_EVIDENCE.md) · [Full docs index](README.md)
