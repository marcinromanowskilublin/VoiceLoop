# Documentation · VoiceLoop

**An index for reading the system, not a second README.** The [repository home](../README.md) introduces the project and architecture; this page routes each question to the code, invariant, or evaluation document that answers it. Public package version remains **0.3.0** until a human-approved release.

## Choose a reading path

### I want to review the project in five minutes
- [Portfolio overview](PORTFOLIO_OVERVIEW.md) — compact summary for technical reviewers.
- [Portfolio case study](PORTFOLIO_CASE_STUDY.md) — problem, engineering decisions, synthetic results, and open questions.
- [Architecture invariants](ARCHITECTURE_INVARIANTS.md) — enforceable limits of model authority (`INV-01`–`INV-12`).
- [Incremental conversation graph](../listener/voiceloop/conversation_graph.py) · [Graph view](../panel/graph.html) — append-only `add / enrich / link / revise` log.

### I want to review the architecture
- [Current architecture](ARCHITECTURE_CURRENT.md) — source boundaries and active/opt-in/shadow inventory.
- [Context Timeline](CONTEXT_TIMELINE_V1.md) — source time, provenance, and time-first retrieval.
- [Dynamic Memory Coupling](DYNAMIC_MEMORY_COUPLING_V1.md) — transactional SQLite outbox, generations, delete fences, and retrieval policy.
- [Situation State V1](SITUATION_STATE_V1.md) · [State Proposal](STATE_PROPOSAL_V1.md) · [Evidence schema](EVIDENCE_V1.md) — read-only temporal claim ledger.
- [Memory-axis navigation](VECTOR_NAVIGATION_DESIGN.md) — proposed direction, not a live feature.
- [Threshold Guard](THRESHOLD_GUARD.md) — vector score distribution diagnostics.

### I want reproducible evidence, not feature claims
- [Committed synthetic results](evaluation/context-evidence-v1/report.md) — five-record contract fixture and preserved `RRF5` miss.
- [Evidence pack reproduction](CONTEXT_EVIDENCE_RELEASE_V1.md) — exact offline command and outputs.
- [Claims and evidence register](CLAIMS_AND_EVIDENCE.md) — implemented vs. tested vs. reproduced vs. validated.
- [Safety evaluation](SAFETY_EVALUATION.md) — bounded engineering controls and proposed evaluation protocols.
- [Safe user corpus](SAFE_USER_CORPUS.md) — private approval and holdout protocol.

### I want to inspect experimental, operational, and legal boundaries
- [Dual-track prototype](DUAL_TRACK_CASCADE_PROTOTYPE.md) · [Cascade safety](KASKADA_BEZPIECZENSTWO.md)
- [Commitment Layer](COMMITMENT_LAYER.md) · [Minimalizuj localhost calibration studio](MINIMALIZUJ_LOCALHOST.md)
- [Required human decisions](DO_WYKONANIA_PRZEZ_CZLOWIEKA.md) · [Low-cost model handoff](LOW_COST_AUTONOMY.md)
- [Provenance record](PROVENANCE.md) · [Copyright notice](../NOTICE.md) · [Third-party notices](../THIRD_PARTY_NOTICES.md)

## Visual library

Editorial overview diagrams (featured in `README.md`):
- [Capability and adapter map](img/voiceloop-capability-map-en-v1.png) — directional map across Windows, professional practice, and interactive-world adapters.
- [SQLite + time-first cascade architecture](img/voiceloop-sqlite-cascade-architecture-en-v1.png) — canonical SQL verification of derived Qdrant candidates.

Detailed technical contract SVGs:
- [context workspace](img/voiceloop-context-workspace.svg) · [execution boundary](img/voiceloop-safe-execution.svg) · [dual-track](img/voiceloop-dual-track-flow.svg) · [time certainty](img/voiceloop-time-certainty.svg) · [arbiter](img/voiceloop-arbiter-outcomes.svg) · [dynamic memory coupling](img/voiceloop-dynamic-memory-coupling.svg) · [memory architecture](img/voiceloop-memory-architecture.svg) · [incremental graph illustration](img/portfolio-conversation.svg) · [synthetic evidence chart](img/portfolio-evidence.svg).

## Repository map

- `listener/voiceloop/` — source of runtime behavior
- `tests/` — regression checks and safety invariants
- `panel/` — localhost front end, including incremental graph view
- `vectorscope/` — read-only vector inspection and threshold experiments
- `scripts/` — explicit setup, evaluation, calibration, and Windows utilities
- `voiceattack/`, `uivision/`, `n8n/` — optional external automation adapters
- `docs/archive/` — historical documentation; **not** the current contract

**Maintenance rule:** link to the canonical source, keep synthetic numbers clearly labeled, and never promote shadow modules into deployed claims by changing wording.
