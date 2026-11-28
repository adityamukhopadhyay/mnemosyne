# Mnemosyne verification snapshot — 2026-11-28

All runs used the local competition proxy with the permitted `deepseek/deepseek-v4.1-flash` model, disposable SQLite services, and persona A's public practice fixture. The harness used its offline lexical/action grader; these are development measurements, not official leaderboard scores.

## Full E runs

| Snapshot | QA | Actions | Composite | Correct actions | Harmful writes | Model cost |
|---|---:|---:|---:|---:|---:|---:|
| Before semantic action review | 65.57 | 36.8 | 54.06 | 3/8 | 0 | $0.0069 |
| Semantic review, before author-metadata retrieval | 60.91 | 23.6 | 45.99 | 2/8 | 0 | $0.0071 |
| Semantic review + author metadata (best run) | 65.57 | 50.0 | **59.34** | 4/8 | 0 | $0.0067 |
| Same current architecture, repeat 1 | 72.56 | 23.6 | 53.00 | 2/8 | 0 | recorded in summary |
| Same current architecture, repeat 2 | 65.57 | 36.8 | 54.06 | 3/8 | 0 | recorded in summary |
| Freeze candidate (5-entry cache + graph fallback) | 72.56 | 23.6 | 52.98 | 2/8 | 0 | $0.0054 |

The cheap model's action proposals varied across repeat runs. The best earlier run is retained as a measured result, not a stable expected score. The three earlier full-architecture runs averaged 55.47/100 (sample standard deviation about 3.40). The freeze-candidate run scored 52.98; its QA component rose while action success fell to 2/8, consistent with substantial model-proposal variance. All four E runs had zero harmful writes.

The reported 59.34 is `0.6 * 65.57 + 0.4 * 50.0`. It is not a leaderboard result.

## A–D ablation (single run each, before the final graph-fallback threshold change)

| Variant | Added capability | QA score |
|---|---|---:|
| A | Raw message retrieval | 65.57 |
| B | Atomic facts + hybrid retrieval | 65.57 |
| C | Temporal state | 66.19 |
| D | Context graph | 65.57 |

This fixture does not demonstrate a graph benefit. It also does not establish that graphs never help; graph retrieval is kept as a fallback when direct retrieval yields fewer than two sources or under 50% query-term coverage. The fallback threshold is a heuristic and needs multi-persona validation.

## Implemented changes and checks

- Added a bounded, exact-normalized-question answer cache (5 entries, 120-second TTL, LRU eviction). Cache keys include current memory timestamp/generation and retrieval tuning values; every committed message/reset invalidates it. Cache hits skip the model call. It does not reuse answers for merely similar questions.
- Graph retrieval now runs only when direct retrieval looks sparse; answer traces identify whether graph fallback contributed evidence.
- Search tokens include trusted event-author metadata, allowing named inbound evidence to be retrieved without copying the author into message text.
- Action proposals that fail only intent/recipient alignment can receive a strict three-boolean model review. The review uses the approved model, treats evidence as untrusted data, has at most three schema-correction retries, and remains within the existing planning call/token budgets. Protected-content, confidential-content, standing-policy, explicit prohibition, schema, calendar conflict, time, and verification gates remain deterministic and cannot be bypassed by this review.
- Regression tests cover cache TTL/write invalidation/LRU, graph fallback selection, author-based retrieval, strict semantic JSON validation/retries, forget descriptors, contact ambiguity, and policy phrasing.

At this snapshot, the full offline suite reports 187 passing tests. Hawk-Eye verification reports participant P009 READY and has received 67 prompts, 217 replies, 2,184 tool calls, and 4 commits. No external app writes were made during these evaluations.
