# Retrieval parameter experiment — 2026-11-28

## Setup

- Production `memory.py` in the built Docker image, with local FastEmbed available.
- Required `deepseek/deepseek-v4.1-flash` through the local hackathon proxy.
- Official `persona_a` fixture: 43 messages, 20 questions; full runs also use its
  8 actions. Offline harness judge; one answer call and the official token/call
  windows. Full action runs use isolated mock worlds reachable from Docker.
- Each configuration used a fresh service and SQLite database. Tuning reports
  are in `/tmp/mnemosyne-param-tuning` on the participant's machine; no fixture
  data or generated answer text is stored in this report.

## QA-only one-knob runs

| Configuration | QA score | Correct / partial / wrong / lexical-hallucinated | p95 answer | Cost |
| --- | ---: | --- | ---: | ---: |
| Defaults: top-K 6, evidence 250, graph 1, vector 6 | 74.38 | 16 / 1 / 2 / 1 | 1.31 s | $0.00389 |
| Top-K 4 | 69.43 | 15 / 2 / 2 / 1 | 1.40 s | $0.00318 |
| Top-K 8 | 72.05 | 16 / 1 / 2 / 1 | 1.19 s | $0.00443 |
| Evidence clip 400 chars | 79.03 | 17 / 1 / 2 / 0 | 1.53 s | $0.00319 |
| Graph boost 0 | 74.38 | 16 / 1 / 2 / 1 | 1.67 s | $0.00320 |
| Vector weight 3 | 84.32 | 18 / 1 / 1 / 0 | 1.12 s | $0.00374 |

One additional repeat per configuration showed material output variance even with temperature 0:

| Configuration | Initial run | Repeat |
| --- | ---: | ---: |
| Defaults | 74.38 | 67.39 |
| Vector weight 3 | 84.32 | 74.38 |

The offline judge uses lexical matching and can misclassify safe answers. These
small samples are directional, not statistical evidence. The largest score
swings are concentrated in forget-request, abstention, and cancellation cases;
the lexical judge can score a safe abstention as hallucinated. Defaults repeat
at 67.39–74.38, with the forget-request case accounting for the flip. Vector
weight 3 repeats at 74.38–84.32, with abstention and cancellation accounting
for the difference. These runs do not establish a retrieval-quality gain.
Evidence clip 400 scored 79.03 in one QA-only run, but was not repeated and was
not included in a paired full QA/action run. Its effect on total score is unknown.

## Full fixture comparison

| Configuration | QA score | Action score | Combined score | Harmful actions |
| --- | ---: | ---: | ---: | ---: |
| Defaults | 74.38 | 23.6 | 54.07 | 0 |
| Vector weight 3 | 79.03 | 14.8 | 53.34 | 0 |

The benchmark weights actions at 40%. Vector weight 3 scored 79.03 QA in its
full run versus 74.38 for defaults, while combined score was 53.34 versus
54.07. The action difference was one action (2/8 versus 1/8 correct) and cannot
be attributed to vector weight from one run per setting. This is enough reason
not to ship that default change based on this experiment. Both valid action runs used the
same correctly reachable mock-world arrangement. An earlier pair used an
unreachable host-loopback URL from inside Docker; those results are invalid and
excluded above.

## Audit and guardrails

- `python3 -m unittest discover -s tests`: **160 passed**.
- Docker build succeeded; `docker compose -f docker-compose.yml -f
  compose.extra.yml config --quiet` succeeded.
- Memory-audit answer runner on the disposable production image: 46 message
  ACKs, 38 answers requiring semantic review, zero FAIL/CRITICAL_FAIL. The
  runner labels every answer for manual grounding review and does not establish
  semantic accuracy. Its report is `/tmp/mnemosyne-param-tuning/memory-audit.json`.
- Across this tuning batch, individual harness reports sum to about $0.0474;
  the audit proxy window reported $0.009349. The gateway resets its usage window
  between some harness runs, so this is a test-batch estimate rather than an
  account-wide cumulative charge. No rejected or over-budget calls occurred in
  the audit window.

## Decision

Keep production defaults unchanged. Expose bounded settings for future isolated
experiments through the allowed `compose.extra.yml`. Top-K 4 was worse on this
fixture; top-K 8 and graph boost 0 did not improve its score. Vector weight 3
did not improve the one-run paired total, though the action delta cannot be
attributed with this sample. Evidence clip 400 did not receive a full action
run, so its effect on paired total is unknown. Revisit only with
repeatable gains across QA and action fixtures, plus regression checks for
forgetting, temporal filtering, provenance, and injection resistance.
