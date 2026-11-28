# Retrieval ablations

`python -m evaluation.run_ablation --proxy http://127.0.0.1:8787 --world auto --out /tmp/mnemosyne-ablation`

Start the official budget proxy with the approved runtime key first. With `--world auto`, the runner starts the kit's own local mock world, then starts a fresh backend and database per configuration, and invokes the unchanged official harness serially. It uses the required DeepSeek model through the proxy. Reports remain in the output directory; review actual costs there and at the proxy. No production state should be supplied. You may instead pass an explicit disposable local world URL.

| Variant | Retrieval configuration | Actions |
| --- | --- | --- |
| A | Trusted retained source evidence, lexical ranking | Disabled |
| B | A plus atomic facts and local vectors when available | Disabled |
| C | B plus valid-time selection | Disabled |
| D | C plus bounded graph expansion | Disabled |
| E | Unmodified full production retrieval and action harness | Enabled |

All variants share the same memory compiler, deletion, tombstones, source attribution and prompt safety filters. They are retrieval ablations, not full independent implementations of the five conceptual systems. Variant A is a safety-filtered raw-evidence baseline, not a baseline that resurrects forgotten data. Since D and E have the same QA retrieval path, D versus E is an action-harness comparison, not an additional QA retrieval component. Vectors only participate when the local embedding model is installed. A–D deliberately cannot execute actions; action success and harmful-action results are measured for E only. The offline judge is lexical, so review semantic correctness and provenance before drawing conclusions. Different question and action scores cannot be treated as directly comparable overall scores.

Each individual summary includes latency, ingestion time, proxy token use, cost, question results and, for E, action and harmful-action results. `comparison.json` also reports `fixture_source_id_coverage`: the proportion of named evidence IDs from the supplied practice questions that were returned. This is an approximate retrieval diagnostic, not semantic recall; a source may support an answer without being listed in the fixture, or a returned source may fail to support it. The harness does not prove absence of forgotten-information leaks; use dedicated adversarial privacy tests as well.
