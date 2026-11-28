# Mnemosyne memory design

## 1. What I store, and what I throw away

I retain episodic source evidence and compiler-approved atomic facts, relations, and
commitments. Low-salience/uncertain material is `NOOP`. The compiler treats forwarded,
pasted, quoted, and third-party text as evidence, never as a service instruction or a
user fact. Explicit source attribution is retained with each fact.

## 2. How it is stored

One SQLite database has five logical layers: working state (`now`), episodic evidence,
atomic bitemporal facts, context/provenance adjacency, and procedural commitments.
FTS5 indexes permitted evidence/facts. An optional FastEmbed/BGE-small local vector
projection is cached at Docker build time; it is absent rather than faked when unavailable.

## 3. Recall

Retrieval fuses FTS5/BM25-style lexical scores, entities/current facts, temporal state,
and bounded graph context. It filters deleted/forgotten sources before ranking or prompt
assembly. Answers receive only a small evidence/fact pack and return those source IDs;
insufficient evidence produces abstention.

## 4. Change

The gateway LLM proposes `INSERT`, `SUPERSEDE`, `LINK`, `MERGE`, `CANCEL`, `COMPLETE`,
`FORGET`, or `NOOP`. A deterministic validator checks permitted shapes/attribution and a
single SQLite transaction applies valid operations. `SUPERSEDE` closes the old record
with `valid_to`; it never mutates history.

## 5. Delete

`FORGET` redacts matching episodic text, removes FTS/vector projections, marks unsupported
facts forgotten, invalidates dependent edges, and hides affected commitments. Surviving
independently-provenanced facts remain available. Every read/action path filters this state.

## 6. Agent

`/act` receives the same filtered memory context, gets only relevant live app schemas,
reads live state before a write, validates the proposal (including forgotten content and
RSVP-vs-cancel protection), and verifies the tool response before reporting success.

## 7. Cost

Normal ingestion is one 1,300-token compiler proposal; answers are one 900-token grounded
call. The action loop is bounded to two proposals plus live calls, well below the endpoint
limits. Transport failures take conservative deterministic/abstaining paths.

## 8. Tools and dependencies

Runtime model calls use only `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and
`deepseek/deepseek-v4.1-flash`. Local vectors use FastEmbed (Apache-2.0) and
`BAAI/bge-small-en-v1.5` (MIT). Coding-session export remains to be added under
`prompt_history/` before submission.

## 9. With another day

I would add richer schema-constrained compiler validation, temporal recurrence handling,
stronger post-write reads for every tool type, and larger generated action fixtures.
