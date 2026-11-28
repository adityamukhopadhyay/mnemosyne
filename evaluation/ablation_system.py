"""Retrieval ablations on the same safe ingestion pipeline.

A-D are QA experiments, not alternative production systems.  E delegates directly
 to the real implementation. Deleted evidence and untrusted spans are excluded in
 every configuration, including the raw-evidence baseline.
"""
import json
import math
import os
from collections import defaultdict

from memory import MemorySystem, hashes_for, search_terms, time_value, title_alias

VARIANTS = {
    "A": {"facts": False, "vectors": False, "temporal": False, "graph": False, "actions": False},
    "B": {"facts": True,  "vectors": True,  "temporal": False, "graph": False, "actions": False},
    "C": {"facts": True,  "vectors": True,  "temporal": True,  "graph": False, "actions": False},
    "D": {"facts": True,  "vectors": True,  "temporal": True,  "graph": True,  "actions": False},
    "E": {"facts": True,  "vectors": True,  "temporal": True,  "graph": True,  "actions": True},
}

class AblationSystem(MemorySystem):
    def __init__(self):
        self.variant = os.environ.get("MNEMOSYNE_ABLATION", "E").upper()
        if self.variant not in VARIANTS:
            raise ValueError("MNEMOSYNE_ABLATION must be A, B, C, D, or E")
        super().__init__()

    def _retrieve(self, question):
        if self.variant in {"D", "E"}:
            return super()._retrieve(question)
        config = VARIANTS[self.variant]
        import re
        history = re.search(r"\bas of\s+(\d{4}-\d{2}-\d{2}(?:T[0-9:.+Z-]+)?)", question, re.I)
        at = time_value(history.group(1) if history else self._now())
        query = search_terms((question[:history.start()] + question[history.end():])[:500] if history else question[:500])
        candidates = self.db.execute("SELECT f.* FROM facts f JOIN evidence e ON e.message_id=f.source_id WHERE f.forgotten=0 AND e.deleted=0 ORDER BY f.recorded_at DESC").fetchall() if config["facts"] else []
        def valid(f):
            start, end = time_value(f["valid_from"]), time_value(f["valid_to"])
            return bool(at and start and start <= at and (end is None or at < end))
        facts = [f for f in candidates if valid(f)] if config["temporal"] else candidates
        current = {f["source_id"] for f in facts}
        stale = {f["source_id"] for f in candidates if not valid(f)} if config["temporal"] else set()
        protected = set(json.loads((self.db.execute("SELECT value FROM working_state WHERE key='protected_hashes'").fetchone() or ["[]"])[0]))
        evidence = []
        for row in self.db.execute("SELECT * FROM evidence WHERE deleted=0"):
            recorded = time_value(row["recorded_at"])
            if not at or not recorded or recorded > at or (row["message_id"] in stale and row["message_id"] not in current):
                continue
            projected = self._project_evidence(row)
            if projected and not protected.intersection(hashes_for(projected)):
                safe = dict(row); safe["text"] = projected; evidence.append(safe)
        sources = {r["message_id"]: r for r in evidence}
        facts = [f for f in facts if f["source_id"] in sources and not protected.intersection(hashes_for(f["subject"]+" "+f["predicate"]+" "+f["value"])) and self._fact_grounded_in_projection(f, sources[f["source_id"]])]
        docs = {r["message_id"]: search_terms(r["text"]) for r in evidence}
        for fact in facts:
            docs[fact["source_id"]] |= search_terms(fact["subject"]+" "+fact["predicate"]+" "+fact["value"])
            try: value = json.loads(fact["value"])
            except (TypeError, ValueError): value = None
            if isinstance(value, dict) and value.get("title"):
                docs[fact["source_id"]] |= search_terms(title_alias(value["title"]))
        frequencies = {term: sum(term in doc for doc in docs.values()) for term in query}
        score = defaultdict(float)
        for source_id, doc in docs.items():
            weights = [math.log((len(docs)+1)/(frequencies[t]+1))+1 for t in query & doc]
            if weights: score[source_id] = 4*max(weights)+sum(weights)
        if config["vectors"] and self.embedder and question:
            try:
                qv = next(self.embedder.embed([question[:500]])).tolist()
                for row in self.db.execute("SELECT v.source_id,v.vector FROM vectors v JOIN evidence e ON e.message_id=v.source_id WHERE e.deleted=0"):
                    if row["source_id"] not in sources: continue
                    source = sources[row["source_id"]]
                    if source["kind"] == "chat" and len(json.loads(source["payload"])) != 1: continue
                    similarity = sum(a*b for a,b in zip(qv, json.loads(row["vector"])))
                    if similarity > 0.35: score[row["source_id"]] += 6*(min(similarity,1.0)-0.35)/0.65
            except Exception:
                pass
        selected = [r for r in sorted(evidence,key=lambda r:(score[r["message_id"]],r["recorded_at"]),reverse=True) if score[r["message_id"]]>0][:6]
        chosen = {r["message_id"] for r in selected}
        selected_facts = sorted((f for f in facts if f["source_id"] in chosen),key=lambda f:score[f["source_id"]],reverse=True)[:12]
        return selected, selected_facts

    def act(self, request, world):
        if not VARIANTS[self.variant]["actions"]:
            return {"reply": "Actions are disabled for this evaluation configuration.", "trace": [{"ablation": self.variant}]}
        return super().act(request, world)
