"""Behavioral checks for evaluation variants; no model or network calls."""
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from evaluation.ablation_system import AblationSystem, VARIANTS
from memory import MemorySystem, hashes_for


class AblationTests(unittest.TestCase):
    def make_system(self, variant):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        env = {"MNEMOSYNE_DB": os.path.join(temp.name,"memory.sqlite3"), "MNEMOSYNE_ABLATION": variant}
        with patch.dict(os.environ, env): system = AblationSystem()
        self.addCleanup(system.close)
        return system

    @staticmethod
    def seed(system):
        with system.db:
            system.db.execute("INSERT INTO working_state VALUES('now','2030-02-01T00:00:00Z')")
            for mid, text in (("old", "garden appointment first"),("new", "garden appointment second")):
                payload=json.dumps({"text":text})
                system.db.execute("INSERT INTO evidence VALUES(?,?,?,?,?,?,0)",(mid,"2030-01-01T00:00:00Z","event","inbound",payload,text))
            system.db.execute("INSERT INTO facts(subject,predicate,value,valid_from,valid_to,recorded_at,source_id,status) VALUES(?,?,?,?,?,?,?,?)",("garden","appointment","first","2030-01-01T00:00:00Z","2030-01-15T00:00:00Z","2030-01-01T00:00:00Z","old","superseded"))
            system.db.execute("INSERT INTO facts(subject,predicate,value,valid_from,recorded_at,source_id) VALUES(?,?,?,?,?,?)",("garden","appointment","second","2030-01-15T00:00:00Z","2030-01-15T00:00:00Z","new"))

    def test_configuration_maps_and_safe_default(self):
        self.assertEqual([VARIANTS[x]["actions"] for x in VARIANTS], [False,False,False,False,True])
        self.assertFalse(VARIANTS["A"]["facts"])
        self.assertTrue(VARIANTS["B"]["vectors"])
        self.assertFalse(VARIANTS["B"]["temporal"])
        self.assertTrue(VARIANTS["C"]["temporal"])
        self.assertFalse(VARIANTS["C"]["graph"])
        self.assertTrue(VARIANTS["D"]["graph"])
        with patch.dict(os.environ, {"MNEMOSYNE_DB": ":memory:"}, clear=False):
            os.environ.pop("MNEMOSYNE_ABLATION", None)
            s=AblationSystem(); self.addCleanup(s.close)
            self.assertEqual(s.variant,"E")
        with patch.object(MemorySystem,"_retrieve",return_value=(["production"],[])):
            self.assertEqual(s._retrieve("x"),(["production"],[]))

    def test_raw_baseline_returns_no_facts_and_b_exposes_old_version(self):
        a=self.make_system("A"); self.seed(a)
        self.assertEqual(a._retrieve("garden appointment")[1],[])
        b=self.make_system("B"); self.seed(b)
        self.assertEqual({f["value"] for f in b._retrieve("garden appointment")[1]}, {"first","second"})
        c=self.make_system("C"); self.seed(c)
        rows,facts=c._retrieve("garden appointment")
        self.assertEqual([f["value"] for f in facts],["second"])
        self.assertNotIn("old",[r["message_id"] for r in rows])

    def test_deleted_and_protected_content_is_not_retrievable_in_any_variant(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                s=self.make_system(variant); self.seed(s)
                with s.db:
                    s.db.execute("UPDATE evidence SET deleted=1 WHERE message_id='old'")
                    s.db.execute("INSERT INTO working_state VALUES('protected_hashes',?)",(json.dumps(sorted(hashes_for('second'))),))
                rows,facts=s._retrieve("garden appointment")
                self.assertEqual(rows,[]); self.assertEqual(facts,[])

    def test_non_full_variants_cannot_mutate_world(self):
        for variant in "ABCD":
            s=self.make_system(variant)
            self.assertIn("disabled",s.act("send a message",{})["reply"])

if __name__ == "__main__": unittest.main()
