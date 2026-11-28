import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import memory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def knob_values(**overrides):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MNEMOSYNE_")}
    env.update(overrides)
    env["PYTHONPATH"] = ROOT
    env.pop("OPENAI_API_KEY", None)
    code = ("import memory;print(memory.TOP_K,memory.EVIDENCE_CHARS,memory.GRAPH_BOOST,"
            "memory.VECTOR_WEIGHT,memory.VECTOR_THRESHOLD)")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                            capture_output=True, text=True, check=True)
    return result.stdout.split()


class RetrievalTuningTests(unittest.TestCase):
    def test_runtime_knobs_have_expected_defaults(self):
        self.assertEqual(knob_values(), ["6", "250", "1", "6", "0.35"])

    def test_environment_values_reach_bounded_runtime_constants(self):
        self.assertEqual(knob_values(MNEMOSYNE_TOP_K="4", MNEMOSYNE_EVIDENCE_CHARS="9999",
                                     MNEMOSYNE_GRAPH_BOOST="-5", MNEMOSYNE_VECTOR_WEIGHT="3",
                                     MNEMOSYNE_VECTOR_THRESHOLD="0.5"),
                         ["4", "600", "0", "3", "0.5"])

    def test_malformed_environment_values_fall_back_to_defaults(self):
        for invalid in ("nan", "inf", "-inf", "", "abc"):
            with self.subTest(invalid=invalid):
                values = knob_values(MNEMOSYNE_TOP_K=invalid, MNEMOSYNE_VECTOR_WEIGHT=invalid,
                                     MNEMOSYNE_VECTOR_THRESHOLD=invalid)
                self.assertEqual(values, ["6", "250", "1", "6", "0.35"])

    def test_integer_knobs_clamp_and_reject_invalid_values(self):
        with patch.dict(os.environ, {"TEST_TUNE": "999"}):
            self.assertEqual(memory.tuning_int("TEST_TUNE", 6, 1, 12), 12)
        with patch.dict(os.environ, {"TEST_TUNE": "0"}):
            self.assertEqual(memory.tuning_int("TEST_TUNE", 6, 1, 12), 1)
        with patch.dict(os.environ, {"TEST_TUNE": "invalid"}):
            self.assertEqual(memory.tuning_int("TEST_TUNE", 6, 1, 12), 6)

    def test_float_knob_clamps(self):
        with patch.dict(os.environ, {"TEST_TUNE": "9.0"}):
            self.assertEqual(memory.tuning_float("TEST_TUNE", .35, .2, .8), .8)
        with patch.dict(os.environ, {"TEST_TUNE": "not-a-number"}):
            self.assertEqual(memory.tuning_float("TEST_TUNE", .35, .2, .8), .35)

    def test_float_knob_rejects_non_finite_values(self):
        for value in ("nan", "inf", "-inf"):
            with self.subTest(value=value), patch.dict(os.environ, {"TEST_TUNE": value}):
                self.assertEqual(memory.tuning_float("TEST_TUNE", .35, .2, .8), .35)


class AppliedTuningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        env = patch.dict(os.environ, {"MNEMOSYNE_DB": os.path.join(self.tmp.name, "tuning.sqlite3")})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(self.tmp.cleanup)
        model = patch.object(memory, "call_llm", return_value="stub")
        model.start()
        self.addCleanup(model.stop)
        self.system = memory.MemorySystem()
        self.system.reset()
        for index in range(5):
            text = "I have a violet lantern " + "and a plain note " * 14 + str(index) + "."
            self.system.add_message({"id": "tune-%d" % index, "ts": "2031-01-0%dT09:00:00+00:00" % (index + 1),
                                     "type": "chat", "turns": [{"role": "user", "content": text}]})
        self.addCleanup(self.system.db.close)

    def test_top_k_changes_retrieved_evidence_count(self):
        for k in (1, 3):
            with self.subTest(top_k=k), patch.object(memory, "TOP_K", k):
                rows, _ = self.system._retrieve("violet lantern")
                self.assertEqual(len(rows), k)

    def test_evidence_chars_changes_answer_evidence_clip(self):
        with patch.object(memory, "EVIDENCE_CHARS", 80):
            short = self.system.answer("violet lantern")["evidence"]
        with patch.object(memory, "EVIDENCE_CHARS", 250):
            long = self.system.answer("violet lantern")["evidence"]
        self.assertTrue(short and long)
        self.assertTrue(all(len(item["text"]) <= 80 for item in short))
        self.assertTrue(any(len(item["text"]) > 80 for item in long))


if __name__ == "__main__":
    unittest.main()
