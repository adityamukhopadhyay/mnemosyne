import os
import unittest
from unittest.mock import patch

import memory


class RetrievalTuningTests(unittest.TestCase):
    def test_runtime_knobs_have_expected_defaults(self):
        self.assertEqual(memory.TOP_K, 6)
        self.assertEqual(memory.EVIDENCE_CHARS, 250)
        self.assertEqual(memory.GRAPH_BOOST, 1)
        self.assertEqual(memory.VECTOR_WEIGHT, 6)
        self.assertEqual(memory.VECTOR_THRESHOLD, 0.35)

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


if __name__ == "__main__":
    unittest.main()
