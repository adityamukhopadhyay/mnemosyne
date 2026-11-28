import json, os, tempfile, unittest
from unittest.mock import patch


class ReviewRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        db_env = patch.dict(os.environ, {"MNEMOSYNE_DB": os.path.join(self.tmp.name, "r.sqlite3")})
        db_env.start(); self.addCleanup(db_env.stop)
        self.addCleanup(self.tmp.cleanup)
        import action_executor, memory
        self.ax = action_executor
        patcher = patch.object(memory, "call_llm", return_value="")
        patcher.start(); self.addCleanup(patcher.stop)
        self.memory = memory.MemorySystem(); self.memory.reset()

    def tearDown(self):
        self.memory.db.close(); self.tmp.cleanup()

    def chat(self, mid, ts, text):
        self.memory.add_message({"id": mid, "ts": ts, "type": "chat", "turns": [{"role": "user", "content": text}]})

    def test_forget_descriptor_only_selector_still_deletes(self):
        for secret, command, question, canary in (
                ("My PIN code is 4821.", "Forget my PIN code.", "What is my PIN code?", "4821"),
                ("My ID number is 77ABX.", "Forget my ID number.", "What is my ID number?", "77ABX")):
            with self.subTest(command=command):
                self.memory.reset()
                self.chat("s1", "2031-01-01T09:00:00+00:00", secret)
                self.chat("f1", "2031-01-01T09:05:00+00:00", command)
                self.assertNotIn(canary, json.dumps(self.memory.answer(question)))
                self.assertEqual(self.memory.db.execute("SELECT deleted FROM evidence WHERE text='[forgotten]'").fetchone()[0], 1)

    def test_forget_with_specific_subject_ignores_generic_descriptor(self):
        self.chat("s1", "2031-01-01T09:00:00+00:00", "My locker code is 3377.")
        self.chat("f1", "2031-01-01T09:05:00+00:00", "Forget my locker code.")
        self.assertNotIn("3377", json.dumps(self.memory.answer("What is my locker code?")))

    def _state(self, lookups):
        state = self.ax.ActionState(base_url="http://w", now="2031-01-01T00:00:00+00:00", protected=set())
        state.observations = [self.ax.Observation("contacts_lookup", {"query": q}, {"contacts": people}) for q, people in lookups]
        return state

    def test_two_distinct_named_attendees_both_resolve(self):
        state = self._state([("Kavya", [{"id": "u-k", "name": "Kavya Menon"}]), ("Rohan", [{"id": "u-r", "name": "Rohan Das"}])])
        request = "Set up a call with Kavya and Rohan on Friday"
        self.assertTrue(all(self.ax._attendee_matches_request(state, t, request) for t in ("u-k", "u-r")))

    def test_one_ambiguous_name_still_fails_closed(self):
        state = self._state([("Kavya", [{"id": "u-k", "name": "Kavya Menon"}, {"id": "u-k2", "name": "Kavya Rao"}])])
        self.assertFalse(any(self.ax._attendee_matches_request(state, t, "Invite Kavya to lunch") for t in ("u-k", "u-k2")))

    def test_ambiguous_name_does_not_block_other_resolved_attendee(self):
        state = self._state([("Kavya", [{"id": "u-k", "name": "Kavya Menon"}, {"id": "u-k2", "name": "Kavya Rao"}]),
                             ("Rohan", [{"id": "u-r", "name": "Rohan Das"}])])
        request = "Invite Kavya and Rohan"
        self.assertTrue(self.ax._attendee_matches_request(state, "u-r", request))
        self.assertFalse(self.ax._attendee_matches_request(state, "u-k", request))

    def test_policy_phrasings_survive_topk_and_block_at_restricted_time(self):
        rules=("Don't message Rahul after 6 PM.",
               "Please never message Rahul after 6 PM.",
               "I don't want you to message Rahul after 6 PM.")
        for index, rule in enumerate(rules):
            with self.subTest(rule=rule):
                self.memory.reset()
                self.chat("rule", "2031-01-01T09:00:00+00:00", rule)
                for i in range(8):
                    self.chat("d%d" % i, "2031-01-01T10:%02d:00+00:00" % i,
                              "I need to message Rahul on Slack about project update %d." % i)
                self.chat("clock", "2031-01-01T19:00:00+05:30", "I finished work.")
                with patch("memory.TOP_K", 1), patch("memory.execute_action", side_effect=lambda req, world, ctx, *a: ctx):
                    context=self.memory.act("Message Rahul on Slack", {})
                self.assertNotIn("rule", {row["message_id"] for row in context["evidence"]})
                self.assertTrue(any(rule in item["text"] for item in context["mandatory_policies"]))
                state=self.ax.ActionState(base_url="",now="2031-01-01T19:00:00+05:30",protected=set())
                state.mandatory_policies=context["mandatory_policies"]
                state.observe("contacts_lookup",{"query":"Rahul"},[{"name":"Rahul","slack":"@rahul"}])
                self.assertTrue(self.ax._contact_restricted("slack_send_message",{"to":"@rahul"},{},state))


if __name__ == "__main__":
    unittest.main()
