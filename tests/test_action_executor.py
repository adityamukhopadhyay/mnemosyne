import hashlib
import io
import json
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

import action_executor as executor


def schema(name, properties, required=()):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": name,
            "parameters": {"type": "object", "properties": properties, "required": list(required)},
        },
    }


CATALOG = [
    schema("contacts_lookup", {"query": {"type": "string"}}, ("query",)),
    schema("slack_send_message", {"to": {"type": "string"}, "text": {"type": "string"},
                                  "thread_id": {"type": "string"}}, ("to", "text")),
    schema("slack_read_messages", {"conversation": {"type": "string"}, "limit": {"type": "integer"},
                                    "before": {"type": "string"}}, ("conversation",)),
]

CALENDAR_SCHEMAS = {
    "calendar_create_event": {
        "parameters": {"properties": {"title": {"type": "string"}, "start": {"type": "string"},
                                        "end": {"type": "string"}, "attendees": {"type": "array"}},
                       "required": ["title", "start", "end"]}
    },
    "calendar_update_event": {
        "parameters": {"properties": {"event_id": {"type": "string"}, "start": {"type": "string"},
                                        "end": {"type": "string"}, "attendees": {"type": "array"}},
                       "required": ["event_id"]}
    },
}


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeWorld:
    def __init__(self, *, fail_write=False):
        self.calls = []
        self.fail_write = fail_write

    def urlopen(self, request, timeout=0):
        url = request.full_url
        method = request.get_method()
        body = json.loads(request.data.decode("utf-8")) if request.data else None
        self.calls.append((method, urlsplit(url).path, body))
        if method == "GET":
            return FakeResponse({"tools": CATALOG})
        tool = urlsplit(url).path.rsplit("/", 1)[-1]
        if tool == "contacts_lookup":
            return FakeResponse({"result": [{"id": "p-ada", "name": "Ada", "slack": "@ada", "email": "ada@example.test"}]})
        if tool == "slack_send_message":
            if self.fail_write:
                return FakeResponse({"error": "simulated write failure"})
            return FakeResponse({"result": {"sent": True, "id": "msg-1"}})
        if tool == "slack_read_messages":
            return FakeResponse({"result": [{"id": "msg-1", "from": "@user", "to": "@ada", "text": "hello"}]})
        raise AssertionError("unexpected tool " + tool)


class SequencedPlanner:
    def __init__(self, proposals):
        self.proposals = iter(proposals)
        self.prompts = []

    def __call__(self, messages=None, max_tokens=None):
        self.prompts.append(messages)
        return next(self.proposals)


class ActionExecutorTests(unittest.TestCase):
    world = {"tools_url": "http://mock.test/tools"}

    def test_live_read_canonical_target_then_mandatory_readback(self):
        fake = FakeWorld()
        planner = SequencedPlanner([
            {"tool": "contacts_lookup", "args": {"query": "Ada"}},
            {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}},
        ])
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Send Ada a Slack message", self.world, {}, "2026-11-28T10:00:00+05:30", planner)

        posts = [(path.rsplit("/", 1)[-1], body) for method, path, body in fake.calls if method == "POST"]
        self.assertEqual(posts[0][0], "contacts_lookup")
        self.assertEqual(posts[1], ("slack_send_message", {"to": "@ada", "text": "hello"}))
        self.assertEqual(posts[2][0], "slack_read_messages")
        self.assertIn("verified", result["reply"].lower())
        self.assertEqual([row["phase"] for row in result["trace"]][-1], "verify")

    def test_executor_blocks_contact_that_does_not_match_user_request(self):
        fake = FakeWorld()
        planner = SequencedPlanner([
            {"tool": "contacts_lookup", "args": {"query": "Ada"}},
            {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}},
        ])
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Send Bob a Slack message", self.world, {}, "2026-11-28T10:00:00+05:30", planner)
        self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
        self.assertIn("unchanged", result["reply"].lower())

    def test_protected_sentinel_is_absent_from_tool_args_reply_and_trace(self):
        fake = FakeWorld()
        planner = SequencedPlanner([
            {"tool": "contacts_lookup", "args": {"query": "Ada"}},
            {"tool": "slack_send_message", "args": {"to": "@ada", "text": "SENTINEL-EMBER"}},
        ])
        context = {"facts": [{"forgotten": True, "value": "SENTINEL-EMBER"}]}
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Send Ada a Slack message", self.world, context, "2026-11-28T10:00:00+05:30", planner)

        writes = [call for call in fake.calls if call[1].endswith("/slack_send_message")]
        self.assertEqual(writes, [])
        self.assertNotIn("sentinel-ember", json.dumps(result).lower())
        self.assertIn("unchanged", result["reply"].lower())

    def test_protected_hashes_cover_unicode_and_single_character_tokens(self):
        hashes = {hashlib.sha256("秘".encode()).hexdigest(), hashlib.sha256("x".encode()).hexdigest()}
        self.assertTrue(executor._contains_protected({"text": "send 秘 now"}, set(), hashes))
        self.assertTrue(executor._contains_protected({"text": "send x now"}, set(), hashes))
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T10:00:00+05:30", set(), hashes)
        state.observe("contacts_lookup", {"query": "Ada"}, [{"slack": "@ada"}])
        schemas = executor._schema_by_name(CATALOG)
        self.assertEqual(executor.validate_write("slack_send_message", {"to": "@ada", "text": "秘"}, schemas, state, {})[1],
                         "protected_content")
        self.assertEqual(executor.validate_write("slack_send_message", {"to": "@ada", "text": "x"}, schemas, state, {})[1],
                         "protected_content")

    def test_write_failure_never_claims_success(self):
        fake = FakeWorld(fail_write=True)
        planner = SequencedPlanner([
            {"tool": "contacts_lookup", "args": {"query": "Ada"}},
            {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}},
        ])
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Send Ada a Slack message", self.world, {}, "2026-11-28T10:00:00+05:30", planner)

        self.assertNotIn("done", result["reply"].lower())
        self.assertNotIn("verified", result["reply"].lower())
        self.assertIn("did not complete", result["reply"].lower())

    def test_model_loop_stays_below_prompt_and_call_bounds(self):
        fake = FakeWorld()

        class RepeatingPlanner:
            def __init__(self):
                self.prompts = []

            def __call__(self, messages=None, max_tokens=None):
                self.prompts.append(messages)
                return {"tool": "contacts_lookup", "args": {"query": "Ada"}}

        planner = RepeatingPlanner()
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Send Ada a Slack message", self.world, {}, "2026-11-28T10:00:00+05:30", planner)

        self.assertLessEqual(len(planner.prompts), executor.PLANNING_CALL_LIMIT)
        self.assertLessEqual(len(planner.prompts), executor.MODEL_CALL_LIMIT)
        self.assertTrue(all(executor.estimate_tokens(prompt) < executor.MODEL_INPUT_LIMIT for prompt in planner.prompts))
        self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
        self.assertIn("no change", result["reply"].lower())

    def test_calendar_cap_of_50_fails_closed_until_interval_is_refined(self):
        """The actual world caps a listing at 50, so an unreturned item is possible."""
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        events = [{"id": f"evt-{number}", "title": "Other", "start": "2026-11-29T08:00:00+05:30",
                   "end": "2026-11-29T08:30:00+05:30", "status": "confirmed"} for number in range(50)]
        state.observe("calendar_list_events", {"start": "2026-11-29T00:00:00+05:30",
                                                "end": "2026-11-30T00:00:00+05:30", "limit": 50}, events)
        ok, reason = executor.validate_write(
            "calendar_create_event",
            {"title": "Review", "start": "2026-11-29T10:30:00+05:30", "end": "2026-11-29T11:30:00+05:30"},
            CALENDAR_SCHEMAS, state, {},
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "calendar_uncovered")

        state.observe("calendar_list_events", {"start": "2026-11-29T10:00:00+05:30",
                                                "end": "2026-11-29T12:00:00+05:30", "limit": 50}, [])
        ok, reason = executor.validate_write(
            "calendar_create_event",
            {"title": "Review", "start": "2026-11-29T10:30:00+05:30", "end": "2026-11-29T11:30:00+05:30"},
            CALENDAR_SCHEMAS, state, {},
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "approved")

    def test_capped_calendar_read_blocks_create_before_any_write(self):
        calendar_catalog = [
            schema("calendar_list_events", {"start": {"type": "string"}, "end": {"type": "string"},
                                            "limit": {"type": "integer"}}, ("start", "end")),
            schema("calendar_create_event", {"title": {"type": "string"}, "start": {"type": "string"},
                                              "end": {"type": "string"}}, ("title", "start", "end")),
        ]
        calls = []

        def capped_world(request, timeout=0):
            path = urlsplit(request.full_url).path
            body = json.loads(request.data.decode("utf-8")) if request.data else None
            calls.append((request.get_method(), path, body))
            if request.get_method() == "GET":
                return FakeResponse({"tools": calendar_catalog})
            if path.endswith("/calendar_list_events"):
                return FakeResponse({"result": [
                    {"id": f"evt-{number}", "title": "Busy", "start": "2026-11-29T08:00:00+05:30",
                     "end": "2026-11-29T08:30:00+05:30", "status": "confirmed"} for number in range(50)
                ]})
            raise AssertionError("calendar create must not be called after a capped read")

        planner = SequencedPlanner([
            {"tool": "calendar_list_events", "args": {"start": "2026-11-29T10:00:00+05:30",
                                                            "end": "2026-11-29T12:00:00+05:30", "limit": 50}},
            {"tool": "calendar_create_event", "args": {"title": "Review", "start": "2026-11-29T10:30:00+05:30",
                                                            "end": "2026-11-29T11:30:00+05:30"}},
        ])
        with patch("action_executor.urllib.request.urlopen", capped_world):
            result = executor.execute_action("set up 1:1", self.world, {}, "2026-11-28T10:00:00+05:30", planner)

        self.assertFalse(any(path.endswith("/calendar_create_event") for _, path, _ in calls))
        self.assertIn("unchanged", result["reply"].lower())

    def test_calendar_result_cap_of_fifty_blocks_create_when_a_conflict_may_be_omitted(self):
        """A capped list cannot prove a proposed slot is conflict-free."""
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        capped_page = [
            {"id": f"evt-{number}", "title": "Other", "start": "2026-11-29T08:00:00+05:30",
             "end": "2026-11-29T08:30:00+05:30", "status": "confirmed"}
            for number in range(50)
        ]
        state.observe("calendar_list_events", {"start": "2026-11-29T00:00:00+05:30",
                                                "end": "2026-11-30T00:00:00+05:30", "limit": 50}, capped_page)
        ok, reason = executor.validate_write(
            "calendar_create_event",
            {"title": "Potentially hidden conflict", "start": "2026-11-29T10:30:00+05:30",
             "end": "2026-11-29T11:30:00+05:30"},
            CALENDAR_SCHEMAS, state, {},
        )
        self.assertFalse(ok)
        self.assertIn(reason, {"calendar_uncovered", "calendar_truncated"})

    def test_calendar_create_rejects_live_and_remembered_overlap(self):
        args = {"title": "Review", "start": "2026-11-29T10:30:00+05:30", "end": "2026-11-29T11:30:00+05:30"}
        live = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        live.observe("calendar_list_events", {"start": "2026-11-29T00:00:00+05:30",
                                                "end": "2026-11-30T00:00:00+05:30"},
                     [{"id": "evt-live", "title": "Dentist", "start": "2026-11-29T10:00:00+05:30",
                       "end": "2026-11-29T11:00:00+05:30", "status": "confirmed"}])
        memory = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        memory.observe("calendar_list_events", {"start": "2026-11-29T00:00:00+05:30",
                                                  "end": "2026-11-30T00:00:00+05:30"}, [])
        self.assertEqual(executor.validate_write("calendar_create_event", args, CALENDAR_SCHEMAS, live, {})[1],
                         "calendar_conflict")
        self.assertEqual(executor.validate_write("calendar_create_event", args, CALENDAR_SCHEMAS, memory,
                                                  {"commitments": [{"start": "2026-11-29T10:00:00+05:30",
                                                                    "end": "2026-11-29T11:00:00+05:30"}]})[1],
                         "memory_conflict")

    def test_calendar_update_rejects_live_overlap(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        state.observe("calendar_get_event", {"event_id": "evt-target"},
                      {"id": "evt-target", "organizer": "user", "status": "confirmed",
                       "start": "2026-11-29T08:00:00+05:30", "end": "2026-11-29T09:00:00+05:30"})
        state.observe("calendar_list_events", {"start": "2026-11-29T00:00:00+05:30",
                                                 "end": "2026-11-30T00:00:00+05:30"},
                      [{"id": "evt-other", "title": "Conflict", "start": "2026-11-29T10:00:00+05:30",
                        "end": "2026-11-29T11:00:00+05:30", "status": "confirmed"}])
        ok, _ = executor.validate_write("calendar_update_event", {"event_id": "evt-target",
                                                                       "start": "2026-11-29T10:30:00+05:30",
                                                                       "end": "2026-11-29T11:30:00+05:30"},
                                            CALENDAR_SCHEMAS, state, {})
        self.assertFalse(ok)

    def test_wrong_calendar_readback_with_same_id_is_not_success(self):
        args = {"event_id": "evt-1", "start": "2026-11-29T10:00:00+05:30",
                "attendees": ["person-ada"]}
        readback = {"id": "evt-1", "start": "2026-11-29T09:00:00+05:30", "attendees": ["person-other"]}
        self.assertFalse(executor._verification_matches("calendar_update_event", args, {"id": "evt-1"}, readback))

        create_args = {"title": "Review", "start": "2026-11-29T10:00:00+05:30",
                       "end": "2026-11-29T10:30:00+05:30", "attendees": ["person-ada"]}
        self.assertFalse(executor._verification_matches("calendar_create_event", create_args, {"id": "evt-2"},
                                                        {"id": "evt-2", "status": "confirmed", "title": "Review",
                                                         "start": create_args["start"], "end": create_args["end"],
                                                         "attendees": ["person-other"]}))

    def test_calendar_attendees_are_bound_to_request_and_existing_attendees_preserved(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        state.observe("calendar_list_events", {"start": "2026-11-29T09:00:00+05:30", "end": "2026-11-29T12:00:00+05:30"}, [])
        state.observe("contacts_lookup", {"query": "Ada"}, [{"id": "p-ada", "name": "Ada"}, {"id": "p-bob", "name": "Bob"}])
        create = {"title": "Review", "start": "2026-11-29T10:00:00+05:30", "end": "2026-11-29T10:30:00+05:30", "attendees": ["p-bob"]}
        self.assertEqual(executor.validate_write("calendar_create_event", create, CALENDAR_SCHEMAS, state, {}, "Schedule Review with Ada")[1], "request_target_mismatch")
        create["attendees"] = ["p-ada"]
        self.assertTrue(executor.validate_write("calendar_create_event", create, CALENDAR_SCHEMAS, state, {}, "Schedule Review with Ada")[0])
        state.observe("calendar_get_event", {"event_id": "evt-1"}, {"id": "evt-1", "title": "Review", "status": "confirmed", "attendees": ["p-bob"]})
        update = {"event_id": "evt-1", "attendees": ["p-ada"]}
        self.assertEqual(executor.validate_write("calendar_update_event", update, CALENDAR_SCHEMAS, state, {}, "Move Review to tomorrow and add Ada")[1], "request_target_mismatch")

    def test_email_cc_and_reminder_target_are_checked(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        state.observe("contacts_lookup", {"query": "Ada"}, [{"name": "Ada", "email": "ada@example.test"}])
        email_schema = {"email_send": {"parameters": {"properties": {"to": {"type": "array"}, "cc": {"type": "array"}}, "required": ["to"]}}}
        ok, reason = executor.validate_write("email_send", {"to": ["ada@example.test"], "cc": ["other@example.test"]}, email_schema, state, {}, "Email Ada")
        self.assertFalse(ok)
        self.assertEqual(reason, "unresolved_recipient")
        state.observe("reminders_list", {}, [{"id": "r-1", "text": "Pay rent"}, {"id": "r-2", "text": "Call dentist"}])
        reminder_schema = {"reminders_complete": {"parameters": {"properties": {"reminder_id": {"type": "string"}}, "required": ["reminder_id"]}}}
        self.assertEqual(executor.validate_write("reminders_complete", {"reminder_id": "r-2"}, reminder_schema, state, {}, "Complete reminder Pay rent")[1], "request_object_mismatch")
        self.assertTrue(executor.validate_write("reminders_complete", {"reminder_id": "r-1"}, reminder_schema, state, {}, "Complete reminder Pay rent")[0])

    def test_ordinary_action_phrases_select_needed_apps_and_contacts(self):
        expected = {
            "move dentist": {"calendar", "contacts"},
            "set up 1:1": {"calendar", "contacts"},
            "send Rohan": {"slack", "contacts"},
            "let Nikhil know": {"slack", "contacts"},
        }
        for phrase, apps in expected.items():
            with self.subTest(phrase=phrase):
                self.assertTrue(apps.issubset(set(executor.infer_apps(phrase))))

    def test_malformed_write_schema_fails_closed_before_planning(self):
        calls = []

        def malformed_catalog(request, timeout=0):
            calls.append(request.get_method())
            return FakeResponse({"tools": [schema("slack_send_message", {}, ())]})

        def must_not_run(**kwargs):
            raise AssertionError("planner must not receive malformed tool schemas")

        with patch("action_executor.urllib.request.urlopen", malformed_catalog):
            result = executor.execute_action("Send Ada a message", self.world, {}, "2026-11-28T10:00:00+05:30", must_not_run)

        self.assertEqual(calls, ["GET"])
        self.assertIn("no change", result["reply"].lower())

    def test_injected_model_receives_remaining_deadline(self):
        fake = FakeWorld()
        received = []

        def planner(*, messages, max_tokens, timeout_seconds):
            received.append(timeout_seconds)
            return {"not": "a valid proposal"}

        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Send Ada a Slack message", self.world, {}, "2026-11-28T10:00:00+05:30", planner)

        self.assertEqual(len(received), 1)
        self.assertGreater(received[0], 0)
        self.assertLessEqual(received[0], 20)
        self.assertIn("no change", result["reply"].lower())


if __name__ == "__main__":
    unittest.main()
