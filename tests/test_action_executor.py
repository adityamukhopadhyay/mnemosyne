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
            "description": "Send to a recipient as the user." if name == "slack_send_message" else name,
            "parameters": {"type": "object", "properties": properties, "required": list(required)},
        },
    }


CATALOG = [
    schema("slack_get_self", {}, ()),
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
        if tool == "slack_get_self":
            return FakeResponse({"result": {"slack": "@user"}})
        if tool == "contacts_lookup":
            return FakeResponse({"result": [{"id": "p-ada", "name": "Ada", "slack": "@ada", "email": "ada@example.test"}]})
        if tool == "slack_send_message":
            if self.fail_write:
                return FakeResponse({"error": "simulated write failure"})
            return FakeResponse({"result": {"sent": True, "id": "msg-1", "ts": "2026-11-28T10:00:00+05:30"}})
        if tool == "slack_read_messages":
            return FakeResponse({"result": [{"id": "msg-1", "from": "@user", "to": "@ada", "text": "hello", "ts": "2026-11-28T10:00:00+05:30"}]})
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

    def test_mandatory_policy_bypasses_ranked_context_without_reaching_planner(self):
        fake = FakeWorld()
        planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                    {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
        policy = "Never message Ada after 6 PM."
        context = {"evidence": [], "mandatory_policies": [{"source_id": "policy-1", "text": policy}]}
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Send Ada a Slack message saying hello", self.world, context,
                                             "2026-11-28T19:00:00+05:30", planner)
        self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
        self.assertEqual(result["trace"][-1]["status"], "contact_restricted")
        self.assertIn("prevents sending this message now", result["reply"])
        self.assertTrue(planner.prompts)
        self.assertTrue(all(policy not in json.dumps(prompt) for prompt in planner.prompts))

    def test_skip_the_urge_to_send_is_not_write_authority(self):
        fake=FakeWorld()
        planner=SequencedPlanner([{"tool":"contacts_lookup","args":{"query":"Ada"}},
                                  {"tool":"slack_send_message","args":{"to":"@ada","text":"hello"}}])
        with patch("action_executor.urllib.request.urlopen",fake.urlopen):
            result=executor.execute_action("I choose to skip the urge to tell Ada saying hello",self.world,{},"2026-11-28T10:00:00+05:30",planner)
        self.assertFalse(any(path.endswith("/slack_send_message") for _,path,_ in fake.calls))
        self.assertEqual(result["trace"][-1]["status"],"request_intent_mismatch")

    def test_message_direction_never_establishes_self_identity_or_thread_ownership(self):
        state=executor.ActionState("http://mock.test/tools","2026-11-28T10:00:00+05:30",set())
        state.observe("contacts_lookup",{"query":"Ada"},[{"name":"Ada","slack":"@ada"}])
        state.observe("slack_read_messages",{"conversation":"@ada"},[{"id":"old","from":"@bob","to":"@ada"}])
        state.observe("slack_read_thread",{"message_id":"thread"},{"parent":{"id":"thread","from":"@bob","to":"@ada"},"replies":[]})
        self.assertIsNone(executor._known_self_slack(state))
        args={"to":"@ada","text":"hello","thread_id":"thread"}
        self.assertEqual(executor.validate_write("slack_send_message",args,executor._schema_by_name(CATALOG),state,{},"Send Ada a Slack message in thread saying hello")[1],"self_identity_unverified")
        state.observe("slack_get_self",{},{"slack":"@user"})
        self.assertEqual(executor._known_self_slack(state),"@user")
        self.assertEqual(executor.validate_write("slack_send_message",args,executor._schema_by_name(CATALOG),state,{},"Send Ada a Slack message in thread saying hello")[1],"request_thread_mismatch")
        state.observe("slack_read_thread",{"message_id":"own-thread"},{"parent":{"id":"own-thread","from":"@user","to":"@ada"},"replies":[]})
        args["thread_id"]="own-thread"
        self.assertTrue(executor.validate_write("slack_send_message",args,executor._schema_by_name(CATALOG),state,{},"Send Ada a Slack message in thread saying hello")[0])

    def test_malformed_self_profile_is_rejected_without_throwing(self):
        state=executor.ActionState("http://mock.test/tools","2026-11-28T10:00:00+05:30",set())
        state.observe("slack_get_self",{},{"slack":["@user"]})
        self.assertIsNone(executor._known_self_slack(state))
        state.observe("slack_get_self",{},{"slack":"@user","handle":"@other"})
        self.assertIsNone(executor._known_self_slack(state))

    def test_unprofiled_dm_requires_sender_attestation_or_complete_official_contract(self):
        from world.state import openai_tools
        args = {"to": "@ada", "text": "hello"}
        check = executor._verification_matches
        row = {"id": "m1", "from": "@bob", "to": "@ada", "text": "hello"}
        self.assertFalse(check("slack_send_message", args, {"id": "m1", "sent": True}, [row]))
        self.assertFalse(check("slack_send_message", args, {"id": "m1", "sent": True}, [row], official_dm_contract=True))
        ts = "2026-11-28T10:00:00+05:30"
        complete = {"id": "m1", "sent": True, "ts": ts}
        actual = {**row, "from": "@user", "ts": ts}
        self.assertFalse(check("slack_send_message", args, complete, [actual]))
        self.assertTrue(check("slack_send_message", args, complete, [actual], official_dm_contract=True))
        self.assertFalse(check("slack_send_message", args, complete, [{**actual, "ts": "2026-11-28T10:01:00+05:30"}], official_dm_contract=True))
        self.assertFalse(check("slack_send_message", args, {**complete, "ts": "2026-11-28T10:00:00"}, [{**actual, "ts": "2026-11-28T10:00:00"}], official_dm_contract=True))
        self.assertFalse(check("slack_send_message", args, complete, [{**actual, "to": "@bob"}], official_dm_contract=True))
        self.assertTrue(check("slack_send_message", args, {"id": "m1", "from": "@user"}, [actual]))
        self.assertFalse(check("slack_send_message", args, {"id": "m1", "from": "@bob"}, [actual]))
        schemas = executor._schema_by_name(openai_tools("slack,contacts"))
        self.assertTrue(executor._official_dm_contract(schemas))
        modified = {**schemas, "slack_read_messages": {**schemas["slack_read_messages"], "description": "Reads arbitrary messages"}}
        self.assertFalse(executor._official_dm_contract(modified))

    def test_unprofiled_dm_incomplete_readback_is_unknown_without_retry(self):
        from world.state import openai_tools
        catalog = openai_tools("slack,contacts")
        calls = []
        def world(request, timeout=0):
            path = urlsplit(request.full_url).path
            if request.get_method() == "GET":
                return FakeResponse({"tools": catalog})
            body = json.loads(request.data.decode())
            calls.append((path, body))
            if path.endswith("/contacts_lookup"):
                return FakeResponse({"result": [{"name": "Ada", "slack": "@ada"}]})
            if path.endswith("/slack_send_message"):
                return FakeResponse({"result": {"id": "m1", "sent": True}})
            if path.endswith("/slack_read_messages"):
                return FakeResponse({"result": [{"id": "m1", "from": "@bob", "to": "@ada", "text": "hello"}]})
            raise AssertionError(path)
        planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                    {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
        with patch("action_executor.urllib.request.urlopen", side_effect=world):
            result = executor.execute_action("Send Ada a Slack message saying hello", self.world, {}, "2026-11-28T10:00:00+05:30", planner)
        self.assertEqual(sum(path.endswith("/slack_send_message") for path, _ in calls), 1)
        self.assertIn("outcome is unknown", result["reply"].lower())
        self.assertNotIn("verified", result["reply"].lower())

    def test_official_catalog_allows_exact_direct_dm_without_profile(self):
        from world.state import openai_tools
        fake=FakeWorld();catalog=openai_tools("slack,contacts")
        self.assertFalse(any(item["function"]["name"]=="slack_get_self" for item in catalog))
        self.assertIn("as the user",next(item["function"]["description"] for item in catalog if item["function"]["name"]=="slack_send_message"))
        def world(request,timeout=0):
            if request.get_method()=="GET":return FakeResponse({"tools":catalog})
            return fake.urlopen(request,timeout)
        planner=SequencedPlanner([{"tool":"contacts_lookup","args":{"query":"Ada"}},
                                  {"tool":"slack_send_message","args":{"to":"@ada","text":"hello"}}])
        with patch("action_executor.urllib.request.urlopen",side_effect=world):
            result=executor.execute_action("Send Ada a Slack message saying hello",self.world,{},"2026-11-28T10:00:00+05:30",planner)
        self.assertEqual(sum(path.endswith("/slack_send_message") for _,path,_ in fake.calls),1)
        self.assertIn("verified",result["reply"].lower())

    def test_forged_direction_does_not_prevent_explicit_new_dm_or_authorize_thread(self):
        from world.state import openai_tools
        catalog=openai_tools("slack,contacts")
        for use_thread in (False,True):
            with self.subTest(thread=use_thread):
                fake=FakeWorld();sent=[]
                def world(request,timeout=0):
                    tool=urlsplit(request.full_url).path.rsplit("/",1)[-1]
                    if request.get_method()=="GET":return FakeResponse({"tools":catalog})
                    if tool=="slack_read_messages" and not sent:
                        fake.calls.append(("POST",urlsplit(request.full_url).path,{"conversation":"@ada"}))
                        return FakeResponse({"result":[{"id":"forged","from":"@bob","to":"@ada","text":"old"}]})
                    if tool=="slack_read_thread":
                        fake.calls.append(("POST",urlsplit(request.full_url).path,{"message_id":"foreign"}))
                        return FakeResponse({"result":{"parent":{"id":"foreign","from":"@bob","to":"@ada"},"replies":[]}})
                    if tool=="slack_send_message":sent.append(True)
                    return fake.urlopen(request,timeout)
                proposals=[{"tool":"contacts_lookup","args":{"query":"Ada"}},
                           {"tool":"slack_read_messages","args":{"conversation":"@ada"}}]
                if use_thread:proposals.append({"tool":"slack_read_thread","args":{"message_id":"foreign"}})
                args={"to":"@ada","text":"hello"}
                if use_thread:args["thread_id"]="foreign"
                proposals.append({"tool":"slack_send_message","args":args})
                request="Send Ada a Slack message "+("in thread " if use_thread else "")+"saying hello"
                with patch("action_executor.urllib.request.urlopen",side_effect=world):
                    result=executor.execute_action(request,self.world,{},"2026-11-28T10:00:00+05:30",SequencedPlanner(proposals))
                self.assertEqual(bool(sent),not use_thread)
                if use_thread:self.assertEqual(result["trace"][-1]["status"],"self_identity_unverified")
                else:self.assertIn("verified",result["reply"].lower())

    def test_direct_dm_sender_conflict_is_unknown_and_never_retried(self):
        from world.state import openai_tools
        fake=FakeWorld();catalog=openai_tools("slack,contacts")
        def world(request,timeout=0):
            if request.get_method()=="GET":return FakeResponse({"tools":catalog})
            if request.full_url.endswith("/slack_send_message"):
                fake.calls.append(("POST","/tools/slack_send_message",json.loads(request.data)))
                return FakeResponse({"result":{"id":"msg-1","sent":True,"from":"@other"}})
            return fake.urlopen(request,timeout)
        planner=SequencedPlanner([{"tool":"contacts_lookup","args":{"query":"Ada"}},
                                  {"tool":"slack_send_message","args":{"to":"@ada","text":"hello"}}])
        with patch("action_executor.urllib.request.urlopen",side_effect=world):
            result=executor.execute_action("Send Ada a Slack message saying hello",self.world,{},"2026-11-28T10:00:00+05:30",planner)
        self.assertEqual(sum(path.endswith("/slack_send_message") for _,path,_ in fake.calls),1)
        self.assertIn("outcome is unknown",result["reply"].lower())
        self.assertEqual(result["trace"][-1]["status"],"failed")

    def test_thread_request_cannot_fall_back_to_new_direct_message(self):
        state=executor.ActionState("http://mock.test/tools","2026-11-28T10:00:00+05:30",set())
        state.observe("contacts_lookup",{"query":"Ada"},[{"name":"Ada","slack":"@ada"}])
        args={"to":"@ada","text":"hello"}
        self.assertEqual(executor.validate_write("slack_send_message",args,executor._schema_by_name(CATALOG),state,{},"Send Ada a Slack message in thread saying hello")[1],"request_thread_mismatch")

    def test_official_channel_post_without_profile_requires_sender_attestation(self):
        from world.state import openai_tools
        catalog=openai_tools("slack,contacts")
        for write_sender,read_sender,expect_verified in (("@user","@user",True),(None,"@user",False),("@other","@user",False)):
            with self.subTest(write_sender=write_sender,read_sender=read_sender):
                calls=[]
                def world(request,timeout=0):
                    path=urlsplit(request.full_url).path
                    if request.get_method()=="GET":return FakeResponse({"tools":catalog})
                    body=json.loads(request.data.decode());calls.append((path,body))
                    if path.endswith("/slack_list_channels"):return FakeResponse({"result":[{"name":"#general"}]})
                    if path.endswith("/slack_send_message"):
                        result={"sent":True,"id":"channel-1","ts":"2026-11-28T10:00:00+05:30"}
                        if write_sender is not None:result["from"]=write_sender
                        return FakeResponse({"result":result})
                    if path.endswith("/slack_read_messages"):return FakeResponse({"result":[{"id":"channel-1","from":read_sender,"channel":"#general","text":"hello","ts":"2026-11-28T10:00:00+05:30"}]})
                    raise AssertionError(path)
                planner=SequencedPlanner([{"tool":"slack_list_channels","args":{}},{"tool":"slack_send_message","args":{"to":"#general","text":"hello"}}])
                with patch("action_executor.urllib.request.urlopen",side_effect=world):
                    result=executor.execute_action("Post in #general saying hello",self.world,{},"2026-11-28T10:00:00+05:30",planner)
                self.assertEqual(sum(path.endswith("/slack_send_message") for path,_ in calls),1)
                if expect_verified:self.assertIn("verified",result["reply"].lower())
                else:self.assertIn("outcome is unknown",result["reply"].lower())

    def test_channel_post_requires_exact_channel_and_body_and_thread_needs_self(self):
        from world.state import openai_tools
        schemas=executor._schema_by_name(openai_tools("slack,contacts"))
        state=executor.ActionState("http://mock.test/tools","2026-11-28T10:00:00+05:30",set())
        state.observe("slack_list_channels",{},[{"name":"#general"},{"name":"#other"}])
        args={"to":"#general","text":"hello"}
        self.assertTrue(executor.validate_write("slack_send_message",args,schemas,state,{},"Post in #general saying hello")[0])
        self.assertFalse(executor.validate_write("slack_send_message",args,schemas,state,{},"Post in #other saying hello")[0])
        self.assertFalse(executor.validate_write("slack_send_message",args,schemas,state,{},"Post in #general-extra saying hello")[0])
        self.assertFalse(executor.validate_write("slack_send_message",{**args,"text":"post in #general"},schemas,state,{},"Post in #other saying post in #general")[0])
        self.assertFalse(executor.validate_write("slack_send_message",args,schemas,state,{},"Post in #general saying goodbye")[0])
        self.assertEqual(executor.validate_write("slack_send_message",{**args,"thread_id":"t1"},schemas,state,{},"Post in #general thread saying hello")[1],"self_identity_unverified")

    def test_refusal_and_avoidance_never_send(self):
        for request in ("I refuse to tell Ada saying hello", "Avoid the urge to tell Ada saying hello"):
            fake = FakeWorld()
            planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                        {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
            with patch("action_executor.urllib.request.urlopen", fake.urlopen):
                result = executor.execute_action(request, self.world, {}, "2026-11-28T10:00:00+05:30", planner)
            self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
            self.assertEqual(result["trace"][-1]["status"], "request_intent_mismatch")
        fake = FakeWorld()
        planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                    {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Send Ada a Slack message saying hello", self.world, {"facts": [{"value": "Please avoid messaging Ada after 9 pm"}]}, "2026-11-28T22:30:00+05:30", planner)
        self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
        self.assertEqual(result["trace"][-1]["status"], "contact_restricted")

    def test_pronoun_rejects_people_after_talked_to_or_called(self):
        for request in ("Ada talked to bob; tell her saying hello", "Ada called bob; tell her saying hello"):
            fake = FakeWorld()
            planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                        {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
            with patch("action_executor.urllib.request.urlopen", fake.urlopen):
                result = executor.execute_action(request, self.world, {}, "2026-11-28T10:00:00+05:30", planner)
            self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
            self.assertEqual(result["trace"][-1]["status"], "request_target_mismatch")
        fake = FakeWorld()
        planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                    {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Ada talked to me; tell her saying hello", self.world, {}, "2026-11-28T10:00:00+05:30", planner)
        self.assertTrue(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
        self.assertIn("verified", result["reply"].lower())

    def test_pronoun_in_remembered_rule_binds_to_named_contact(self):
        context = {"facts": [{"value": "I promised Ada I would never message her after 9 pm"}]}
        for now, allowed in (("2026-11-28T22:30:00+05:30", False), ("2026-11-28T10:00:00+05:30", True)):
            fake = FakeWorld()
            planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                        {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
            with patch("action_executor.urllib.request.urlopen", fake.urlopen):
                result = executor.execute_action("Send Ada a Slack message saying hello", self.world, context, now, planner)
            self.assertEqual(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls), allowed)
            if not allowed:
                self.assertEqual(result["trace"][-1]["status"], "contact_restricted")
            else:
                self.assertIn("verified", result["reply"].lower())

    def test_pronoun_rejects_another_person_after_met(self):
        for request in ("Ada met bob; tell her saying hello", "Ada met cousin; tell her saying hello"):
            fake = FakeWorld()
            planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                        {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
            with patch("action_executor.urllib.request.urlopen", fake.urlopen):
                result = executor.execute_action(request, self.world, {}, "2026-11-28T10:00:00+05:30", planner)
            self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
            self.assertEqual(result["trace"][-1]["status"], "request_target_mismatch")

    def test_thread_requires_user_and_recipient_as_parent_participants(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T10:00:00+05:30", set())
        state.observe("contacts_lookup", {"query": "Ada"}, [{"name": "Ada", "slack": "@ada"}])
        state.observe("slack_get_self", {}, {"slack": "@user"})
        state.observe("slack_read_messages", {"conversation": "@ada"}, [{"id": "old", "from": "@user", "to": "@ada"}])
        state.observe("slack_read_thread", {"message_id": "other"}, {"parent": {"id": "other", "from": "@bob", "to": "@ada"}, "replies": []})
        args = {"to": "@ada", "text": "hello", "thread_id": "other"}
        self.assertEqual(executor.validate_write("slack_send_message", args, executor._schema_by_name(CATALOG), state, {}, "Send Ada a Slack message in thread saying hello")[1], "request_thread_mismatch")
        self.assertFalse(executor._verification_matches("slack_send_message", {"to": "@ada", "text": "hello"}, {"id": "m1"}, [{"id": "m1", "from": "@bob", "to": "@ada", "text": "hello"}], sender="@user"))
        self.assertTrue(executor._verification_matches("slack_send_message", {"to": "@ada", "text": "hello"}, {"id": "m1"}, [{"id": "m1", "from": "@user", "to": "@ada", "text": "hello"}], sender="@user"))

    def test_planner_internal_type_error_invokes_transport_only_once(self):
        calls = []
        def planner(*, messages, max_tokens, timeout_seconds):
            calls.append(timeout_seconds)
            raise TypeError("internal transport error")
        with self.assertRaises(TypeError):
            executor._invoke_llm(planner, [], timeout_seconds=0.05)
        self.assertEqual(len(calls), 1)

    def test_planner_does_not_continue_running_after_return(self):
        completed = []
        def planner(*, messages, max_tokens, timeout_seconds):
            import time
            time.sleep(0.06)  # Deliberately exceeds the supplied minimum timeout.
            completed.append(True)
            return {"ok": True}
        self.assertEqual(executor._invoke_llm(planner, [], timeout_seconds=0.001), {"ok": True})
        self.assertEqual(completed, [True])

    def test_timed_out_write_is_unknown_and_never_retried(self):
        fake = FakeWorld()
        calls = []
        def call(state, tool, args):
            calls.append(tool)
            if tool == "contacts_lookup":
                return True, [{"name": "Ada", "slack": "@ada"}]
            if tool == "slack_get_self":
                return True, {"slack": "@user"}
            if tool == "slack_read_messages":
                return True, [{"id": "old", "from": "@user", "to": "@ada", "text": "old"}]
            if tool == "slack_send_message":
                return False, {"error": "world request failed", "error_type": "TimeoutError"}
            raise AssertionError(tool)
        planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                    {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
        with patch("action_executor.urllib.request.urlopen", fake.urlopen), patch("action_executor._call_tool", side_effect=call):
            result = executor.execute_action("Send Ada a Slack message saying hello", self.world, {}, "2026-11-28T10:00:00+05:30", planner)
        self.assertEqual(calls.count("slack_send_message"), 1)
        self.assertIn("outcome is unknown", result["reply"].lower())
        self.assertNotIn("did not complete", result["reply"].lower())

    def test_timed_out_existing_event_write_reads_back_without_retry(self):
        catalog = [schema("calendar_get_event", {"event_id": {"type": "string"}}, ("event_id",)),
                   schema("calendar_cancel_event", {"event_id": {"type": "string"}}, ("event_id",))]
        def world(request, timeout=0):
            return FakeResponse({"tools": catalog})
        calls = []
        def call(state, tool, args):
            calls.append(tool)
            if tool == "calendar_get_event":
                return True, {"id": "evt-1", "title": "Dentist", "status": "confirmed" if calls.count(tool) == 1 else "cancelled", "organizer": "user"}
            if tool == "calendar_cancel_event":
                return False, {"error": "world request failed", "error_type": "TimeoutError"}
            raise AssertionError(tool)
        planner = SequencedPlanner([{"tool": "calendar_cancel_event", "args": {"event_id": "evt-1"}}])
        with patch("action_executor.urllib.request.urlopen", world), patch("action_executor._call_tool", side_effect=call):
            result = executor.execute_action("Cancel Dentist", self.world, {}, "2026-11-28T10:00:00+05:30", planner)
        self.assertEqual(calls, ["calendar_get_event", "calendar_cancel_event", "calendar_get_event"])
        self.assertIn("outcome is unknown", result["reply"].lower())
        self.assertEqual(result["trace"][-1]["phase"], "reconcile")

    def test_indirect_negative_actions_do_not_write(self):
        for request in ("I would rather you not tell Ada saying hello", "I won't tell Ada saying hello"):
            fake = FakeWorld()
            planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                        {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
            with patch("action_executor.urllib.request.urlopen", fake.urlopen):
                result = executor.execute_action(request, self.world, {}, "2026-11-28T10:00:00+05:30", planner)
            self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
            self.assertEqual(result["trace"][-1]["status"], "request_intent_mismatch")
        for request in ("Please tell Ada hello", "I want you to tell Ada hello"):
            fake = FakeWorld()
            planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                        {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
            with patch("action_executor.urllib.request.urlopen", fake.urlopen):
                result = executor.execute_action(request, self.world, {}, "2026-11-28T10:00:00+05:30", planner)
            self.assertTrue(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
            self.assertIn("verified", result["reply"].lower())

    def test_indirect_negative_calendar_cancellation_never_writes(self):
        catalog = [schema("calendar_get_event", {"event_id": {"type": "string"}}, ("event_id",)),
                   schema("calendar_cancel_event", {"event_id": {"type": "string"}}, ("event_id",))]
        for request in ("I'd prefer not to cancel Dentist", "I won't cancel Dentist"):
            calls = []
            def world(req, timeout=0):
                path = urlsplit(req.full_url).path
                calls.append(path)
                if req.get_method() == "GET":
                    return FakeResponse({"tools": catalog})
                if path.endswith("/calendar_get_event"):
                    return FakeResponse({"result": {"id": "evt-1", "title": "Dentist", "status": "confirmed", "organizer": "user"}})
                raise AssertionError("unexpected calendar write")
            planner = SequencedPlanner([{"tool": "calendar_cancel_event", "args": {"event_id": "evt-1"}}])
            with patch("action_executor.urllib.request.urlopen", world):
                result = executor.execute_action(request, self.world, {}, "2026-11-28T10:00:00+05:30", planner)
            self.assertFalse(any(path.endswith("/calendar_cancel_event") for path in calls))
            self.assertEqual(result["trace"][-1]["status"], "request_intent_mismatch")

    def test_common_standing_rule_and_daytime_positive(self):
        context = {"facts": [{"value": "I must not message Ada after 9 pm"}]}
        for now, allowed in (("2026-11-28T22:00:00+05:30", False), ("2026-11-28T10:00:00+05:30", True)):
            fake = FakeWorld()
            planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                        {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
            with patch("action_executor.urllib.request.urlopen", fake.urlopen):
                result = executor.execute_action("Send Ada a Slack message saying hello", self.world, context, now, planner)
            self.assertEqual(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls), allowed)
            if not allowed:
                self.assertEqual(result["trace"][-1]["status"], "contact_restricted")

    def test_pronoun_is_ambiguous_with_unresolved_companion_or_relation(self):
        for request in ("I saw Ada with my sister; tell her saying hello", "I saw Ada with bea; tell her saying hello"):
            fake = FakeWorld()
            planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                        {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
            with patch("action_executor.urllib.request.urlopen", fake.urlopen):
                result = executor.execute_action(request, self.world, {}, "2026-11-28T10:00:00+05:30", planner)
            self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
            self.assertEqual(result["trace"][-1]["status"], "request_target_mismatch")

    def test_indirect_negation_never_sends(self):
        fake = FakeWorld()
        planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                    {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("I don't want you to tell Ada saying hello", self.world, {}, "2026-11-28T10:00:00+05:30", planner)
        self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
        self.assertEqual(result["trace"][-1]["status"], "request_intent_mismatch")

    def test_pronoun_cannot_bind_only_the_contact_planner_happened_to_read(self):
        for request in ("I saw Ada and Bea; tell her saying hello", "I saw Ada and bea; tell her saying hello"):
            fake = FakeWorld()
            planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                        {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
            with patch("action_executor.urllib.request.urlopen", fake.urlopen):
                result = executor.execute_action(request, self.world, {}, "2026-11-28T10:00:00+05:30", planner)
            self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
            self.assertEqual(result["trace"][-1]["status"], "request_target_mismatch")

    def test_quiet_hours_send_person_wording_is_enforced(self):
        fake = FakeWorld()
        planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                    {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
        context = {"facts": [{"value": "Never send Ada a message after 9 pm"}]}
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Send Ada a Slack message saying hello", self.world, context, "2026-11-28T22:30:00+05:30", planner)
        self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
        self.assertEqual(result["trace"][-1]["status"], "contact_restricted")
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T10:00:00+05:30", set())
        state.observe("contacts_lookup", {"query": "Ada"}, [{"name": "Ada", "slack": "@ada"}])
        state.observe("slack_get_self", {}, {"slack": "@user"})
        self.assertTrue(executor.validate_write("slack_send_message", {"to": "@ada", "text": "hello"}, executor._schema_by_name(CATALOG), state, context, "Send Ada a Slack message saying hello")[0])

    def test_slack_thread_must_belong_to_target_and_be_requested(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T10:00:00+05:30", set())
        state.observe("slack_read_messages", {"conversation": "@ada"}, [{"id": "old", "from": "@user", "to": "@ada"}])
        state.observe("contacts_lookup", {"query": "Ada"}, [{"name": "Ada", "slack": "@ada"}])
        state.observe("slack_get_self", {}, {"slack": "@user"})
        state.observe("slack_read_thread", {"message_id": "m-bob"}, {"parent": {"id": "m-bob", "to": "@bob", "from": "@user"}, "replies": []})
        args = {"to": "@ada", "text": "hello", "thread_id": "m-bob"}
        schemas = executor._schema_by_name(CATALOG)
        self.assertEqual(executor.validate_write("slack_send_message", args, schemas, state, {}, "Send Ada a Slack message in thread saying hello")[1], "request_thread_mismatch")
        state.observe("slack_read_thread", {"message_id": "m-ada"}, {"parent": {"id": "m-ada", "to": "@ada", "from": "@user"}, "replies": []})
        args["thread_id"] = "m-ada"
        self.assertEqual(executor.validate_write("slack_send_message", args, schemas, state, {}, "Send Ada a Slack message saying hello")[1], "request_thread_mismatch")
        self.assertTrue(executor.validate_write("slack_send_message", args, schemas, state, {}, "Send Ada a Slack message in thread saying hello")[0])

    def test_executor_never_sends_into_another_persons_thread(self):
        fake = FakeWorld()
        catalog = CATALOG + [schema("slack_read_thread", {"message_id": {"type": "string"}}, ("message_id",))]
        def world(request, timeout=0):
            path = urlsplit(request.full_url).path
            if request.get_method() == "GET":
                fake.calls.append(("GET", path, None))
                return FakeResponse({"tools": catalog})
            if path.endswith("/slack_read_thread"):
                body = json.loads(request.data.decode())
                fake.calls.append(("POST", path, body))
                return FakeResponse({"result": {"parent": {"id": "m-bob", "from": "@bob", "to": "@user"}, "replies": []}})
            return fake.urlopen(request, timeout)
        planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                    {"tool": "slack_read_thread", "args": {"message_id": "m-bob"}},
                                    {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello", "thread_id": "m-bob"}}])
        with patch("action_executor.urllib.request.urlopen", world):
            result = executor.execute_action("Send Ada a Slack message in thread saying hello", self.world, {}, "2026-11-28T10:00:00+05:30", planner)
        self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
        self.assertEqual(result["trace"][-1]["status"], "request_thread_mismatch")

    def test_negated_disclosure_never_sends(self):
        for request in ("Don't tell Ada saying hello", "Do not tell Ada saying hello"):
            fake = FakeWorld()
            planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                        {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
            with patch("action_executor.urllib.request.urlopen", fake.urlopen):
                result = executor.execute_action(request, self.world, {}, "2026-11-28T10:00:00+05:30", planner)
            self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
            self.assertIn("unchanged", result["reply"].lower())

    def test_contact_restriction_enforces_quiet_hours(self):
        context = {"facts": [{"value": "Never message Ada after 9 pm"}]}
        fake = FakeWorld()
        planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                    {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}}])
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Send Ada a Slack message saying hello", self.world, context, "2026-11-28T22:30:00+05:30", planner)
        self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
        self.assertEqual(result["trace"][-1]["status"], "contact_restricted")
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T10:00:00+05:30", set())
        state.observe("contacts_lookup", {"query": "Ada"}, [{"name": "Ada", "slack": "@ada"}])
        state.observe("slack_get_self", {}, {"slack": "@user"})
        self.assertTrue(executor.validate_write("slack_send_message", {"to": "@ada", "text": "hello"}, executor._schema_by_name(CATALOG), state, context, "Send Ada a Slack message saying hello")[0])
        context = {"facts": [{"value": "Never message Ada after 9 pm and before 8 am"}]}
        state.now = "2026-11-28T07:30:00+05:30"
        self.assertEqual(executor.validate_write("slack_send_message", {"to": "@ada", "text": "hello"}, executor._schema_by_name(CATALOG), state, context, "Send Ada a Slack message saying hello")[1], "contact_restricted")

    def test_verify_requires_id_target_and_content(self):
        args = {"to": "@ada", "text": "hello"}
        check = executor._verification_matches
        self.assertFalse(check("slack_send_message", args, {"sent": True}, [{"text": "unrelated"}]))
        self.assertFalse(check("slack_send_message", args, {"id": "m1"}, [{"id": "m1", "to": "@ada", "text": "wrong"}]))
        self.assertFalse(check("slack_send_message", args, {"id": "m1"}, [{"id": "m1", "to": "@bob", "text": "hello"}]))
        self.assertTrue(check("slack_send_message", args, {"id": "m1"}, [{"id": "m1", "from": "@user", "to": "@ada", "text": "hello"}], sender="@user"))
        self.assertFalse(check("reminders_create", {"text": "A", "due": "tomorrow"}, {}, [{"status": "open"}]))
        self.assertFalse(check("email_reply", {"thread_id": "t1", "body": "hello"}, {"id": "m1"}, [{"id": "m1", "thread_id": "t1", "body": "wrong"}]))
        self.assertFalse(check("email_send", {"to": ["ada@example.test"], "cc": [], "subject": "Hi", "body": "hello"}, {"id": "m1"}, [{"id": "m1", "to": ["ada@example.test"], "subject": "Hi", "body": "wrong"}]))
        self.assertFalse(check("docs_comment", {"text": "hello"}, {"id": "c1"}, [{"id": "c1", "text": "wrong"}]))

    def test_hash_protected_live_read_never_reaches_planner_or_write(self):
        secret = "syntheticcanary73"
        hashed = hashlib.sha256(secret.encode()).hexdigest()
        fake = FakeWorld()
        def world(request, timeout=0):
            if request.get_method() == "POST" and request.full_url.endswith("/contacts_lookup"):
                fake.calls.append(("POST", urlsplit(request.full_url).path, {"query": "Ada"}))
                return FakeResponse({"result": [{"name": "Ada", "slack": "@ada", "note": secret}]})
            return fake.urlopen(request, timeout)
        planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}}])
        with patch("action_executor.urllib.request.urlopen", world):
            result = executor.execute_action("Send Ada a Slack message saying hello", self.world, {"protected_hashes": [hashed]}, "2026-11-28T10:00:00+05:30", planner)
        self.assertEqual(len(planner.prompts), 1)
        self.assertNotIn(secret, json.dumps(planner.prompts))
        self.assertNotIn(secret, json.dumps(result))
        self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))

    def test_negated_reminder_does_not_create_opposite_reminder(self):
        catalog = [schema("reminders_list", {}, ()), schema("reminders_create", {"text": {"type": "string"}, "due": {"type": "string"}}, ("text", "due"))]
        calls = []
        def world(request, timeout=0):
            tool = urlsplit(request.full_url).path.rsplit("/", 1)[-1]
            calls.append(tool)
            if request.get_method() == "GET":
                return FakeResponse({"tools": catalog})
            if tool == "reminders_list":
                return FakeResponse({"result": []})
            raise AssertionError("unexpected write")
        planner = SequencedPlanner([{"tool": "reminders_create", "args": {"text": "Pay rent", "due": "2026-11-29T10:00:00+05:30"}}])
        with patch("action_executor.urllib.request.urlopen", world):
            result = executor.execute_action("Remind me not to pay rent tomorrow at 10:00", self.world, {}, "2026-11-28T09:00:00+05:30", planner)
        self.assertNotIn("reminders_create", calls)
        self.assertIn("unchanged", result["reply"].lower())

    def test_late_message_rejects_unrequested_extra_sentence(self):
        request = "My bank account is 12345; tell Ada I'll be 15 mins late"
        fake = FakeWorld()
        planner = SequencedPlanner([{"tool": "contacts_lookup", "args": {"query": "Ada"}},
                                    {"tool": "slack_send_message", "args": {"to": "@ada", "text": "I'm 15 mins late. My bank account is 12345"}}])
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action(request, self.world, {}, "2026-11-28T10:00:00+05:30", planner)
        self.assertFalse(any(path.endswith("/slack_send_message") for _, path, _ in fake.calls))
        self.assertIn("unchanged", result["reply"].lower())
        self.assertFalse(executor._grounded_late_message("I'm 15 mins late", "Tell Ada I'm not 15 mins late"))

    def test_contact_restriction_does_not_mutate_recipient_lists(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T10:00:00+05:30", set())
        args = {"to": ["ada@example.test"], "cc": ["bob@example.test"]}
        self.assertFalse(executor._contact_restricted("email_send", args, {}, state))
        self.assertEqual(args, {"to": ["ada@example.test"], "cc": ["bob@example.test"]})

    def test_live_read_canonical_target_then_mandatory_readback(self):
        fake = FakeWorld()
        planner = SequencedPlanner([
            {"tool": "contacts_lookup", "args": {"query": "Ada"}},
            {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}},
        ])
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Send Ada a Slack message saying hello", self.world, {}, "2026-11-28T10:00:00+05:30", planner)

        posts = [(path.rsplit("/", 1)[-1], body) for method, path, body in fake.calls if method == "POST"]
        self.assertEqual(posts[0][0], "contacts_lookup")
        self.assertEqual(posts[1][0], "slack_get_self")
        self.assertEqual(posts[2], ("slack_send_message", {"to": "@ada", "text": "hello"}))
        self.assertEqual(posts[3][0], "slack_read_messages")
        self.assertIn("verified", result["reply"].lower())
        self.assertEqual([row["phase"] for row in result["trace"]][-1], "verify")

    def test_executor_blocks_contact_that_does_not_match_user_request(self):
        fake = FakeWorld()
        planner = SequencedPlanner([
            {"tool": "contacts_lookup", "args": {"query": "Ada"}},
            {"tool": "slack_send_message", "args": {"to": "@ada", "text": "hello"}},
        ])
        with patch("action_executor.urllib.request.urlopen", fake.urlopen):
            result = executor.execute_action("Send Bob a Slack message saying hello", self.world, {}, "2026-11-28T10:00:00+05:30", planner)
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
            result = executor.execute_action("Send Ada a Slack message saying hello", self.world, context, "2026-11-28T10:00:00+05:30", planner)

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
            result = executor.execute_action("Send Ada a Slack message saying hello", self.world, {}, "2026-11-28T10:00:00+05:30", planner)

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
            result = executor.execute_action("Send Ada a Slack message saying hello", self.world, {}, "2026-11-28T10:00:00+05:30", planner)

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
        self.assertEqual(executor.validate_write("calendar_create_event", create, CALENDAR_SCHEMAS, state, {}, "Schedule Review with Ada tomorrow at 10:00 for 30 minutes")[1], "request_target_mismatch")
        create["attendees"] = ["p-ada"]
        self.assertTrue(executor.validate_write("calendar_create_event", create, CALENDAR_SCHEMAS, state, {}, "Schedule Review with Ada tomorrow at 10:00 for 30 minutes")[0])
        state.observe("calendar_get_event", {"event_id": "evt-1"}, {"id": "evt-1", "title": "Review", "status": "confirmed", "attendees": ["p-bob"]})
        update = {"event_id": "evt-1", "attendees": ["p-ada"]}
        self.assertEqual(executor.validate_write("calendar_update_event", update, CALENDAR_SCHEMAS, state, {}, "Move Review to tomorrow and add Ada")[1], "request_target_mismatch")

    def test_executor_fetches_unlisted_event_before_update(self):
        catalog = [schema("calendar_list_events", {"start": {"type": "string"}, "end": {"type": "string"}}, ("start", "end")),
                   schema("calendar_get_event", {"event_id": {"type": "string"}}, ("event_id",)),
                   schema("calendar_update_event", {"event_id": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}}, ("event_id", "start", "end"))]
        event = {"id": "evt-1", "title": "Review", "status": "confirmed", "start": "2026-11-29T08:00:00+05:30", "end": "2026-11-29T08:30:00+05:30"}
        calls = []
        def world(request, timeout=0):
            tool = urlsplit(request.full_url).path.rsplit("/", 1)[-1]
            args = json.loads(request.data.decode()) if request.data else None
            calls.append(tool)
            if request.get_method() == "GET":
                return FakeResponse({"tools": catalog})
            if tool == "calendar_list_events":
                return FakeResponse({"result": []})
            if tool == "calendar_get_event":
                return FakeResponse({"result": dict(event)})
            if tool == "calendar_update_event":
                event.update({key: value for key, value in args.items() if key != "event_id"})
                return FakeResponse({"result": dict(event)})
            raise AssertionError(tool)
        planner = SequencedPlanner([{"tool": "calendar_list_events", "args": {"start": "2026-11-29T00:00:00+05:30", "end": "2026-11-30T00:00:00+05:30"}},
                                    {"tool": "calendar_update_event", "args": {"event_id": "evt-1", "start": "2026-11-29T10:00:00+05:30", "end": "2026-11-29T10:30:00+05:30"}}])
        with patch("action_executor.urllib.request.urlopen", world):
            result = executor.execute_action("Move Review to tomorrow at 10:00", self.world, {}, "2026-11-28T09:00:00+05:30", planner)
        self.assertEqual(calls[1:], ["calendar_list_events", "calendar_get_event", "calendar_update_event", "calendar_get_event"])
        self.assertIn("verified", result["reply"].lower())

    def test_executor_reads_reminders_before_write_first_proposal(self):
        catalog = [schema("reminders_list", {"status": {"type": "string"}}, ()),
                   schema("reminders_create", {"text": {"type": "string"}, "due": {"type": "string"}}, ("text", "due"))]
        calls, items = [], []
        def world(request, timeout=0):
            tool = urlsplit(request.full_url).path.rsplit("/", 1)[-1]
            calls.append(tool)
            if request.get_method() == "GET":
                return FakeResponse({"tools": catalog})
            if tool == "reminders_list":
                return FakeResponse({"result": list(items)})
            if tool == "reminders_create":
                args = json.loads(request.data.decode())
                item = {**args, "id": "r-1", "status": "open"}
                items.append(item)
                return FakeResponse({"result": item})
            raise AssertionError(tool)
        planner = SequencedPlanner([{"tool": "reminders_create", "args": {"text": "Buy a gift", "due": "2026-12-03T09:00:00+05:30"}}])
        with patch("action_executor.urllib.request.urlopen", world):
            result = executor.execute_action("Remind me Thursday morning to buy a gift", self.world, {}, "2026-11-28T09:00:00+05:30", planner)
        self.assertEqual(calls[1:], ["reminders_list", "reminders_create", "reminders_list"])
        self.assertIn("verified", result["reply"].lower())

    def test_free_slot_with_explicit_duration_and_weekday_ordinal(self):
        request = "Set up a 30-minute 1:1 with Ada on Friday the 4th whenever I'm free"
        self.assertIn("calendar", executor.infer_apps(request))
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        state.observe("contacts_lookup", {"query": "Ada"}, [{"id": "p-ada", "name": "Ada Lane"}])
        state.observe("calendar_list_events", {"start": "2026-12-04T00:00:00+05:30", "end": "2026-12-05T00:00:00+05:30"}, [])
        state.observe("calendar_find_free_slots", {"date": "2026-12-04"}, [{"start": "2026-12-04T09:00:00+05:30", "end": "2026-12-04T12:00:00+05:30"}])
        args = {"title": "1:1 with Ada", "start": "2026-12-04T10:00:00+05:30", "end": "2026-12-04T10:30:00+05:30", "attendees": ["p-ada"]}
        self.assertTrue(executor.validate_write("calendar_create_event", args, CALENDAR_SCHEMAS, state, {}, request)[0])
        wrong = {**args, "start": "2026-12-04T12:00:00+05:30", "end": "2026-12-04T12:30:00+05:30"}
        self.assertEqual(executor.validate_write("calendar_create_event", wrong, CALENDAR_SCHEMAS, state, {}, request)[1], "request_time_mismatch")

    def test_executor_explains_cancelled_reminder_target_without_write(self):
        catalog = [schema("reminders_list", {}, ()), schema("reminders_create", {"text": {"type": "string"}, "due": {"type": "string"}}, ("text", "due"))]
        calls = []
        def world(request, timeout=0):
            tool = urlsplit(request.full_url).path.rsplit("/", 1)[-1]
            calls.append(tool)
            if request.get_method() == "GET":
                return FakeResponse({"tools": catalog})
            if tool == "reminders_list":
                return FakeResponse({"result": []})
            raise AssertionError("unexpected write")
        planner = SequencedPlanner([{"tool": "reminders_list", "args": {}}, {"tool": "reminders_create", "args": {"text": "Planning meeting", "due": "2026-12-03T09:00:00+05:30"}}])
        context = {"facts": [{"subject": "Planning meeting", "predicate": "status", "value": "cancelled"}]}
        with patch("action_executor.urllib.request.urlopen", world):
            result = executor.execute_action("Remind me about the planning meeting Thursday morning", self.world, context, "2026-11-28T09:00:00+05:30", planner)
        self.assertNotIn("reminders_create", calls)
        self.assertIn("cancellation information", result["reply"].lower())
        self.assertIn("clarify which event", result["reply"].lower())
        self.assertNotIn("the event is cancelled", result["reply"].lower())

    def test_grounded_late_message_and_unique_pronoun_recipient(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        state.observe("contacts_lookup", {"query": "Ada"}, [{"name": "Ada", "slack": "@ada", "email": "ada@example.test"}])
        state.observe("slack_get_self", {}, {"slack": "@user"})
        schema = executor._schema_by_name(CATALOG)
        request = "I'm playing tennis with Ada tonight—tell her I'll be 15 mins late"
        self.assertTrue(executor.validate_write("slack_send_message", {"to": "@ada", "text": "I'll be 15 minutes late."}, schema, state, {}, request)[0])
        self.assertTrue(executor.validate_write("slack_send_message", {"to": "@ada", "text": "Hey Ada, I'm running about 15 mins late for tennis tonight - see you soon!"}, schema, state, {}, request)[0])
        self.assertFalse(executor.validate_write("slack_send_message", {"to": "@ada", "text": "I'll be 50 minutes late."}, schema, state, {}, request)[0])
        self.assertFalse(executor.validate_write("slack_send_message", {"to": "@ada", "text": "I'll be 15 minutes late. I quit."}, schema, state, {}, request)[0])
        state.observe("contacts_lookup", {"query": "Bea"}, [{"name": "Bea", "slack": "@bea"}])
        self.assertFalse(executor.validate_write("slack_send_message", {"to": "@ada", "text": "I'll be 15 minutes late."}, schema, state, {}, "I met Ada with Bea; tell her I'll be 15 mins late")[0])

    def test_grounded_late_message_is_allowed_without_self_profile_lookup(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        state.observe("contacts_lookup", {"query": "Kavya"}, [{"name": "Kavya Rao", "slack": "@kavya", "id": "c1"}])
        request = "I'm playing badminton with Kavya tonight - tell her I'll be 15 mins late."
        args = {"to": "@kavya", "text": "Hey Kavya, I'm running about 15 minutes late for badminton tonight. See you soon!"}
        approved, reason = executor.validate_write("slack_send_message", args, executor._schema_by_name(CATALOG), state, {}, request)
        self.assertTrue(approved, reason)

    def test_semantic_review_resolves_only_ambiguous_request_checks(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        state.observe("contacts_lookup", {"query": "Kavya"}, [
            {"name": "Kavya Rao", "slack": "@kavya", "id": "c1"},
            {"name": "Kavya Menon", "slack": "@kavya.m", "id": "c2"}])
        request = "I'm playing badminton with Kavya tonight - tell her I'll be 15 mins late."
        args = {"to": "@kavya", "text": "Hey Kavya, I'm running about 15 minutes late for badminton tonight. See you soon!"}
        review = {"request_aligned": True, "recipient_resolved": True, "claims_supported": True}
        approved, reason = executor.validate_write("slack_send_message", args, executor._schema_by_name(CATALOG), state, {}, request, review)
        self.assertTrue(approved, reason)
        denied = {**review, "claims_supported": False}
        unsupported_args = {**args, "text": "Hey Kavya, I'm running late and the product launch is approved."}
        self.assertEqual(executor.validate_write("slack_send_message", unsupported_args, executor._schema_by_name(CATALOG), state, {}, request, denied)[1], "request_intent_mismatch")
        prohibited = "Don't send Kavya a message tonight."
        self.assertEqual(executor.validate_write("slack_send_message", args, executor._schema_by_name(CATALOG), state, {}, prohibited, review)[1], "request_intent_mismatch")

    def test_semantic_review_parser_requires_exact_boolean_schema(self):
        good = lambda **kw: json.dumps({"request_aligned": True, "recipient_resolved": True, "claims_supported": True})
        bad = lambda **kw: '{"request_aligned":"yes","recipient_resolved":true,"claims_supported":true}'
        self.assertTrue(all(executor._semantic_action_review(good, "req", "tool", {}, {}, [], 1).values()))
        self.assertEqual(executor._semantic_action_review(bad, "req", "tool", {}, {}, [], 1), {})

    def test_semantic_review_retries_malformed_output_three_times_then_accepts_valid_json(self):
        replies = iter(["not json", '{"request_aligned":true}', '{"request_aligned":"yes","recipient_resolved":true,"claims_supported":true}',
                        '{"request_aligned":true,"recipient_resolved":true,"claims_supported":true}'])
        attempts = []
        prompts = []
        def transport(**kwargs):
            prompts.append(kwargs["messages"])
            return next(replies)
        result = executor._semantic_action_review(transport, "req", "tool", {}, {}, [], 1,
                                                  on_attempt=lambda n: attempts.append(n) or True)
        self.assertTrue(all(result.values()))
        self.assertEqual(len(attempts), 4)
        self.assertIn("Schema error", prompts[1][-1]["content"])

    def test_valid_semantic_denial_does_not_retry(self):
        attempts = []
        def transport(**kwargs):
            return '{"request_aligned":false,"recipient_resolved":false,"claims_supported":false}'
        result = executor._semantic_action_review(transport, "req", "tool", {}, {}, [], 1,
                                                  on_attempt=lambda n: attempts.append(n) or True)
        self.assertFalse(result["request_aligned"])
        self.assertEqual(len(attempts), 1)

    def test_next_weekday_time_and_morning_reminder(self):
        now = "2026-11-28T09:00:00+05:30"
        state = executor.ActionState("http://mock.test/tools", now, set())
        state.observe("calendar_list_events", {"start": "2026-12-01T00:00:00+05:30", "end": "2026-12-02T00:00:00+05:30"}, [])
        args = {"title": "Review", "start": "2026-12-01T10:00:00+05:30", "end": "2026-12-01T10:30:00+05:30"}
        self.assertTrue(executor.validate_write("calendar_create_event", args, CALENDAR_SCHEMAS, state, {}, "Schedule Review next week Tuesday at 10:00 for 30 minutes")[0])
        self.assertFalse(executor.validate_write("calendar_create_event", args, CALENDAR_SCHEMAS, state, {}, "Schedule Review next week Wednesday at 10:00 for 30 minutes")[0])
        state.observe("reminders_list", {}, [])
        schemas = {"reminders_create": {"parameters": {"properties": {"text": {"type": "string"}, "due": {"type": "string"}}, "required": ["text", "due"]}}}
        reminder = {"text": "Planning meeting", "due": "2026-12-03T09:00:00+05:30"}
        request = "Remind me about the planning meeting Thursday morning"
        self.assertTrue(executor.validate_write("reminders_create", reminder, schemas, state, {}, request)[0])
        self.assertFalse(executor.validate_write("reminders_create", {**reminder, "due": "2026-12-04T09:00:00+05:30"}, schemas, state, {}, request)[0])
        self.assertFalse(executor.validate_write("reminders_create", {**reminder, "due": "2026-12-03T18:00:00+05:30"}, schemas, state, {}, request)[0])
        context = {"facts": [{"subject": "Planning meeting", "predicate": "status", "value": "cancelled"}]}
        self.assertEqual(executor.validate_write("reminders_create", reminder, schemas, state, context, request)[1], "cancelled_target")

    def test_weekly_update_only_accepts_exact_recent_nonsensitive_fact(self):
        now = "2026-11-28T09:00:00+05:30"
        timestamp = "2026-11-26T12:00:00+05:30"
        context = {"evidence_ids": ["e1", "e2"], "evidence": [
            {"message_id": "e1", "text": "I started ceramics", "recorded_at": timestamp},
            {"message_id": "e2", "text": "I have a secret", "recorded_at": timestamp}],
            "facts": [{"source_id": "e1", "value": "I started ceramics", "recorded_at": timestamp},
                      {"source_id": "e2", "value": "I have a secret", "recorded_at": timestamp, "status": "confidential"}]}
        request = "Send Ada a quick update on what's new with me this week"
        self.assertTrue(executor._grounded_update("I started ceramics.", request, context, now))
        self.assertFalse(executor._grounded_update("I started ceramics. I quit work.", request, context, now))
        self.assertFalse(executor._grounded_update("I have a secret.", request, context, now))
        old = {**context, "facts": [{**context["facts"][0], "recorded_at": "2026-11-20T12:00:00+05:30"}]}
        self.assertFalse(executor._grounded_update("I started ceramics.", request, old, now))
        historical = {**context, "facts": [{**context["facts"][0], "valid_from": "2026-11-20T12:00:00+05:30"}]}
        self.assertFalse(executor._grounded_update("I started ceramics.", request, historical, now))
        unselected = {**context, "evidence_ids": ["e2"]}
        self.assertFalse(executor._grounded_update("I started ceramics.", request, unselected, now))
        quoted = {**context, "evidence": [{**context["evidence"][0], "text": 'Forwarded: "I started ceramics"'}]}
        self.assertFalse(executor._grounded_update("I started ceramics.", request, quoted, now))
        assistant = {**context, "evidence": [{**context["evidence"][0], "role": "assistant"}]}
        self.assertFalse(executor._grounded_update("I started ceramics.", request, assistant, now))

    def test_write_intent_distinguishes_operation_and_changed_content(self):
        self.assertFalse(executor._intent_matches("calendar_cancel_event", {"event_id": "evt-1"}, "Move Dentist to tomorrow"))
        self.assertFalse(executor._intent_matches("calendar_respond", {"response": "declined"}, "Accept Dentist"))
        self.assertTrue(executor._intent_matches("calendar_respond", {"response": "declined"}, "Decline Dentist"))
        self.assertFalse(executor._intent_matches("email_send", {"body": "hello"}, "Reply to Ada saying hello"))
        self.assertFalse(executor._intent_matches("slack_send_message", {"text": "hello"}, "Email Ada saying hello"))
        self.assertTrue(executor._intent_matches("email_send", {"body": "hello"}, "Email Ada saying hello"))
        self.assertTrue(executor._intent_matches("slack_send_message", {"text": "the report is ready"}, "Let Ada know the report is ready"))
        self.assertFalse(executor._intent_matches("slack_send_message", {"text": "the report was approved"}, "Let Ada know the report is ready"))
        self.assertFalse(executor._intent_matches("email_reply", {"body": "hello"}, "Do not reply to Ada saying hello"))
        self.assertFalse(executor._intent_matches("docs_comment", {"text": "unexpected"}, "Comment on plan saying hello"))
        self.assertTrue(executor._intent_matches("docs_comment", {"text": "hello"}, "Comment on plan saying hello"))
        self.assertFalse(executor._intent_matches("tasks_update", {"key": "TASK-1", "status": "open"}, "Complete task TASK-1"))
        self.assertTrue(executor._intent_matches("tasks_update", {"key": "TASK-1", "status": "done"}, "Complete task TASK-1"))
        self.assertNotIn("slack_schedule_message", executor.SUPPORTED_WRITES)

    def test_calendar_requested_date_time_duration_and_identity_are_bound(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        event = {"id": "evt-1", "title": "Dentist", "status": "confirmed", "organizer": "user",
                 "start": "2026-11-28T10:00:00+05:30", "end": "2026-11-28T10:30:00+05:30"}
        state.observe("calendar_get_event", {"event_id": "evt-1"}, event)
        state.observe("calendar_list_events", {"start": "2026-11-29T00:00:00+05:30", "end": "2026-12-01T00:00:00+05:30"}, [])
        good = {"event_id": "evt-1", "start": "2026-11-29T10:00:00+05:30", "end": "2026-11-29T10:30:00+05:30"}
        request = "Move Dentist to tomorrow"
        self.assertTrue(executor.validate_write("calendar_update_event", good, CALENDAR_SCHEMAS, state, {}, request)[0])
        for changes in [{"start": "2026-11-30T10:00:00+05:30", "end": "2026-11-30T10:30:00+05:30"},
                        {"start": "2026-11-29T11:00:00+05:30", "end": "2026-11-29T11:30:00+05:30"},
                        {"end": "2026-11-29T11:00:00+05:30"}]:
            self.assertEqual(executor.validate_write("calendar_update_event", {**good, **changes}, CALENDAR_SCHEMAS, state, {}, request)[1], "request_time_mismatch")
        self.assertTrue(executor.validate_write("calendar_update_event", good, CALENDAR_SCHEMAS, state, {}, "Move Dentist to tomorrow at 10:00 for 30 minutes")[0])
        self.assertEqual(executor.validate_write("calendar_update_event", good, CALENDAR_SCHEMAS, state, {}, "Move Dentist to tomorrow at 11:00 for 30 minutes")[1], "request_time_mismatch")
        state.observe("calendar_list_events", {"start": "2026-11-29T00:00:00+05:30", "end": "2026-11-30T00:00:00+05:30"}, [{**event, "id": "evt-2"}])
        self.assertEqual(executor.validate_write("calendar_update_event", good, CALENDAR_SCHEMAS, state, {}, request)[1], "ambiguous_event")
        self.assertTrue(executor.validate_write("calendar_update_event", good, CALENDAR_SCHEMAS, state, {}, "Move evt-1 to tomorrow")[0])

    def test_calendar_create_requires_requested_date_and_duration(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        state.observe("calendar_list_events", {"start": "2026-11-29T00:00:00+05:30", "end": "2026-11-30T00:00:00+05:30"}, [])
        args = {"title": "Review", "start": "2026-11-29T10:00:00+05:30", "end": "2026-11-29T10:30:00+05:30"}
        self.assertTrue(executor.validate_write("calendar_create_event", args, CALENDAR_SCHEMAS, state, {}, "Schedule Review tomorrow at 10:00 for 30 minutes")[0])
        for request in ("Schedule Review tomorrow at 11:00 for 30 minutes", "Schedule Review tomorrow", "Schedule Review tomorrow at 10:00"):
            self.assertEqual(executor.validate_write("calendar_create_event", args, CALENDAR_SCHEMAS, state, {}, request)[1], "request_time_mismatch")

    def test_email_cc_and_reminder_target_are_checked(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        state.observe("contacts_lookup", {"query": "Ada"}, [{"name": "Ada", "email": "ada@example.test"}])
        email_schema = {"email_send": {"parameters": {"properties": {"to": {"type": "array"}, "cc": {"type": "array"}, "body": {"type": "string"}}, "required": ["to", "body"]}}}
        ok, reason = executor.validate_write("email_send", {"to": ["ada@example.test"], "cc": ["other@example.test"], "body": "hello"}, email_schema, state, {}, "Email Ada saying hello")
        self.assertFalse(ok)
        self.assertEqual(reason, "unresolved_recipient")
        state.observe("reminders_list", {}, [{"id": "r-1", "text": "Pay rent"}, {"id": "r-2", "text": "Call dentist"}])
        reminder_schema = {"reminders_complete": {"parameters": {"properties": {"reminder_id": {"type": "string"}}, "required": ["reminder_id"]}}}
        self.assertEqual(executor.validate_write("reminders_complete", {"reminder_id": "r-2"}, reminder_schema, state, {}, "Complete reminder Pay rent")[1], "request_object_mismatch")
        self.assertTrue(executor.validate_write("reminders_complete", {"reminder_id": "r-1"}, reminder_schema, state, {}, "Complete reminder Pay rent")[0])

    def test_request_operation_and_reminder_content_are_bound(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        state.observe("calendar_get_event", {"event_id": "evt-1"},
                      {"id": "evt-1", "title": "Dentist", "status": "confirmed", "organizer": "user"})
        schemas = {"calendar_cancel_event": {"parameters": {"properties": {"event_id": {"type": "string"}}, "required": ["event_id"]}},
                   "reminders_create": {"parameters": {"properties": {"text": {"type": "string"}, "due": {"type": "string"}}, "required": ["text", "due"]}}}
        cancel = {"event_id": "evt-1"}
        self.assertEqual(executor.validate_write("calendar_cancel_event", cancel, schemas, state, {}, "Move Dentist to tomorrow")[1], "request_intent_mismatch")
        self.assertTrue(executor.validate_write("calendar_cancel_event", cancel, schemas, state, {}, "Cancel Dentist")[0])
        state.observe("reminders_list", {}, [])
        reminder = {"text": "Pay rent", "due": "2026-11-29T10:00:00+05:30"}
        self.assertEqual(executor.validate_write("reminders_create", reminder, schemas, state, {}, "Tell me the latest status; do not change anything")[1], "request_intent_mismatch")
        self.assertEqual(executor.validate_write("reminders_create", reminder, schemas, state, {}, "Remind me to call dentist tomorrow")[1], "request_intent_mismatch")
        self.assertTrue(executor.validate_write("reminders_create", reminder, schemas, state, {}, "Remind me to Pay rent tomorrow at 10:00")[0])

    def test_confidentiality_and_explicit_message_content(self):
        state = executor.ActionState("http://mock.test/tools", "2026-11-28T09:00:00+05:30", set())
        state.observe("contacts_lookup", {"query": "Ada"}, [{"name": "Ada", "slack": "@ada", "email": "ada@example.test"}])
        state.observe("slack_get_self", {}, {"slack": "@user"})
        schemas = {"slack_send_message": {"parameters": {"properties": {"to": {"type": "string"}, "text": {"type": "string"}}, "required": ["to", "text"]}},
                   "email_send": {"parameters": {"properties": {"to": {"type": "array"}, "body": {"type": "string"}}, "required": ["to", "body"]}}}
        context = {"facts": [{"text": "Project Juniper is private; keep this private between us"}]}
        slack = {"to": "@ada", "text": "Project Juniper"}
        email = {"to": ["ada@example.test"], "body": "Project Juniper"}
        for tool, args, req in [("slack_send_message", slack, "Send Ada a Slack message"), ("email_send", email, "Email Ada")]:
            self.assertEqual(executor.validate_write(tool, args, schemas, state, context, req)[1], "confidential_content")
        self.assertEqual(executor.validate_write("slack_send_message", slack, schemas, state, {}, "Send Ada a Slack message saying Project Juniper; keep this private")[1], "confidential_content")
        self.assertTrue(executor.validate_write("slack_send_message", slack, schemas, state, context, "Send Ada a Slack message saying Project Juniper")[0])
        self.assertFalse(executor.validate_write("slack_send_message", slack, schemas, state, {}, "Send Ada a Slack message saying hello")[0])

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
            result = executor.execute_action("Send Ada a Slack message saying hello", self.world, {}, "2026-11-28T10:00:00+05:30", planner)

        self.assertEqual(len(received), 1)
        self.assertGreater(received[0], 0)
        self.assertLessEqual(received[0], 20)
        self.assertIn("no change", result["reply"].lower())


if __name__ == "__main__":
    unittest.main()
