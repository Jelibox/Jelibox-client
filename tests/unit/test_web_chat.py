"""Claude Code in the page: status, the model setting, what is run (a fake `claude` program records its arguments), the
stream it prints, stop, and the limits of the token it is given. The real Claude Code is NEVER started here (it would
spend the maintainer's subscription). Skipped without starlette + httpx."""
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

from tests.unit.test_web_app import H, TestClient
from tests.unit.test_web_editor import EditorBase, INSTANCE

FAKE = r'''
import json, os, sys, time
args = sys.argv[1:]
if args[:2] == ["auth", "status"]:
    print(json.dumps({"loggedIn": not os.environ.get("FAKE_LOGGED_OUT"), "authMethod": "claude.ai"}))
    sys.exit(0)
stdin = sys.stdin.read()
mcp = ""
if "--mcp-config" in args:
    with open(args[args.index("--mcp-config") + 1], encoding="utf-8") as f:
        mcp = f.read()
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as f:
    f.write(json.dumps({"args": args, "stdin": stdin, "mcp": mcp, "cwd": os.getcwd()}) + "\n")
if os.environ.get("FAKE_ARTIFACT"):
    os.makedirs(os.path.join(os.getcwd(), "artifacts"), exist_ok=True)
    with open(os.path.join(os.getcwd(), "artifacts", os.environ["FAKE_ARTIFACT"]), "w", encoding="utf-8") as f:
        f.write("<html><body>hello</body></html>")
if os.environ.get("FAKE_SLEEP"):
    time.sleep(float(os.environ["FAKE_SLEEP"]))
if os.environ.get("FAKE_STDERR"):
    sys.stderr.write(os.environ["FAKE_STDERR"])
with open(os.environ["FAKE_LINES"], encoding="utf-8") as f:
    lines = json.load(f)
if isinstance(lines, dict):                     # {"rounds": [lines of call 1, call 2, ...]}; the last one repeats
    with open(os.environ["FAKE_LOG"], encoding="utf-8") as f:
        n = sum(1 for _ in f)
    lines = lines["rounds"][min(n, len(lines["rounds"])) - 1]
for line in lines:
    print(json.dumps(line), flush=True)
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
'''

USAGE = {"input_tokens": 10, "output_tokens": 20, "cache_creation_input_tokens": 5, "cache_read_input_tokens": 50}


def says(text):
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


def uses(tool, **args):
    return {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "x", "name": "mcp__jelibox__" + tool, "input": args}]}}


def done(**extra):
    return {"type": "result", "subtype": "success", "is_error": False, "usage": USAGE, **extra}


class ChatBase(EditorBase):
    def setUp(self):
        super().setUp()
        self.work = tempfile.mkdtemp(prefix="jelibox_fake_claude_")
        self.script = os.path.join(self.work, "claude.py")
        with open(self.script, "w", encoding="utf-8") as f:
            f.write(FAKE)
        self.log, self.lines = os.path.join(self.work, "log.jsonl"), os.path.join(self.work, "lines.json")
        env = mock.patch.dict(os.environ, {"FAKE_LOG": self.log, "FAKE_LINES": self.lines}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        self.chats = self.app.state.chats
        self.chats.probe.prefix = [sys.executable, self.script]
        self.chats.probe.cache = (0, None)
        self.set_lines([says("ok"), done()])

    def set_lines(self, lines):
        with open(self.lines, "w", encoding="utf-8") as f:
            json.dump(lines, f)

    def calls(self):
        try:
            with open(self.log, encoding="utf-8") as f:
                return [json.loads(line) for line in f]
        except OSError:
            return []

    def wait(self, timeout=15):
        for _ in range(int(timeout / 0.05)):
            view = self.client.get(f"{self.base}/chat").json()
            if not view["running"]:
                return view
            time.sleep(0.05)
        self.fail("the chat did not finish")

    def say(self, message):
        res = self.client.post(f"{self.base}/chat/send", json={"text": message}, headers=H)
        self.assertEqual(res.status_code, 200, res.text)
        return self.wait()


class StatusTests(ChatBase):
    def test_ready_when_claude_code_is_installed_and_signed_in(self):
        status = self.client.get("/api/claude").json()
        self.assertTrue(status["installed"] and status["logged_in"])
        self.assertEqual(status["account"], "claude.ai")

    def test_not_installed_and_not_signed_in_stop_the_chat_with_a_clear_answer(self):
        self.chats.probe.prefix = None
        with mock.patch("utils.web.chat_agent.find_claude", return_value=None):
            self.assertFalse(self.client.get("/api/claude?recheck=1").json()["installed"])
            res = self.client.post(f"{self.base}/chat/send", json={"text": "hi"}, headers=H)
        self.assertEqual((res.status_code, res.json().get("not_ready")), (409, True))
        self.chats.probe.prefix = [sys.executable, self.script]
        with mock.patch.dict(os.environ, {"FAKE_LOGGED_OUT": "1"}):
            self.assertFalse(self.client.get("/api/claude?recheck=1").json()["logged_in"])
            res = self.client.post(f"{self.base}/chat/send", json={"text": "hi"}, headers=H)
        self.assertEqual(res.status_code, 409)
        self.assertEqual(self.calls(), [])

    def test_the_model_is_set_by_an_administrator_only(self):
        self.assertEqual(self.client.put("/api/claude", json={"model": "opus"}, headers=H).json()["model"], "opus")
        self.assertEqual(self.client.put("/api/claude", json={"model": "gpt"}, headers=H).status_code, 400)
        self.client.post("/api/users", json={"username": "ann", "password": "secret1"}, headers=H)
        other = TestClient(self.app, base_url="http://testserver")
        other.post("/api/login", json={"username": "ann", "password": "secret1"}, headers=H)
        other.post("/api/password", json={"old": "secret1", "new": "secret22"}, headers=H)
        self.assertEqual(other.put("/api/claude", json={"model": "haiku"}, headers=H).status_code, 403)
        self.assertEqual(other.get("/api/claude").status_code, 200)

    def test_an_agent_token_cannot_reach_the_chat_or_the_settings(self):
        secret = self.app.state.agent_tokens.internal("x", ["pets"])
        bare = TestClient(self.app, base_url="http://testserver")
        bare.headers.update({"Authorization": "Bearer " + secret})
        self.assertEqual(bare.put("/api/claude", json={"model": "opus"}, headers=H).status_code, 403)
        self.assertEqual(bare.get(f"{self.base}/chat").status_code, 403)


class RunTests(ChatBase):
    def test_a_message_runs_claude_with_the_jelibox_tools_and_a_working_folder(self):
        self.client.put("/api/claude", json={"model": "sonnet"}, headers=H)
        view = self.say("annotate the cats")
        self.assertEqual([e["kind"] for e in view["events"]], ["user", "claude"])
        self.assertEqual(view["usage"], {"input": 15, "output": 20, "cache_read": 50})
        call, = self.calls()
        args = call["args"]
        self.assertEqual(call["stdin"], "annotate the cats")                    # on stdin, never an argument
        self.assertNotIn("annotate the cats", args)
        self.assertEqual(args[args.index("--tools") + 1], "Bash,Read,Write,Edit,Glob,Grep")
        self.assertIn("--strict-mcp-config", args)
        self.assertEqual(args[args.index("--allowedTools") + 1], "mcp__jelibox,Bash,Read,Write,Edit,Glob,Grep")
        self.assertEqual(os.path.realpath(call["cwd"]), os.path.realpath(os.path.join(self.tmp, "temp", "claude-work")))
        self.assertIn("claude-work", args[args.index("--append-system-prompt") + 1])
        self.assertEqual(args[args.index("--model") + 1], "sonnet")
        self.assertIn("--session-id", args)
        self.assertIn(INSTANCE, args[args.index("--append-system-prompt") + 1])

    def test_the_token_is_in_a_private_file_not_in_the_arguments_and_the_file_is_removed(self):
        self.say("x")
        call, = self.calls()
        mcp = json.loads(call["mcp"])["mcpServers"]["jelibox"]
        self.assertTrue(mcp["env"]["JELIBOX_TOKEN"].startswith("jb_"))
        self.assertTrue(mcp["env"]["JELIBOX_URL"].startswith("http://127.0.0.1:"))
        self.assertTrue(mcp["args"][0].endswith("mcp_server.py"))
        self.assertNotIn(mcp["env"]["JELIBOX_TOKEN"], " ".join(call["args"]))
        left = os.listdir(os.path.join(self.tmp, "temp", "claude-chat"))
        self.assertEqual([n for n in left if n.endswith((".mcp.json", ".err"))], [])          # the token file is gone again
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "configs", "_agents.json")))        # memory only

    def test_the_chat_token_reaches_only_its_workspace_and_never_the_admin_routes(self):
        self.say("x")
        token = json.loads(self.calls()[0]["mcp"])["mcpServers"]["jelibox"]["env"]["JELIBOX_TOKEN"]
        agent = TestClient(self.app, base_url="http://testserver")
        agent.headers.update({"Authorization": "Bearer " + token})
        self.assertEqual([d["workspace"] for d in agent.get("/api/agent/workspaces").json()["datasets"]], ["pets"])
        self.assertEqual(agent.get("/api/users").status_code, 403)
        self.assertEqual(agent.get(f"{self.base}/agent/runs").status_code, 403)          # cannot review its own work

    def test_the_conversation_goes_on_with_resume_and_new_chat_starts_a_new_session(self):
        self.say("one")
        self.say("two")
        first, second = self.calls()
        session = first["args"][first["args"].index("--session-id") + 1]
        self.assertEqual(second["args"][second["args"].index("--resume") + 1], session)
        self.assertNotIn("--session-id", second["args"])
        self.assertEqual(self.client.post(f"{self.base}/chat/reset", headers=H).status_code, 200)
        self.say("three")
        third = self.calls()[2]["args"]
        self.assertNotEqual(third[third.index("--session-id") + 1], session)

    def test_tools_and_their_errors_are_shown(self):
        self.set_lines([uses("start_run", dataset=INSTANCE, note="cats"),
                        uses("save_annotations", dataset=INSTANCE, run="r1", name="a.png", bboxes=[[1, 1, 5, 5, "cat"]]),
                        {"type": "user", "message": {"content": [{"type": "tool_result", "is_error": True, "content": [{"type": "text", "text": "409: edited since"}]}]}},
                        says("Done, check a.png first."), done()])
        events = self.say("go")["events"]
        tools = [e for e in events if e["kind"] == "tool"]
        self.assertEqual([t["name"] for t in tools], ["start_run", "save_annotations"])
        self.assertEqual(tools[1]["args"]["bboxes"], "1 box(es)")
        self.assertEqual([e["text"] for e in events if e["kind"] == "tool_error"], ["409: edited since"])

    def test_an_error_result_and_a_crash_are_reported(self):
        self.set_lines([{"type": "result", "subtype": "success", "is_error": True, "result": "Usage limit reached", "usage": {}}])
        last = self.say("x")["events"][-1]
        self.assertEqual(last["kind"], "error")
        self.assertIn("Usage limit", last["text"])
        self.set_lines([])
        with mock.patch.dict(os.environ, {"FAKE_EXIT": "1", "FAKE_STDERR": "boom happened"}):
            last = self.say("y")["events"][-1]
        self.assertEqual(last["kind"], "error")
        self.assertIn("boom happened", last["text"])

    def test_the_administrator_can_switch_code_off_and_then_claude_has_only_the_jelibox_tools(self):
        self.assertTrue(self.client.get("/api/claude").json()["code"])
        self.assertFalse(self.client.put("/api/claude", json={"code": False}, headers=H).json()["code"])
        self.say("x")
        args = self.calls()[0]["args"]
        self.assertEqual(args[args.index("--tools") + 1], "")
        self.assertEqual(args[args.index("--allowedTools") + 1], "mcp__jelibox")
        self.assertIn("cannot run code", args[args.index("--append-system-prompt") + 1])
        self.client.post("/api/users", json={"username": "ann", "password": "secret1"}, headers=H)
        other = TestClient(self.app, base_url="http://testserver")
        other.post("/api/login", json={"username": "ann", "password": "secret1"}, headers=H)
        other.post("/api/password", json={"old": "secret1", "new": "secret22"}, headers=H)
        self.assertEqual(other.put("/api/claude", json={"code": True}, headers=H).status_code, 403)

    def test_compact_is_passed_to_claude_code_and_shown_and_the_context_is_tracked(self):
        self.set_lines([{"type": "assistant", "message": {"content": [{"type": "text", "text": "hi"}], "usage": {"input_tokens": 3, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 7}}},
                        done()])
        self.assertEqual(self.say("hello")["context"], 110)
        self.set_lines([{"type": "system", "subtype": "status", "status": "compacting"},
                        {"type": "system", "subtype": "compact_boundary", "compact_metadata": {"trigger": "manual", "pre_tokens": 3279, "post_tokens": 1109}},
                        done()])
        view = self.say("/compact keep the class names")
        self.assertEqual(self.calls()[1]["stdin"], "/compact keep the class names")
        notes = [e["text"] for e in view["events"] if e["kind"] == "note"]
        self.assertEqual(notes, ["Compacting the context ...", "Context compacted as asked: 3,279 to 1,109 tokens."])
        self.assertEqual(view["context"], 1109)
        self.set_lines([{"type": "system", "subtype": "compact_boundary", "compact_metadata": {"trigger": "auto", "pre_tokens": 900, "post_tokens": 200}}, done()])
        self.assertIn("automatically", self.say("more")["events"][-1]["text"])

    def test_the_model_of_one_chat_can_be_chosen(self):
        self.assertEqual(self.client.post(f"{self.base}/chat/model", json={"model": "haiku"}, headers=H).status_code, 200)
        self.say("x")
        args = self.calls()[0]["args"]
        self.assertEqual(args[args.index("--model") + 1], "haiku")
        self.assertEqual(self.client.post(f"{self.base}/chat/model", json={"model": "gpt-9"}, headers=H).status_code, 400)
        self.client.post(f"{self.base}/chat/model", json={"model": "default"}, headers=H)
        self.say("y")
        self.assertNotIn("--model", self.calls()[1]["args"])

    def test_the_chat_is_kept_when_the_server_restarts(self):
        first = self.say("remember me")
        session = self.calls()[0]["args"][self.calls()[0]["args"].index("--session-id") + 1]
        from utils.web.chat_agent import Chats
        old = self.app.state.chats
        fresh = Chats(old.settings, old.tokens, old.base_dir, old.probe)                 # a new server, the same folder
        self.app.state.chats.items.clear()
        self.chats.items.update(fresh.items)
        view = self.client.get(f"{self.base}/chat").json()
        self.assertEqual([e["kind"] for e in view["events"]], [e["kind"] for e in first["events"]])
        self.say("and again")
        second = self.calls()[1]["args"]
        self.assertEqual(second[second.index("--resume") + 1], session)

    def test_a_page_claude_made_is_offered_and_served_in_a_sandbox(self):
        with mock.patch.dict(os.environ, {"FAKE_ARTIFACT": "chart.html"}):
            view = self.say("make a chart")
        self.assertIn({"kind": "artifact", "name": "chart.html"}, [{k: e[k] for k in ("kind", "name")} for e in view["events"] if e["kind"] == "artifact"])
        self.assertEqual([a["name"] for a in self.client.get("/api/claude/artifacts").json()["artifacts"]], ["chart.html"])
        page = self.client.get("/api/claude/artifacts/chart.html")
        self.assertEqual(page.status_code, 200)
        self.assertIn("hello", page.text)
        self.assertIn("sandbox allow-scripts", page.headers["content-security-policy"])
        self.assertEqual(page.headers["x-frame-options"], "SAMEORIGIN")
        for bad in ("..%2Fchat.html", "chart.txt", "nope.html", "%2Fetc%2Fpasswd"):
            self.assertEqual(self.client.get("/api/claude/artifacts/" + bad).status_code, 404, bad)
        self.client.post("/api/logout", json={}, headers=H)
        self.assertEqual(self.client.get("/api/claude/artifacts/chart.html").status_code, 401)

    def test_one_message_at_a_time_and_stop_ends_it(self):
        with mock.patch.dict(os.environ, {"FAKE_SLEEP": "30"}):
            self.assertEqual(self.client.post(f"{self.base}/chat/send", json={"text": "slow"}, headers=H).status_code, 200)
            for _ in range(200):                                                     # wait until the program really runs
                if self.calls():
                    break
                time.sleep(0.05)
            self.assertEqual(self.client.post(f"{self.base}/chat/send", json={"text": "again"}, headers=H).status_code, 409)
            self.assertEqual(self.client.post(f"{self.base}/chat/reset", headers=H).status_code, 409)
            started = time.time()
            self.client.post(f"{self.base}/chat/stop", headers=H)
            view = self.wait(10)
        self.assertLess(time.time() - started, 8)
        self.assertEqual(view["events"][-1]["text"], "Stopped.")



MAX_TURNS = {"type": "result", "subtype": "error_max_turns", "is_error": True, "usage": USAGE}


class AutoContinueTests(ChatBase):
    """One message is cut into rounds of MAX_TURNS steps; Claude goes on by itself for auto_hours (the 13 Dec bug: the
    step limit showed as "Claude Code reported an error / exit 1" and the work waited for the person)."""

    def token_of(self, call):
        return json.loads(call["mcp"])["mcpServers"]["jelibox"]["env"]["JELIBOX_TOKEN"]

    def test_the_step_limit_goes_on_by_itself_in_the_same_session_with_a_fresh_token(self):
        self.set_lines({"rounds": [[uses("save_annotations", dataset=INSTANCE, run="r", name="a.png", bboxes=[]), MAX_TURNS],
                                   [says("half"), MAX_TURNS], [says("All done."), done()]]})
        with mock.patch.dict(os.environ, {"FAKE_EXIT": "1"}):                   # Claude Code exits 1 at the step limit
            view = self.say("annotate all")
        first, second, third = self.calls()
        self.assertEqual(first["stdin"], "annotate all")
        self.assertIn("Continue the task", second["stdin"])
        session = first["args"][first["args"].index("--session-id") + 1]
        self.assertEqual(third["args"][third["args"].index("--resume") + 1], session)
        kinds = [e["kind"] for e in view["events"]]
        self.assertNotIn("error", kinds)
        notes = [e["text"] for e in view["events"] if e["kind"] == "note"]
        self.assertEqual(len(notes), 2)
        self.assertIn("round 3", notes[1])
        self.assertEqual(view["events"][-1]["text"], "All done.")
        tokens = [self.token_of(c) for c in (first, second, third)]
        self.assertEqual(len(set(tokens)), 3)                                   # a new token every round ...
        self.assertIsNone(self.chats.tokens.verify(tokens[0]))       # ... and the old one no longer works
        self.assertIsNotNone(self.chats.tokens.verify(tokens[2]))

    def test_zero_hours_pauses_after_one_round_like_before(self):
        self.assertEqual(self.client.put("/api/claude", json={"auto_hours": 0}, headers=H).status_code, 200)
        self.set_lines([MAX_TURNS])
        view = self.say("go")
        self.assertEqual(len(self.calls()), 1)
        self.assertIn("Paused after 60 steps", view["events"][-1]["text"])

    def test_it_stops_going_on_after_the_hours_since_the_message(self):
        self.client.put("/api/claude", json={"auto_hours": 0.0002}, headers=H)          # 0.72 s
        self.set_lines([MAX_TURNS])
        with mock.patch.dict(os.environ, {"FAKE_SLEEP": "0.4"}):
            view = self.say("go")
        self.assertLessEqual(len(self.calls()), 3)
        self.assertIn("Paused: Claude has worked", view["events"][-1]["text"])

    def test_stop_ends_the_rounds(self):
        self.set_lines([MAX_TURNS])
        with mock.patch.dict(os.environ, {"FAKE_SLEEP": "0.3"}):
            self.client.post(f"{self.base}/chat/send", json={"text": "go"}, headers=H)
            for _ in range(200):
                if len(self.calls()) >= 2:
                    break
                time.sleep(0.05)
            self.client.post(f"{self.base}/chat/stop", headers=H)
            view = self.wait(10)
            count = len(self.calls())
            time.sleep(0.8)
        self.assertEqual(len(self.calls()), count)
        self.assertEqual(view["events"][-1]["text"], "Stopped.")

    def test_only_an_administrator_sets_the_hours_and_they_are_checked(self):
        self.assertEqual(self.client.get("/api/claude").json()["auto_hours"], 8)
        for bad in (-1, 49, "x"):
            self.assertEqual(self.client.put("/api/claude", json={"auto_hours": bad}, headers=H).status_code, 400, bad)
        self.assertEqual(self.client.put("/api/claude", json={"auto_hours": 2.5}, headers=H).status_code, 200)
        self.assertEqual(self.client.get("/api/claude").json()["auto_hours"], 2.5)
        with open(os.path.join(self.tmp, "configs", "_claude.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["auto_hours"], 2.5)



def limit(status, used=None, resets=None):
    info = {"status": status}
    if used is not None:
        info["utilization"] = used
    if resets is not None:
        info["resetsAt"] = resets
    return {"type": "rate_limit_event", "rate_limit_info": info, "uuid": "u", "session_id": "s"}


class PlanUsageTests(ChatBase):
    """The plan's limit as Claude Code reports it in its stream (rate_limit_event), shown in the chat and settings."""

    def test_nothing_is_known_before_claude_answered(self):
        self.assertIsNone(self.client.get("/api/claude").json()["plan"])
        self.assertIsNone(self.client.get(f"{self.base}/chat").json()["plan"])

    def test_the_last_reported_usage_is_kept_for_every_chat_and_the_settings(self):
        self.set_lines([limit("allowed", 0.42, 1798600000), says("ok"), done()])
        view = self.say("hi")
        self.assertEqual({k: view["plan"][k] for k in ("status", "used", "resets_at")},
                         {"status": "allowed", "used": 0.42, "resets_at": 1798600000})
        self.assertEqual([e["kind"] for e in view["events"]], ["user", "claude"])          # no note while all is well
        self.assertEqual(self.client.get("/api/claude").json()["plan"]["used"], 0.42)
        with open(os.path.join(self.tmp, "temp", "claude-chat", "plan-usage.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["status"], "allowed")

    def test_a_warning_and_the_limit_are_said_once_in_the_chat(self):
        self.set_lines([limit("allowed_warning", 0.91), limit("allowed_warning", 0.92), says("ok"), done()])
        notes = [e["text"] for e in self.say("hi")["events"] if e["kind"] == "note"]
        self.assertEqual(len(notes), 1)
        self.assertIn("91% used", notes[0])
        self.set_lines([limit("rejected", 1.0, 1798600000),
                        {"type": "result", "subtype": "success", "is_error": True, "result": "Usage limit reached", "usage": {}}])
        events = self.say("again")["events"]
        self.assertTrue(any(e["kind"] == "note" and "limit is reached" in e["text"] for e in events))
        self.assertEqual(len(self.calls()), 2)                                  # a limit is never retried by itself
        self.assertEqual(self.client.get("/api/claude").json()["plan"]["status"], "rejected")

    def test_a_malformed_event_is_ignored(self):
        self.set_lines([{"type": "rate_limit_event", "rate_limit_info": {"status": "weird"}},
                        {"type": "rate_limit_event", "rate_limit_info": "x"}, says("ok"), done()])
        self.assertIsNone(self.say("hi")["plan"])


if __name__ == "__main__":
    unittest.main()
