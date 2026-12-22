"""utils/mcp_server.py: the MCP protocol, and every tool against the real web app (through a test client)."""
import json
import os
import subprocess
import sys
import unittest
from unittest import mock

from tests.helpers import REPO
from tests.unit.test_web_agent import AgentBase, INSTANCE
from utils import mcp_server as mcp


def msg(method, ident=1, **params):
    return {"jsonrpc": "2.0", "id": ident, "method": method, "params": params}


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tools = mcp.Tools(lambda *a, **k: (_ for _ in ()).throw(AssertionError("no call expected")))

    def test_initialize_lists_tools_and_carries_the_rules_for_the_agent(self):
        got = mcp.handle(self.tools, msg("initialize", protocolVersion="2025-03-26"))["result"]
        self.assertEqual((got["protocolVersion"], got["serverInfo"]["name"]), ("2025-03-26", "jelibox"))
        self.assertIn("review", got["instructions"])
        names = [t["name"] for t in mcp.handle(self.tools, msg("tools/list"))["result"]["tools"]]
        self.assertIn("auto_annotate", names)
        self.assertEqual(len(names), len(set(names)))
        for tool in mcp.TOOLS:
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertTrue(set(tool["inputSchema"].get("required", [])) <= set(tool["inputSchema"]["properties"]), tool["name"])
            self.assertTrue(hasattr(mcp.Tools, "t_" + tool["name"]), tool["name"])

    def test_notifications_get_no_answer_and_unknown_methods_an_error(self):
        self.assertIsNone(mcp.handle(self.tools, {"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertEqual(mcp.handle(self.tools, msg("nope"))["error"]["code"], -32601)
        self.assertEqual(mcp.handle(self.tools, msg("ping"))["result"], {})

    def test_bad_arguments_and_unknown_tools_are_tool_errors_not_crashes(self):
        for params in ({"name": "look", "arguments": {}}, {"name": "ghost", "arguments": {}}):
            got = mcp.handle(self.tools, msg("tools/call", **params))["result"]
            self.assertTrue(got["isError"], params)

    def test_the_stdio_loop_needs_a_token_and_survives_garbage(self):
        env = {k: v for k, v in os.environ.items() if k != "JELIBOX_TOKEN"}
        run = lambda env, stdin: subprocess.run([sys.executable, os.path.join(REPO, "utils", "mcp_server.py")], input=stdin,
                                                capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(run(env, "").returncode, 2)
        out = run({**env, "JELIBOX_TOKEN": "jb_x", "JELIBOX_URL": "http://127.0.0.1:9"}, "not json\n" + json.dumps(msg("tools/list")) + "\n")
        lines = [json.loads(line) for line in out.stdout.splitlines()]
        self.assertEqual((out.returncode, lines[0]["error"]["code"], len(lines[1]["result"]["tools"])), (0, -32700, len(mcp.TOOLS)))


class ToolTests(AgentBase):
    def setUp(self):
        super().setUp()

        def api(method, path, body=None):
            res = self.agent.request(method, path, json=body)
            if res.status_code >= 400:
                raise mcp.ApiError(f"{res.status_code}: {res.json().get('error')}")
            return res.headers.get("content-type", ""), res.content
        self.tools = mcp.Tools(api, sleep=lambda s: None)

    def call(self, tool, **args):
        return mcp.handle(self.tools, msg("tools/call", name=tool, arguments=args))["result"]

    def data(self, tool, **args):
        got = self.call(tool, **args)
        self.assertFalse(got["isError"], got)
        return json.loads(got["content"][0]["text"])

    def test_a_whole_session(self):
        info = self.data("list_datasets")["datasets"][0]
        self.assertEqual((info["instance"], info["classes"]), (INSTANCE + "@detection", ["cat", "dog"]))
        self.assertEqual(self.data("list_images", dataset=INSTANCE, filter="unannotated")["total"], 3)
        run = self.data("start_run", dataset=INSTANCE, note="cats")["id"]
        saved = self.data("save_annotations", dataset=INSTANCE, run=run, name="a.png", bboxes=[[10, 10, 50, 50, "cat"]], note="clear")
        self.assertEqual(saved["review"], "pending")
        self.assertEqual(self.data("get_annotations", dataset=INSTANCE, name="a.png")["bboxes"], [[10.0, 10.0, 50.0, 50.0, "cat"]])
        picture = self.call("look", dataset=INSTANCE, name="a.png", x1=0, y1=0, x2=100, y2=100)["content"][0]
        self.assertEqual((picture["type"], picture["mimeType"]), ("image", "image/jpeg"))
        import base64
        self.assertEqual(base64.b64decode(picture["data"])[:2], b"\xff\xd8")
        sheet = self.call("contact_sheet", dataset=INSTANCE, names=["a.png", "b.png"], cols=2)["content"][0]
        self.assertEqual(sheet["type"], "image")
        self.assertEqual(self.data("find_suspects", dataset=INSTANCE)["checked"], 1)
        status = self.data("run_status", dataset=INSTANCE, run=run, state="pending")
        self.assertEqual(status["pictures"]["pictures"][0]["name"], "a.png")
        done = self.data("finish_run", dataset=INSTANCE, run=run, summary="one cat, sure")
        self.assertEqual(done["summary"], "one cat, sure")

    def test_boxes_change_by_operation_and_the_answer_is_short(self):
        run = self.data("start_run", dataset=INSTANCE, note="grow")["id"]
        self.data("save_annotations", dataset=INSTANCE, run=run, name="a.png",
                  bboxes=[[10, 40, 50, 60, "cat"], [60, 10, 80, 30, "dog"], [5, 5, 9, 9, "cat"]])
        got = self.data("edit_boxes", dataset=INSTANCE, run=run, edits=[
            {"name": "a.png", "index": 0, "op": "grow_up", "factor": 2},
            {"name": "a.png", "index": 1, "op": "set_class", "class": "cat"},
            {"name": "a.png", "index": 2, "op": "delete"},
            {"name": "a.png", "op": "add", "box": [70, 70, 90, 90, "dog"]},
            {"name": "nope.png", "index": 0, "op": "delete"}])
        self.assertEqual(got["changed"], 1)
        self.assertEqual([f["name"] for f in got["failed"]], ["nope.png"])
        boxes = self.data("get_annotations", dataset=INSTANCE, name="a.png")["bboxes"]
        self.assertEqual(boxes, [[10.0, 20.0, 50.0, 60.0, "cat"], [60.0, 10.0, 80.0, 30.0, "cat"], [70.0, 70.0, 90.0, 90.0, "dog"]])
        bad = self.data("edit_boxes", dataset=INSTANCE, run=run, edits=[{"name": "a.png", "index": 9, "op": "delete"}])
        self.assertEqual(bad["changed"], 0)
        self.assertIn("No box number 9", bad["failed"][0]["why"])
        self.assertTrue(self.call("edit_boxes", dataset=INSTANCE, run=run, edits=[])["isError"])

    def test_edits_can_come_from_a_file_and_stay_one_reviewable_run(self):
        import tempfile
        run = self.data("start_run", dataset=INSTANCE, note="file")["id"]
        self.data("save_annotations", dataset=INSTANCE, run=run, name="b.png", bboxes=[[10, 10, 30, 30, "dog"]])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "edits.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump([{"name": "b.png", "index": 0, "op": "shift", "dx": 5, "dy": 0}], f)
            self.assertEqual(self.data("apply_edits_file", dataset=INSTANCE, run=run, path=path)["changed"], 1)
            with open(path, "w", encoding="utf-8") as f:
                f.write("{}")
            self.assertTrue(self.call("apply_edits_file", dataset=INSTANCE, run=run, path=path)["isError"])
            self.assertTrue(self.call("apply_edits_file", dataset=INSTANCE, run=run, path=os.path.join(tmp, "missing"))["isError"])
        self.assertEqual(self.data("get_annotations", dataset=INSTANCE, name="b.png")["bboxes"], [[15.0, 10.0, 35.0, 30.0, "dog"]])
        self.assertEqual(self.data("run_status", dataset=INSTANCE, run=run)["counts"]["pending"], 1)

    def test_delete_images_only_proposes_and_names_can_come_from_a_file(self):
        import tempfile
        run = self.data("start_run", dataset=INSTANCE, note="dups")["id"]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "names.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("b.png\nc.jpg\n")
            got = self.data("delete_images", dataset=INSTANCE, run=run, names_file=path, reason="duplicate")
        self.assertEqual(got["proposed"], 2)
        self.assertEqual(self.data("list_images", dataset=INSTANCE)["total"], 3)           # still all there
        self.assertEqual(self.data("diff_run", dataset=INSTANCE, run=run)["totals"]["pictures"], 2)

    def test_server_errors_come_back_as_readable_tool_errors(self):
        got = self.call("save_annotations", dataset=INSTANCE, run="1-abcd", name="a.png", bboxes=[])
        self.assertTrue(got["isError"])
        self.assertIn("does not exist", got["content"][0]["text"])
        self.assertIn("404", self.call("look", dataset=INSTANCE, name="ghost.png")["content"][0]["text"])

    def test_auto_annotate_waits_for_the_job_and_reports_it(self):
        run = self.data("start_run", dataset=INSTANCE, note="cats")["id"]

        def build(ctx, status=None, conf=None, exclude=None, polygon=False):
            return lambda bgr: ([{"rect": (10, 10, 60, 60), "conf": 0.9, "cls": "cat"}], False)
        with mock.patch("utils.web.assistant.build_predictor", build), mock.patch("utils.web.assistant.needs_download", lambda c: None):
            out = self.data("auto_annotate", dataset=INSTANCE, run=run, prompts=[{"prompt": "cat", "class": "cat"}], limit=2, wait_seconds=30)
        self.assertEqual((out["state"], out["result"]["annotated"]), ("done", 2))

    def test_a_job_that_is_still_running_gives_its_id(self):
        job = {"id": "abc", "state": "running", "done": 3, "total": 9, "text": "x"}
        self.assertEqual(mcp.Tools._describe(job)["job"], "abc")
        ticks = iter(range(100))
        tools = mcp.Tools(lambda *a, **k: ("", json.dumps(job).encode()), sleep=lambda s: None, clock=lambda: next(ticks))
        self.assertEqual(json.loads(tools.t_job_status("abc", wait_seconds=3)[0]["text"])["state"], "running")


if __name__ == "__main__":
    unittest.main()
