"""The agent API: tokens, what an agent token may reach, runs (write, review, revert), pictures to look at, suspects.
Skipped without starlette + httpx."""
import os
import time
import unittest
from unittest import mock

from tests.unit.test_web_app import H, TestClient
from tests.unit.test_web_editor import EditorBase, INSTANCE


class AgentBase(EditorBase):
    def setUp(self):
        super().setUp()
        self.agent_base = f"/api/agent/ws/{INSTANCE}"
        self.secret = self.make_token()
        self.agent = TestClient(self.app, base_url="http://testserver")           # no cookie: only the token
        self.agent.headers.update({"Authorization": "Bearer " + self.secret})

    def make_token(self, name="Claude", workspaces=("pets",), write=True):
        return self.app.state.agent_tokens.internal(name, list(workspaces), write)

    def other(self, secret):
        client = TestClient(self.app, base_url="http://testserver")
        client.headers.update({"Authorization": "Bearer " + secret})
        return client

    def start_run(self, note="find the cats"):
        res = self.agent.post(f"{self.agent_base}/runs", json={"note": note})
        self.assertEqual(res.status_code, 200, res.text)
        return res.json()["id"]

    def put(self, run, name, bboxes, **extra):
        return self.agent.put(f"{self.agent_base}/runs/{run}/annotations/{name}", json={"bboxes": bboxes, **extra})

    def review(self, run, action, names=None):
        body = {} if names is None else {"names": names}
        return self.client.post(f"{self.base}/agent/runs/{run}/{action}", json=body, headers=H)


class TokenTests(AgentBase):
    def test_a_token_lives_in_memory_only(self):
        self.assertTrue(self.secret.startswith("jb_"))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "configs", "_agents.json")))
        self.assertEqual(self.client.get("/api/agent-tokens").status_code, 404)          # nothing to manage by hand any more

    def test_a_forgotten_expired_or_made_up_token_is_refused(self):
        tokens = self.app.state.agent_tokens
        tokens.forget(self.secret)
        self.assertEqual(self.agent.get("/api/agent/workspaces").status_code, 401)
        self.assertEqual(self.other("jb_nonsense").get("/api/agent/workspaces").status_code, 401)
        old = self.other(tokens.internal("Old", ["pets"], True, lifetime=-1))
        self.assertEqual(old.get("/api/agent/workspaces").status_code, 401)


class ReachTests(AgentBase):
    def test_a_token_reaches_the_agent_api_and_nothing_else(self):
        self.assertEqual(self.agent.get("/api/agent/workspaces").status_code, 200)
        for path in ("/api/workspaces", f"/api/ws/{INSTANCE}", "/api/users", "/api/train", f"/api/ws/{INSTANCE}/agent/runs"):
            self.assertEqual(self.agent.get(path).status_code, 403, path)
        self.assertEqual(self.agent.delete(f"/api/ws/{INSTANCE}/images/a.png", headers=H).status_code, 403)

    def test_a_token_is_limited_to_its_workspaces(self):
        other = self.other(self.make_token("Other", workspaces=["birds"]))
        self.assertEqual(other.get("/api/agent/workspaces").json()["datasets"], [])
        self.assertEqual(other.get(f"{self.agent_base}/images").status_code, 403)
        seen = self.agent.get("/api/agent/workspaces").json()["datasets"]
        self.assertEqual([(d["instance"], d["classes"]) for d in seen], [(INSTANCE + "@detection", ["cat", "dog"])])

    def test_a_read_only_token_looks_but_does_not_write(self):
        reader = self.other(self.make_token("Reader", write=False))
        self.assertEqual(reader.get(f"{self.agent_base}/images").status_code, 200)
        self.assertEqual(reader.post(f"{self.agent_base}/runs", json={}).status_code, 403)
        self.assertFalse(reader.get("/api/agent/workspaces").json()["datasets"][0]["write"])

    def test_an_agent_cannot_approve_its_own_work(self):
        run = self.start_run()
        self.put(run, "a.png", [[10, 10, 50, 50, "cat"]])
        for action in ("accept", "revert"):
            self.assertEqual(self.agent.post(f"{self.base}/agent/runs/{run}/{action}", json={}).status_code, 403)
        self.assertEqual(self.client.get(f"{self.base}/agent/pending").json()["pending"], {"a.png": run})

    def test_a_person_without_a_session_is_refused_too(self):
        self.client.post("/api/logout", json={}, headers=H)
        self.assertEqual(self.client.get(f"{self.base}/agent/runs").status_code, 401)


class LookTests(AgentBase):
    def test_the_picture_list_can_be_filtered(self):
        self.save("a.png", bboxes=[[10, 10, 50, 50, "cat"]])
        listing = lambda f: self.agent.get(f"{self.agent_base}/images?filter={f}").json()
        self.assertEqual(listing("all")["names"], ["a.png", "b.png", "c.jpg"])
        self.assertEqual(listing("annotated")["names"], ["a.png"])
        self.assertEqual(listing("unannotated")["names"], ["b.png", "c.jpg"])
        self.assertEqual(self.agent.get(f"{self.agent_base}/images?limit=1&offset=1").json()["names"], ["b.png"])
        self.assertEqual(self.agent.get(f"{self.agent_base}/images?filter=bad").status_code, 400)

    def test_annotations_come_in_original_pixels(self):
        self.save("a.png", bboxes=[[10, 20, 110, 120, "dog"]])
        got = self.agent.get(f"{self.agent_base}/annotations/a.png").json()
        self.assertEqual((got["width"], got["height"], got["bboxes"]), (320, 240, [[10.0, 20.0, 110.0, 120.0, "dog"]]))

    def test_a_picture_a_crop_and_a_sheet_are_jpegs(self):
        self.save("a.png", bboxes=[[10, 20, 110, 120, "dog"]])
        whole = self.agent.get(f"{self.agent_base}/view/a.png?max=200")
        self.assertEqual((whole.status_code, whole.headers["content-type"], whole.content[:2]), (200, "image/jpeg", b"\xff\xd8"))
        crop = self.agent.get(f"{self.agent_base}/view/a.png?x1=0&y1=0&x2=120&y2=130")
        self.assertEqual(crop.content[:2], b"\xff\xd8")
        sheet = self.agent.get(f"{self.agent_base}/sheet?names=a.png,b.png,c.jpg&cols=2&cell=128")
        self.assertEqual(sheet.content[:2], b"\xff\xd8")
        self.assertEqual(self.agent.get(f"{self.agent_base}/sheet?names=").status_code, 400)
        self.assertEqual(self.agent.get(f"{self.agent_base}/view/ghost.png").status_code, 404)
        self.assertEqual(self.agent.get(f"{self.agent_base}/view/a.png?x1=0&y1=0&x2=1&y2=1").status_code, 400)

    def test_suspects_point_at_boxes_that_look_wrong(self):
        self.save("a.png", bboxes=[[10, 10, 100, 100, "cat"], [11, 11, 100, 100, "cat"], [200, 10, 203, 100, "dog"]])
        self.save("b.png", bboxes=[[10, 10, 100, 100, "cat"], [10, 10, 100, 100, "dog"]])
        got = self.agent.get(f"{self.agent_base}/suspects").json()
        kinds = {(s["picture"], s["kind"]) for s in got["suspects"]}
        self.assertEqual(got["checked"], 2)
        self.assertIn(("a.png", "duplicate"), kinds)
        self.assertIn(("a.png", "tiny"), kinds)
        self.assertIn(("b.png", "class_conflict"), kinds)
        self.assertEqual(self.agent.get(f"{self.agent_base}/suspects?kinds=nope").status_code, 400)


class RunTests(AgentBase):
    def test_what_an_agent_writes_waits_for_a_review_and_is_not_a_sam2_reference(self):
        run = self.start_run()
        res = self.put(run, "a.png", [[10, 10, 50, 50, "cat"]], note="clear cat")
        self.assertEqual((res.status_code, res.json()["review"]), (200, "pending"))
        self.assertEqual(self.load("a.png")["bboxes"], [[10.0, 10.0, 50.0, 50.0, "cat"]])
        meta = self.agent.get(f"{self.agent_base}/runs/{run}").json()
        self.assertEqual((meta["agent"], meta["note"], meta["counts"]["pending"]), ("agent:Claude", "find the cats", 1))
        listed = self.client.get(f"{self.base}/agent/runs").json()["runs"]
        self.assertEqual([r["id"] for r in listed], [run])

    def test_reverting_puts_the_old_annotations_back(self):
        self.save("a.png", bboxes=[[1, 1, 30, 30, "dog"]])
        run = self.start_run()
        self.put(run, "a.png", [[10, 10, 50, 50, "cat"]])
        self.put(run, "b.png", [[5, 5, 40, 40, "cat"]])                          # b had no annotation file at all
        out = self.review(run, "revert").json()
        self.assertEqual((out["reverted"], out["skipped_changed"]), (2, 0))
        self.assertEqual(self.load("a.png")["bboxes"], [[1.0, 1.0, 30.0, 30.0, "dog"]])
        self.assertFalse(os.path.exists(os.path.join(self.labels, "b.txt")))
        self.assertFalse(os.path.exists(os.path.join(self.labels, "b.txt")))
        self.assertEqual(self.client.get(f"{self.base}/agent/pending").json()["pending"], {})
        self.assertEqual(self.review(run, "revert").json()["reverted"], 0)        # nothing left to take back

    def test_the_first_state_is_kept_when_a_run_writes_a_picture_twice(self):
        self.save("a.png", bboxes=[[1, 1, 30, 30, "dog"]])
        run = self.start_run()
        self.put(run, "a.png", [[10, 10, 50, 50, "cat"]])
        self.put(run, "a.png", [[10, 10, 60, 60, "cat"]])
        self.review(run, "revert")
        self.assertEqual(self.load("a.png")["bboxes"], [[1.0, 1.0, 30.0, 30.0, "dog"]])

    def test_a_picture_a_person_edited_afterwards_is_never_reverted(self):
        run = self.start_run()
        self.put(run, "a.png", [[10, 10, 50, 50, "cat"]])
        self.put(run, "b.png", [[10, 10, 50, 50, "cat"]])
        time.sleep(0.02)
        self.save("a.png", bboxes=[[20, 20, 80, 80, "dog"]], force=True)         # a person fixed a.png
        out = self.review(run, "revert").json()
        self.assertEqual((out["reverted"], out["skipped_changed"]), (1, 1))
        self.assertEqual(self.load("a.png")["bboxes"], [[20.0, 20.0, 80.0, 80.0, "dog"]])
        states = {p["name"]: p["review"] for p in self.client.get(f"{self.base}/agent/runs/{run}").json()["pictures"]["pictures"]}
        self.assertEqual(states, {"a.png": "changed", "b.png": "reverted"})

    def test_the_agent_cannot_write_over_a_picture_a_person_edited_during_the_run(self):
        run = self.start_run()
        self.put(run, "a.png", [[10, 10, 50, 50, "cat"]])
        time.sleep(0.02)
        self.save("a.png", bboxes=[[20, 20, 80, 80, "dog"]], force=True)
        self.assertEqual(self.put(run, "a.png", [[1, 1, 9, 9, "cat"]]).status_code, 409)
        self.assertEqual(self.load("a.png")["bboxes"], [[20.0, 20.0, 80.0, 80.0, "dog"]])

    def test_accepting_closes_the_question_and_a_reviewed_picture_is_not_rewritten(self):
        run = self.start_run()
        self.put(run, "a.png", [[10, 10, 50, 50, "cat"]])
        remembered = []
        with mock.patch("utils.web.assistant.sam_store") as store:
            store.return_value.remember = lambda *a: remembered.append(a[0])
            self.assertEqual(self.review(run, "accept").json()["accepted"], 1)
        self.assertEqual([os.path.basename(p) for p in remembered], ["a.png"])
        self.assertEqual(self.review(run, "revert").json()["reverted"], 0)        # accepted is final
        self.assertEqual(self.load("a.png")["bboxes"], [[10.0, 10.0, 50.0, 50.0, "cat"]])
        self.assertEqual(self.put(run, "a.png", [[1, 1, 9, 9, "cat"]]).status_code, 400)

    def test_part_of_a_run_can_be_decided(self):
        run = self.start_run()
        self.put(run, "a.png", [[10, 10, 50, 50, "cat"]])
        self.put(run, "b.png", [[10, 10, 50, 50, "cat"]])
        self.assertEqual(self.review(run, "revert", ["a.png"]).json()["reverted"], 1)
        self.assertEqual(self.client.get(f"{self.base}/agent/pending").json()["pending"], {"b.png": run})
        self.assertEqual(self.review(run, "accept", "a.png").status_code, 400)

    def test_a_finished_run_takes_no_more_pictures_and_a_wrong_class_is_refused(self):
        run = self.start_run()
        self.assertEqual(self.put(run, "a.png", [[10, 10, 50, 50, "bird"]]).status_code, 400)
        self.assertEqual(self.agent.post(f"{self.agent_base}/runs/{run}/finish", json={"summary": "done"}).json()["summary"], "done")
        self.assertEqual(self.put(run, "a.png", [[10, 10, 50, 50, "cat"]]).status_code, 400)
        self.assertEqual(self.agent.get(f"{self.agent_base}/runs/1-abcd").status_code, 404)
        self.assertEqual(self.agent.get(f"{self.agent_base}/runs/..%2F..").status_code, 404)

    def test_tags_are_not_touched(self):
        self.client.put(f"{self.base}/tag/a.png", json={"tag": "test"}, headers=H)
        run = self.start_run()
        self.put(run, "a.png", [[10, 10, 50, 50, "cat"]])
        self.review(run, "revert")
        self.assertEqual(self.load("a.png")["tag"], "test")


class AutoAnnotateTests(AgentBase):
    def fake(self, boxes_for):
        """Replace the model: boxes_for(picture's pixel width) -> predictions."""
        def build(ctx, status=None, conf=None, exclude=None, polygon=False):
            return lambda bgr: (boxes_for(bgr), False)
        return mock.patch("utils.web.assistant.build_predictor", build), mock.patch("utils.web.assistant.needs_download", lambda ctx: None)

    def wait(self, job):
        for _ in range(200):
            state = self.agent.get(f"/api/agent/jobs/{job['id']}").json()
            if state["state"] != "running":
                return state
            time.sleep(0.05)
        self.fail("the job did not end")

    def test_the_assistant_writes_through_the_run_and_leaves_empty_pictures_alone(self):
        run = self.start_run()
        a, b = self.fake(lambda bgr: [{"rect": (10, 10, 60, 60), "conf": 0.9, "cls": "cat"}])
        with a, b:
            res = self.agent.post(f"{self.agent_base}/runs/{run}/autoannotate",
                                  json={"prompts": [{"prompt": "cat", "class": "cat"}], "limit": 2})
            self.assertEqual(res.status_code, 202, res.text)
            state = self.wait(res.json())
        self.assertEqual(state["state"], "done", state)
        self.assertEqual((state["result"]["annotated"], state["result"]["pictures"]), (2, 2))
        pending = self.client.get(f"{self.base}/agent/pending").json()["pending"]
        self.assertEqual(sorted(pending), ["a.png", "b.png"])
        self.assertFalse(os.path.exists(os.path.join(self.labels, "c.txt")))             # beyond the limit
        self.review(run, "revert")
        self.assertEqual(self.client.get(self.base).json()["annotated"], [])

    def test_a_picture_with_nothing_found_is_not_saved_as_background(self):
        run = self.start_run()
        a, b = self.fake(lambda bgr: [])
        with a, b:
            state = self.wait(self.agent.post(f"{self.agent_base}/runs/{run}/autoannotate",
                                              json={"prompts": [{"prompt": "cat", "class": "cat"}]}).json())
        self.assertEqual((state["result"]["annotated"], state["result"]["nothing_found"]), (0, 3))
        self.assertEqual(self.client.get(self.base).json()["annotated"], [])

    def test_labelled_pictures_are_skipped_by_default(self):
        self.save("a.png", bboxes=[[1, 1, 30, 30, "dog"]])
        run = self.start_run()
        a, b = self.fake(lambda bgr: [{"rect": (10, 10, 60, 60), "conf": 0.9, "cls": "cat"}])
        with a, b:
            state = self.wait(self.agent.post(f"{self.agent_base}/runs/{run}/autoannotate",
                                              json={"prompts": [{"prompt": "cat", "class": "cat"}]}).json())
        self.assertEqual(state["result"]["annotated"], 2)
        self.assertEqual(self.load("a.png")["bboxes"], [[1.0, 1.0, 30.0, 30.0, "dog"]])

    def test_a_model_that_must_be_downloaded_asks_first(self):
        run = self.start_run()
        pending = {"title": "YOLO-World - first use", "message": "download?"}
        with mock.patch("utils.web.assistant.needs_download", lambda ctx: pending):
            res = self.agent.post(f"{self.agent_base}/runs/{run}/autoannotate", json={"prompts": [{"prompt": "cat", "class": "cat"}]})
        self.assertEqual((res.status_code, res.json()["needs_confirm"]["title"]), (409, "YOLO-World - first use"))

    def test_a_prompt_for_a_class_that_does_not_exist_is_refused_and_a_read_only_token_cannot_run_it(self):
        run = self.start_run()
        res = self.agent.post(f"{self.agent_base}/runs/{run}/autoannotate", json={"prompts": [{"prompt": "bird", "class": "bird"}]})
        self.assertEqual(res.status_code, 400)
        reader = self.other(self.make_token("Reader", write=False))
        self.assertEqual(reader.post(f"{self.agent_base}/runs/{run}/autoannotate", json={}).status_code, 403)


if __name__ == "__main__":
    unittest.main()


class MoreToolsTests(AgentBase):
    def test_the_config_names_the_classes_and_the_model_in_use(self):
        got = self.agent.get(f"{self.agent_base}/config").json()
        self.assertEqual((got["classes"], got["workspace"]), (["cat", "dog"], "pets"))
        for key in ("mode", "provider", "confidence", "own_model", "yolo_world"):
            self.assertIn(key, got)

    def test_the_picture_list_filters_by_class_box_count_and_size(self):
        self.save("a.png", bboxes=[[10, 10, 50, 50, "cat"]])
        self.save("b.png", bboxes=[[10, 10, 50, 50, "dog"], [60, 60, 90, 90, "cat"]])
        names = lambda q: self.agent.get(f"{self.agent_base}/images?{q}").json()["names"]
        self.assertEqual(names("classes=dog"), ["b.png"])
        self.assertEqual(names("classes=cat"), ["a.png", "b.png"])
        self.assertEqual(names("min_boxes=2"), ["b.png"])
        self.assertEqual(names("max_boxes=0"), ["c.jpg"])
        self.assertEqual(names("min_side=100000"), [])

    def test_look_alike_pictures_are_grouped(self):
        got = self.agent.get(f"{self.agent_base}/duplicates?max_distance=0").json()
        self.assertEqual(got["checked"], 3)
        self.assertIsInstance(got["examples"], list)
        self.assertEqual(self.agent.get(f"{self.agent_base}/duplicates?max_distance=99").status_code, 200)

    def test_a_run_is_compared_with_what_was_there_before(self):
        self.save("a.png", bboxes=[[10, 10, 50, 50, "cat"], [60, 60, 90, 90, "dog"], [1, 1, 8, 8, "cat"]])
        run = self.start_run()
        self.put(run, "a.png", [[10, 10, 50, 50, "cat"], [60, 60, 90, 90, "cat"], [20, 20, 40, 60, "dog"]])
        got = self.agent.get(f"{self.agent_base}/runs/{run}/diff").json()
        row = got["pictures"][0]
        self.assertEqual((row["name"], row["kept"]), ("a.png", 1))
        self.assertEqual(row["class_changed"], [{"box": 1, "from": "dog", "to": "cat"}])
        self.assertEqual((row["removed"], row["added"]), ([2], [2]))
        self.assertEqual(got["totals"]["pictures"], 1)

    def test_auto_annotate_can_redo_one_class_inside_the_run(self):
        self.save("a.png", bboxes=[[10, 10, 50, 50, "cat"], [60, 60, 90, 90, "dog"]])
        self.save("b.png", bboxes=[[10, 10, 50, 50, "dog"]])
        run = self.start_run()
        def build(ctx, status=None, conf=None, exclude=None, polygon=False):
            return lambda bgr: ([{"rect": (12, 12, 48, 48), "conf": 0.9, "cls": "cat"}], False)
        with mock.patch("utils.web.assistant.build_predictor", build), mock.patch("utils.web.assistant.needs_download", lambda ctx: None):
            bad = self.agent.post(f"{self.agent_base}/runs/{run}/autoannotate", json={"only_with_classes": ["bird"]})
            self.assertEqual(bad.status_code, 400)
            res = self.agent.post(f"{self.agent_base}/runs/{run}/autoannotate", json={"replace_classes": ["cat"]})
            self.assertEqual(res.status_code, 202, res.text)
            for _ in range(200):
                state = self.agent.get(f"/api/agent/jobs/{res.json()['id']}").json()
                if state["state"] != "running":
                    break
                time.sleep(0.05)
        self.assertEqual(state["state"], "done", state)
        self.assertEqual(state["result"]["pictures"], 1)                                # only a.png had a cat
        self.assertEqual(sorted(b[4] for b in self.load("b.png")["bboxes"]), ["dog"])     # untouched


class DeleteProposalTests(AgentBase):
    def pic(self, name):
        return os.path.join(self.datasets, INSTANCE, name)

    def propose(self, run, names, **extra):
        return self.agent.post(f"{self.agent_base}/runs/{run}/delete-images", json={"names": names, **extra})

    def test_a_proposal_deletes_nothing_until_the_person_accepts(self):
        run = self.start_run("duplicates")
        got = self.propose(run, ["b.png", "nope.png"], reason="same as a.png").json()
        self.assertEqual((got["proposed"], [f["name"] for f in got["failed"]]), (1, ["nope.png"]))
        self.assertTrue(os.path.exists(self.pic("b.png")))
        pending = self.client.get(f"{self.base}/agent/pending").json()
        self.assertEqual((list(pending["pending"]), pending["deleting"]), (["b.png"], ["b.png"]))
        self.assertEqual(self.client.get(f"{self.base}/agent/runs").json()["runs"][0]["deleting"], 1)
        out = self.review(run, "accept").json()
        self.assertEqual((out["accepted"], out["deleted"]), (1, 1))
        self.assertFalse(os.path.exists(self.pic("b.png")))
        self.assertNotIn("b.png", self.client.get(self.base).json()["images"])

    def test_reverting_keeps_the_picture_and_an_edited_picture_is_never_deleted(self):
        self.save("a.png", bboxes=[[10, 10, 50, 50, "cat"]])
        run = self.start_run()
        self.propose(run, ["a.png", "b.png"])
        self.assertEqual(self.review(run, "revert", ["b.png"]).json()["reverted"], 1)
        self.save("a.png", bboxes=[[12, 12, 52, 52, "cat"]])                         # the person edits it meanwhile
        out = self.review(run, "accept").json()
        self.assertEqual((out["deleted"], out["accepted"]), (0, 0))
        for name in ("a.png", "b.png"):
            self.assertTrue(os.path.exists(self.pic(name)))
        self.assertEqual(self.client.get(f"{self.base}/agent/runs").json()["runs"][0]["counts"]["changed"], 1)

    def test_writing_annotations_withdraws_a_proposal_and_a_reader_may_not_propose(self):
        run = self.start_run()
        self.propose(run, ["a.png"])
        self.put(run, "a.png", [[10, 10, 50, 50, "cat"]])
        self.assertEqual(self.client.get(f"{self.base}/agent/pending").json()["deleting"], [])
        reader = self.other(self.make_token("Reader", write=False))
        self.assertEqual(reader.post(f"{self.agent_base}/runs/{run}/delete-images", json={"names": ["c.jpg"]}).status_code, 403)
        self.assertEqual(self.propose(run, []).status_code, 400)

    def test_a_deleted_picture_stops_waiting_in_other_runs(self):
        first, second = self.start_run("one"), self.start_run("two")
        self.propose(first, ["b.png"])
        self.propose(second, ["b.png"])
        self.review(second, "accept")
        self.assertEqual(self.client.get(f"{self.base}/agent/pending").json(), {"pending": {}, "deleting": []})
