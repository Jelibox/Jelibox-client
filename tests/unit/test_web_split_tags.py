"""Split tags through the web API: the editor's Split box, the Train window's Refresh / Reset tags, and the training
job that carries the tags' file. Skipped without starlette + httpx."""
import os
import time
import unittest

from tests.unit.test_web_app import H
from tests.unit.test_web_training import TrainBase


class TagBase(TrainBase):
    def splits(self):
        from utils import split_tags
        return split_tags.Tags(os.path.join(self.tmp, "YOLOdataset", "pets", "splits.json"))

    def tag(self, name, tag, **extra):
        return self.client.put(f"{self.base}/tag/{name}", json={"tag": tag, **extra}, headers=H)

    def finish(self, res):
        self.assertEqual(res.status_code, 202, res.text)
        for _ in range(200):
            job = self.client.get(f"/api/jobs/{res.json()['id']}").json()
            if job["state"] != "running":
                self.assertEqual(job["state"], "done", job)
                return job
            time.sleep(0.05)
        self.fail("the job did not end")


class EditorTests(TagBase):
    def test_a_picture_is_tagged_and_the_tag_comes_back_with_it(self):
        res = self.tag("a.png", "valid")
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json()["tag"], "valid")
        self.assertEqual(res.json()["counts"], {"train": 0, "valid": 1, "test": 0, "untagged": 2})
        self.assertEqual(self.load("a.png")["tag"], "valid")
        self.assertIsNone(self.load("b.png")["tag"])

    def test_the_same_tag_name_is_understood_in_other_spellings_and_none_takes_it_off(self):
        self.assertEqual(self.tag("a.png", "val").json()["tag"], "valid")
        self.assertEqual(self.tag("a.png", "train").json()["tag"], "train")
        res = self.tag("a.png", None)
        self.assertEqual((res.status_code, res.json()["tag"]), (200, None))
        self.assertEqual(res.json()["counts"]["untagged"], 3)

    def test_a_wrong_tag_or_picture_is_refused(self):
        self.assertEqual(self.tag("a.png", "holdout").status_code, 400)
        self.assertEqual(self.tag("nope.png", "train").status_code, 404)
        self.assertEqual(self.splits().get(), {})

    def test_opening_a_dataset_tells_how_the_pictures_are_tagged(self):
        self.tag("a.png", "train")
        self.tag("b.png", "test")
        self.assertEqual(self.client.get(self.base).json()["tag_counts"], {"train": 1, "valid": 0, "test": 1, "untagged": 1})

    def test_the_tag_is_saved_in_the_workspace_file_next_to_the_labels(self):
        self.tag("a.png", "valid")
        self.assertEqual(self.splits().get(), {"a": "valid"})

    def test_deleting_a_picture_takes_its_tag_with_it(self):
        self.tag("a.png", "valid")
        self.assertEqual(self.client.delete(f"{self.base}/images/a.png", headers=H).status_code, 200)
        self.assertEqual(self.splits().get(), {})

    def test_it_needs_a_session_and_the_header(self):
        self.assertEqual(self.client.put(f"{self.base}/tag/a.png", json={"tag": "train"}).status_code, 403)
        self.client.post("/api/logout", json={}, headers=H)
        self.assertEqual(self.client.put(f"{self.base}/tag/a.png", json={"tag": "train"}, headers=H).status_code, 401)


class TrainWindowTests(TagBase):
    def label_two(self):
        self.assertEqual(self.save("a.png", bboxes=[[10, 10, 50, 50, "cat"]]).status_code, 200)
        self.assertEqual(self.save("b.png", bboxes=[[10, 10, 50, 50, "dog"]]).status_code, 200)

    def test_the_setup_shows_the_tags_that_are_saved(self):
        self.tag("a.png", "valid")
        self.assertEqual(self.client.get(self.url).json()["tag_counts"], {"train": 0, "valid": 1, "test": 0, "untagged": 0})

    def test_refresh_counts_only_by_default(self):
        self.label_two()
        self.finish(self.post(f"{self.url}/recount"))
        self.assertEqual(self.splits().get(), {})
        counts = self.client.get(self.url).json()["counts"]
        self.assertEqual(counts["tags"], {"train": 0, "valid": 0, "test": 0, "untagged": 2})

    def test_refresh_with_tag_gives_a_tag_to_the_pictures_without_one_and_keeps_the_others(self):
        self.label_two()
        self.tag("a.png", "test")
        self.finish(self.post(f"{self.url}/recount", {"tag": {"valid_pct": 50, "test_pct": 0, "shuffle": False, "background": False}}))
        tags = self.splits().get()
        self.assertEqual(tags["a"], "test")
        self.assertEqual(set(tags), {"a", "b"})
        counts = self.client.get(self.url).json()["counts"]
        self.assertEqual(counts["tags"]["untagged"], 0)

    def test_mix_replaces_every_tag_with_a_new_random_one_at_the_shares(self):
        from unittest import mock
        self.label_two()
        self.tag("a.png", "test")
        self.tag("b.png", "test")
        self.tag("c.jpg", "valid")                                     # not labelled: not part of the training, keeps its tag

        class Reversed:                                               # a "random" order that is not the order of the names
            def __init__(self, seed=None):
                pass

            def shuffle(self, items):
                items.reverse()
        with mock.patch("utils.workspace_counts.random.Random", Reversed):
            self.finish(self.post(f"{self.url}/mix-tags", {"valid_pct": 50, "test_pct": 0, "background": False}))
        tags = self.splits().get()
        self.assertEqual((tags["b"], tags["a"], tags["c"]), ("train", "valid", "valid"))
        self.assertEqual(self.client.get(self.url).json()["tag_counts"]["test"], 0)

    def test_mix_needs_two_labelled_pictures_and_sane_shares(self):
        res = self.post(f"{self.url}/mix-tags", {"valid_pct": 20, "test_pct": 0})
        self.assertEqual(res.status_code, 202)
        for _ in range(200):
            job = self.client.get(f"/api/jobs/{res.json()['id']}").json()
            if job["state"] != "running":
                break
            time.sleep(0.05)
        self.assertEqual(job["state"], "error")
        self.assertIn("at least 2", job["error"])
        self.assertEqual(self.splits().get(), {})
        self.assertEqual(self.post(f"{self.url}/mix-tags", {"valid_pct": 80, "test_pct": 40}).status_code, 400)
        self.assertEqual(self.post(f"{self.url}/mix-tags", {"valid_pct": 500}).status_code, 400)

    def test_mix_needs_a_signed_in_user(self):
        self.post("/api/logout")
        self.assertEqual(self.client.post(f"{self.url}/mix-tags", json={}, headers=H).status_code, 401)

    def test_a_wrong_share_is_refused(self):
        res = self.post(f"{self.url}/recount", {"tag": {"valid_pct": 500}})
        self.assertEqual(res.status_code, 400)

    def test_reset_tags_takes_every_tag_off(self):
        self.label_two()
        self.tag("a.png", "valid")
        self.tag("c.jpg", "test")
        self.finish(self.post(f"{self.url}/reset-tags"))
        self.assertEqual(self.splits().get(), {})
        self.assertEqual(self.client.get(self.url).json()["tag_counts"]["untagged"], 0)

    def test_reset_tags_is_refused_while_this_workspace_trains(self):
        from utils import process_guard
        self.tag("a.png", "valid")
        process_guard.claim(self.tmp, "pets", os.getpid())                 # this test process stands in for the training
        self.addCleanup(process_guard.release, self.tmp, os.getpid())
        res = self.post(f"{self.url}/reset-tags")
        self.assertEqual(res.status_code, 400)
        self.assertEqual(self.splits().get(), {"a": "valid"})

    def test_a_training_gets_the_tags_file_in_its_job(self):
        res = self.post(self.url, self.yolo())
        self.assertEqual(res.status_code, 200, res.text)
        self.wait_end()
        job = self.job_file("yolo_run")
        self.assertEqual(job["splits_file"], os.path.join(self.tmp, "YOLOdataset", "pets", "splits.json"))

    def test_the_mix_choice_still_goes_to_the_job(self):
        self.post(self.url, self.yolo(shuffle=True))
        self.wait_end()
        self.assertTrue(self.job_file("yolo_run")["shuffle"])


if __name__ == "__main__":
    unittest.main()
