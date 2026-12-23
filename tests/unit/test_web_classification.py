"""Image Classification (3.1): one class per picture, its own import / export / training data / assistant."""
import csv
import os
import tempfile
import time
import unittest
from unittest import mock

from tests.unit.test_web_app import H
from tests.unit.test_web_editor import INSTANCE, EditorBase, make_dataset

CLS = {**H, "X-Jelibox-Task": "classification"}


class ClassificationBase(EditorBase):
    def setUp(self):
        super().setUp()
        from utils import workspace_config
        workspace_config.add_task("pets", "classification", ["cat", "dog"])
        self.cls_labels = os.path.join(self.tmp, "annotations", "classification", "pets")

    def put(self, name, label, **extra):
        return self.client.put(f"{self.base}/annotations/{name}", json={"bboxes": [], "polygons": [], "label": label, **extra},
                               headers=CLS)

    def get(self, name):
        return self.client.get(f"{self.base}/annotations/{name}", headers=CLS).json()

    def finish(self, response):
        job = response.json()
        for _ in range(300):
            data = self.client.get(f"/api/jobs/{job['id']}").json()
            if data["state"] != "running":
                return data
            time.sleep(0.03)
        self.fail("the job did not end")


class LabelTests(ClassificationBase):
    def test_a_picture_gets_one_class_saved_as_its_number(self):
        self.assertIsNone(self.get("a.png")["label"])
        self.assertEqual(self.put("a.png", "dog").status_code, 200)
        self.assertEqual(open(os.path.join(self.cls_labels, "a.txt")).read(), "1")
        self.assertEqual(self.get("a.png")["label"], "dog")
        self.assertEqual(self.put("a.png", "bird").status_code, 400)
        self.assertEqual(self.put("a.png", None, version=self.get("a.png")["version"]).status_code, 200)
        self.assertIsNone(self.get("a.png")["label"])
        self.assertFalse(os.path.exists(os.path.join(self.labels, "a.txt")), "detection is untouched")

    def test_the_picture_list_by_class_and_deleting_a_class(self):
        self.put("a.png", "dog")
        self.put("b.png", "cat")
        self.assertEqual(self.client.get(f"{self.base}/by-class", headers=CLS).json()["classes"],
                         {"cat": ["b.png"], "dog": ["a.png"]})
        self.client.delete(f"{self.base}/classes/cat", headers=CLS)
        self.assertEqual((self.get("a.png")["label"], self.get("b.png")["label"]), ("dog", None))

    def test_counts_see_one_object_per_picture(self):
        from utils import head_data
        self.put("a.png", "dog")
        self.put("b.png", "dog")
        pairs, _empty = head_data.scan_labels([os.path.join(self.datasets, INSTANCE)], self.cls_labels)
        self.assertEqual((len(pairs), head_data.class_counts(pairs, 2)), (2, [0, 2]))

    def test_a_run_of_claude_saves_a_class_and_revert_puts_the_old_one_back(self):
        self.put("a.png", "cat")
        from utils.web.agent_runs import AgentRuns
        from utils.web.editing import Workspace
        runs = AgentRuns(Workspace(self.tmp, INSTANCE, "classification"))
        run = runs.start("claude", "check")["id"]
        runs.save(run, "a.png", [], [], label="dog")
        self.assertEqual(self.get("a.png")["label"], "dog")
        runs.revert(run, ["a.png"])
        self.assertEqual(self.get("a.png")["label"], "cat")


class ImportExportTests(ClassificationBase):
    def test_folders_give_the_classes_and_the_split(self):
        from utils import dataset_import as di, workspace_config
        src = tempfile.mkdtemp()
        for rel in ("train/cat/c1.png", "train/dog/d1.png", "valid/dog/d2.png", "test/cat/c2.png"):
            make_dataset(os.path.dirname(os.path.join(src, rel)), "", names=(os.path.basename(rel),))
        result = di.import_dataset(src, "zoo", task="classification")
        self.assertEqual((result["classes"], result["annotated_count"]), (["cat", "dog"], 4))
        self.assertEqual(workspace_config.tasks_of("zoo"), ["classification"])
        folder = os.path.join(self.tmp, "annotations", "classification", "zoo")
        self.assertEqual(open(os.path.join(folder, "d2.txt")).read(), "1")
        self.assertEqual(result["split_from_folder"], {"train": 2, "valid": 1, "test": 1})
        self.assertEqual(di.class_from_path("images/train/cat/a.jpg"), "cat")
        self.assertIsNone(di.class_from_path("a.jpg"))

    def test_export_as_class_folders_and_as_csv(self):
        from utils.web import exporting
        from utils.web.editing import Workspace
        self.put("a.png", "cat")
        self.put("b.png", "dog")
        ws = Workspace(self.tmp, INSTANCE, "classification")
        self.assertEqual([f["id"] for f in exporting.dataset_info(ws)["formats"]], ["folders", "csv"])
        from utils import dataset_export as de, split_tags
        records = de.find_workspace_images(os.path.join(self.tmp, "datasetsInput"), "pets", (".png", ".jpg"))
        tags = split_tags.Tags(split_tags.path_for(self.tmp, "pets"))
        tags.update({"a.png": "train", "b.png": "valid"})
        out = de.export_classes(records, ws.labels, "pets", ["cat", "dog"], os.path.join(self.tmp, "f"), 70, 20, tags=tags)
        self.assertTrue(os.path.isfile(os.path.join(out, "train", "cat", "a.png")))
        self.assertTrue(os.path.isfile(os.path.join(out, "valid", "dog", "b.png")))
        self.assertTrue(os.path.isdir(os.path.join(out, "test", "cat")), "every class folder in every part")
        out = de.export_classes(records, ws.labels, "pets", ["cat", "dog"], os.path.join(self.tmp, "c"), 70, 20, csv=True, tags=tags)
        with open(os.path.join(out, "labels.csv")) as f:
            self.assertEqual(sorted(tuple(r) for r in csv.reader(f))[:2], [("filename", "class", "split"), ("train/a.png", "cat", "train")])


class TrainingDataTests(ClassificationBase):
    def test_the_training_copy_is_a_folder_per_class_in_every_part(self):
        from utils import split_tags, yolo_train_job as ytj
        from utils.train_support import build_yolo_job
        names = [f"p{i}.png" for i in range(12)]
        make_dataset(self.datasets, INSTANCE, names=names)
        for i, n in enumerate(names):
            self.put(n, "cat" if i % 2 else "dog")
        tags = split_tags.Tags(split_tags.path_for(self.tmp, "pets"))
        tags.update({n: "valid" if i < 3 else "train" for i, n in enumerate(names)})
        job = build_yolo_job(images_folders=[os.path.join(self.datasets, INSTANCE)], labels_folder=self.cls_labels,
                             classes=["cat", "dog"], init_weights="yolo11s-cls.pt", imgsz=224, epochs=1, batch=4, lr=0.001,
                             freeze=0, val_fraction=0.2, out_dir=os.path.join(self.tmp, "run"), task="classify",
                             augment={"x": 1}, splits_file=split_tags.path_for(self.tmp, "pets"))
        self.assertNotIn("augment", job)
        prepared = ytj.prepare(job)
        scratch = prepared["yaml"]
        self.assertEqual(sorted(os.listdir(os.path.join(scratch, "val"))), ["cat", "dog"])
        self.assertEqual(len(os.listdir(os.path.join(scratch, "train", "cat"))) + len(os.listdir(os.path.join(scratch, "train", "dog"))), 9)
        self.assertEqual((prepared["n_train"], prepared["n_val"]), (9, 3))

    def test_the_train_window_offers_classification_models(self):
        info = self.client.get(f"{self.base}/train", headers=CLS).json()
        self.assertEqual((info["task"], info["defaults"]["base"]), ("classify", "yolo11s-cls.pt"))
        self.assertTrue(all(m.endswith("-cls.pt") for m in info["stock"]["yolo"]))


class AssistantTests(ClassificationBase):
    def test_auto_annotate_classifies_when_sure_and_infer_only_answers(self):
        from utils.web import assistant
        answers = {"a.png": ("dog", 0.9), "b.png": ("cat", 0.1), "c.jpg": ("cat", 0.8)}
        calls = []

        def fake(ctx, status=None):
            def predict(bgr):
                name = calls.pop(0)
                return answers[name]
            return predict
        real_read = assistant.read_bgr
        with mock.patch.object(assistant, "classifier", fake), \
                mock.patch.object(assistant, "read_bgr", lambda p: calls.append(os.path.basename(p)) or real_read(p)):
            job = self.finish(self.client.post(f"{self.base}/autoannotate", json={}, headers=CLS))
            self.assertEqual(job["state"], "done", job.get("error"))
            self.assertEqual((job["result"]["annotated"], job["result"]["no_detection"]), (2, 1))
            self.assertEqual((self.get("a.png")["label"], self.get("b.png")["label"]), ("dog", None))
            self.put("b.png", None)
            res = self.finish(self.client.post(f"{self.base}/infer", json={"name": "a.png"}, headers=CLS))
            self.assertEqual(res["result"]["label"], "dog")

    def test_settings_show_the_classification_form(self):
        data = self.client.get(f"{self.base}/assistant", headers=CLS).json()
        self.assertEqual((data["mode"], data["provider"]), ("classify", "custom_model"))
        res = self.client.put(f"{self.base}/assistant", json={"section": "classify", "confidence": 0.6, "model_path": ""}, headers=CLS)
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(self.client.get(f"{self.base}/assistant", headers=CLS).json()["confidence"], 0.6)


class AnalysisTests(ClassificationBase):
    def test_every_picture_counts_once_for_its_class_and_nothing_can_be_removed(self):
        from utils import dataset_analysis as da
        self.put("a.png", "dog")
        self.put("b.png", "dog")
        data = da.analyze("pets", {INSTANCE: os.path.join(self.datasets, INSTANCE)}, self.cls_labels, ["cat", "dog"],
                          "classification")
        self.assertEqual((data.n_objects, data.class_counts()), (2, [("dog", 2)]))
        self.assertEqual(set(data.kind), {"image"})


if __name__ == "__main__":
    unittest.main()
