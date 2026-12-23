"""Pose (3.2): boxes with keypoints, one skeleton per workspace, YOLO pose / COCO keypoints in and out, training data."""
import json
import os
import tempfile
import time
import unittest
from unittest import mock

from tests.unit.test_web_app import H
from tests.unit.test_web_editor import INSTANCE, EditorBase, make_dataset

POSE = {**H, "X-Jelibox-Task": "pose"}
THREE = {"keypoints": "head\nleft_hand\nright_hand", "edges": "head - left_hand\nhead - right_hand",
         "mirror": "left_hand - right_hand"}


class PoseBase(EditorBase):
    def setUp(self):
        super().setUp()
        from utils import workspace_config
        workspace_config.add_task("pets", "pose", ["person", "dog"])
        self.pose_labels = os.path.join(self.tmp, "annotations", "pose", "pets")
        self.assertEqual(self.client.put(f"{self.base}/skeleton", json=THREE, headers=POSE).status_code, 200)

    def put(self, name, bboxes, **extra):
        return self.client.put(f"{self.base}/annotations/{name}", json={"bboxes": bboxes, "polygons": [], **extra},
                               headers=POSE)

    def get(self, name):
        return self.client.get(f"{self.base}/annotations/{name}", headers=POSE).json()

    def finish(self, response):
        job = response.json()
        for _ in range(300):
            data = self.client.get(f"/api/jobs/{job['id']}").json()
            if data["state"] != "running":
                return data
            time.sleep(0.03)
        self.fail("the job did not end")

    def label_text(self, name):
        with open(os.path.join(self.pose_labels, os.path.splitext(name)[0] + ".txt")) as f:
            return f.read()


class SkeletonTests(PoseBase):
    def test_a_new_pose_task_starts_with_the_coco_person(self):
        from utils import skeleton, workspace_config
        workspace_config.add_task("zoo", "pose", ["a"])
        self.assertEqual(workspace_config.get_skeleton("zoo"), skeleton.coco())
        self.assertEqual(len(skeleton.coco()["keypoints"]), 17)

    def test_the_skeleton_window_texts_become_names_edges_and_flip_idx(self):
        got = self.client.get(f"{self.base}/skeleton", headers=POSE).json()
        self.assertEqual(got["skeleton"], {"keypoints": ["head", "left_hand", "right_hand"], "edges": [[0, 1], [0, 2]],
                                           "flip_idx": [0, 2, 1]})
        self.assertEqual(got["form"]["mirror"], "left_hand - right_hand")
        self.assertEqual(self.client.get(self.base, headers=POSE).json()["skeleton"]["keypoints"][0], "head")
        bad = self.client.put(f"{self.base}/skeleton", json={**THREE, "edges": "head - foot"}, headers=POSE)
        self.assertEqual(bad.status_code, 400)
        self.assertIn("head - foot", bad.json()["error"])

    def test_points_can_be_added_but_not_taken_away_once_objects_are_saved(self):
        self.put("a.png", [[2, 2, 20, 20, "person", [[5, 5, 2]]]])
        fewer = self.client.put(f"{self.base}/skeleton", json={**THREE, "keypoints": "head\nleft_hand", "edges": "",
                                                                "mirror": ""}, headers=POSE)
        self.assertEqual(fewer.status_code, 400)
        more = self.client.put(f"{self.base}/skeleton", json={**THREE, "keypoints": THREE["keypoints"] + "\ntail"},
                               headers=POSE)
        self.assertEqual(more.status_code, 200)
        self.assertEqual(self.get("a.png")["bboxes"][0][5], [[5, 5, 2], [0, 0, 0], [0, 0, 0], [0, 0, 0]])


class LabelTests(PoseBase):
    def test_a_box_and_its_keypoints_are_saved_as_a_yolo_pose_line(self):
        self.assertEqual(self.put("a.png", [[10, 10, 30, 30, "dog", [[20, 12, 2], [12, 20, 1]]]]).status_code, 200)
        parts = self.label_text("a.png").split()
        self.assertEqual(len(parts), 1 + 4 + 3 * 3)
        self.assertEqual(parts[0], "1")
        self.assertEqual(parts[-3:], ["0.000000", "0.000000", "0"], "a missing point")
        self.assertEqual(parts[7], "2")
        got = self.get("a.png")["bboxes"]
        self.assertEqual(got[0][4], "dog")
        self.assertEqual(got[0][5][2], [0, 0, 0])
        self.assertEqual(got[0][5][1][2], 1)
        self.assertFalse(os.path.exists(os.path.join(self.labels, "a.txt")), "detection is untouched")

    def test_bad_keypoints_are_refused(self):
        self.assertEqual(self.put("a.png", [[1, 1, 20, 20, "dog", [[1, 1, 7]]]]).status_code, 400)
        self.assertEqual(self.put("a.png", [[1, 1, 20, 20, "dog", [[1, 1, 2]] * 4]]).status_code, 400)
        self.assertEqual(self.put("a.png", [[1, 1, 20, 20, "dog"]]).status_code, 200, "a box alone: all points missing")
        self.assertEqual(self.get("a.png")["bboxes"][0][5], [[0, 0, 0]] * 3)

    def test_counts_and_by_class_read_the_box_of_a_pose_line(self):
        from utils import head_data
        self.put("a.png", [[1, 1, 20, 20, "dog", [[5, 5, 2], [6, 6, 2], [7, 7, 2]]]])
        pairs, _ = head_data.scan_labels([os.path.join(self.datasets, INSTANCE)], self.pose_labels)
        self.assertEqual(head_data.class_counts(pairs, 2), [0, 1])
        self.assertEqual(self.client.get(f"{self.base}/by-class", headers=POSE).json()["classes"], {"dog": ["a.png"]})

    def test_copy_to_detection_keeps_the_boxes(self):
        from utils import workspace_manager as wm
        self.put("a.png", [[10, 10, 30, 30, "dog", [[20, 12, 2], [12, 20, 1]]]])
        wm.copy_to_task("pets", "segmentation", source="pose")
        with open(os.path.join(self.tmp, "annotations", "segmentation", "pets", "a.txt")) as f:
            self.assertEqual(len(f.read().split()), 9, "a box as a 4-point polygon, no keypoints")


ONE = [[10, 10, 30, 30, "dog", [[20, 12, 2], [12, 20, 1], [0, 0, 0]]]]       # head, left hand (hidden), no right hand


class ExportImportTests(PoseBase):
    def records(self):
        from utils import dataset_export as de, split_tags
        tags = split_tags.Tags(split_tags.path_for(self.tmp, "pets"))
        tags.update({"a.png": "train", "b.png": "valid", "c.jpg": "train"})
        return de.find_workspace_images(os.path.join(self.tmp, "datasetsInput"), "pets", (".png", ".jpg")), tags

    def test_the_formats_and_a_yolo_pose_export(self):
        from utils import dataset_export as de, workspace_config
        from utils.web import exporting
        from utils.web.editing import Workspace
        ws = Workspace(self.tmp, INSTANCE, "pose")
        self.assertEqual([f["id"] for f in exporting.dataset_info(ws)["formats"]], ["yolo", "coco"])
        self.put("a.png", ONE)
        records, tags = self.records()
        out = de.export_yolo(records, ws.labels, "pets", ["person", "dog"], os.path.join(self.tmp, "y"), 70, 20, tags=tags,
                             skeleton=workspace_config.get_skeleton("pets"))
        with open(os.path.join(out, "data.yml")) as f:
            text = f.read()
        self.assertIn("kpt_shape: [3, 3]", text)
        self.assertIn("flip_idx: [0, 2, 1]", text)
        with open(os.path.join(out, "train", "labels", "a.txt")) as f:
            self.assertEqual(len(f.read().split()), 14)

    def test_a_coco_keypoints_export_has_the_points_and_the_skeleton(self):
        from utils import dataset_export as de, workspace_config
        self.put("a.png", ONE)
        records, tags = self.records()
        out = de.export_coco(records, None, "pets", ["person", "dog"], os.path.join(self.tmp, "c"), 70, 20, tags=tags,
                             skeleton=workspace_config.get_skeleton("pets"), labels_dir=self.pose_labels)
        with open(os.path.join(out, "annotations", "instances_train.json")) as f:
            coco = json.load(f)
        self.assertEqual(coco["categories"][1]["keypoints"], ["head", "left_hand", "right_hand"])
        self.assertEqual(coco["categories"][1]["skeleton"], [[1, 2], [1, 3]])
        ann = coco["annotations"][0]
        self.assertEqual((ann["num_keypoints"], ann["keypoints"][2], ann["keypoints"][5], ann["keypoints"][6:]), (2, 2, 1, [0, 0, 0]))

    def test_yolo_pose_import_without_data_yaml_reads_the_shape_from_the_lines(self):
        from utils import dataset_import as di, workspace_config
        src = tempfile.mkdtemp()
        make_dataset(src, "", names=("p1.png",))
        with open(os.path.join(src, "classes.txt"), "w") as f:
            f.write("person\n")
        with open(os.path.join(src, "p1.txt"), "w") as f:
            f.write("0 0.5 0.5 0.2 0.2 0.5 0.5 1 0 0 0")
        di.import_dataset(src, "zoo", task="pose")
        self.assertEqual(workspace_config.get_skeleton("zoo")["keypoints"], ["point_1", "point_2"])
        with open(os.path.join(self.tmp, "annotations", "pose", "zoo", "p1.txt")) as f:
            self.assertEqual(f.read().split()[5:], ["0.500000", "0.500000", "1", "0.000000", "0.000000", "0"])

    @unittest.skipUnless(__import__("importlib").util.find_spec("yaml"), "needs PyYAML (it comes with ultralytics)")
    def test_yolo_pose_import_reads_kpt_shape_and_gives_a_new_workspace_its_skeleton(self):
        from utils import dataset_import as di, workspace_config
        src = tempfile.mkdtemp()
        make_dataset(src, "", names=("p1.png", "p2.png"))
        with open(os.path.join(src, "data.yaml"), "w") as f:
            f.write("names: {0: person}\nkpt_shape: [2, 2]\nflip_idx: [1, 0]\nkpt_names: {0: left_hand, 1: right_hand}\n")
        with open(os.path.join(src, "p1.txt"), "w") as f:
            f.write("0 0.5 0.5 0.2 0.2 0.5 0.5 0 0")
        result = di.import_dataset(src, "zoo", task="pose")
        self.assertEqual((result["classes"], result["annotated_count"]), (["person"], 1))
        self.assertEqual(workspace_config.get_skeleton("zoo"), {"keypoints": ["left_hand", "right_hand"], "edges": [],
                                                                 "flip_idx": [1, 0]})
        with open(os.path.join(self.tmp, "annotations", "pose", "zoo", "p1.txt")) as f:
            self.assertEqual(f.read().split()[5:], ["0.500000", "0.500000", "2", "0.000000", "0.000000", "0"])

    def test_coco_keypoints_import_and_a_skeleton_that_does_not_fit_is_refused(self):
        from utils import dataset_import as di, workspace_config
        src = tempfile.mkdtemp()
        make_dataset(src, "", names=("q1.png",))
        coco = {"images": [{"id": 1, "file_name": "q1.png", "width": 320, "height": 240}],
                "categories": [{"id": 1, "name": "cat", "keypoints": ["nose", "tail"], "skeleton": [[1, 2]]}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 100, 50],
                                 "keypoints": [20, 20, 2, 0, 0, 0]}]}
        with open(os.path.join(src, "ann.json"), "w") as f:
            json.dump(coco, f)
        di.import_dataset(src, "farm", task="pose")
        self.assertEqual(workspace_config.get_skeleton("farm")["edges"], [[0, 1]])
        with open(os.path.join(self.tmp, "annotations", "pose", "farm", "q1.txt")) as f:
            self.assertEqual(len(f.read().split()), 11)
        self.put("a.png", ONE)                                  # pets has saved objects with 3 points
        with self.assertRaises(ValueError):
            di.import_dataset(src, "pets", task="pose")


class AugmentTests(unittest.TestCase):
    def test_a_mirrored_copy_swaps_left_and_right_points_and_a_turn_does_not(self):
        from utils.augment_geometry import GeoTransform, yolo_label_text
        line = "0 0.5 0.5 0.2 0.2 0.25 0.5 2 0.75 0.5 1"
        flipped = yolo_label_text(line, GeoTransform(100, 100, flip_h=True), [1, 0]).split()
        self.assertEqual(flipped[5:], ["0.250000", "0.500000", "1", "0.750000", "0.500000", "2"],
                         "the old right point (hidden) is the new left one")
        turned = yolo_label_text(line, GeoTransform(100, 100, flip_h=True, flip_v=True), [1, 0]).split()
        self.assertEqual(turned[5:], ["0.750000", "0.500000", "2", "0.250000", "0.500000", "1"], "two flips = a turn")
        missing = yolo_label_text("0 0.5 0.5 0.2 0.2 0 0 0 0.75 0.5 2", GeoTransform(100, 100, angle=90), [1, 0]).split()
        self.assertEqual(missing[5:8], ["0.000000", "0.000000", "0"])


class TrainingDataTests(PoseBase):
    def test_the_training_copy_has_kpt_shape_and_padded_labels(self):
        from utils import split_tags, workspace_config, yolo_train_job as ytj
        from utils.train_support import build_yolo_job
        names = [f"p{i}.png" for i in range(12)]
        make_dataset(self.datasets, INSTANCE, names=names)
        for n in names:
            self.put(n, ONE)
        self.client.put(f"{self.base}/skeleton", json={**THREE, "keypoints": THREE["keypoints"] + "\ntail"}, headers=POSE)
        tags = split_tags.Tags(split_tags.path_for(self.tmp, "pets"))
        tags.update({n: "valid" if i < 3 else "train" for i, n in enumerate(names)})
        job = build_yolo_job(images_folders=[os.path.join(self.datasets, INSTANCE)], labels_folder=self.pose_labels,
                             classes=["person", "dog"], init_weights="yolo11n-pose.pt", imgsz=320, epochs=1, batch=4,
                             lr=0.001, freeze=0, val_fraction=0.2, out_dir=os.path.join(self.tmp, "run"), task="pose",
                             splits_file=split_tags.path_for(self.tmp, "pets"), skeleton=workspace_config.get_skeleton("pets"))
        self.assertEqual((job["kpt_shape"], job["flip_idx"]), ([4, 3], [0, 2, 1, 3]))
        prepared = ytj.prepare(job)
        with open(prepared["yaml"]) as f:
            text = f.read()
        self.assertIn("kpt_shape: [4, 3]", text)
        self.assertIn("flip_idx: [0, 2, 1, 3]", text)
        with open(os.path.join(prepared["scratch"], "train", "labels", "p5.txt")) as f:
            self.assertEqual(len(f.read().split()), 5 + 4 * 3, "the point added later is written as missing")

    def test_the_train_window_offers_pose_models(self):
        info = self.client.get(f"{self.base}/train", headers=POSE).json()
        self.assertEqual((info["task"], info["defaults"]["base"]), ("pose", "yolo11s-pose.pt"))
        self.assertTrue(all(m.endswith("-pose.pt") for m in info["stock"]["yolo"]))


class _Tensor(list):
    def tolist(self):
        return [list(x) if isinstance(x, (list, tuple)) else x for x in self]

    def item(self):
        return self[0]


class _Scalar(float):
    def item(self):
        return float(self)


class _Box:
    def __init__(self, xyxy, cls, conf):
        self.xyxy, self.cls, self.conf = [_Tensor(xyxy)], [_Scalar(cls)], [_Scalar(conf)]


class _Result:
    def __init__(self, boxes, points):
        self.boxes, self.masks = boxes, None
        self.keypoints = type("K", (), {"data": _Tensor(points)})()


class AssistantTests(PoseBase):
    def test_a_pose_model_adds_boxes_with_their_keypoints(self):
        from utils.web import assistant
        result = _Result([_Box([40, 40, 120, 120], 0, 0.9)], [[(60, 50, 0.9), (50, 80, 0.2), (90, 80, 0.8)]])
        preds, polygon = assistant.collect([result], lambda i: ["person", "dog"][i])
        self.assertFalse(polygon)
        self.assertEqual(preds[0]["kpts"], [[60, 50, 2], [0, 0, 0], [90, 80, 2]])

        def fake(ctx, status=None, **kw):
            return lambda bgr: (assistant.collect([result], lambda i: ["person", "dog"][i]))
        with mock.patch.object(assistant, "build_predictor", fake):
            res = self.finish(self.client.post(f"{self.base}/infer", json={"name": "a.png", "bboxes": [], "polygons": []},
                                               headers=POSE))
            self.assertEqual(res["state"], "done", res.get("error"))
            self.assertEqual(res["result"]["bboxes"][0][5][2], [90, 80, 2])
            job = self.finish(self.client.post(f"{self.base}/autoannotate", json={"only_unlabeled": False}, headers=POSE))
            self.assertEqual(job["state"], "done", job.get("error"))
        self.assertEqual(self.get("b.png")["bboxes"][0][5][0], [60.0, 50.0, 2])

    def test_settings_show_the_pose_form_and_a_model_with_other_points_is_refused(self):
        from utils.web import assistant
        from utils.web.editing import Workspace
        data = self.client.get(f"{self.base}/assistant", headers=POSE).json()
        self.assertEqual((data["mode"], data["title"]), ("pose", "Your pose model"))
        res = self.client.put(f"{self.base}/assistant", json={"section": "pose", "confidence": 0.4, "model_path": ""}, headers=POSE)
        self.assertEqual(res.status_code, 200, res.text)
        model = type("M", (), {"task": "pose", "model": type("N", (), {"kpt_shape": [17, 3]})()})()
        with self.assertRaises(assistant.AssistantError):
            assistant._check_pose_model(assistant.Ctx(Workspace(self.tmp, INSTANCE, "pose")), model)


class AnalysisTests(PoseBase):
    def test_the_boxes_of_pose_lines_are_counted(self):
        from utils import dataset_analysis as da
        self.put("a.png", ONE + [[50, 50, 52, 52, "person"]])
        data = da.analyze("pets", {INSTANCE: os.path.join(self.datasets, INSTANCE)}, self.pose_labels, ["person", "dog"], "pose")
        self.assertEqual(data.n_objects, 2)
        out = da.remove_small(data, None, da.LETTERBOX, 8)
        self.assertEqual(out["objects"], 1)
        self.assertEqual(self.get("a.png")["bboxes"][0][5][1], [12.0, 20.0, 1], "the keypoints of the kept box stay")


if __name__ == "__main__":
    unittest.main()
