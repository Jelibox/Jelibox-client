"""The 3.0 migration: vocdataset/ + YOLOdataset/ -> annotations/<task>/, configs with tasks, models per task, a backup."""
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from unittest import mock

from PIL import Image

from utils import migrate_v3, workspace_config as wcfg


def voc(path, size, boxes=(), polygons=()):
    rows = "".join(f"<object><name>{c}</name><type>bbox</type><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{x}</xmax>"
                   f"<ymax>{y}</ymax></bndbox></object>" for c, (a, b, x, y) in boxes)
    rows += "".join(f"<object><name>{c}</name><type>polygon</type><polygon>"
                    + "".join(f"<point><x>{x}</x><y>{y}</y></point>" for x, y in pts) + "</polygon></object>"
                    for c, pts in polygons)
    head = f"<size><width>{size[0]}</width><height>{size[1]}</height><depth>3</depth></size>" if size else ""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"<annotation><filename>x</filename>{head}{rows}</annotation>")


def write(path, text=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base, True)
        self._old = wcfg.CONFIGS_ROOT
        wcfg.CONFIGS_ROOT = os.path.join(self.base, "configs")
        self.addCleanup(setattr, wcfg, "CONFIGS_ROOT", self._old)
        b = self.base
        for ws, names in (("cars", ("c1", "c2", "c3")), ("mixed", ("m1", "m2")), ("empty", ("e1",)), ("bare", ("b1",))):
            folder = os.path.join(b, "datasetsInput", ws + "-1")
            os.makedirs(folder)
            for n in names:
                Image.new("RGB", (200, 100)).save(os.path.join(folder, n + ".png"))
        # cars: boxes only; c1 has a sub-pixel YOLO label that says the same as its XML, c3 only a YOLO label
        voc(os.path.join(b, "vocdataset", "cars", "c1.xml"), (200, 100), boxes=[("car", (20, 10, 100, 50))])
        write(os.path.join(b, "YOLOdataset", "cars", "labels", "c1.txt"), "0 0.300100 0.300000 0.400000 0.400000")
        voc(os.path.join(b, "vocdataset", "cars", "c2.xml"), (200, 100), boxes=[("bus", (0, 0, 50, 50))])
        write(os.path.join(b, "YOLOdataset", "cars", "labels", "c3.txt"), "1 0.5 0.5 0.2 0.2")
        write(os.path.join(b, "YOLOdataset", "cars", "splits.json"), json.dumps({"version": 1, "tags": {"c1": "valid"}}))
        write(os.path.join(b, "YOLOdataset", "cars", "agent_runs", "123-abcd", "meta.json"), "{}")
        write(os.path.join(b, "models", "cars", "modelAssistant.pt"), "weights")
        write(os.path.join(b, "configs", "cars.json"), json.dumps({"version": 1, "classes": ["car", "bus"], "label_assistant": {
            "confidence": 0.5, "custom_head": {"head_path": "models/cars/head_best.pt"}}}))
        # mixed: a box picture and a polygon picture
        voc(os.path.join(b, "vocdataset", "mixed", "m1.xml"), (200, 100), boxes=[("cat", (0, 0, 100, 100))])
        voc(os.path.join(b, "vocdataset", "mixed", "m2.xml"), (200, 100), polygons=[("dog", [(20, 10), (60, 10), (40, 90)])])
        write(os.path.join(b, "models", "mixed", "modelAssistant.pt"), "weights")
        write(os.path.join(b, "configs", "mixed.json"), json.dumps({"version": 1, "classes": ["cat", "dog"]}))
        # empty: saved with nothing in it; bare: never annotated
        voc(os.path.join(b, "vocdataset", "empty", "e1.xml"), (200, 100))
        write(os.path.join(b, "configs", "bare.json"), json.dumps({"version": 1, "classes": ["thing"]}))
        write(os.path.join(b, "vocdataset", ".gitignore"), "*")

    def path(self, *parts):
        return os.path.join(self.base, *parts)

    def read(self, *parts):
        with open(self.path(*parts), encoding="utf-8") as f:
            return f.read()

    def migrate(self):
        return migrate_v3.migrate(self.base, log=lambda text: None)

    def test_boxes_only_become_detection_and_everything_moves_along(self):
        report = self.migrate()
        self.assertEqual(report["workspaces"]["cars"]["tasks"], ["detection"])
        self.assertEqual(report["workspaces"]["cars"]["objects"], {"detection": 3})
        self.assertEqual(self.read("annotations", "detection", "cars", "c1.txt"),
                         "0 0.300100 0.300000 0.400000 0.400000")          # the sub-pixel YOLO numbers were kept
        self.assertEqual(self.read("annotations", "detection", "cars", "c2.txt"),
                         "1 0.125000 0.250000 0.250000 0.500000")
        self.assertEqual(self.read("annotations", "detection", "cars", "c3.txt"),
                         "1 0.500000 0.500000 0.200000 0.200000")          # no XML: read from the YOLO label
        self.assertEqual(json.loads(self.read("annotations", "splits", "cars.json"))["tags"], {"c1": "valid"})
        self.assertTrue(os.path.isfile(self.path("annotations", "runs", "detection", "cars", "123-abcd", "meta.json")))
        self.assertEqual(self.read("models", "cars", "detection", "modelAssistant.pt"), "weights")
        self.assertFalse(os.path.exists(self.path("models", "cars", "modelAssistant.pt")))
        self.assertEqual(wcfg.tasks_of("cars"), ["detection"])
        self.assertEqual(wcfg.get_classes("cars", "detection"), ["car", "bus"])
        a = wcfg.get_assistant("cars", "detection")
        self.assertEqual((a["confidence"], a["custom_head"]["head_path"]), (0.5, "models/cars/detection/head_best.pt"))
        self.assertNotIn("legacy", wcfg.load("cars"))

    def test_a_mixed_workspace_gets_both_tasks(self):
        self.migrate()
        self.assertEqual(wcfg.tasks_of("mixed"), ["detection", "segmentation"])
        det = self.read("annotations", "detection", "mixed", "m2.txt")
        self.assertEqual(det, "1 0.200000 0.500000 0.200000 0.800000")          # the polygon's box
        seg = self.read("annotations", "segmentation", "mixed", "m1.txt").split()
        self.assertEqual(len(seg), 9)                                           # the box as 4 points
        self.assertEqual(self.read("models", "mixed", "segmentation", "modelAssistant.pt"), "weights")
        self.assertEqual(self.read("models", "mixed", "detection", "modelAssistant.pt"), "weights")

    def test_empty_files_mean_detection_and_no_annotation_means_no_task(self):
        self.migrate()
        self.assertEqual(wcfg.tasks_of("empty"), ["detection"])
        self.assertEqual(self.read("annotations", "detection", "empty", "e1.txt"), "")
        self.assertEqual(wcfg.tasks_of("bare"), [])
        self.assertEqual(wcfg.legacy_classes("bare"), ["thing"])

    def test_the_old_folders_go_to_a_zip_that_holds_every_file(self):
        report = self.migrate()
        self.assertFalse(os.path.exists(self.path("vocdataset")))
        self.assertFalse(os.path.exists(self.path("YOLOdataset")))
        with zipfile.ZipFile(report["backup"]) as z:
            names = set(z.namelist())
        self.assertIn("vocdataset/cars/c1.xml", {n.replace(os.sep, "/") for n in names})
        self.assertIn("YOLOdataset/cars/splits.json", {n.replace(os.sep, "/") for n in names})
        self.assertFalse(migrate_v3.needed(self.base))
        self.assertIsNone(migrate_v3.run_if_needed(self.base, log=lambda t: None), "it runs once")

    def test_a_count_that_does_not_match_stops_it_and_changes_nothing(self):
        real = migrate_v3.task_lines
        with mock.patch.object(migrate_v3, "task_lines", lambda *a: real(*a)[:-1] if a[1] else real(*a)):
            result = migrate_v3.run_if_needed(self.base, log=lambda t: None)
        self.assertIn("error", result)
        self.assertTrue(os.path.isfile(self.path("vocdataset", "cars", "c1.xml")))
        self.assertFalse(os.path.exists(self.path("annotations")))
        self.assertFalse(os.path.exists(self.path("annotations.migrating")), "the half-written copy is gone")
        self.assertEqual(json.loads(self.read("configs", "cars.json"))["version"], 1)
        self.assertTrue(os.path.isfile(self.path("models", "cars", "modelAssistant.pt")))

    def test_folders_that_hold_only_a_gitignore_are_not_a_migration(self):
        other = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, other, True)
        write(os.path.join(other, "vocdataset", ".gitignore"), "*")
        write(os.path.join(other, "YOLOdataset", ".gitignore"), "*")
        self.assertFalse(migrate_v3.needed(other))
        self.assertIsNone(migrate_v3.run_if_needed(other, log=lambda t: None))
        self.assertFalse(os.path.exists(os.path.join(other, "vocdataset")))


if __name__ == "__main__":
    unittest.main()
