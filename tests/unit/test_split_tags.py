"""Split tags (utils/split_tags.py): a picture keeps its part (train / valid / test) between trainings and exports.
Also what the exporters, the training job and the Add Workspace folder reading do with them."""
import json
import os
import random
import tempfile
import threading
import unittest

from utils import dataset_export as de
from utils import split_tags as st
from utils import yolo_train_job as yj


def store():
    folder = tempfile.mkdtemp()
    return st.Tags(os.path.join(folder, "annotations", "splits", "ws" + ".json"))


class BasicsTests(unittest.TestCase):
    def test_a_tag_is_train_valid_or_test_and_the_usual_other_names_are_understood(self):
        self.assertEqual([st.normalize(t) for t in ("train", "VAL", "validation", "Valid", "testing", None, "")],
                         ["train", "valid", "valid", "valid", "test", None, None])
        with self.assertRaises(ValueError):
            st.normalize("holdout")

    def test_a_picture_is_known_by_its_base_name(self):
        self.assertEqual(st.key("/x/y/cat 01.jpg"), "cat 01")
        self.assertEqual(st.key("a.b.png"), "a.b")

    def test_the_tags_are_saved_next_to_the_labels_and_survive_a_new_object(self):
        s = store()
        s.update({"a.jpg": "train", "b.png": "valid", "c": "test"})
        again = st.Tags(s.path)
        self.assertEqual(again.get(), {"a": "train", "b": "valid", "c": "test"})
        self.assertEqual(again.tag_of("/any/where/b.jpg"), "valid")
        self.assertEqual(st.path_for("/base", "ws"), os.path.join("/base", "annotations", "splits", "ws.json"))

    def test_none_takes_a_tag_off_and_a_wrong_tag_changes_nothing(self):
        s = store()
        s.update({"a": "train", "b": "valid"})
        s.update({"a": None})
        self.assertEqual(s.get(), {"b": "valid"})
        with self.assertRaises(ValueError):
            s.update({"b": "nope"})
        self.assertEqual(s.get(), {"b": "valid"})

    def test_counts_can_be_limited_to_some_pictures(self):
        s = store()
        s.update({"a": "train", "b": "train", "c": "valid", "gone": "test"})
        self.assertEqual(s.counts(["a", "c", "d.jpg"]), {"train": 1, "valid": 1, "test": 0, "untagged": 1})

    def test_clear_removes_all_or_some(self):
        s = store()
        s.update({"a": "train", "b": "valid"})
        s.clear(["a"])
        self.assertEqual(s.get(), {"b": "valid"})
        s.clear()
        self.assertEqual(s.get(), {})
        s.clear()                                             # nothing there: no error

    def test_damaged_or_foreign_files_read_as_empty(self):
        s = store()
        os.makedirs(os.path.dirname(s.path))
        for text in ("{not json", "[1, 2]", json.dumps({"tags": {"a": "holdout", "b": "train"}})):
            with open(s.path, "w") as f:
                f.write(text)
            self.assertIn(s.get(), ({}, {"b": "train"}))

    def test_writers_at_the_same_time_do_not_lose_each_others_tags(self):
        s = store()

        def write(n):
            for i in range(25):
                st.Tags(s.path).update({f"w{n}_{i}": "train"})
        threads = [threading.Thread(target=write, args=(n,)) for n in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(s.get()), 150)
        self.assertFalse(os.path.exists(s.path + ".lock"))

    def test_a_lock_left_by_a_dead_process_is_taken_over(self):
        s = store()
        os.makedirs(os.path.dirname(s.path))
        with open(s.path + ".lock", "w"):
            pass
        old = os.path.getmtime(s.path + ".lock") - 120
        os.utime(s.path + ".lock", (old, old))
        s.update({"a": "train"})
        self.assertEqual(s.get(), {"a": "train"})


class FolderNameTests(unittest.TestCase):
    def test_the_nearest_folder_that_names_a_part_wins(self):
        for path, tag in (("train/images/a.jpg", "train"), ("valid/a.jpg", "valid"), ("images/val/a.jpg", "valid"),
                          ("Test/labels/a.jpg", "test"), ("train\\images\\a.jpg", "train"), ("val/train/a.jpg", "train"),
                          ("a.jpg", None), ("pictures/cats/a.jpg", None), ("testing_ground/a.jpg", None)):
            self.assertEqual(st.tag_from_path(path), tag, path)


class GivingTagsTests(unittest.TestCase):
    def test_the_plan_fills_the_short_parts_first(self):
        self.assertEqual(st.plan(100, [700, 200, 100], (770, 220, 110)), [70, 20, 10])
        self.assertEqual(st.plan(10, [0, 0, 0], (7, 2, 1)), [7, 2, 1])
        self.assertEqual(st.plan(10, [10, 0, 0], (10, 5, 5)), [0, 5, 5])            # train is already full
        self.assertEqual(sum(st.plan(7, [0, 0, 0], (1, 1, 1))), 7)
        self.assertEqual(sum(st.plan(50, [100, 100, 100], (10, 10, 10))), 50, "no part is short: shared by the shares")

    def test_the_untagged_are_tagged_in_blocks_by_position(self):
        s = store()
        names = [f"p{i:02d}.jpg" for i in range(10)]
        out = st.tag_untagged(s, names, st.fractions_to_targets(0.2, 0.1))
        self.assertEqual(out, {"train": 7, "valid": 2, "test": 1, "untagged": 0})
        tags = s.get()
        self.assertEqual([tags[f"p{i:02d}"] for i in range(10)], ["train"] * 7 + ["valid"] * 2 + ["test"])

    def test_mixing_changes_the_order_and_a_seed_repeats_it(self):
        names = [f"p{i:02d}" for i in range(30)]
        a, b = store(), store()
        st.tag_untagged(a, names, st.fractions_to_targets(0.2, 0.1), random.Random(4))
        st.tag_untagged(b, names, st.fractions_to_targets(0.2, 0.1), random.Random(4))
        self.assertEqual(a.get(), b.get())
        self.assertNotEqual([a.get()[n] for n in names], ["train"] * 21 + ["valid"] * 6 + ["test"] * 3)
        self.assertEqual(a.counts(names), {"train": 21, "valid": 6, "test": 3, "untagged": 0})

    def test_tags_that_exist_are_never_changed_and_new_pictures_get_their_share(self):
        s = store()
        first = [f"a{i:03d}" for i in range(100)]
        st.tag_untagged(s, first, st.fractions_to_targets(0.2, 0.1))
        before = dict(s.get())
        more = first + [f"b{i:03d}" for i in range(50)]
        out = st.tag_untagged(s, more, st.fractions_to_targets(0.2, 0.1), random.Random(1))
        after = s.get()
        self.assertTrue(all(after[k] == v for k, v in before.items()))
        self.assertEqual(out, {"train": 105, "valid": 30, "test": 15, "untagged": 0})

    def test_the_export_rounding_is_what_the_exporters_always_did(self):
        s = store()
        names = [f"x{i}" for i in range(10)]
        train, valid, test = st.partition(names, lambda n: n, s, 70, 20)
        self.assertEqual((len(train), len(valid), len(test)), (7, 2, 1))
        self.assertEqual(sorted(train + valid + test), sorted(names))
        self.assertEqual(st.partition(names, lambda n: n, s, 20, 70), (train, valid, test), "tagged: other shares change nothing")

    def test_a_training_split_follows_the_tags_and_an_untagged_picture_trains(self):
        s = store()
        pairs = [(f"/i/{n}.jpg", f"/l/{n}.txt") for n in "abcdef"]
        s.update({"a": "valid", "b": "test"})
        train, val, test = st.split_pairs(pairs, s)
        self.assertEqual(([p[0][3] for p in train], [p[0][3] for p in val], [p[0][3] for p in test]), (list("cdef"), ["a"], ["b"]))
        self.assertEqual(s.get(), {"a": "valid", "b": "test"}, "nothing is tagged by a training")

    def test_a_training_split_needs_a_picture_in_train_and_in_valid(self):
        s = store()
        pairs = [(f"/i/{n}.jpg", f"/l/{n}.txt") for n in "abcdef"]
        with self.assertRaises(ValueError) as caught:                      # no tags at all: all of them train
            st.split_pairs(pairs, s)
        self.assertIn("Re-split", str(caught.exception))
        s.update({n: "valid" for n in "abcdef"})
        with self.assertRaises(ValueError) as caught:
            st.split_pairs(pairs, s)
        self.assertIn("train", str(caught.exception))
        with self.assertRaises(ValueError):
            st.split_pairs(pairs[:1], store())

    def test_resplit_tags_every_name_in_order_or_mixed_and_replaces_old_tags(self):
        s = store()
        names = [f"x{i}.jpg" for i in range(10)]
        s.update({"x0": "test", "x9": "valid"})
        out = st.resplit(s, names, 70, 20)
        self.assertEqual(out, {"train": 7, "valid": 2, "test": 1})
        tags = s.get()
        self.assertEqual([tags[f"x{i}"] for i in range(10)], ["train"] * 7 + ["valid"] * 2 + ["test"])
        a = random.Random(3)
        st.resplit(s, names, 70, 20, mix=True, rng=a)
        self.assertEqual(st.count(s.get().values()), {"train": 7, "valid": 2, "test": 1})
        self.assertNotEqual([s.get()[f"x{i}"] for i in range(10)], ["train"] * 7 + ["valid"] * 2 + ["test"])

    def test_tag_new_keeps_what_came_with_a_tag_and_fills_the_rest_toward_the_shares(self):
        s = store()
        names = [f"n{i}" for i in range(10)]
        s.update({"n0": "test", "n1": "test"})                              # came with its own split
        out = st.tag_new(s, names, 70, 20)
        self.assertEqual((s.get()["n0"], s.get()["n1"]), ("test", "test"))
        self.assertEqual(out, {"train": 6, "valid": 2, "test": 2})          # 7 / 2 / 1 wanted: the two that came as test stay test


class ManifestTests(unittest.TestCase):
    def test_what_an_export_writes_is_read_back(self):
        folder = tempfile.mkdtemp()
        st.write_manifest(folder, {"train": ["/x/a.jpg", "b.png"], "valid": ["c.jpg"], "test": []}, "ws")
        self.assertEqual(st.read_manifest(os.path.join(folder, st.MANIFEST_NAME)), {"a": "train", "b": "train", "c": "valid"})

    def test_another_json_file_is_not_a_manifest(self):
        folder = tempfile.mkdtemp()
        path = os.path.join(folder, "x.json")
        with open(path, "w") as f:
            json.dump({"train": ["a.jpg"]}, f)
        self.assertEqual(st.read_manifest(path), {})
        self.assertEqual(st.read_manifest(os.path.join(folder, "missing.json")), {})


def make_workspace(count=10):
    root = tempfile.mkdtemp()
    images, labels, voc = (os.path.join(root, n) for n in ("datasetsInput", "labels", "voc"))
    os.makedirs(os.path.join(images, "ws-1"))
    os.makedirs(labels)
    os.makedirs(voc)
    from PIL import Image
    for i in range(count):
        name = f"p{i:02d}"
        Image.new("RGB", (32, 24), (i * 10, 0, 0)).save(os.path.join(images, "ws-1", name + ".png"))
        with open(os.path.join(labels, name + ".txt"), "w") as f:
            f.write("0 0.5 0.5 0.4 0.4\n")
        with open(os.path.join(voc, name + ".xml"), "w") as f:
            f.write(f"<annotation><filename>{name}.png</filename><size><width>32</width><height>24</height><depth>3</depth></size>"
                    "<object><name>cat</name><bndbox><xmin>4</xmin><ymin>4</ymin><xmax>20</xmax><ymax>16</ymax></bndbox></object></annotation>")
    return root, images, labels, voc


def parts_of(target, layout):
    """{part: sorted picture names} of an export folder."""
    out = {}
    for part, sub in layout.items():
        folder = os.path.join(target, *sub)
        out[part] = sorted(f for f in os.listdir(folder) if f.endswith(".png")) if os.path.isdir(folder) else []
    return out


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.root, self.images, self.labels, self.voc = make_workspace()
        self.records = de.find_workspace_images(self.images, "ws", (".png",))
        self.tags = st.Tags(os.path.join(self.root, "splits.json"))

    def out(self):
        return os.path.join(tempfile.mkdtemp(), "out")

    def test_yolo_exports_put_a_picture_in_the_same_part_every_time(self):
        layout = {"train": ("train", "images"), "valid": ("val", "images"), "test": ("test", "images")}
        first, second = self.out(), self.out()
        de.export_yolo(list(self.records), self.labels, "ws", ["cat"], first, 70, 20, rng=random.Random(1), tags=self.tags)
        de.export_yolo(list(self.records), self.labels, "ws", ["cat"], second, 40, 40, rng=random.Random(99), tags=self.tags)
        self.assertEqual(parts_of(first, layout), parts_of(second, layout))
        self.assertEqual([len(v) for v in parts_of(first, layout).values()], [7, 2, 1])

    def test_a_picture_tagged_by_hand_goes_where_it_was_tagged(self):
        self.tags.update({"p00": "test", "p01": "valid"})
        target = self.out()
        de.export_yolo(list(self.records), self.labels, "ws", ["cat"], target, 80, 10, rng=random.Random(3), tags=self.tags)
        self.assertIn("p00.png", os.listdir(os.path.join(target, "test", "images")))
        self.assertIn("p01.png", os.listdir(os.path.join(target, "val", "images")))

    def test_voc_and_coco_follow_the_same_tags(self):
        yolo = self.out()
        de.export_yolo(list(self.records), self.labels, "ws", ["cat"], yolo, 70, 20, rng=random.Random(5), tags=self.tags)
        want = parts_of(yolo, {"train": ("train", "images"), "valid": ("val", "images"), "test": ("test", "images")})
        voc = self.out()
        de.export_voc(list(self.records), self.voc, "ws", voc, 10, 10, rng=random.Random(6), tags=self.tags)
        self.assertEqual(parts_of(voc, {"train": ("train",), "valid": ("valid",), "test": ("test",)}), want)
        coco = self.out()
        de.export_coco(list(self.records), self.voc, "ws", ["cat"], coco, 50, 50, rng=random.Random(7), tags=self.tags)
        self.assertEqual(parts_of(coco, {"train": ("images", "train"), "valid": ("images", "val"), "test": ("images", "test")}), want)

    def test_pictures_added_later_get_a_tag_and_the_old_ones_stay(self):
        de.export_yolo(list(self.records), self.labels, "ws", ["cat"], self.out(), 70, 20, rng=random.Random(1), tags=self.tags)
        before = self.tags.get()
        from PIL import Image
        for i in range(10, 20):
            name = f"p{i:02d}"
            Image.new("RGB", (32, 24)).save(os.path.join(self.images, "ws-1", name + ".png"))
            with open(os.path.join(self.labels, name + ".txt"), "w") as f:
                f.write("0 0.5 0.5 0.4 0.4\n")
        records = de.find_workspace_images(self.images, "ws", (".png",))
        de.export_yolo(records, self.labels, "ws", ["cat"], self.out(), 70, 20, rng=random.Random(2), tags=self.tags)
        after = self.tags.get()
        self.assertTrue(all(after[k] == v for k, v in before.items()))
        self.assertEqual(len(after), 20)
        self.assertEqual(self.tags.counts(), {**{"train": 14, "valid": 4, "test": 2}, "untagged": 0})

    def test_every_export_says_what_it_put_where_for_add_workspace_to_read(self):
        for fmt in ("yolo", "voc", "coco"):
            target = self.out()
            if fmt == "yolo":
                de.export_yolo(list(self.records), self.labels, "ws", ["cat"], target, 70, 20, rng=random.Random(1), tags=self.tags)
            elif fmt == "voc":
                de.export_voc(list(self.records), self.voc, "ws", target, 70, 20, rng=random.Random(1), tags=self.tags)
            else:
                de.export_coco(list(self.records), self.voc, "ws", ["cat"], target, 70, 20, rng=random.Random(1), tags=self.tags)
            found = st.read_manifest(os.path.join(target, st.MANIFEST_NAME))
            self.assertEqual(found, {k: v for k, v in self.tags.get().items()}, fmt)

    def test_without_tags_the_split_is_made_from_the_shares_as_before_and_still_described(self):
        target = self.out()
        de.export_yolo(list(self.records), self.labels, "ws", ["cat"], target, 70, 20, rng=random.Random(1))
        counts = [len(os.listdir(os.path.join(target, p, "images"))) for p in ("train", "val", "test")]
        self.assertEqual(counts, [7, 2, 1])
        self.assertEqual(len(st.read_manifest(os.path.join(target, st.MANIFEST_NAME))), 10)


class TrainingJobTests(unittest.TestCase):
    def setUp(self):
        self.root, self.images, self.labels, self.voc = make_workspace(12)
        self.splits = os.path.join(self.root, "annotations", "splits", "ws" + ".json")
        self.job = {"kind": "yolo", "images_folders": [os.path.join(self.images, "ws-1")], "labels_folder": self.labels,
                    "classes": ["cat"], "val_fraction": 0.25, "scratch_dir": os.path.join(self.root, "scratch"),
                    "splits_file": self.splits}

    def names(self, res, part):
        return sorted(os.listdir(os.path.join(res["scratch"], part, "images")))

    def test_the_tags_decide_the_parts_and_a_picture_without_a_tag_trains(self):
        st.Tags(self.splits).update({"p00": "valid", "p01": "valid", "p02": "valid"})
        res = yj.prepare(self.job)
        self.assertEqual((res["n_train"], res["n_val"], res["n_test"]), (9, 3, 0))
        self.assertEqual(sorted(st.Tags(self.splits).get()), ["p00", "p01", "p02"], "the training tags nothing")
        self.assertEqual(self.names(res, "val"), ["p00.png", "p01.png", "p02.png"])

    def test_a_workspace_without_any_split_asks_for_a_re_split(self):
        with self.assertRaises(ValueError) as caught:
            yj.prepare(self.job)
        self.assertIn("Re-split", str(caught.exception))

    def test_a_picture_tagged_test_makes_a_test_part(self):
        st.Tags(self.splits).update({"p00": "test", "p01": "valid"})
        res = yj.prepare(self.job)
        self.assertEqual(self.names(res, "test"), ["p00.png"])
        self.assertIn("p01.png", self.names(res, "val"))

    def test_a_job_without_a_splits_file_is_split_as_before(self):
        job = {k: v for k, v in self.job.items() if k != "splits_file"}
        res = yj.prepare(job)
        self.assertEqual((res["n_train"], res["n_val"]), (9, 3))
        self.assertFalse(os.path.exists(self.splits), "nothing is saved without a splits file")

    def test_a_run_that_goes_on_keeps_its_own_validation_pictures(self):
        st.Tags(self.splits).update({f"p{i:02d}": "valid" for i in range(12)})            # the tags say something else
        res = yj.prepare({**self.job, "fixed_split": {"val": ["p03.png", "p04.png"], "test": []}})
        self.assertEqual(self.names(res, "val"), ["p03.png", "p04.png"])

    def test_the_job_file_gets_the_splits_file(self):
        from utils.train_support import build_yolo_job
        job = build_yolo_job(images_folders=[], labels_folder="l", classes=["a"], init_weights="w", imgsz=640, epochs=1, batch=1,
                             lr=0.01, freeze=0, val_fraction=0.2, out_dir="o", splits_file="/x/splits.json")
        self.assertEqual(job["splits_file"], "/x/splits.json")
        self.assertNotIn("splits_file", build_yolo_job(images_folders=[], labels_folder="l", classes=["a"], init_weights="w",
                                                       imgsz=640, epochs=1, batch=1, lr=0.01, freeze=0, val_fraction=0.2, out_dir="o"))


if __name__ == "__main__":
    unittest.main()
