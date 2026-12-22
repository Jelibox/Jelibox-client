"""Add Workspace imports a whole folder tree (images + VOC / YOLO / COCO): prefix, class order, and what happens to
objects of classes an existing workspace does not have."""
import json
import os
import tempfile
import unittest
from unittest import mock

from tests.helpers import isolated_workspace, make_images

ctx = isolated_workspace()

from utils import workspace_config as wc                        # noqa: E402
from utils import workspace_manager as wm                       # noqa: E402
from utils import dataset_import as di                          # noqa: E402
from utils import archive_support                               # noqa: E402
from utils import model_bundle, run_state                       # noqa: E402
from utils import split_tags                                    # noqa: E402

SIZE = (200, 100)


def voc_xml(path, name, objects):
    rows = "".join(f"<object><name>{c}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{x}</xmax><ymax>{y}</ymax>"
                   f"</bndbox></object>" for c, (a, b, x, y) in objects)
    with open(path, "w") as f:
        f.write(f"<annotation><filename>{name}</filename><size><width>{SIZE[0]}</width><height>{SIZE[1]}</height>"
                f"<depth>3</depth></size>{rows}</annotation>")


class Base(unittest.TestCase):
    def setUp(self):
        self.src = tempfile.mkdtemp()
        self.made = []

    def workspace(self, name, classes=None):
        self.made.append(name)
        if classes:
            wc.set_classes(name, classes)
        return name

    def tearDown(self):
        for name in self.made:
            try:
                wm.delete_workspace(name)
            except Exception:
                pass
            if wc.exists(name):
                os.remove(os.path.join(ctx.configs, name + ".json"))

    def voc(self, name, task="detection"):
        """The picture's annotations as VOC XML (what a VOC export writes), read from its label and its size."""
        from utils import annotation_io as aio
        ws = name_ws(self)
        folder = [wm.instance_path(i) for i in wm.list_workspaces()[ws]]
        picture = next(os.path.join(f, n) for f in folder for n in os.listdir(f) if os.path.splitext(n)[0] == name)
        w, h = aio.image_size(picture)
        boxes, polygons = aio.read_label(os.path.join(ctx.root, "annotations", task, ws), name + ".txt",
                                         wc.get_classes(ws, task), w, h)
        return aio.prettify_xml(aio.build_voc_xml(os.path.basename(picture), (h, w, 3), boxes, polygons))

    def label(self, ws, name, task="detection"):
        with open(os.path.join(ctx.root, "annotations", task, ws, name + ".txt")) as f:
            return f.read().split("\n")


def name_ws(test):
    return test.made[-1]


class NewWorkspaceTests(Base):
    def test_typed_classes_come_first_then_the_ones_found_in_the_annotations(self):
        names = make_images(self.src, count=1, size=SIZE)
        voc_xml(os.path.join(self.src, "img1.xml"), names[0], [("pear", (10, 10, 50, 50)), ("apple", (60, 10, 90, 50))])
        ws = self.workspace("newws")
        result = di.import_dataset(self.src, ws, classes=["apple", "kiwi"])
        self.assertEqual(result["classes"], ["apple", "kiwi", "pear"])
        self.assertEqual(wc.get_classes(ws), ["apple", "kiwi", "pear"])
        self.assertEqual(result["skipped"], {})
        self.assertEqual(sorted(l.split()[0] for l in self.label(ws, "img1")), ["0", "2"])

    def test_images_only_with_typed_classes_keeps_them(self):
        make_images(self.src, count=2, size=SIZE)
        ws = self.workspace("plain")
        result = di.import_dataset(self.src, ws, classes=["a", "b"])
        self.assertEqual((result["format"], result["image_count"]), (None, 2))
        self.assertEqual(wc.get_classes(ws), ["a", "b"])

    def test_every_subfolder_is_searched_and_the_prefix_renames_images_and_annotations(self):
        sub = os.path.join(self.src, "train", "images")
        names = make_images(sub, count=2, size=SIZE)
        voc_xml(os.path.join(self.src, "train", "x.xml"), names[0], [])      # not matching any image
        voc_xml(os.path.join(sub, "img1.xml"), names[0], [("cat", (10, 10, 50, 50))])
        ws = self.workspace("tree")
        result = di.import_dataset(self.src, ws, prefix="p-")
        self.assertEqual(result["image_count"], 2)
        folder = os.path.join(ctx.datasets, result["instance_name"])
        self.assertEqual(sorted(os.listdir(folder)), ["p-1.png", "p-2.png"])
        self.assertIn("<filename>p-1.png</filename>", self.voc("p-1"))


class SplitTagTests(Base):
    """The train / valid / test part of a picture travels with it: from a Jelibox export (jelibox_splits.json) or from
    the folder names of a dataset made by another tool."""

    def tags(self, ws):
        return split_tags.Tags(os.path.join(ctx.root, "annotations", "splits", ws + ".json")).get()

    def split_folders(self):
        made = {}
        for part, count in (("train", 3), ("valid", 2), ("test", 1)):
            folder = os.path.join(self.src, part, "images")
            names = make_images(folder, count=count, size=SIZE)
            # make_images numbers its pictures from 1 in every folder: rename so the names differ between parts
            for i, n in enumerate(names):
                new = f"{part}_{i}.png"
                os.rename(os.path.join(folder, n), os.path.join(folder, new))
                made[new[:-4]] = part
        return made

    def test_the_folder_names_give_the_tags(self):
        made = self.split_folders()
        ws = self.workspace("tagfolders")
        result = di.import_dataset(self.src, ws)
        self.assertEqual(self.tags(ws), made)
        self.assertEqual(result["split_tags"], {"train": 3, "valid": 2, "test": 1})

    def test_a_single_folder_called_test_proves_nothing(self):
        make_images(os.path.join(self.src, "test"), count=3, size=SIZE)
        ws = self.workspace("tagone")
        result = di.import_dataset(self.src, ws)
        self.assertEqual(self.tags(ws), {})
        self.assertIsNone(result["split_tags"])

    def test_the_manifest_of_an_export_wins_over_the_folders(self):
        made = self.split_folders()
        moved = dict(made)
        moved["train_0"] = "test"                                     # the export said so, whatever folder it is in
        split_tags.write_manifest(self.src, {"train": [n + ".png" for n, p in moved.items() if p == "train"],
                                             "valid": [n + ".png" for n, p in moved.items() if p == "valid"],
                                             "test": [n + ".png" for n, p in moved.items() if p == "test"]})
        ws = self.workspace("tagmanifest")
        di.import_dataset(self.src, ws)
        self.assertEqual(self.tags(ws), moved)

    def test_the_manifest_is_not_taken_for_a_coco_file(self):
        make_images(self.src, count=2, size=SIZE)
        split_tags.write_manifest(self.src, {"train": ["img1.png"], "valid": ["img2.png"]})
        scan = di.scan_dataset_folder(self.src)
        self.assertEqual(scan["coco"], [])
        self.assertTrue(scan["split_manifest"].endswith(split_tags.MANIFEST_NAME))

    def test_a_prefix_renames_the_tags_with_the_pictures(self):
        self.split_folders()
        ws = self.workspace("tagprefix")
        di.import_dataset(self.src, ws, prefix="n-")
        tags = self.tags(ws)
        self.assertEqual(sorted(tags), [f"n-{i}" for i in range(1, 7)])
        self.assertEqual(sorted(tags.values()), ["test", "train", "train", "train", "valid", "valid"])

    def test_a_split_asked_for_gives_every_picture_a_tag_in_order(self):
        make_images(self.src, count=10, size=SIZE)
        ws = self.workspace("tagsplit")
        result = di.import_dataset(self.src, ws, split={"train": 70, "valid": 20, "mix": False})
        tags = self.tags(ws)
        self.assertEqual(len(tags), 10)
        self.assertEqual(result["split_tags"], {"train": 7, "valid": 2, "test": 1})
        order = sorted(tags, key=split_tags.natural_key)
        self.assertEqual([tags[n] for n in order], ["train"] * 7 + ["valid"] * 2 + ["test"])

    def test_a_split_asked_for_can_be_mixed(self):
        make_images(self.src, count=30, size=SIZE)
        ws = self.workspace("tagmixed")
        di.import_dataset(self.src, ws, split={"train": 70, "valid": 20, "mix": True})
        tags = self.tags(ws)
        order = sorted(tags, key=split_tags.natural_key)
        self.assertEqual(split_tags.count(tags.values()), {"train": 21, "valid": 6, "test": 3})
        self.assertNotEqual([tags[n] for n in order], ["train"] * 21 + ["valid"] * 6 + ["test"] * 3)

    def test_pictures_that_come_with_a_split_keep_it_and_the_rest_fill_the_shares(self):
        made = self.split_folders()                                   # 3 train, 2 valid, 1 test, from the folder names
        ws = self.workspace("tagkeep")
        result = di.import_dataset(self.src, ws, split={"train": 50, "valid": 50, "mix": False})
        self.assertEqual(self.tags(ws), made)                         # all six came with one: nothing is moved
        self.assertEqual(result["split_tags"], {"train": 3, "valid": 2, "test": 1})

    def test_images_without_any_hint_get_no_tags(self):
        make_images(self.src, count=3, size=SIZE)
        ws = self.workspace("tagnone")
        self.assertIsNone(di.import_dataset(self.src, ws)["split_tags"])
        self.assertEqual(self.tags(ws), {})

    def test_the_summary_before_adding_tells_about_the_tags(self):
        from utils.web import importing
        self.split_folders()
        self.assertEqual(importing.summarize(self.src)["split_tags"], {"train": 3, "valid": 2, "test": 1})
        plain = tempfile.mkdtemp()
        make_images(plain, count=2, size=SIZE)
        self.assertIsNone(importing.summarize(plain)["split_tags"])


class ArchiveTests(Base):
    """Pictures and annotations inside archives, read together with the loose files of the folder."""

    def zip_of(self, folder, name, files):
        import zipfile
        os.makedirs(folder, exist_ok=True)
        with zipfile.ZipFile(os.path.join(folder, name), "w") as z:
            for rel, path in files.items():
                z.write(path, rel)

    def test_pictures_and_annotations_in_separate_archives_are_imported_together(self):
        loose = tempfile.mkdtemp()
        names = make_images(loose, count=2, size=SIZE)
        with open(os.path.join(loose, "classes.txt"), "w") as f:
            f.write("cat\ndog\n")
        labels = []
        for i in (1, 2):
            path = os.path.join(loose, f"img{i}.txt")
            with open(path, "w") as f:
                f.write("0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
            labels.append(path)
        self.zip_of(os.path.join(self.src, "a", "b"), "pictures.zip", {n: os.path.join(loose, n) for n in names})
        self.zip_of(self.src, "annotations.zip", {os.path.basename(p): p for p in labels} |
                    {"classes.txt": os.path.join(loose, "classes.txt")})
        work = tempfile.mkdtemp()
        extra = archive_support.unpack_all(self.src, dest=work)
        self.assertEqual(len(extra), 2)
        scan = di.scan_dataset_folder(self.src, extra)
        self.assertEqual((len(scan["images"]), len(scan["yolo"])), (2, 2))
        ws = self.workspace("zipped")
        result = di.import_dataset(self.src, ws, extra_folders=extra)
        self.assertEqual((result["image_count"], result["format"], result["classes"]), (2, "YOLO", ["cat", "dog"]))
        self.assertEqual(sorted(l.split()[0] for l in self.label(ws, "img1")), ["0", "1"])
        self.assertEqual(sorted(os.listdir(self.src)), ["a", "annotations.zip"], "the chosen folder is not touched")

    def test_without_extra_folders_the_archives_are_ignored(self):
        self.zip_of(self.src, "pictures.zip", {})
        with self.assertRaises(ValueError):
            di.import_dataset(self.src, self.workspace("empty"))


class ManyFilesTests(Base):
    """A big dataset on a slow disk is read with many files open at once: the result must be the same as one by one."""

    def tree(self, root):
        found = {}
        for d, _x, files in os.walk(root):
            for f in files:
                with open(os.path.join(d, f), "rb") as fh:
                    found[os.path.relpath(os.path.join(d, f), root)] = fh.read()
        return found

    def make_voc(self, count=14):
        names = make_images(self.src, count=count, size=SIZE)
        for i, name in enumerate(names):
            voc_xml(os.path.join(self.src, name.replace(".png", ".xml")), name,
                    [("cat" if i % 2 else "dog", (10, 10, 50, 50)), ("bird", (60, 10, 90, 50))] if i % 3 else [("dog", (5, 5, 40, 40))])

    def make_yolo(self, count=14):
        make_images(self.src, count=count, size=SIZE)
        with open(os.path.join(self.src, "classes.txt"), "w") as f:
            f.write("cat\ndog\nbird\n")
        for i in range(1, count + 1):
            with open(os.path.join(self.src, f"img{i}.txt"), "w") as f:
                f.write(f"{i % 3} 0.5 0.5 0.2 0.2\n{(i + 1) % 3} 0.3 0.3 0.1 0.1\n")

    def import_with(self, ws, parallel, classes=None):
        old = di.PARALLEL_MIN
        di.PARALLEL_MIN = 1 if parallel else 10 ** 9
        calls = []
        try:
            result = di.import_dataset(self.src, ws, classes=classes, progress_cb=lambda d, t, text: calls.append((d, t, text)))
        finally:
            di.PARALLEL_MIN = old
        return result, calls

    def same_both_ways(self, make, locked=False):
        make()
        results = []
        for parallel in (False, True):
            ws = self.workspace(f"{'par' if parallel else 'ser'}{len(self.made)}", ["dog", "cat"] if locked else None)
            result, calls = self.import_with(ws, parallel)
            labels = self.tree(os.path.join(ctx.root, "annotations", "detection", ws))
            pictures = sorted(os.listdir(os.path.join(ctx.datasets, result["instance_name"])))
            results.append(({k: v for k, v in result.items() if k != "instance_name"}, labels, pictures, calls))
        (r1, l1, p1, c1), (r2, l2, p2, c2) = results
        self.assertEqual(r1, r2)
        self.assertEqual((l1, p1), (l2, p2))
        self.assertTrue(l1 and p1)
        return r1, c1, c2

    def test_voc_is_the_same_read_many_at_a_time(self):
        result, serial, parallel = self.same_both_ways(self.make_voc)
        self.assertEqual(result["classes"], ["dog", "cat", "bird"])
        self.assertEqual((result["annotated_count"], result["image_count"]), (14, 14))

    def test_yolo_is_the_same_read_many_at_a_time(self):
        result, _s, _p = self.same_both_ways(self.make_yolo)
        self.assertEqual(result["classes"], ["cat", "dog", "bird"])

    def test_a_locked_workspace_skips_the_same_objects_either_way(self):
        result, _s, _p = self.same_both_ways(self.make_voc, locked=True)
        self.assertEqual(result["skipped"], {"bird": 9})

    def test_the_progress_ends_at_the_total_and_never_goes_back_while_copying(self):
        self.make_voc()
        _r, calls = self.import_with(self.workspace("progress"), True)
        copying = [d for d, t, text in calls if text.startswith("Copying")]
        self.assertEqual(copying[-1], 14)
        self.assertEqual(copying, sorted(copying))
        self.assertTrue(all(t == calls[-1][1] for d, t, text in calls if text.startswith(("Copying", "Converting", "Reading the annotations"))))
        self.assertEqual(calls[-1][0], calls[-1][1], "the last report is the end")

    def test_the_pool_keeps_the_order_and_a_stop_from_the_progress_ends_it_early(self):
        import time
        self.assertEqual(di._parallel(lambda n: n * 2, range(500), None), [n * 2 for n in range(500)])
        ran = []

        def slow(n):
            ran.append(n)
            time.sleep(0.002)
            return n

        def stop(done, total, text):
            if done >= 200:
                raise KeyboardInterrupt("stop")
        with self.assertRaises(KeyboardInterrupt):
            di._parallel(slow, range(3000), stop)
        self.assertLess(len(ran), 1500, "the waiting tasks were cancelled, not run to the end")

    def test_scan_classes_reports_how_far_it_is(self):
        self.make_voc(count=450)
        scan = di.scan_dataset_folder(self.src)
        seen = []
        counts = di.scan_classes(scan, "voc", lambda d, t, text: seen.append((d, t)))
        self.assertEqual(seen[-1], (450, 450))
        self.assertEqual(sum(counts.values()), 450 * 2 - 150)

    def test_a_pool_that_is_small_is_not_used(self):
        import threading
        names = []
        di._parallel(lambda n: names.append(threading.current_thread().name), range(10), None)
        self.assertEqual(set(names), {threading.current_thread().name})

    def test_the_listing_says_how_many_files_it_found(self):
        make_images(self.src, count=3, size=SIZE)
        for i in range(4100):
            open(os.path.join(self.src, f"n{i}.txt"), "w").close()
        seen = []
        di.scan_dataset_folder(self.src, progress=lambda d, t, text: seen.append(text))
        self.assertTrue(seen and "found" in seen[-1])


class DiskRoomTests(Base):
    def test_pictures_that_do_not_fit_are_refused_before_anything_is_made(self):
        make_images(self.src, count=3, size=SIZE)
        before = sorted(os.listdir(ctx.datasets))
        with mock.patch.object(di, "_free_bytes", return_value=10 << 20):
            with self.assertRaises(ValueError) as caught:
                di.import_dataset(self.src, self.workspace("nospace"))
        self.assertIn("only 0.0 GB is free", str(caught.exception))
        self.assertEqual(sorted(os.listdir(ctx.datasets)), before, "no empty dataset folder is left")

    def test_plenty_of_room_imports_as_before(self):
        make_images(self.src, count=2, size=SIZE)
        with mock.patch.object(di, "_free_bytes", return_value=500 << 30):
            self.assertEqual(di.import_dataset(self.src, self.workspace("room"))["image_count"], 2)

    def test_the_size_is_a_sample_times_the_count(self):
        folder = tempfile.mkdtemp()
        paths = []
        for i in range(1000):
            p = os.path.join(folder, f"{i}.bin")
            with open(p, "wb") as f:
                f.write(b"x" * 100)
            paths.append(p)
        self.assertEqual(di.estimate_bytes(paths), 100 * 1000)
        self.assertEqual(di.estimate_bytes([]), 0)
        self.assertEqual(di.estimate_bytes(["/definitely/missing"]), 0)


class ShrinkTests(Base):
    """Reduce picture size: the pictures are saved smaller and the annotations follow them."""

    def picture(self, ws, instance, name):
        from PIL import Image
        with Image.open(os.path.join(ctx.datasets, instance, name)) as img:
            return img.size

    def test_voc_boxes_and_the_size_in_the_xml_follow_the_smaller_picture(self):
        names = make_images(self.src, count=2, size=SIZE)              # 200 x 100
        voc_xml(os.path.join(self.src, "img1.xml"), names[0], [("cat", (20, 10, 100, 50))])
        ws = self.workspace("shrunk_voc")
        result = di.import_dataset(self.src, ws, shrink={"max_side": 100, "quality": 80})
        self.assertEqual(self.picture(ws, result["instance_name"], "img1.png"), (100, 50))
        xml = self.voc("img1")
        for want in ("<width>100</width>", "<height>50</height>", "<xmin>10</xmin>", "<ymin>5</ymin>", "<xmax>50</xmax>", "<ymax>25</ymax>"):
            self.assertIn(want, xml)
        x, y, w, h = [float(v) for v in self.label(ws, "img1")[0].split()[1:]]
        self.assertEqual((round(x, 3), round(y, 3), round(w, 3), round(h, 3)), (0.3, 0.3, 0.4, 0.4))
        self.assertEqual(result["shrink"]["resized"], 2)
        self.assertLess(result["shrink"]["to_bytes"], result["shrink"]["from_bytes"])

    def test_yolo_fractions_stay_and_the_xml_is_written_at_the_new_size(self):
        make_images(self.src, count=1, size=SIZE)
        with open(os.path.join(self.src, "classes.txt"), "w") as f:
            f.write("cat\n")
        with open(os.path.join(self.src, "img1.txt"), "w") as f:
            f.write("0 0.5 0.5 0.4 0.4\n")
        ws = self.workspace("shrunk_yolo")
        di.import_dataset(self.src, ws, shrink={"max_side": 100, "quality": 80})
        self.assertEqual(self.label(ws, "img1")[0], "0 0.500000 0.500000 0.400000 0.400000")
        xml = self.voc("img1")
        self.assertIn("<width>100</width>", xml)
        self.assertIn("<xmin>30</xmin>", xml)                          # 0.3 * 100

    def test_coco_pixels_are_scaled(self):
        names = make_images(self.src, count=1, size=SIZE)
        coco = {"images": [{"id": 1, "file_name": names[0], "width": SIZE[0], "height": SIZE[1]}],
                "categories": [{"id": 1, "name": "cat"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [20, 10, 80, 40]}]}
        with open(os.path.join(self.src, "_annotations.coco.json"), "w") as f:
            json.dump(coco, f)
        ws = self.workspace("shrunk_coco")
        di.import_dataset(self.src, ws, shrink={"max_side": 100, "quality": 80})
        xml = self.voc("img1")
        for want in ("<xmin>10</xmin>", "<ymin>5</ymin>", "<xmax>50</xmax>", "<ymax>25</ymax>"):
            self.assertIn(want, xml)

    def test_a_polygon_is_scaled_too_and_a_locked_workspace_still_skips(self):
        names = make_images(self.src, count=1, size=SIZE)
        with open(os.path.join(self.src, "img1.xml"), "w") as f:
            f.write(f"<annotation><filename>{names[0]}</filename><size><width>200</width><height>100</height><depth>3</depth></size>"
                    "<object><name>cat</name><type>polygon</type><polygon><point><x>20</x><y>10</y></point><point><x>100</x><y>10</y></point>"
                    "<point><x>100</x><y>50</y></point></polygon></object>"
                    "<object><name>bird</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object></annotation>")
        ws = self.workspace("shrunk_poly")
        wc.set_classes(ws, ["cat"], "segmentation")
        result = di.import_dataset(self.src, ws, shrink={"max_side": 100, "quality": 80}, task="segmentation")
        from utils import annotation_io as aio
        _boxes, polygons = aio.read_label(os.path.join(ctx.root, "annotations", "segmentation", ws), "img1.txt", ["cat"], 100, 50)
        self.assertEqual(polygons, [[[[10, 5], [50, 5], [50, 25]], "cat"]])
        self.assertEqual(wc.tasks_of(ws), ["segmentation"])
        self.assertEqual(result["skipped"], {"bird": 1})

    def test_a_picture_smaller_than_the_limit_keeps_its_size_and_its_annotations(self):
        names = make_images(self.src, count=1, size=SIZE)
        voc_xml(os.path.join(self.src, "img1.xml"), names[0], [("cat", (20, 10, 100, 50))])
        ws = self.workspace("shrunk_none")
        result = di.import_dataset(self.src, ws, shrink={"max_side": 1920, "quality": 80})
        self.assertEqual(self.picture(ws, result["instance_name"], "img1.png"), SIZE)
        self.assertIn("<xmin>20</xmin>", self.voc("img1"))
        self.assertEqual(result["shrink"]["resized"], 0)

    def test_off_is_the_old_copy_and_the_choice_is_checked(self):
        make_images(self.src, count=1, size=SIZE)
        result = di.import_dataset(self.src, self.workspace("shrunk_off"))
        self.assertIsNone(result["shrink"])
        self.assertIsNone(di.sanitize_shrink(None))
        self.assertEqual(di.sanitize_shrink({"max_side": "1280"}), {"max_side": 1280, "quality": 85})
        for bad in ({"max_side": 10}, {"max_side": 99999}, {"quality": 5}, {"quality": 101}, {"max_side": "x"}):
            with self.assertRaises(ValueError):
                di.sanitize_shrink(bad)

    def test_jpeg_gets_smaller_with_a_lower_quality_and_the_room_estimate_uses_it(self):
        import numpy as np
        from PIL import Image
        rng = np.random.default_rng(1)
        os.makedirs(self.src, exist_ok=True)
        paths = []
        for i in range(4):
            p = os.path.join(self.src, f"p{i}.jpg")
            Image.fromarray(rng.integers(0, 255, (600, 800, 3), dtype=np.uint8)).save(p, quality=95)
            paths.append(p)
        full = di.estimate_bytes(paths)
        small = di.estimate_shrunk_bytes(paths, {"max_side": 400, "quality": 70})
        self.assertLess(small, full / 3)
        with mock.patch.object(di, "_free_bytes", return_value=(small + (260 << 20))):
            di.check_room_for_pictures(paths, ctx.datasets, {"max_side": 400, "quality": 70})        # fits when reduced
            with self.assertRaises(ValueError) as caught:
                di.check_room_for_pictures(paths * 1000, ctx.datasets)
        self.assertIn("Reduce picture size", str(caught.exception))

    def test_an_unreadable_picture_is_copied_as_it_is(self):
        with open(os.path.join(self.src, "broken.jpg"), "wb") as f:
            f.write(b"not a picture")
        ws = self.workspace("shrunk_broken")
        result = di.import_dataset(self.src, ws, shrink={"max_side": 100, "quality": 80})
        with open(os.path.join(ctx.datasets, result["instance_name"], "broken.jpg"), "rb") as f:
            self.assertEqual(f.read(), b"not a picture")

    def test_many_pictures_through_the_pool_give_the_same_result(self):
        names = make_images(self.src, count=60, size=SIZE)
        for n in names:
            voc_xml(os.path.join(self.src, n.replace(".png", ".xml")), n, [("cat", (20, 10, 100, 50))])
        old = di.PARALLEL_MIN
        di.PARALLEL_MIN = 1
        try:
            result = di.import_dataset(self.src, self.workspace("shrunk_pool"), shrink={"max_side": 100, "quality": 80})
        finally:
            di.PARALLEL_MIN = old
        self.assertEqual(result["shrink"]["resized"], 60)
        self.assertEqual(result["annotated_count"], 60)


class ModelFolderTests(Base):
    """A folder with the marker of jelibox-model.json is a saved training run: it goes to models/<workspace>, not into the dataset."""

    def a_model_folder(self, into, classes=("cat", "dog"), epoch=4, epochs=10):
        """Make the checkpoint folder of a run (in a scratch models folder) and put it inside `into`."""
        scratch = tempfile.mkdtemp()
        run = os.path.join(scratch, "models", "old", "yolo_run")
        run_state.write(run, status="paused", epoch=epoch, epochs=epochs, classes=list(classes), imgsz=320, batch=8,
                        split={"val": ["x.png"], "test": []}, dataset={"pictures": 3, "annotations": 5})
        for rel in ("resume_point.pt", "train_run/weights/best.pt"):
            full = os.path.join(run, *rel.split("/"))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "wb") as f:
                f.write(b"model")
        return model_bundle.build(os.path.join(scratch, "models", "old"), "old", into)

    def installed(self, ws):
        return os.path.join(ctx.root, "models", ws, "detection", "yolo_run")

    def test_pictures_and_a_model_folder_in_one_upload_make_the_workspace_and_install_the_run(self):
        make_images(self.src, count=2, size=SIZE)
        self.a_model_folder(os.path.join(self.src, "deep"))
        scan = di.scan_dataset_folder(self.src)
        self.assertEqual(len(scan["model_folders"]), 1)
        ws = self.workspace("withmodel")
        result = di.import_dataset(self.src, ws)
        self.assertEqual((result["image_count"], result["model"]["epoch"], result["model"]["epochs"]), (2, 4, 10))
        self.assertEqual(run_state.describe(self.installed(ws))["epoch"], 4)
        self.assertTrue(os.path.isfile(os.path.join(self.installed(ws), "train_run", "weights", "best.pt")))
        self.assertEqual(wc.get_classes(ws), ["cat", "dog"], "the saved run knows the classes when nobody typed any")
        folder = os.path.join(ctx.datasets, result["instance_name"])
        self.assertEqual(sorted(os.listdir(folder)), ["img1.png", "img2.png"], "the model files are not pictures of the dataset")

    def test_typed_classes_win_over_the_ones_of_the_saved_run(self):
        make_images(self.src, count=1, size=SIZE)
        self.a_model_folder(self.src)
        ws = self.workspace("typed")
        di.import_dataset(self.src, ws, classes=["dog", "cat"])
        self.assertEqual(wc.get_classes(ws), ["dog", "cat"])

    def test_a_model_folder_alone_goes_into_a_workspace_that_exists(self):
        first = tempfile.mkdtemp()
        make_images(first, count=2, size=SIZE)
        ws = self.workspace("exists", ["cat", "dog"])
        di.import_dataset(first, ws)
        before = sorted(os.listdir(ctx.datasets))
        self.a_model_folder(self.src)
        result = di.import_dataset(self.src, ws)
        self.assertEqual((result["instance_name"], result["image_count"], result["model"]["epoch"]), (None, 0, 4))
        self.assertEqual(sorted(os.listdir(ctx.datasets)), before, "no dataset folder is made for a model alone")
        self.assertEqual(run_state.describe(self.installed(ws))["status"], "paused")

    def test_a_model_folder_alone_needs_its_workspace_to_exist(self):
        self.a_model_folder(self.src)
        with self.assertRaises(ValueError) as caught:
            di.import_dataset(self.src, self.workspace("nothere"))
        self.assertIn("no pictures", str(caught.exception))
        self.assertFalse(os.path.exists(self.installed("nothere")))

    def test_nothing_is_installed_while_a_training_runs_in_that_workspace(self):
        make_images(self.src, count=1, size=SIZE)
        self.a_model_folder(self.src)
        ws = self.workspace("busy")
        with mock.patch("utils.process_guard.running_training", return_value={"pid": 1, "workspace": "busy"}):
            with self.assertRaises(ValueError) as caught:
                di.import_dataset(self.src, ws)
        self.assertIn("training is running", str(caught.exception))
        self.assertFalse(os.path.exists(self.installed(ws)))
        self.assertFalse([d for d in os.listdir(ctx.datasets) if d.startswith("busy")], "no half import is left")

    def test_a_folder_without_its_checkpoint_is_refused_before_anything_is_copied(self):
        make_images(self.src, count=1, size=SIZE)
        folder = self.a_model_folder(self.src)
        os.remove(os.path.join(folder, "yolo_run", "resume_point.pt"))
        with self.assertRaises(ValueError):
            di.import_dataset(self.src, self.workspace("broken"))
        self.assertFalse([d for d in os.listdir(ctx.datasets) if d.startswith("broken")])


class ExistingWorkspaceTests(Base):
    def test_voc_objects_of_unknown_classes_are_skipped_and_counted(self):
        names = make_images(self.src, count=1, size=SIZE)
        voc_xml(os.path.join(self.src, "img1.xml"), names[0],
                [("cat", (10, 10, 50, 50)), ("gloves", (60, 10, 90, 50)), ("gloves", (100, 10, 150, 50))])
        ws = self.workspace("locked", ["dog", "cat"])
        result = di.import_dataset(self.src, ws)
        self.assertEqual(result["skipped"], {"gloves": 2})
        self.assertEqual(wc.get_classes(ws), ["dog", "cat"], "the workspace's classes are never changed")
        xml = self.voc("img1")
        self.assertIn("<name>cat</name>", xml)
        self.assertNotIn("gloves", xml)
        self.assertEqual([l.split()[0] for l in self.label(ws, "img1")], ["1"])        # cat = index 1 in the workspace

    def test_yolo_labels_follow_the_workspace_order_not_the_source_order(self):
        names = make_images(self.src, count=1, size=SIZE)
        with open(os.path.join(self.src, "classes.txt"), "w") as f:
            f.write("cat\ndog\ngloves\n")                      # the source has cat = 0, dog = 1
        with open(os.path.join(self.src, "img1.txt"), "w") as f:
            f.write("0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n2 0.8 0.8 0.1 0.1\n")
        ws = self.workspace("yolo_locked", ["dog", "cat"])     # the workspace has dog = 0, cat = 1
        result = di.import_dataset(self.src, ws)
        self.assertEqual(result["skipped"], {"gloves": 1})
        self.assertEqual([l.split()[0] for l in self.label(ws, "img1")], ["1", "0"])
        xml = self.voc("img1")
        self.assertNotIn("gloves", xml)
        self.assertEqual(wc.get_classes(ws), ["dog", "cat"])

    def test_coco_objects_of_unknown_classes_are_skipped(self):
        names = make_images(self.src, count=1, size=SIZE)
        coco = {"images": [{"id": 1, "file_name": names[0], "width": SIZE[0], "height": SIZE[1]}],
                "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "gloves"}],
                "annotations": [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40]},
                                {"image_id": 1, "category_id": 2, "bbox": [60, 10, 30, 30]}]}
        with open(os.path.join(self.src, "_annotations.coco.json"), "w") as f:
            json.dump(coco, f)
        ws = self.workspace("coco_locked", ["cat"])
        result = di.import_dataset(self.src, ws)
        self.assertEqual(result["skipped"], {"gloves": 1})
        self.assertEqual(len(self.label(ws, "img1")), 1)

    def test_a_workspace_without_classes_yet_takes_them_from_the_annotations(self):
        names = make_images(self.src, count=1, size=SIZE)
        voc_xml(os.path.join(self.src, "img1.xml"), names[0], [("cat", (10, 10, 50, 50))])
        ws = self.workspace("empty_cfg")
        wc.set_classes(ws, [])
        result = di.import_dataset(self.src, ws)
        self.assertEqual(result["skipped"], {})
        self.assertEqual(wc.get_classes(ws), ["cat"])


class PreviewTests(Base):
    def test_scan_classes_counts_objects_per_class_for_every_format(self):
        names = make_images(self.src, count=2, size=SIZE)
        voc_xml(os.path.join(self.src, "img1.xml"), names[0], [("cat", (1, 1, 9, 9)), ("cat", (1, 1, 9, 9)),
                                                              ("dog", (1, 1, 9, 9))])
        scan = di.scan_dataset_folder(self.src)
        self.assertEqual(di.scan_classes(scan, "voc"), {"cat": 2, "dog": 1})
        self.assertEqual(di.scan_classes(scan, None), {})

    def test_scan_classes_for_yolo_uses_the_class_file_names(self):
        make_images(self.src, count=1, size=SIZE)
        with open(os.path.join(self.src, "classes.txt"), "w") as f:
            f.write("cat\ndog\n")
        with open(os.path.join(self.src, "img1.txt"), "w") as f:
            f.write("1 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n")
        scan = di.scan_dataset_folder(self.src)
        self.assertEqual(di.scan_classes(scan, "yolo"), {"cat": 1, "dog": 2})

    def test_same_file_name_in_two_subfolders_is_counted(self):
        make_images(os.path.join(self.src, "train"), count=1, size=SIZE)
        make_images(os.path.join(self.src, "valid"), count=1, size=SIZE)
        scan = di.scan_dataset_folder(self.src)
        self.assertEqual((len(scan["images"]), scan["duplicates"]), (1, 1))

    def test_a_folder_inside_datasets_root_is_refused(self):
        with self.assertRaises(ValueError):
            di.import_dataset(ctx.instance_dir, "loopws")


def make_video(path, frames=25, size=(64, 48), fps=25):
    """A small MJPG .avi whose frame k has the grey level 10 + 8 * k, so a saved picture says which frame it is."""
    import cv2
    import numpy as np
    os.makedirs(os.path.dirname(path), exist_ok=True)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert writer.isOpened(), "this OpenCV cannot write MJPG"
    for k in range(frames):
        writer.write(np.full((size[1], size[0], 3), 10 + 8 * k, np.uint8))
    writer.release()
    return path


def grey_level(path):
    import cv2
    import numpy as np
    return float(cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR).mean())


class VideoTests(Base):
    def folder_of(self, instance):
        return os.path.join(ctx.datasets, instance)

    def test_videos_are_found_by_extension_and_are_not_images(self):
        for name in ("a.AVI", "b.mp4", "c.MOV", "d.mkv", "e.webm", "notes.txt"):
            open(os.path.join(self.src, name), "wb").close()
        make_images(self.src, count=1, size=SIZE)
        scan = di.scan_dataset_folder(self.src)
        self.assertEqual([os.path.basename(v) for v in scan["videos"]], ["a.AVI", "b.mp4", "c.MOV", "d.mkv", "e.webm"])
        self.assertEqual(len(scan["images"]), 1)

    def test_skip_frames_numbers(self):
        self.assertEqual((di.sanitize_skip_frames("10"), di.sanitize_skip_frames(" 3 "), di.sanitize_skip_frames(1)),
                         (10, 3, 1))
        for bad in ("0", "-1", "abc", "", None, "2.5", "20000"):
            with self.assertRaisesRegex(ValueError, "whole number from 1 to 10000"):
                di.sanitize_skip_frames(bad)
        self.assertEqual(di.DEFAULT_SKIP_FRAMES, 10)

    def test_how_many_pictures_a_video_gives(self):
        self.assertEqual([di.frames_to_save(n, 10) for n in (0, 1, 10, 11, 25, 100)], [0, 1, 1, 2, 3, 10])
        self.assertEqual(di.frames_to_save(25, 1), 25)
        self.assertEqual(di.frames_to_save(-1, 10), 0)

    def test_probing_reads_the_length_from_the_header_and_survives_a_broken_file(self):
        good = make_video(os.path.join(self.src, "clip.avi"), frames=25)
        bad = os.path.join(self.src, "broken.mp4")
        with open(bad, "wb") as f:
            f.write(b"this is not a video")
        found = {os.path.basename(p["path"]): p for p in di.probe_videos([good, bad])}
        self.assertEqual(found["clip.avi"]["frames"], 25)
        self.assertEqual(found["broken.mp4"]["frames"], 0)

    def test_every_tenth_frame_by_default_named_after_the_video_and_the_frame(self):
        make_video(os.path.join(self.src, "clip.avi"), frames=25)
        ws = self.workspace("vid1")
        result = di.import_dataset(self.src, ws)
        folder = self.folder_of(result["instance_name"])
        names = sorted(os.listdir(folder))
        self.assertEqual(names, ["clip_f000000.jpg", "clip_f000010.jpg", "clip_f000020.jpg"])
        self.assertEqual((result["frames"], result["videos"], result["image_count"], result["skip_frames"]), (3, 1, 3, 10))
        self.assertEqual(result["video_errors"], [])
        self.assertEqual((result["format"], result["annotated_count"]), (None, 0))
        levels = [grey_level(os.path.join(folder, n)) for n in names]
        for got, frame in zip(levels, (0, 10, 20)):                        # they really are frames 0, 10 and 20
            self.assertAlmostEqual(got, 10 + 8 * frame, delta=6)

    def test_other_skip_values(self):
        make_video(os.path.join(self.src, "clip.avi"), frames=25)
        ws = self.workspace("vid2")
        every = di.import_dataset(self.src, ws, skip_frames=1)
        self.assertEqual(every["frames"], 25)
        seven = di.import_dataset(self.src, ws, skip_frames=7)
        self.assertEqual(seven["frames"], 4)                                # frames 0, 7, 14, 21
        self.assertEqual(len(os.listdir(self.folder_of(seven["instance_name"]))), 4)

    def test_images_and_a_video_in_one_folder_and_only_the_images_have_annotations(self):
        names = make_images(self.src, count=2, size=SIZE)
        voc_xml(os.path.join(self.src, "img1.xml"), names[0], [("cat", (10, 10, 50, 50))])
        make_video(os.path.join(self.src, "sub", "clip.avi"), frames=25)
        ws = self.workspace("vid3")
        result = di.import_dataset(self.src, ws, classes=["cat"])
        folder = self.folder_of(result["instance_name"])
        self.assertEqual(sorted(os.listdir(folder)),
                         ["clip_f000000.jpg", "clip_f000010.jpg", "clip_f000020.jpg", "img1.png", "img2.png"])
        self.assertEqual((result["image_count"], result["frames"], result["annotated_count"]), (5, 3, 1))
        label_files = os.listdir(os.path.join(ctx.root, "annotations", "detection", ws))
        self.assertEqual(label_files, ["img1.txt"], "a picture cut from a video starts without annotations")

    def test_a_prefix_numbers_the_frames_after_the_images(self):
        make_images(self.src, count=2, size=SIZE)
        make_video(os.path.join(self.src, "clip.avi"), frames=25)
        ws = self.workspace("vid4")
        result = di.import_dataset(self.src, ws, prefix="p-")
        self.assertEqual(sorted(os.listdir(self.folder_of(result["instance_name"]))),
                         ["p-1.png", "p-2.png", "p-3.jpg", "p-4.jpg", "p-5.jpg"])

    def test_two_videos_with_the_same_name_do_not_overwrite_each_other(self):
        make_video(os.path.join(self.src, "a", "clip.avi"), frames=25)
        make_video(os.path.join(self.src, "b", "clip.avi"), frames=25)
        ws = self.workspace("vid5")
        result = di.import_dataset(self.src, ws)
        names = sorted(os.listdir(self.folder_of(result["instance_name"])))
        self.assertEqual(len(names), 6)
        self.assertEqual(len(set(names)), 6)
        self.assertEqual((result["frames"], result["videos"]), (6, 2))

    def test_an_unreadable_video_is_reported_and_the_rest_still_imports(self):
        make_video(os.path.join(self.src, "clip.avi"), frames=25)
        with open(os.path.join(self.src, "broken.mp4"), "wb") as f:
            f.write(b"this is not a video")
        ws = self.workspace("vid6")
        result = di.import_dataset(self.src, ws)
        self.assertEqual((result["frames"], result["videos"]), (3, 1))
        self.assertEqual(len(result["video_errors"]), 1)
        self.assertIn("broken.mp4", result["video_errors"][0])

    def test_only_unreadable_videos_is_an_error_and_leaves_no_empty_dataset_behind(self):
        with open(os.path.join(self.src, "broken.mp4"), "wb") as f:
            f.write(b"this is not a video")
        ws = self.workspace("vid7")
        with self.assertRaisesRegex(ValueError, "No pictures could be read"):
            di.import_dataset(self.src, ws)
        self.assertFalse(os.path.isdir(self.folder_of("vid7-1")))

    def test_a_bad_skip_value_is_refused_before_anything_is_copied(self):
        make_video(os.path.join(self.src, "clip.avi"), frames=25)
        ws = self.workspace("vid8")
        with self.assertRaisesRegex(ValueError, "Skip frames"):
            di.import_dataset(self.src, ws, skip_frames=0)
        self.assertFalse(os.path.isdir(self.folder_of("vid8-1")))

    def test_progress_names_the_video_it_is_working_on(self):
        make_video(os.path.join(self.src, "clip.avi"), frames=25)
        ws = self.workspace("vid9")
        seen = []
        di.import_dataset(self.src, ws, progress_cb=lambda done, total, label=None: seen.append((done, total, label)))
        labels = [l for _, _, l in seen if l]
        self.assertTrue(any("Extracting frames from clip.avi" in l for l in labels), labels)
        self.assertTrue(all(0 <= d <= t for d, t, _ in seen), seen)

    def test_a_folder_without_images_or_videos_says_so(self):
        with self.assertRaisesRegex(ValueError, "No images or videos"):
            di.import_dataset(tempfile.mkdtemp(), "novid")


if __name__ == "__main__":
    unittest.main()
