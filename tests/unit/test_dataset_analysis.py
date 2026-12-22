"""Analyze Dataset numbers: reading a task's YOLO labels, the calculated resize, the small-object warning."""
import os
import tempfile
import unittest

from PIL import Image

from utils import dataset_analysis as da

CLASSES = ["car", "person"]


def label(path, size, objects):
    """A YOLO label. objects: (class, (xmin, ymin, xmax, ymax)) for a box, (class, [(x, y), ...]) for a polygon,
    in pixels of a picture of `size` (width, height)."""
    w, h = size
    rows = []
    for name, geo in objects:
        idx = CLASSES.index(name)
        if isinstance(geo, tuple):
            x1, y1, x2, y2 = geo
            rows.append(f"{idx} {(x1 + x2) / 2 / w} {(y1 + y2) / 2 / h} {(x2 - x1) / w} {(y2 - y1) / h}")
        else:
            rows.append(f"{idx} " + " ".join(f"{x / w} {y / h}" for x, y in geo))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(rows))


class Workspace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.a, self.b, self.labels = (os.path.join(root, n) for n in ("ws-1", "ws-2", "labels"))
        for d in (self.a, self.b, self.labels):
            os.makedirs(d)
        sizes = {"p1": (1000, 500), "p2": (640, 640), "p3": (640, 640), "q2": (64, 64)}
        for folder, names in ((self.a, ("p1", "p2", "p3")), (self.b, ("q1", "q2"))):
            for n in names:
                if n in sizes:
                    Image.new("RGB", sizes[n]).save(os.path.join(folder, n + ".jpg"))
                else:
                    open(os.path.join(folder, n + ".jpg"), "wb").close()      # q1: a picture that cannot be read
        # p1: 1000x500 image with a car (200x100) and a polygon person (40..60 x 100..180)
        label(os.path.join(self.labels, "p1.txt"), (1000, 500), [("car", (100, 100, 300, 200)),
                                                                ("person", [(40, 100), (60, 100), (60, 180), (40, 180)])])
        label(os.path.join(self.labels, "p2.txt"), (640, 640), [("car", (0, 0, 64, 32))])
        label(os.path.join(self.labels, "p3.txt"), (640, 640), [])                      # annotated, nothing in it
        label(os.path.join(self.labels, "q1.txt"), (100, 100), [("car", (0, 0, 50, 50))])  # its picture has no size
        label(os.path.join(self.labels, "ghost.txt"), (640, 640), [("car", (0, 0, 10, 10))])   # no such image
        self.data = self.analyze()

    def analyze(self, folders=None, labels=None, progress=None):
        return da.analyze("ws", folders or {"ws-1": self.a, "ws-2": self.b}, labels or self.labels, CLASSES,
                          "detection", progress)


class ExamplesTests(Workspace):
    def test_the_smallest_objects_come_with_their_picture_and_box(self):
        found = da.examples(self.data, limit=60, count=6)
        self.assertTrue(found["flagged"])
        items = found["items"]
        self.assertEqual([i["class"] for i in items], ["person", "car"])           # 20 x 80 and 64 x 32: smallest shortest side first
        person = items[0]
        self.assertEqual((person["dataset"], person["picture"], person["kind"]), ("ws-1", "p1.jpg", "polygon"))
        self.assertEqual(person["box"], [40, 100, 60, 180])
        self.assertEqual(person["image"], [1000, 500])
        self.assertEqual(items[1]["box"], [0, 0, 64, 32])

    def test_a_view_at_another_size_reports_the_object_at_that_size(self):
        found = da.examples(self.data, size=320, limit=20, count=6)
        car = [i for i in found["items"] if i["picture"] == "p2.jpg"][0]
        self.assertEqual(car["original"], [64, 32])
        self.assertEqual(car["viewed"], [32, 16])

    def test_without_small_objects_it_shows_the_smallest_ones(self):
        found = da.examples(self.data, limit=1, count=2)
        self.assertFalse(found["flagged"])
        self.assertEqual(len(found["items"]), 2)

    def test_another_seed_picks_other_objects_and_is_repeatable(self):
        a = da.examples(self.data, limit=1000, count=2, seed=3)
        b = da.examples(self.data, limit=1000, count=2, seed=3)
        self.assertEqual(a, b)
        self.assertEqual(len(a["items"]), 2)

    def test_an_annotation_without_a_picture_file_is_left_out(self):
        os.remove(os.path.join(self.a, "p2.jpg"))
        pictures = [i["picture"] for i in da.examples(self.data, limit=1000, count=10)["items"]]
        self.assertNotIn("p2.jpg", pictures)


class ReadingTests(Workspace):
    def test_counts(self):
        d = self.data
        self.assertEqual((d.n_images, d.n_labelled, d.n_unlabelled), (5, 2, 3))
        self.assertEqual(d.n_objects, 3)                    # q1's object means nothing without its picture's size
        self.assertEqual(d.n_unmatched_xml, 1)
        self.assertEqual(d.n_no_size, 1)
        self.assertEqual([(i["name"], i["images"], i["labelled"]) for i in d.instances], [("ws-1", 3, 2), ("ws-2", 2, 0)])

    def test_classes_most_objects_first_and_counts(self):
        self.assertEqual(self.data.class_counts(), [("car", 2), ("person", 1)])

    def test_a_polygon_counts_through_its_bounding_box(self):
        v = da.view(self.data)
        i = list(v["cls"]).index("person")
        self.assertEqual((v["w"][i], v["h"][i]), (20, 80))
        self.assertIn("polygon", self.data.kind)

    def test_image_sizes_and_objects_per_image(self):
        self.assertEqual(dict(self.data.image_sizes), {(1000, 500): 1, (640, 640): 2})
        self.assertEqual(sorted(self.data.per_image), [1, 2])

    def test_a_broken_label_is_skipped(self):
        with open(os.path.join(self.labels, "p2.txt"), "wb") as f:
            f.write(b"\xff\xfe oops")
        self.assertEqual(self.analyze().n_objects, 2)

    def test_a_workspace_without_annotations(self):
        d = self.analyze({"ws-1": self.a}, os.path.join(self.tmp.name, "nothing"))
        self.assertEqual((d.n_images, d.n_objects), (3, 0))
        self.assertEqual(da.small_summary(da.view(d)), None)
        self.assertIsNone(da.smallest(da.view(d)))


class ResizeTests(Workspace):
    def test_original_view_changes_nothing(self):
        v = da.view(self.data)
        self.assertEqual(sorted(v["w"]), [20, 64, 200])

    def test_letterbox_scales_by_the_longest_side(self):
        v = da.view(self.data, 500)                     # 1000x500 -> 0.5; 640x640 -> 500/640
        by = {(c, round(float(w), 2)) for c, w in zip(v["cls"], v["w"])}
        self.assertIn(("car", 100.0), by)               # 200 * 0.5
        self.assertIn(("person", 10.0), by)             # 20 * 0.5
        self.assertIn(("car", round(64 * 500 / 640, 2)), by)

    def test_stretch_scales_width_and_height_separately(self):
        v = da.view(self.data, 640, da.STRETCH)
        i = [k for k, (c, w) in enumerate(zip(v["cls"], v["w"])) if c == "car" and w == 200 * 640 / 1000][0]
        self.assertAlmostEqual(v["h"][i], 100 * 640 / 500)

    def test_every_counted_object_is_in_the_simulation(self):
        self.assertEqual(len(da.view(self.data, 640)["w"]), 3)

    def test_smallest_is_by_area(self):
        # areas: car 20000, person 1600, car 2048
        self.assertEqual(da.smallest(da.view(self.data)), (20.0, 80.0))

    def test_compare_has_one_row_per_size_and_shrinks_with_the_size(self):
        rows = da.compare(self.data, sizes=(320, 640, 1280))
        self.assertEqual([r["size"] for r in rows], [320, 640, 1280])
        sides = [min(r["smallest"]) for r in rows]
        self.assertEqual(sides, sorted(sides))
        self.assertAlmostEqual(sides[1] * 2, sides[2])


class SmallObjectTests(Workspace):
    def test_nothing_small_means_no_warning(self):
        import numpy as np
        v = {"cls": np.array(["car", "car"], dtype=object), "w": np.array([200.0, 90.0]), "h": np.array([100.0, 80.0])}
        self.assertIsNone(da.small_summary(v))

    def test_counts_objects_with_a_side_under_the_limit(self):
        info = da.small_summary(da.view(self.data), 32)
        # person 20x80 is under 32; the 64x32 car is not (32 is not under 32)
        self.assertEqual(info["count"], 1)
        self.assertEqual(info["by_class"], [("person", 1)])
        self.assertAlmostEqual(info["percent"], 100 / 3)

    def test_shrinking_the_images_makes_more_objects_small(self):
        before = da.small_summary(da.view(self.data), 32)["count"]
        after = da.small_summary(da.view(self.data, 320), 32)["count"]
        self.assertGreater(after, before)


class SourcesAndProgressTests(Workspace):
    def test_every_object_knows_its_label_file(self):
        self.assertEqual(len(self.data.src), self.data.n_objects)
        self.assertEqual(sorted({os.path.basename(p) for p in self.data.src}), ["p1.txt", "p2.txt"])

    def test_small_sources_lists_each_file_once(self):
        # only the 20 x 80 polygon person (p1) has a side under 32 px
        self.assertEqual([os.path.basename(p) for p in da.small_sources(self.data)], ["p1.txt"])
        self.assertEqual([os.path.basename(p) for p in da.small_sources(self.data, limit=60)], ["p1.txt", "p2.txt"])

    def test_the_resize_decides_which_files_are_small(self):
        files = lambda size: sorted(os.path.basename(p) for p in da.small_sources(self.data, size))
        self.assertEqual(files(640), ["p1.txt"])
        self.assertEqual(files(100), ["p1.txt", "p2.txt"])

    def test_analyze_reports_progress_up_to_the_end(self):
        seen = []
        self.analyze(progress=lambda d, t, label=None: seen.append((d, t, label)))
        self.assertEqual(seen[0][2], "Counting images...")
        self.assertEqual(seen[-1][0], seen[-1][1])
        self.assertIn("Reading annotations", seen[-1][2])
        self.assertTrue(all(0 <= d <= t for d, t, _ in seen))


class SpreadTests(unittest.TestCase):
    def test_spread(self):
        self.assertEqual(da.spread([1, 2, 3, 10]), {"min": 1.0, "median": 2.5, "mean": 4.0, "max": 10.0})
        self.assertIsNone(da.spread([]))


if __name__ == "__main__":
    unittest.main()
