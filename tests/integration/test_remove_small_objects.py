"""Analyze Dataset -> "Remove these objects": the task's YOLO labels lose the small objects, nothing else."""
import os
import tempfile
import unittest

from tests.helpers import isolated_workspace

ctx = isolated_workspace()

from PIL import Image                                            # noqa: E402

from utils import dataset_analysis as da                       # noqa: E402

CLASSES = ["car", "person"]


def write_label(path, size, objects):
    """objects: (class, (xmin, ymin, xmax, ymax)) or (class, [(x, y), ...]) in pixels of a `size` picture."""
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


class RemoveTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.mkdtemp()
        self.images, self.labels = (os.path.join(root, n) for n in ("ws-1", "labels"))
        for d in (self.images, self.labels):
            os.makedirs(d)
        for n, size in (("a", (1000, 500)), ("b", (640, 640)), ("c", (640, 640))):
            Image.new("RGB", size).save(os.path.join(self.images, n + ".jpg"))
        open(os.path.join(self.images, "d.jpg"), "wb").close()           # d: a picture whose size cannot be read
        # a: 1000x500 - a big car, a 20 px wide person, a small polygon person
        write_label(os.path.join(self.labels, "a.txt"), (1000, 500), [
            ("car", (100, 100, 400, 300)), ("person", (10, 10, 30, 100)),
            ("person", [(500, 100), (520, 100), (520, 150), (500, 150)])])
        # b: only a tiny object -> left empty
        write_label(os.path.join(self.labels, "b.txt"), (640, 640), [("car", (0, 0, 10, 10))])
        # c: nothing small
        write_label(os.path.join(self.labels, "c.txt"), (640, 640), [("car", (0, 0, 100, 100))])
        write_label(os.path.join(self.labels, "d.txt"), (100, 100), [("car", (0, 0, 10, 10)), ("car", (0, 0, 20, 20))])
        self.data = self.analyze()

    def analyze(self):
        return da.analyze("ws", {"ws-1": self.images}, self.labels, CLASSES, "detection")

    def label(self, name):
        with open(os.path.join(self.labels, name + ".txt"), encoding="utf-8") as f:
            return f.read().split("\n")

    def remove(self, **kw):
        return da.remove_small(self.data, **kw)

    def test_original_sizes_small_objects_leave_the_label(self):
        result = self.remove()
        self.assertEqual(result, {"objects": 3, "files": 2, "emptied": 1})        # a: 2, b: 1
        self.assertEqual(len(self.label("a")), 1)
        self.assertTrue(self.label("a")[0].startswith("0 "))                      # car = index 0
        self.assertEqual(self.label("b"), [""], "an image left with nothing gets an empty label file")

    def test_a_file_with_nothing_small_is_not_rewritten(self):
        path = os.path.join(self.labels, "c.txt")
        with open(path, "rb") as f:
            before = f.read()
        self.remove()
        with open(path, "rb") as f:
            self.assertEqual(f.read(), before)

    def test_a_label_whose_picture_has_no_size_is_left_alone(self):
        before = self.label("d")
        self.remove()
        self.assertEqual(self.label("d"), before, "without the picture's size its objects mean nothing")

    def test_simulated_view_removes_what_is_small_after_the_resize(self):
        # 1000x500 at 320 px letterbox: x0.32. car 300x200 -> 96x64 stays, person 20x90 -> 6.4 wide goes, the
        # polygon person 20x50 -> 6.4 goes. 640x640 at 320: x0.5, car 10x10 -> 5 goes, car 100x100 -> 50 stays.
        small = da.small_sources(self.data, 320, da.LETTERBOX)
        self.assertEqual(sorted(os.path.basename(p) for p in small), ["a.txt", "b.txt"])
        result = self.remove(size=320, mode=da.LETTERBOX)
        self.assertEqual(result["objects"], 3)
        self.assertEqual(len(self.label("a")), 1)

    def test_a_big_input_size_flags_nothing(self):
        self.assertEqual(da.small_sources(self.data, 4000, da.LETTERBOX), [])
        self.assertEqual(self.remove(size=4000), {"objects": 0, "files": 0, "emptied": 0})

    def test_stretch_scales_each_side_on_its_own(self):
        # a 400 x 90 box in a 1000 x 100 image at 100 px: letterbox x0.1 -> 40 x 9 (small), stretch x0.1 / x1 -> 40 x 90
        Image.new("RGB", (1000, 100)).save(os.path.join(self.images, "c.jpg"))
        write_label(os.path.join(self.labels, "c.txt"), (1000, 100), [("car", (0, 0, 400, 90))])
        self.data = self.analyze()
        names = lambda mode: [os.path.basename(p) for p in da.small_sources(self.data, 100, mode)]
        self.assertIn("c.txt", names(da.LETTERBOX))
        self.assertNotIn("c.txt", names(da.STRETCH))

    def test_progress_is_reported(self):
        seen = []
        self.remove(progress_cb=lambda done, total, label=None: seen.append((done, total, label)))
        self.assertEqual(seen[-1][0], seen[-1][1])
        self.assertTrue(any("Removing objects" in (s[2] or "") for s in seen))

    def test_analysis_after_the_removal_no_longer_sees_them(self):
        self.remove()
        again = self.analyze()
        self.assertEqual(da.small_sources(again), [])
        self.assertEqual(again.n_objects, 2)                                       # a: car, c: car


if __name__ == "__main__":
    unittest.main()
