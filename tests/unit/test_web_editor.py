"""The annotation editor API: open, pictures, annotations (save, validate, conflicts, ZeroFill), classes, delete."""
import io
import os
import unittest

from tests.unit.test_web_app import H, WebBase

INSTANCE = "pets-1"


def make_dataset(datasets, instance=INSTANCE, names=("b.png", "a.png", "c.jpg", "note.txt", "d.bmp"), size=(320, 240)):
    from PIL import Image
    folder = os.path.join(datasets, instance)
    os.makedirs(folder, exist_ok=True)
    for name in names:
        path = os.path.join(folder, name)
        if name.lower().endswith((".png", ".jpg", ".bmp")):
            Image.new("RGB", size, (200, 200, 200)).save(path)
        else:
            with open(path, "w") as f:
                f.write("x")
    return folder


class EditorBase(WebBase):
    def setUp(self):
        super().setUp()
        from utils import workspace_config
        make_dataset(self.datasets)
        workspace_config.set_classes("pets", ["cat", "dog"])
        self.signed_in()
        self.base = f"/api/ws/{INSTANCE}"
        self.voc = None                                             # the 2.x XML folder: gone in 3.0
        self.labels = os.path.join(self.tmp, "annotations", "detection", "pets")

    def save(self, name="a.png", bboxes=None, polygons=None, **extra):
        body = {"bboxes": bboxes or [], "polygons": polygons or [], **extra}
        return self.client.put(f"{self.base}/annotations/{name}", json=body, headers=H)

    def load(self, name="a.png"):
        return self.client.get(f"{self.base}/annotations/{name}").json()


class OpenTests(EditorBase):
    def test_lists_the_pictures_like_the_desktop_editor_and_the_classes(self):
        data = self.client.get(self.base).json()
        self.assertEqual(data["images"], ["a.png", "b.png", "c.jpg"])           # .bmp and .txt are not listed
        self.assertEqual(data["annotated"], [])
        self.assertEqual([c["name"] for c in data["classes"]], ["cat", "dog"])
        self.assertRegex(data["classes"][0]["color"], r"^#[0-9a-f]{6}$")
        self.assertEqual((data["instance"], data["workspace"]), (INSTANCE, "pets"))

    def test_lists_the_pictures_of_one_class(self):
        self.save("a.png", bboxes=[[10, 10, 50, 50, "cat"]])
        self.save("b.png", bboxes=[[10, 10, 50, 50, "dog"], [60, 60, 90, 90, "cat"]])
        self.save("c.jpg")
        got = self.client.get(f"{self.base}/by-class").json()["classes"]
        self.assertEqual(got, {"cat": ["a.png", "b.png"], "dog": ["b.png"]})
        self.save("a.png", bboxes=[[10, 10, 50, 50, "dog"]])                   # a changed picture is read again
        self.assertEqual(self.client.get(f"{self.base}/by-class").json()["classes"]["dog"], ["a.png", "b.png"])

    def test_a_workspace_without_classes_gets_the_default_one(self):
        from utils import workspace_config
        workspace_config.set_classes("pets", [])
        self.assertEqual([c["name"] for c in self.client.get(self.base).json()["classes"]], ["Object"])

    def test_unknown_datasets_and_no_session(self):
        for name in ("ghost-1", "pets-9", "..", "pets-1%2F..%2Fpets-1"):
            self.assertIn(self.client.get(f"/api/ws/{name}").status_code, (404, 405), name)
        self.client.post("/api/logout", json={}, headers=H)
        self.assertEqual(self.client.get(self.base).status_code, 401)


class ImageTests(EditorBase):
    def test_serves_the_file(self):
        res = self.client.get(f"{self.base}/image/a.png")
        self.assertEqual((res.status_code, res.headers["content-type"]), (200, "image/png"))
        self.assertTrue(res.content.startswith(b"\x89PNG"))

    def test_only_listed_pictures_are_served(self):
        for name in ("note.txt", "d.bmp", "ghost.png", "..%2Fpets-1%2Fa.png", "%2e%2e", "a.png%00"):
            self.assertEqual(self.client.get(f"{self.base}/image/{name}").status_code in (404, 400), True, name)

    def test_the_size_follows_the_exif_rotation(self):
        from PIL import Image
        img = Image.new("RGB", (200, 100), (10, 10, 10))
        exif = img.getexif()
        exif[274] = 6                                       # rotated: shown as 100 x 200
        img.save(os.path.join(self.datasets, INSTANCE, "turned.jpg"), exif=exif)
        data = self.load("turned.jpg")
        self.assertEqual((data["width"], data["height"]), (100, 200))


class SaveTests(EditorBase):
    def test_detection_saves_boxes_and_a_polygon_becomes_its_box(self):
        res = self.save("a.png", bboxes=[[32, 24, 160, 120, "dog"]], polygons=[[[[10, 10], [100, 10], [100, 90]], "cat"]])
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual((res.json()["annotated"], res.json()["total"]), (1, 3))
        with open(os.path.join(self.labels, "a.txt")) as f:
            lines = f.read().splitlines()
        self.assertEqual([len(l.split()) for l in lines], [5, 5])
        data = self.load("a.png")
        self.assertEqual((data["width"], data["height"]), (320, 240))
        self.assertEqual(data["bboxes"], [[32, 24, 160, 120, "dog"], [10, 10, 100, 90, "cat"]])
        self.assertEqual(data["polygons"], [])

    def test_segmentation_keeps_polygons_a_box_becomes_four_points_and_detection_is_untouched(self):
        from utils import workspace_config as wcfg
        wcfg.add_task("pets", "segmentation", ["cat", "dog"])
        seg = {**H, "X-Jelibox-Task": "segmentation"}
        body = {"bboxes": [[32, 24, 160, 120, "dog"]], "polygons": [[[[10, 10], [100, 10], [100, 90]], "cat"]]}
        self.assertEqual(self.client.put(f"{self.base}/annotations/a.png", json=body, headers=seg).status_code, 200)
        data = self.client.get(f"{self.base}/annotations/a.png", headers=seg).json()
        self.assertEqual(data["bboxes"], [])
        self.assertEqual(data["polygons"], [[[[32, 24], [160, 24], [160, 120], [32, 120]], "dog"],
                                            [[[10, 10], [100, 10], [100, 90]], "cat"]])
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "annotations", "segmentation", "pets", "a.txt")))
        self.assertFalse(os.path.exists(os.path.join(self.labels, "a.txt")))
        self.assertEqual(self.client.get(self.base, headers=seg).json()["task"], "segmentation")

    def test_a_task_the_workspace_does_not_have_is_refused(self):
        res = self.client.get(self.base, headers={"X-Jelibox-Task": "segmentation"})
        self.assertEqual(res.status_code, 400)
        self.assertIn("Copy it to this task", res.json()["error"])
        self.assertIn("Copy it to this task", self.client.get(self.base, headers={"X-Jelibox-Task": "pose"}).json()["error"])
        self.assertIn("Unknown task", self.client.get(self.base, headers={"X-Jelibox-Task": "depth"}).json()["error"])

    def test_boxes_only_make_detection_lines(self):
        self.save("a.png", bboxes=[[0, 0, 160, 120, "cat"]])
        with open(os.path.join(self.labels, "a.txt")) as f:
            self.assertEqual(f.read(), "0 0.250000 0.250000 0.500000 0.500000")

    def test_an_empty_save_marks_the_picture_as_done(self):
        self.save("b.png")
        self.assertEqual(self.client.get(self.base).json()["annotated"], ["b.png"])
        self.assertEqual(open(os.path.join(self.labels, "b.txt")).read(), "")

    def test_values_are_checked_before_anything_is_written(self):
        bad = [
            {"bboxes": [[1, 2, 3, 4, "bird"]]},                                 # unknown class
            {"bboxes": [[1, 2, 3, "dog"]]},                                     # wrong length
            {"bboxes": [["x", 2, 30, 40, "dog"]]},
            {"bboxes": [[1, 2, float("nan"), 40, "dog"]]},
            {"bboxes": "nope"},
            {"polygons": [[[[1, 1], [2, 2]], "dog"]]},                          # two points
            {"polygons": [[[[1, 1], [2, 2], ["a", 3]], "dog"]]},
            {"polygons": [[[[1, 1], [2, 2], [3, 3]], "bird"]]},
            {"bboxes": [[1, 1, 9, 9, "dog"]] * 5001},
        ]
        for body in bad:
            res = self.client.put(f"{self.base}/annotations/a.png", content=__import__("json").dumps(body).replace("NaN", "null"),
                                  headers={**H, "Content-Type": "application/json"})
            self.assertEqual(res.status_code, 400, body if len(str(body)) < 200 else "many")
        self.assertEqual(os.listdir(self.labels), [])

    def test_boxes_are_kept_inside_the_picture_and_the_corners_sorted(self):
        self.save("a.png", bboxes=[[400, 300, -20, -10, "dog"], [10, 10, 10.2, 90, "cat"]])
        self.assertEqual(self.load("a.png")["bboxes"], [[0, 0, 320, 240, "dog"]])     # the 0.2 px sliver is dropped

    def test_unknown_picture_is_a_404(self):
        self.assertEqual(self.save("ghost.png").status_code, 404)
        self.assertEqual(self.client.get(f"{self.base}/annotations/ghost.png").status_code, 404)

    def test_changes_need_the_header(self):
        res = self.client.put(f"{self.base}/annotations/a.png", json={"bboxes": [], "polygons": []})
        self.assertEqual(res.status_code, 403)

    def test_a_damaged_label_is_reported_not_a_crash(self):
        os.makedirs(self.labels, exist_ok=True)
        with open(os.path.join(self.labels, "a.txt"), "wb") as f:
            f.write(b"\xff\xfe\x00garbage")
        res = self.client.get(f"{self.base}/annotations/a.png")
        self.assertEqual(res.status_code, 400)
        self.assertIn("damaged", res.json()["error"])


class ConflictTests(EditorBase):
    def test_a_stale_version_is_refused_and_force_overrides(self):
        first = self.load("a.png")
        self.assertEqual(first["version"], "0")
        mine = self.save("a.png", bboxes=[[1, 1, 50, 50, "cat"]], version=first["version"])
        self.assertEqual(mine.status_code, 200)
        other = self.save("a.png", bboxes=[[60, 60, 120, 120, "dog"]], version=first["version"])     # still the old one
        self.assertEqual(other.status_code, 409)
        self.assertTrue(other.json()["conflict"])
        self.assertEqual(self.load("a.png")["bboxes"], [[1, 1, 50, 50, "cat"]])
        forced = self.save("a.png", bboxes=[[60, 60, 120, 120, "dog"]], version=first["version"], force=True)
        self.assertEqual(forced.status_code, 200)
        self.assertEqual(self.load("a.png")["bboxes"], [[60, 60, 120, 120, "dog"]])

    def test_the_new_version_is_the_one_to_send_next(self):
        v1 = self.save("a.png", bboxes=[[1, 1, 50, 50, "cat"]], version="0").json()["version"]
        self.assertEqual(self.load("a.png")["version"], v1)
        self.assertEqual(self.save("a.png", bboxes=[], version=v1).status_code, 200)


class ZeroFillTests(EditorBase):
    def test_regions_are_burned_into_the_picture_file(self):
        from PIL import Image
        res = self.save("a.png", masks=[[[20, 20], [120, 20], [120, 100], [20, 100]]])
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json()["masks"], 1)
        with Image.open(os.path.join(self.datasets, INSTANCE, "a.png")) as im:
            self.assertEqual(im.getpixel((60, 60)), (0, 0, 0))
            self.assertEqual(im.getpixel((200, 200)), (200, 200, 200))

    def test_a_region_needs_three_points(self):
        self.assertEqual(self.save("a.png", masks=[[[1, 1], [5, 5]]]).status_code, 400)
        self.assertEqual(self.save("a.png", masks="x").status_code, 400)

    def test_a_jpeg_stays_a_jpeg(self):
        self.assertEqual(self.save("c.jpg", masks=[[[0, 0], [50, 0], [50, 50]]]).status_code, 200)
        with open(os.path.join(self.datasets, INSTANCE, "c.jpg"), "rb") as f:
            self.assertEqual(f.read(3), b"\xff\xd8\xff")


class DeleteImageTests(EditorBase):
    def test_removes_the_picture_and_its_annotation_files(self):
        self.save("a.png", bboxes=[[1, 1, 50, 50, "cat"]])
        res = self.client.delete(f"{self.base}/images/a.png", headers=H)
        self.assertEqual(res.json()["images"], ["b.png", "c.jpg"])
        self.assertEqual(res.json()["annotated"], [])
        self.assertFalse(os.path.exists(os.path.join(self.datasets, INSTANCE, "a.png")))
        self.assertFalse(os.path.exists(os.path.join(self.labels, "a.txt")))
        self.assertTrue(os.path.exists(os.path.join(self.datasets, INSTANCE, "note.txt")))     # not ours: untouched

    def test_needs_the_header_and_a_listed_name(self):
        self.assertEqual(self.client.delete(f"{self.base}/images/a.png").status_code, 403)
        self.assertEqual(self.client.delete(f"{self.base}/images/note.txt", headers=H).status_code, 404)
        self.assertTrue(os.path.exists(os.path.join(self.datasets, INSTANCE, "note.txt")))


class ClassTests(EditorBase):
    def test_add_and_list(self):
        res = self.client.post(f"{self.base}/classes", json={"name": "bird"}, headers=H)
        self.assertEqual([c["name"] for c in res.json()["classes"]], ["cat", "dog", "bird"])
        self.assertEqual([c["name"] for c in self.client.get(f"{self.base}/classes").json()["classes"]],
                         ["cat", "dog", "bird"])

    def test_bad_names_are_refused(self):
        for name in ("", "a b", "dog", "x" * 33, "a/b", None):
            res = self.client.post(f"{self.base}/classes", json={"name": name}, headers=H)
            self.assertEqual(res.status_code, 400, repr(name))

    def test_deleting_a_class_rewrites_every_picture(self):
        self.save("a.png", bboxes=[[1, 1, 50, 50, "cat"], [60, 60, 120, 120, "dog"]])
        self.save("b.png", bboxes=[[5, 5, 90, 90, "cat"]])
        res = self.client.delete(f"{self.base}/classes/cat", headers=H)
        self.assertEqual([c["name"] for c in res.json()["classes"]], ["dog"])
        self.assertEqual(self.load("a.png")["bboxes"], [[60, 60, 120, 120, "dog"]])
        self.assertEqual(self.load("b.png")["bboxes"], [])
        with open(os.path.join(self.labels, "a.txt")) as f:
            self.assertTrue(f.read().startswith("0 "))                          # dog moved from index 1 to 0

    def test_the_last_class_stays(self):
        self.client.delete(f"{self.base}/classes/cat", headers=H)
        res = self.client.delete(f"{self.base}/classes/dog", headers=H)
        self.assertEqual(res.status_code, 400)
        self.assertEqual(self.client.delete(f"{self.base}/classes/ghost", headers=H).status_code, 400)

    def test_needs_the_header(self):
        self.assertEqual(self.client.post(f"{self.base}/classes", json={"name": "bird"}).status_code, 403)
        self.assertEqual(self.client.delete(f"{self.base}/classes/cat").status_code, 403)

    def test_saving_a_deleted_class_is_refused_with_a_hint(self):
        self.client.delete(f"{self.base}/classes/cat", headers=H)
        res = self.save("a.png", bboxes=[[1, 1, 50, 50, "cat"]])
        self.assertEqual(res.status_code, 400)
        self.assertIn("Unknown class", res.json()["error"])


class TaskTests(EditorBase):
    def test_the_tasks_and_the_workspaces_that_have_them_are_listed(self):
        tasks = self.client.get("/api/tasks").json()["tasks"]
        self.assertEqual([(t["id"], t["ready"]) for t in tasks],
                         [("detection", True), ("segmentation", True), ("pose", True), ("classification", True)])
        rows = self.client.get("/api/workspaces").json()["workspaces"]
        self.assertEqual([(r["name"], r["tasks"]) for r in rows], [("pets", ["detection"])])

    def test_copy_to_a_task_converts_the_boxes_and_keeps_the_classes(self):
        self.save("a.png", bboxes=[[32, 24, 160, 120, "dog"]])
        res = self.client.post("/api/workspaces/pets/tasks", json={"task": "segmentation"}, headers=H)
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual((res.json()["labels"], res.json()["classes"]), (1, ["cat", "dog"]))
        seg = {**H, "X-Jelibox-Task": "segmentation"}
        data = self.client.get(f"{self.base}/annotations/a.png", headers=seg).json()
        self.assertEqual(data["polygons"], [[[[32, 24], [160, 24], [160, 120], [32, 120]], "dog"]])
        self.assertEqual(self.client.post("/api/workspaces/pets/tasks", json={"task": "segmentation"}, headers=H).status_code, 400)
        pose = self.client.post("/api/workspaces/pets/tasks", json={"task": "pose"}, headers=H)
        self.assertEqual((pose.status_code, pose.json()["labels"]), (200, 0), "boxes alone are no pose: it starts empty")
        self.assertEqual(self.client.post("/api/workspaces/ghost/tasks", json={"task": "segmentation"}, headers=H).status_code, 400)

    def test_every_task_has_its_own_label_assistant_mode(self):
        seg = {**H, "X-Jelibox-Task": "segmentation"}
        self.client.put("/api/mode", json={"mode": "sam2_dynamic"}, headers=seg)
        self.assertEqual(self.client.get("/api/mode", headers=seg).json()["mode"], "sam2_dynamic")
        self.assertEqual(self.client.get("/api/mode").json()["mode"], "yolo_world")

    def test_claude_addresses_a_task_in_the_dataset_name(self):
        from utils.web.editing import Workspace
        ws = Workspace(self.tmp, INSTANCE + "@detection")
        self.assertEqual((ws.instance, ws.task), (INSTANCE, "detection"))


class LabelFormatTests(unittest.TestCase):
    def test_task_lines_parse_back_and_convert_between_tasks(self):
        from utils import annotation_io as aio
        boxes, polys = [[-10, 20, 160, 400, "cat"]], [[[(32.0, 24.0), (160.0, 24.0), (96.0, 120.0)], "dog"]]
        det = aio.task_lines("detection", boxes, polys, ["cat", "dog"], 320, 240)
        self.assertEqual(det, ["0 0.250000 0.541667 0.500000 0.916667",          # the corners clamped first
                               "1 0.300000 0.300000 0.400000 0.400000"])        # the polygon's box
        seg = aio.task_lines("segmentation", boxes, polys, ["cat", "dog"], 320, 240)
        self.assertEqual([len(l.split()) for l in seg], [9, 7])
        self.assertEqual(aio.parse_yolo("\n".join(seg), ["cat", "dog"], 320, 240)[1][1],
                         [[[32.0, 24.0], [160.0, 24.0], [96.0, 120.0]], "dog"])
        self.assertEqual(aio.convert_label_text(seg[1], "detection"), det[1])
        self.assertEqual(aio.convert_label_text("1 0.5 0.5 0.2 0.4", "segmentation"),
                         "1 0.400000 0.300000 0.600000 0.300000 0.600000 0.700000 0.400000 0.700000")
        self.assertEqual(aio.parse_yolo("9 0.5 0.5 0.1 0.1\nx y\n0 0.5 0.5 0.1", ["cat"], 100, 100), ([], []))

if __name__ == "__main__":
    unittest.main()
