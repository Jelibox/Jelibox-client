"""Add Workspace and delete through the web API: folder browser, uploads, zip files, import jobs, deletes."""
import io
import os
import time
import unittest
import zipfile

from tests.unit.test_archive_support import make_rar_parts, rar_readable
from tests.unit.test_web_app import H, TestClient, WebBase


def importing_module():
    from utils.web import importing
    return importing


def png_bytes(color=(40, 90, 150), size=(64, 48)):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def write_yolo_dataset(folder, count=3):
    os.makedirs(folder, exist_ok=True)
    for i in range(1, count + 1):
        with open(os.path.join(folder, f"img{i}.png"), "wb") as f:
            f.write(png_bytes((i * 40, 90, 150)))
        with open(os.path.join(folder, f"img{i}.txt"), "w") as f:
            f.write("0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
    with open(os.path.join(folder, "classes.txt"), "w") as f:
        f.write("cat\ndog\n")


class FlowBase(WebBase):
    def setUp(self):
        super().setUp()
        self.signed_in()

    def post(self, path, body=None, client=None):
        return (client or self.client).post(path, json=body or {}, headers=H)

    def finish(self, job, client=None):
        """Wait for a job (started with a 202 answer) and return its final state."""
        job = job.json() if hasattr(job, "json") else job
        for _ in range(200):
            data = (client or self.client).get(f"/api/jobs/{job['id']}").json()
            if data["state"] != "running":
                return data
            time.sleep(0.05)
        self.fail("the job did not end")

    def source(self, name="source"):
        folder = os.path.join(self.tmp, name)
        write_yolo_dataset(folder)
        return folder

    def upload(self, files, client=None):
        client = client or self.client
        upload_id = client.post("/api/uploads", json={}, headers=H).json()["id"]
        for rel, data in files.items():
            res = client.put(f"/api/uploads/{upload_id}/file", params={"path": rel}, content=data,
                             headers={**H, "Content-Type": "application/octet-stream"})
            self.assertEqual(res.status_code, 200, rel)
        return upload_id


class ImportSplitTests(FlowBase):
    def tags(self, name):
        from utils import split_tags
        return split_tags.Tags(os.path.join(self.tmp, "annotations", "splits", name + ".json")).get()

    def test_every_picture_gets_a_split_even_when_the_page_sends_none(self):
        job = self.finish(self.post("/api/import", {"name": "plain", "folder": self.source()}))
        self.assertEqual(job["state"], "done", job)
        self.assertEqual(len(self.tags("plain")), 3)                         # the default: 70 / 20 / 10 in order
        self.assertEqual(job["result"]["split_tags"], {"train": 2, "valid": 1, "test": 0})

    def test_the_shares_of_the_dialog_are_used(self):
        job = self.finish(self.post("/api/import", {"name": "shares", "folder": self.source(), "split": {"train": 34, "valid": 33, "mix": False}}))
        self.assertEqual(job["result"]["split_tags"], {"train": 1, "valid": 1, "test": 1})

    def test_wrong_shares_are_refused_before_anything_is_added(self):
        for split in ({"train": 80, "valid": 40}, {"train": "many"}, {"train": -5}):
            res = self.post("/api/import", {"name": "bad", "folder": self.source(), "split": split})
            self.assertEqual(res.status_code, 400, split)
        self.assertEqual(self.client.get("/api/workspaces").json()["workspaces"], [])


class FolderBrowserTests(FlowBase):
    def test_lists_folders_with_their_parent(self):
        for name in ("beta", "Alpha", ".hidden"):
            os.makedirs(os.path.join(self.tmp, "browse", name))
        with open(os.path.join(self.tmp, "browse", "file.txt"), "w") as f:
            f.write("x")
        data = self.client.get("/api/folders", params={"path": os.path.join(self.tmp, "browse")}).json()
        self.assertEqual(data["folders"], ["Alpha", "beta"])
        self.assertEqual(os.path.normcase(data["parent"]), os.path.normcase(self.tmp))

    def test_no_path_gives_the_start_places_and_a_bad_path_an_error(self):
        data = self.client.get("/api/folders").json()
        self.assertTrue(data["roots"])
        self.assertEqual(self.client.get("/api/folders", params={"path": os.path.join(self.tmp, "nope")}).status_code, 400)

    def test_needs_a_session(self):
        self.post("/api/logout")
        self.assertEqual(self.client.get("/api/folders").status_code, 401)


class ScanTests(FlowBase):
    def test_a_server_folder_is_summarised_like_the_desktop_dialog(self):
        data = self.post("/api/scan", {"folder": self.source()}).json()
        self.assertEqual((data["images"], data["format"], data["annotation_files"]), (3, "yolo", 3))
        self.assertEqual(data["classes"], {"cat": 3, "dog": 3})
        self.assertFalse(data["yolo_unnamed"])

    def test_unreadable_or_empty_folders_are_explained(self):
        os.makedirs(os.path.join(self.tmp, "empty"))
        self.assertIn("No images", self.post("/api/scan", {"folder": os.path.join(self.tmp, "empty")}).json()["error"])
        self.assertIn("does not exist", self.post("/api/scan", {"folder": os.path.join(self.tmp, "x")}).json()["error"])
        self.assertEqual(self.post("/api/scan", {}).status_code, 400)

    def test_mixed_annotation_formats_are_refused(self):
        folder = self.source()
        with open(os.path.join(folder, "img1.xml"), "w") as f:
            f.write("<annotation/>")
        self.assertIn("more than one annotation format", self.post("/api/scan", {"folder": folder}).json()["error"])

    def test_an_existing_workspace_keeps_its_classes_and_lists_what_it_would_skip(self):
        self.finish(self.post("/api/import", {"name": "pets", "folder": self.source("one")}))
        other = self.source("two")
        with open(os.path.join(other, "classes.txt"), "w") as f:
            f.write("cat\nbird\n")
        data = self.post("/api/scan", {"folder": other, "workspace": "pets"}).json()
        self.assertEqual(data["locked_classes"], ["cat", "dog"])
        self.assertEqual(data["skipped_classes"], ["bird"])


class ImportTests(FlowBase):
    def test_import_from_a_server_folder_makes_the_workspace(self):
        start = self.post("/api/import", {"name": "pets", "folder": self.source(), "classes": ["cat", "dog"]})
        self.assertEqual(start.status_code, 202)
        job = self.finish(start)
        self.assertEqual(job["state"], "done", job.get("error"))
        self.assertEqual((job["result"]["instance_name"], job["result"]["image_count"], job["result"]["annotated_count"]),
                         ("pets-1", 3, 3))
        self.assertEqual(sorted(os.listdir(os.path.join(self.datasets, "pets-1"))), ["img1.png", "img2.png", "img3.png"])
        rows = self.client.get("/api/workspaces").json()["workspaces"]
        self.assertEqual([(w["name"], [i["name"] for i in w["instances"]]) for w in rows], [("pets", ["pets-1"])])

    def test_a_second_import_adds_an_instance_to_the_workspace(self):
        self.finish(self.post("/api/import", {"name": "pets", "folder": self.source("one")}))
        job = self.finish(self.post("/api/import", {"workspace": "pets", "folder": self.source("two"), "prefix": "b-"}))
        self.assertEqual(job["result"]["instance_name"], "pets-2")
        self.assertEqual(sorted(os.listdir(os.path.join(self.datasets, "pets-2"))), ["b-1.png", "b-2.png", "b-3.png"])

    def test_bad_input_is_refused_before_anything_starts(self):
        folder = self.source()
        cases = [({"name": "", "folder": folder}, "name"), ({"name": "a b", "folder": folder}, "letters"),
                 ({"name": "pets-3", "folder": folder}, "suffix"), ({"name": "pets"}, "folder"),
                 ({"name": "pets", "folder": folder, "prefix": "bad prefix!"}, "Prefix"),
                 ({"workspace": "ghost", "folder": folder}, "does not exist"),
                 ({"name": "pets", "folder": folder, "classes": ["x" * 40]}, "too long")]
        for body, word in cases:
            res = self.post("/api/import", body)
            self.assertEqual(res.status_code, 400, body)
            self.assertIn(word.lower(), res.json()["error"].lower(), body)
        self.assertEqual(os.listdir(self.datasets), [])

    def test_a_folder_inside_datasetsinput_is_refused_by_the_importer(self):
        inside = os.path.join(self.datasets, "already-1")
        write_yolo_dataset(inside)
        job = self.finish(self.post("/api/import", {"name": "again", "folder": inside}))
        self.assertEqual(job["state"], "error")
        self.assertIn("already inside", job["error"])

    def test_needs_a_session_and_the_header(self):
        self.assertEqual(self.client.post("/api/import", json={}).status_code, 403)
        self.post("/api/logout")
        self.assertEqual(self.post("/api/import", {}).status_code, 401)
        self.assertEqual(self.client.get("/api/jobs/abc").status_code, 401)

    def test_unknown_job(self):
        self.assertEqual(self.client.get("/api/jobs/doesnotexist").status_code, 404)


class UploadTests(FlowBase):
    def test_upload_scan_import_and_the_staging_folder_is_removed(self):
        files = {f"set/img{i}.png": png_bytes((i * 50, 20, 20)) for i in (1, 2)}
        files["set/classes.txt"] = b"cat\n"
        files["set/img1.txt"] = b"0 0.5 0.5 0.4 0.4\n"
        upload_id = self.upload(files)
        scanned = self.post("/api/scan", {"upload_id": upload_id}).json()
        self.assertEqual((scanned["images"], scanned["format"], scanned["classes"]), (2, "yolo", {"cat": 1}))
        job = self.finish(self.post("/api/import", {"name": "up", "upload_id": upload_id, "classes": ["cat"]}))
        self.assertEqual(job["state"], "done", job.get("error"))
        self.assertEqual(job["result"]["annotated_count"], 1)
        self.assertEqual(sorted(os.listdir(os.path.join(self.datasets, "up-1"))), ["img1.png", "img2.png"])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "temp", "uploads", upload_id)))

    def test_a_zip_file_is_unpacked_and_unsafe_names_inside_it_are_skipped(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("data/a.png", png_bytes())
            z.writestr("data/b.png", png_bytes((9, 9, 9)))
            z.writestr("../../escape.png", png_bytes())
            z.writestr("/abs.png", png_bytes())              # a leading slash is just dropped: it lands inside
        upload_id = self.upload({"dataset.zip": buf.getvalue()})
        scanned = self.post("/api/scan", {"upload_id": upload_id}).json()
        self.assertEqual(scanned["images"], 3)                 # a, b and abs: the ".." entry was skipped
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "temp", "escape.png")))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "escape.png")))

    def test_a_split_rar_for_the_pictures_and_a_rar_for_the_labels_are_unpacked(self):
        if not rar_readable():
            self.skipTest("needs the rar program and a 7-Zip program that reads rar (py7zz)")
        staging = os.path.join(self.tmp, "rars")
        pictures = {f"pics/img{i}.png": png_bytes((i * 40, 90, 150), (200, 150)) + os.urandom(3000) for i in (1, 2, 3)}
        parts = make_rar_parts(pictures, os.path.join(staging, "deep", "folder"), "fire")
        self.assertGreater(len(parts), 1)
        labels = {f"labels/img{i}.txt": b"0 0.5 0.5 0.2 0.2\n" for i in (1, 2, 3)}
        labels["classes.txt"] = b"cat\ndog\n"
        make_rar_parts(labels, staging, "annotations", volume="500k")
        files = {os.path.relpath(os.path.join(d, f), staging).replace(os.sep, "/"): open(os.path.join(d, f), "rb").read()
                 for d, _dirs, names in os.walk(staging) for f in names}
        upload_id = self.upload(files)
        scanned = self.post("/api/scan", {"upload_id": upload_id}).json()
        self.assertEqual((scanned["images"], scanned["format"], scanned["classes"]), (3, "yolo", {"cat": 3}))
        folder = os.path.join(self.tmp, "temp", "uploads", upload_id)
        left = [f for _d, _dirs, names in os.walk(folder) for f in names if f.endswith(".rar")]
        self.assertEqual(left, [], "the archives are removed once unpacked")

    def test_a_split_archive_with_a_missing_part_is_reported(self):
        upload_id = self.upload({"fire.part1.rar": b"x", "fire.part3.rar": b"x", "img1.png": png_bytes()})
        res = self.post("/api/scan", {"upload_id": upload_id})
        self.assertEqual(res.status_code, 400)
        self.assertIn("part 2", res.json()["error"])

    def checkpoint_zip(self):
        """The zip a browser gets from Download checkpoint (a model folder), made the same way."""
        import io
        import zipfile
        from utils import model_bundle, run_state
        models = os.path.join(self.tmp, "scratch_models", "old")
        run = os.path.join(models, "yolo_run")
        run_state.write(run, status="paused", epoch=3, epochs=8, classes=["cat", "dog"], imgsz=320, batch=8,
                        split={"val": ["img3.png"], "test": []}, dataset={"pictures": 3, "annotations": 6})
        os.makedirs(os.path.join(run, "train_run", "weights"), exist_ok=True)
        for rel in ("resume_point.pt", "train_run/weights/best.pt"):
            with open(os.path.join(run, *rel.split("/")), "wb") as f:
                f.write(b"weights")
        folder = model_bundle.build(models, "old", os.path.join(self.tmp, "carry"))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for d, _x, files in os.walk(folder):
                for f in files:
                    z.write(os.path.join(d, f), os.path.join("old-checkpoint", os.path.relpath(os.path.join(d, f), folder)))
        return buf.getvalue()

    def test_a_checkpoint_zip_uploaded_with_the_dataset_goes_to_the_models_folder(self):
        import zipfile, io
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as z:
            for i in (1, 2, 3):
                z.writestr(f"d/img{i}.png", png_bytes((i * 40, 90, 150)))
                z.writestr(f"d/img{i}.txt", "0 0.5 0.5 0.2 0.2\n")
            z.writestr("d/classes.txt", "cat\ndog\n")
        upload_id = self.upload({"dataset.zip": data.getvalue(), "pets-checkpoint.zip": self.checkpoint_zip()})
        scanned = self.post("/api/scan", {"upload_id": upload_id, "name": "up"}).json()
        self.assertEqual((scanned["images"], scanned["model"]["epoch"], scanned["model"]["epochs"]), (3, 3, 8))
        job = self.finish(self.post("/api/import", {"name": "up", "upload_id": upload_id, "classes": ["cat", "dog"]}))
        self.assertEqual(job["state"], "done", job.get("error"))
        self.assertEqual(job["result"]["model"]["epoch"], 3)
        run = os.path.join(self.tmp, "models", "up", "detection", "yolo_run")
        self.assertTrue(os.path.isfile(os.path.join(run, "resume_point.pt")))
        self.assertEqual(sorted(os.listdir(os.path.join(self.datasets, "up-1"))),
                         ["img1.png", "img2.png", "img3.png"], "only the pictures are in the dataset")

    def test_a_checkpoint_alone_needs_an_existing_workspace(self):
        upload_id = self.upload({"pets-checkpoint.zip": self.checkpoint_zip()})
        res = self.post("/api/scan", {"upload_id": upload_id, "name": "brandnew"}).json()
        self.assertIn("no pictures", res["error"])
        source = self.source()
        job = self.finish(self.post("/api/import", {"name": "up", "folder": source, "classes": ["cat", "dog"]}))
        self.assertEqual(job["state"], "done", job.get("error"))
        upload_id = self.upload({"pets-checkpoint.zip": self.checkpoint_zip()})
        scanned = self.post("/api/scan", {"upload_id": upload_id, "workspace": "up"}).json()
        self.assertEqual((scanned["error"], scanned["images"], scanned["model"]["epoch"]), (None, 0, 3))
        job = self.finish(self.post("/api/import", {"workspace": "up", "upload_id": upload_id}))
        self.assertEqual(job["state"], "done", job.get("error"))
        self.assertEqual((job["result"]["image_count"], job["result"]["instance_name"]), (0, None))
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "models", "up", "detection", "yolo_run", "resume_point.pt")))

    def a_zip_of_a_dataset(self):
        import io
        import zipfile
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as z:
            for i in (1, 2, 3):
                z.writestr(f"d/img{i}.png", png_bytes((i * 40, 90, 150)))
                z.writestr(f"d/img{i}.txt", "0 0.5 0.5 0.2 0.2\n")
            z.writestr("d/classes.txt", "cat\ndog\n")
        return data.getvalue()

    def test_scan_as_a_job_answers_at_once_and_ends_with_the_same_summary(self):
        from unittest import mock
        from utils import archive_support
        real = archive_support._unzip

        def slow(path, target):
            time.sleep(0.6)                                  # a big zip: far longer than a tunnel waits for an answer
            return real(path, target)
        upload_id = self.upload({"dataset.zip": self.a_zip_of_a_dataset()})
        with mock.patch.object(archive_support, "_unzip", slow):
            began = time.time()
            started = self.post("/api/scan/start", {"upload_id": upload_id})
            self.assertEqual(started.status_code, 202)
            self.assertLess(time.time() - began, 0.5, "the request must not wait for the unpacking")
            job = self.finish(started)
        self.assertEqual(job["state"], "done", job.get("error"))
        summary = job["result"]
        self.assertEqual((summary["images"], summary["format"], summary["classes"]), (3, "yolo", {"cat": 3}))
        sync = self.post("/api/scan", {"upload_id": upload_id}).json()
        self.assertEqual(sync["images"], 3, "the same upload read again (its zip is unpacked and gone)")

    def test_scan_as_a_job_reports_what_it_cannot_use_and_wrong_ids(self):
        upload_id = self.upload({"notes.txt": b"nothing here"})
        job = self.finish(self.post("/api/scan/start", {"upload_id": upload_id}))
        self.assertEqual(job["state"], "done")
        self.assertIn("No images or videos", job["result"]["error"])
        self.assertEqual(self.post("/api/scan/start", {"upload_id": "0123456789abcdef"}).status_code, 400)
        self.assertEqual(self.post("/api/scan/start", {}).status_code, 400)
        self.assertEqual(self.client.post("/api/scan/start", json={}).status_code, 403)

    def test_the_scan_job_reports_counts_and_stops_when_asked(self):
        from unittest import mock
        from utils.web import importing
        seen = []

        def slow(folder, workspace=None, progress=None, extra_folders=(), task=None):
            for i in range(1, 101):
                progress(i, 100, "Reading the annotations")
                seen.append(i)
                time.sleep(0.03)
            return {"error": None, "images": 1}
        upload_id = self.upload({"a.png": b"x"})
        with mock.patch.object(importing, "summarize", slow):
            started = self.post("/api/scan/start", {"upload_id": upload_id})
            time.sleep(0.4)
            now = self.client.get(f"/api/jobs/{started.json()['id']}").json()
            self.assertEqual((now["state"], now["total"], now["text"]), ("running", 100, "Reading the annotations"))
            self.assertGreater(now["done"], 0)
            self.assertEqual(self.post(f"/api/jobs/{started.json()['id']}/cancel").status_code, 200)
            job = self.finish(started)
        self.assertEqual(job["state"], "cancelled")
        self.assertLess(len(seen), 100, "it stopped instead of reading everything")

    def server_folder_with_zips(self):
        folder = os.path.join(self.tmp, "zips")
        os.makedirs(folder)
        with zipfile.ZipFile(os.path.join(folder, "pics.zip"), "w") as z:
            for i in (1, 2):
                z.writestr(f"pics/img{i}.png", png_bytes((i * 40, 90, 150)))
        with zipfile.ZipFile(os.path.join(folder, "labels.zip"), "w") as z:
            z.writestr("labels/classes.txt", "cat\ndog\n")
            for i in (1, 2):
                z.writestr(f"labels/img{i}.txt", "0 0.5 0.5 0.2 0.2\n")
        return folder

    def test_a_folder_on_the_server_with_archives_is_unpacked_and_left_alone(self):
        folder = self.server_folder_with_zips()
        started = self.post("/api/scan/start", {"folder": folder, "workspace": "zipws"})
        job = self.finish(started)
        self.assertEqual(job["state"], "done", job)
        self.assertEqual((job["result"]["images"], job["result"]["classes"]), (2, {"cat": 2}))
        self.assertEqual(sorted(os.listdir(folder)), ["labels.zip", "pics.zip"], "the chosen folder is never changed")
        imp = self.post("/api/import", {"folder": folder, "name": "zipws"})
        done = self.finish(imp)
        self.assertEqual(done["state"], "done", done)
        self.assertEqual(done["result"]["image_count"], 2)
        self.assertEqual(sorted(os.listdir(folder)), ["labels.zip", "pics.zip"])
        archives = os.path.join(self.tmp, "temp", "archives")
        self.assertEqual(os.listdir(archives) if os.path.isdir(archives) else [], [], "the unpacked copy is removed after the import")

    def test_the_import_can_reduce_the_pictures_and_a_wrong_choice_is_refused(self):
        from PIL import Image
        folder = self.source("big")
        for i in (1, 2, 3):
            Image.new("RGB", (400, 200), (i * 40, 90, 150)).save(os.path.join(folder, f"img{i}.png"))
        refused = self.post("/api/import", {"name": "small", "folder": folder, "shrink": {"max_side": 5}})
        self.assertEqual(refused.status_code, 400)
        self.assertIn("longest side", refused.json()["error"])
        done = self.finish(self.post("/api/import", {"name": "small", "folder": folder, "shrink": {"max_side": 100, "quality": 80}}))
        self.assertEqual(done["state"], "done", done)
        self.assertEqual(done["result"]["shrink"]["resized"], 3)
        with Image.open(os.path.join(self.tmp, "datasetsInput", done["result"]["instance_name"], "img1.png")) as img:
            self.assertEqual(img.size, (100, 50))

    def test_the_archives_can_be_unpacked_somewhere_else(self):
        from unittest import mock
        elsewhere = os.path.join(self.tmp, "elsewhere")
        folder = self.server_folder_with_zips()
        seen = []
        real = importing_module().unpack_all

        def spy(folder_, dest=None, **kw):
            seen.append(dest)
            return real(folder_, dest=dest, **kw)
        with mock.patch.dict(os.environ, {"JELIBOX_UNPACK_DIR": elsewhere}):
            from utils.web.app import create_app
            client = TestClient(create_app(os.path.join(self.tmp, "configs", "_users.json"), base_dir=self.tmp))
            self.assertEqual(client.post("/api/login", json={"username": "admin", "password": "adminpass1"}, headers=H).status_code, 200)
            with mock.patch("utils.web.importing.unpack_all", spy):
                job = client.post("/api/scan/start", json={"folder": folder}, headers=H).json()
                for _ in range(200):
                    state = client.get(f"/api/jobs/{job['id']}").json()
                    if state["state"] != "running":
                        break
                    time.sleep(0.05)
        self.assertEqual(state["state"], "done", state)
        self.assertTrue(seen and seen[0].startswith(elsewhere), seen)

    def test_the_import_reuses_the_unpacking_of_the_scan(self):
        from utils import archive_support
        from unittest import mock
        folder = self.server_folder_with_zips()
        real = archive_support.unpack_all
        calls = []

        def counting(*a, **k):
            calls.append(1)
            return real(*a, **k)
        with mock.patch("utils.web.importing.unpack_all", counting):
            self.finish(self.post("/api/scan/start", {"folder": folder, "workspace": "zipws2"}))
            self.finish(self.post("/api/import", {"folder": folder, "name": "zipws2"}))
        self.assertEqual(len(calls), 1)

    def test_a_broken_zip_ends_the_scan_job_with_its_message(self):
        upload_id = self.upload({"bad.zip": b"this is not a zip"})
        job = self.finish(self.post("/api/scan/start", {"upload_id": upload_id}))
        self.assertEqual(job["state"], "error")
        self.assertIn("not a valid zip", job["error"])

    def test_two_scans_of_one_upload_unpack_it_only_once(self):
        from unittest import mock
        from utils import archive_support
        real = archive_support._unzip
        calls = []

        def slow(path, target):
            calls.append(path)
            time.sleep(0.5)
            return real(path, target)
        upload_id = self.upload({"dataset.zip": self.a_zip_of_a_dataset()})
        with mock.patch.object(archive_support, "_unzip", slow):
            first = self.post("/api/scan/start", {"upload_id": upload_id})
            second = self.post("/api/scan/start", {"upload_id": upload_id})      # a retry after a cut connection
            a, b = self.finish(first), self.finish(second)
        self.assertEqual(len(calls), 1)
        self.assertEqual((a["result"]["images"], b["result"]["images"], b["result"]["duplicates"]), (3, 3, 0))

    def test_an_import_unpacks_by_itself_and_does_not_need_a_scan_first(self):
        upload_id = self.upload({"dataset.zip": self.a_zip_of_a_dataset()})
        started = self.post("/api/import", {"name": "direct", "upload_id": upload_id, "classes": ["cat", "dog"], "skip_frames": 0})
        self.assertEqual(started.status_code, 202)
        job = self.finish(started)
        self.assertEqual(job["state"], "done", job.get("error"))
        self.assertEqual(job["result"]["image_count"], 3)

    def test_a_broken_zip_ends_the_import_job_not_the_request(self):
        upload_id = self.upload({"bad.zip": b"nope"})
        started = self.post("/api/import", {"name": "broken", "upload_id": upload_id})
        self.assertEqual(started.status_code, 202)
        job = self.finish(started)
        self.assertEqual(job["state"], "error")
        self.assertIn("not a valid zip", job["error"])

    def test_a_broken_zip_is_reported(self):
        upload_id = self.upload({"bad.zip": b"this is not a zip"})
        res = self.post("/api/scan", {"upload_id": upload_id})
        self.assertEqual(res.status_code, 400)
        self.assertIn("not a valid zip", res.json()["error"])

    def test_file_names_cannot_leave_the_staging_folder(self):
        upload_id = self.post("/api/uploads").json()["id"]
        for bad in ("../evil.png", "a/../../evil.png", "..\\evil.png", "C:/evil.png", "", "con.png",
                    "a/NUL", "x\x00y.png", "trailing."):
            res = self.client.put(f"/api/uploads/{upload_id}/file", params={"path": bad}, content=b"x",
                                  headers={**H, "Content-Type": "application/octet-stream"})
            self.assertEqual(res.status_code, 400, repr(bad))
        staging = os.path.join(self.tmp, "temp", "uploads")
        self.assertEqual(os.listdir(os.path.join(staging, upload_id)), [])
        self.assertEqual(os.listdir(staging), [upload_id])
        res = self.client.put(f"/api/uploads/{upload_id}/file", params={"path": "/etc/ok.png"}, content=b"x",
                              headers={**H, "Content-Type": "application/octet-stream"})
        self.assertEqual(res.status_code, 200)                  # an absolute name is made relative: inside staging
        self.assertTrue(os.path.isfile(os.path.join(staging, upload_id, "etc", "ok.png")))

    def test_an_upload_belongs_to_one_user(self):
        upload_id = self.upload({"a.png": png_bytes()})
        self.post("/api/users", {"username": "ana", "password": "secret1"})
        self.app.state.access.set_roles("ana", "some-workspace", ["manager"])       # a manager, but not of this upload
        other = TestClient(self.app, base_url="http://testserver")
        self.assertEqual(other.post("/api/login", json={"username": "ana", "password": "secret1"}, headers=H).status_code, 200)
        self.assertEqual(self.post("/api/scan", {"upload_id": upload_id}, client=other).status_code, 400)
        self.assertEqual(other.delete(f"/api/uploads/{upload_id}", headers=H).status_code, 404)
        self.assertEqual(other.put(f"/api/uploads/{upload_id}/file", params={"path": "x.png"}, content=b"x",
                                   headers=H).status_code, 400)

    def test_an_invalid_upload_id_is_refused(self):
        for bad in ("../../etc", "zzzzzzzzzzzzzzzz", "abc"):
            self.assertEqual(self.post("/api/scan", {"upload_id": bad}).status_code, 400, bad)

    def test_discarding_an_upload_deletes_its_files(self):
        upload_id = self.upload({"a.png": png_bytes()})
        self.assertEqual(self.client.delete(f"/api/uploads/{upload_id}", headers=H).status_code, 200)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "temp", "uploads", upload_id)))


class DeleteTests(FlowBase):
    def make(self, name="pets"):
        self.finish(self.post("/api/import", {"name": name, "folder": self.source("a_" + name)}))
        self.finish(self.post("/api/import", {"workspace": name, "folder": self.source("b_" + name), "prefix": "n-"}))

    def test_stats_for_the_confirmation(self):
        self.make()
        data = self.client.get("/api/workspaces/pets/stats").json()
        self.assertEqual((data["instances"], data["image_count"], data["label_count"]), (["pets-1", "pets-2"], 6, 6))

    def test_delete_one_instance_keeps_the_others(self):
        self.make()
        job = self.finish(self.client.delete("/api/workspaces/pets/instances/pets-2", headers=H))
        self.assertEqual(job["state"], "done", job.get("error"))
        self.assertEqual(sorted(os.listdir(self.datasets)), ["pets-1"])

    def test_delete_a_workspace_removes_its_data_and_stored_counts(self):
        self.make()
        self.post("/api/workspaces/recount")
        job = self.finish(self.client.delete("/api/workspaces/pets", headers=H))
        self.assertEqual(job["state"], "done", job.get("error"))
        self.assertEqual(os.listdir(self.datasets), [])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "annotations", "detection", "pets")))
        self.make()                                                      # same name again: no old numbers
        row = self.client.get("/api/workspaces").json()["workspaces"][0]
        self.assertIsNone(row["counted"])

    def test_unknown_names_and_paths_are_not_found(self):
        self.make()
        for path in ("/api/workspaces/ghost", "/api/workspaces/pets/instances/ghost-1",
                     "/api/workspaces/pets/instances/pets-1%2F..%2Fpets-2", "/api/workspaces/pets%2F..%2Fpets"):
            self.assertIn(self.client.delete(path, headers=H).status_code, (404, 405), path)
        self.assertEqual(sorted(os.listdir(self.datasets)), ["pets-1", "pets-2"])

    def test_deleting_needs_the_header_and_a_session(self):
        self.make()
        self.assertEqual(self.client.delete("/api/workspaces/pets").status_code, 403)
        self.post("/api/logout")
        self.assertEqual(self.client.delete("/api/workspaces/pets", headers=H).status_code, 401)
        self.assertEqual(sorted(os.listdir(self.datasets)), ["pets-1", "pets-2"])

    def test_a_workspace_that_is_training_cannot_be_deleted(self):
        from unittest import mock
        self.make()
        with mock.patch("utils.process_guard.running_training", return_value={"pid": 1, "workspace": "pets"}):
            self.assertEqual(self.client.delete("/api/workspaces/pets", headers=H).status_code, 409)
        self.assertEqual(sorted(os.listdir(self.datasets)), ["pets-1", "pets-2"])


if __name__ == "__main__":
    unittest.main()
