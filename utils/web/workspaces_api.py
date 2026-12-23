"""
The workspace routes of the web API (Add Workspace, delete, jobs). `routes(guard, jobs, uploads, base_dir)` returns
the Starlette routes; `guard(request)` is the sign-in / header check of app.py.

The file system is only touched through utils/workspace_manager.py, utils/dataset_import.py and importing.py, the same
code the desktop window uses. Imports and deletes take one lock: two of them at once could pick the same instance name.
"""
import os
import threading

from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Route

from .. import dataset_import as di
from .. import process_guard, tasks, workspace_counts
from .. import workspace_manager as wm
from . import importing
from .assignments import Assignments
from .editing import task_from

change_lock = threading.Lock()


def fail(message, status=400, **extra):
    return JSONResponse({"error": message, **extra}, status_code=status)


async def body_of(request):
    try:
        data = await request.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def routes(guard, jobs, uploads, base_dir):
    # JELIBOX_UNPACK_DIR: where archives are unpacked (a notebook whose output folder is small: a disk with more room)
    unpacks = importing.FolderUnpacks(os.environ.get("JELIBOX_UNPACK_DIR") or os.path.join(base_dir, "temp", "archives"))

    def need(request):
        return guard(request)

    def own_job(user, job_id):
        """A job of this account (the super admin sees every job); None for anyone else's, as if it did not exist."""
        job = jobs.get(job_id)
        return job if job is not None and (user["admin"] or job.user == user["name"]) else None

    # ---------------------------------------------------------------- jobs
    async def job_item(request):
        user, error = need(request)
        if error:
            return error
        job = own_job(user, request.path_params["job_id"])
        if job is None:
            return fail("Unknown job.", 404)
        return JSONResponse(job.public())

    async def job_cancel(request):
        user, error = need(request)
        if error:
            return error
        job = own_job(user, request.path_params["job_id"])
        if job is None:
            return fail("Unknown job.", 404)
        job.cancel()
        return JSONResponse(job.public())

    # ---------------------------------------------------------------- folders and uploads
    async def folders(request):
        user, error = need(request)
        if error:
            return error
        try:
            return JSONResponse(await run_in_threadpool(importing.list_folder, request.query_params.get("path", ""),
                                                        request.query_params.get("ext", "")))
        except ValueError as exc:
            return fail(str(exc))

    async def upload_new(request):
        user, error = need(request)
        if error:
            return error
        return JSONResponse({"id": await run_in_threadpool(uploads.create, user["name"])}, status_code=201)

    async def upload_file(request):
        user, error = need(request)
        if error:
            return error
        try:
            path = uploads.target(request.path_params["upload_id"], user["name"], request.query_params.get("path", ""))
        except ValueError as exc:
            return fail(str(exc))
        room = importing.free_bytes(uploads.root)
        if int(request.headers.get("content-length") or 0) > room:
            return fail("Not enough free disk space on the server.", 507)
        part, received = path + ".part", 0
        try:
            with open(part, "wb") as out:
                async for chunk in request.stream():
                    received += len(chunk)
                    if received > room:
                        raise ValueError("Not enough free disk space on the server.")
                    await run_in_threadpool(out.write, chunk)
            os.replace(part, path)
        except ValueError as exc:
            _remove(part)
            return fail(str(exc), 507)
        except Exception:
            _remove(part)
            raise
        return JSONResponse({"ok": True, "bytes": received})

    async def upload_remove(request):
        user, error = need(request)
        if error:
            return error
        try:
            uploads.check(request.path_params["upload_id"], user["name"])
        except ValueError as exc:
            return fail(str(exc), 404)
        await run_in_threadpool(uploads.remove, request.path_params["upload_id"])
        return JSONResponse({"ok": True})

    def source_folder(data, user, unpack=True, log=None):
        """The folder to import from: an upload's staging folder (archives unpacked, which can take minutes for a big one:
        callers that must answer at once pass unpack=False and do it in a job) or a folder on the server."""
        if data.get("upload_id"):
            folder = uploads.check(str(data["upload_id"]), user["name"])
            if unpack:
                uploads.unpack_archives(folder, log, str(data["upload_id"]))
            return folder
        folder = str(data.get("folder") or "").strip()
        if not folder:
            raise ValueError("Choose a dataset folder first.")
        return os.path.abspath(folder)

    def unpacked_in(data, folder, log=None):
        """Where the archives of a folder on the server were unpacked (an upload's were unpacked in place)."""
        return [] if data.get("upload_id") else unpacks.prepare(folder, log)

    async def scan(request):
        user, error = need(request)
        if error:
            return error
        data = await body_of(request)
        try:
            folder = await run_in_threadpool(source_folder, data, user)
            extra = await run_in_threadpool(unpacked_in, data, folder)
            return JSONResponse(await run_in_threadpool(importing.summarize, folder, data.get("workspace") or None, None, extra))
        except ValueError as exc:
            return fail(str(exc))

    async def scan_start(request):
        """The same as /api/scan as a job: unpacking and reading a big dataset takes longer than a proxy or tunnel in front
        of the server waits for an answer (Cloudflare cuts a request after about 100 seconds), so the page polls instead."""
        user, error = need(request)
        if error:
            return error
        data = await body_of(request)
        try:
            source_folder(data, user, unpack=False)                      # a wrong upload id or no folder: answered at once
        except ValueError as exc:
            return fail(str(exc))

        class Stopped(Exception):
            pass

        task = task_from(request) or tasks.DEFAULT

        def work(job):
            def tick(done, total, text):
                if job.cancelled():                       # "Add now" or Cancel: stop reading, free the disk
                    raise Stopped()
                job.progress(done, total, text)
            try:
                tick(0, 0, "Reading the folder ...")
                say = lambda text: job.progress(0, 0, text)                    # no stop here: a half unpacking is thrown away
                folder = source_folder(data, user, log=say)
                extra = unpacked_in(data, folder, say)
                tick(0, 0, "Reading the pictures and annotations ...")
                return importing.summarize(folder, data.get("workspace") or None, tick, extra, task)
            except Stopped:
                return None

        job = jobs.start("scan", "Reading the folder", user["name"], work)
        return JSONResponse(job.public(), status_code=202)

    # ---------------------------------------------------------------- import
    def task_of(request):
        """The task the page works in (Add Workspace imports into it)."""
        task = task_from(request) or tasks.DEFAULT
        if task not in tasks.READY:
            raise ValueError(f"{tasks.title(task)} is not available in this version yet.")
        return task

    def checked_import(data, user, task=tasks.DEFAULT):
        """Validate everything the dialog sent; returns the arguments of import_dataset."""
        existing = wm.list_workspaces()
        if data.get("workspace"):
            name = str(data["workspace"])
            if name not in existing:
                raise ValueError(f"The workspace '{name}' does not exist.")
        else:
            name = wm.sanitize_workspace_name(data.get("name"))
        if name in existing and not guard.access.can(user, name, "manage"):           # adding pictures: its managers
            raise ValueError("Only a manager of this workspace can add pictures to it.")
        if name not in existing and not user["admin"]:                                # a new workspace: the super admin
            raise ValueError("Only an administrator can make a new workspace (and give its roles).")
        source_folder(data, user, unpack=False)                          # cheap checks only: the job reads the folder
        prefix = di.sanitize_filename_prefix(data.get("prefix"))
        skip = data.get("skip_frames", di.DEFAULT_SKIP_FRAMES)           # checked by the importer, when there are videos
        shrink = di.sanitize_shrink(data.get("shrink"))
        classes = None
        raw = [str(c).strip() for c in (data.get("classes") or []) if str(c).strip()]
        if raw and not wm.existing_classes_for_workspace(name, task):
            classes = wm.parse_classes_input("{" + ", ".join(raw) + "}")
        return name, prefix, skip, classes, shrink

    def split_of(raw):
        """{train, valid, mix} the pictures without a split of their own get (70 / 20 / 10, in order, when nothing is sent)."""
        raw = raw if isinstance(raw, dict) else {}
        try:
            train, valid = int(raw.get("train", 70)), int(raw.get("valid", 20))
        except (TypeError, ValueError):
            raise ValueError("The split shares must be whole numbers.")
        if train < 0 or valid < 0 or train + valid > 100 or train + valid + (100 - train - valid) != 100:
            raise ValueError("The train and valid shares must be between 0 and 100 together.")
        return {"train": train, "valid": valid, "mix": bool(raw.get("mix"))}

    async def import_start(request):
        user, error = need(request)
        if error:
            return error
        data = await body_of(request)
        try:
            task = task_of(request)
            name, prefix, skip, classes, shrink = await run_in_threadpool(checked_import, data, user, task)
            split = split_of(data.get("split"))
        except ValueError as exc:
            return fail(str(exc))
        upload_id = str(data.get("upload_id") or "")

        def work(job):
            folder = None
            try:
                say = lambda text: job.progress(0, 0, text)
                say("Reading the folder ...")
                folder = source_folder(data, user, log=say)
                extra = unpacked_in(data, folder, say)             # the scan's unpacking is reused when it finished
                with change_lock:
                    job.progress(0, 0, "Starting the import ...")
                    return di.import_dataset(folder, name, prefix=prefix, classes=classes, skip_frames=skip,
                                             progress_cb=lambda done, total, text: job.progress(done, total, text),
                                             extra_folders=extra, shrink=shrink, split=split, task=task)
            finally:
                if upload_id:
                    uploads.remove(upload_id)
                elif folder:
                    unpacks.remove(folder)                         # the unpacked copy; the chosen folder is never changed

        job = jobs.start("import", f'Adding to "{name}"', user["name"], work)
        return JSONResponse(job.public(), status_code=202)

    # ---------------------------------------------------------------- delete
    def known(name, instance=None):
        groups = wm.list_workspaces()
        if name not in groups or (instance is not None and instance not in groups[name]):
            raise ValueError("That workspace does not exist.")

    def training_in(name):
        info = process_guard.running_training(base_dir)
        return bool(info and info.get("workspace") == name)

    async def stats(request):
        user, error = need(request)
        if error:
            return error
        name = request.path_params["name"]
        try:
            known(name)
        except ValueError as exc:
            return fail(str(exc), 404)
        return JSONResponse(await run_in_threadpool(wm.workspace_stats, name))

    async def delete_workspace(request):
        user, error = need(request)
        if error:
            return error
        name = request.path_params["name"]
        try:
            known(name)
        except ValueError as exc:
            return fail(str(exc), 404)
        if training_in(name):
            return fail("A training is running in this workspace. Stop it first.", 409)

        def work(job):
            with change_lock:
                wm.delete_workspace(name, progress_cb=lambda done, total, text: job.progress(done, total, text))
                workspace_counts.forget(name)
                guard.access.forget_workspace(name)
                Assignments(base_dir, name).delete_all()
            return {"deleted": name}

        return JSONResponse(jobs.start("delete", f'Deleting "{name}"', user["name"], work).public(), status_code=202)

    async def delete_instance(request):
        user, error = need(request)
        if error:
            return error
        name, instance = request.path_params["name"], request.path_params["instance"]
        try:
            known(name, instance)
        except ValueError as exc:
            return fail(str(exc), 404)
        if training_in(name):
            return fail("A training is running in this workspace. Stop it first.", 409)

        def work(job):
            with change_lock:
                wm.delete_instance(instance, progress_cb=lambda done, total, text: job.progress(done, total, text))
            return {"deleted": instance}

        return JSONResponse(jobs.start("delete", f'Deleting "{instance}"', user["name"], work).public(), status_code=202)

    return [
        Route("/api/jobs/{job_id}", job_item),
        Route("/api/jobs/{job_id}/cancel", job_cancel, methods=["POST"]),
        Route("/api/folders", folders),
        Route("/api/uploads", upload_new, methods=["POST"]),
        Route("/api/uploads/{upload_id}/file", upload_file, methods=["PUT"]),
        Route("/api/uploads/{upload_id}", upload_remove, methods=["DELETE"]),
        Route("/api/scan", scan, methods=["POST"]),
        Route("/api/scan/start", scan_start, methods=["POST"]),
        Route("/api/import", import_start, methods=["POST"]),
        Route("/api/workspaces/{name}/stats", stats),
        Route("/api/workspaces/{name}", delete_workspace, methods=["DELETE"]),
        Route("/api/workspaces/{name}/instances/{instance}", delete_instance, methods=["DELETE"]),
    ]


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass
