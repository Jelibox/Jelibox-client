"""
Analyze Dataset routes. `routes(guard, jobs, base_dir)` returns the Starlette routes.

POST /api/workspaces/<name>/analysis       reads the XML files (a job); its result holds a token and the first view
POST /api/analysis/<token>/view            the numbers for another size / mode / limit (calculated, nothing on disk)
POST /api/analysis/<token>/examples        a few of the small objects (picture + box) to look at
POST /api/analysis/<token>/remove-small    deletes the flagged objects from the dataset (a job), then re-reads it
"""
import os

from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Route

from .. import app_settings, process_guard, tasks, workspace_config
from .. import dataset_analysis as da
from .. import workspace_manager as wm
from . import analysis
from .editing import task_from
from .workspaces_api import body_of, change_lock, fail


def routes(guard, jobs, base_dir):
    cache = analysis.Cache()

    def read(name, task, progress=None):
        if task not in workspace_config.tasks_of(name):
            raise ValueError(f"The workspace {name} has no {tasks.title(task)} annotations.")
        folders = {i: wm.instance_path(i) for i in wm.list_workspaces().get(name, [])}
        return da.analyze(name, folders, tasks.labels_dir(base_dir, task, name),
                          workspace_config.get_classes(name, task) or [], task, progress)

    def saved_limit():
        try:
            return int(app_settings.get("small_limit", da.SMALL_LIMIT))
        except (TypeError, ValueError):
            return da.SMALL_LIMIT

    def view_of(body):
        size, mode, limit = analysis.check_view(body, saved_limit())
        if limit != saved_limit():
            app_settings.set("small_limit", limit)                     # remembered, like the desktop window
        return size, mode, limit

    async def start(request):
        user, error = guard(request)
        if error:
            return error
        name = request.path_params["name"]
        if name not in wm.list_workspaces():
            return fail("That workspace does not exist.", 404)
        body = await body_of(request)
        try:
            size, mode, limit = view_of(body)
        except ValueError as exc:
            return fail(str(exc))

        task = task_from(request) or (workspace_config.tasks_of(name) or [tasks.DEFAULT])[0]

        def work(job):
            data = read(name, task, lambda done, total, text: job.progress(done, total, text))
            job.progress(None, None, "Calculating ...")
            return {"token": cache.add(name, user["name"], data), "view": analysis.payload(data, size, mode, limit)}

        return JSONResponse(jobs.start("analyze", f'Analyzing "{name}"', user["name"], work).public(), status_code=202)

    async def view(request):
        user, error = guard(request)
        if error:
            return error
        kept = cache.get(request.path_params["token"])
        if kept is None or not guard.access.can(user, kept.workspace, "manage"):
            return fail("This analysis is no longer open. Analyze the workspace again.", 404)
        try:
            size, mode, limit = view_of(await body_of(request))
        except ValueError as exc:
            return fail(str(exc))
        return JSONResponse(await run_in_threadpool(analysis.payload, kept.data, size, mode, limit))

    async def examples(request):
        user, error = guard(request)
        if error:
            return error
        kept = cache.get(request.path_params["token"])
        if kept is None or not guard.access.can(user, kept.workspace, "manage"):
            return fail("This analysis is no longer open. Analyze the workspace again.", 404)
        body = await body_of(request)
        try:
            size, mode, limit = view_of(body)
            seed = int(body.get("seed") or 0)
        except (TypeError, ValueError) as exc:
            return fail(str(exc) if isinstance(exc, ValueError) and str(exc) else "Bad request.")
        return JSONResponse(await run_in_threadpool(da.examples, kept.data, size, mode, limit, 6, seed))

    async def remove_small(request):
        user, error = guard(request)
        if error:
            return error
        token = request.path_params["token"]
        kept = cache.get(token)
        if kept is None or not guard.access.can(user, kept.workspace, "manage"):
            return fail("This analysis is no longer open. Analyze the workspace again.", 404)
        try:
            size, mode, limit = view_of(await body_of(request))
        except ValueError as exc:
            return fail(str(exc))
        name = kept.workspace
        if kept.data.task == tasks.CLASSIFICATION:
            return fail("Image Classification has no objects to remove: a small picture is still one picture.", 409)
        info = process_guard.running_training(base_dir)
        if info and info.get("workspace") == name:
            return fail("A training is running in this workspace. Stop it first.", 409)
        if da.small_summary(da.view(kept.data, size, mode) if size else da.view(kept.data), limit) is None:
            return fail("No object is under the limit.", 409)

        def work(job):
            with change_lock:
                result = da.remove_small(kept.data, size, mode, limit,
                                         lambda done, total, text: job.progress(done, total, text))
                job.progress(0, 0, "Reading the annotations again ...")
                data = read(name, kept.data.task)
            cache.replace(token, data)
            return {**result, "view": analysis.payload(data, size, mode, limit)}

        return JSONResponse(jobs.start("remove-small", f'Removing small objects from "{name}"', user["name"],
                                       work).public(), status_code=202)

    return [
        Route("/api/workspaces/{name}/analysis", start, methods=["POST"]),
        Route("/api/analysis/{token}/view", view, methods=["POST"]),
        Route("/api/analysis/{token}/examples", examples, methods=["POST"]),
        Route("/api/analysis/{token}/remove-small", remove_small, methods=["POST"]),
    ]
