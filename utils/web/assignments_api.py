"""
Assignment routes (COLLAB_PLAN.md step 2; the rights are in access.RULES):

  /api/assignments/mine                        an annotator's assignments in every workspace (My assignments)
  /api/workspaces/<ws>/assignments             GET the list, POST a new one {annotator, count, deadline, note}   (a manager)
  /api/workspaces/<ws>/assignments/<id>        PUT {deadline} or {move_to}, DELETE cancels                       (a manager)
  /api/ws/<dataset>/submit                     the annotator sends their saved pictures of this task for review
  /api/ws/<dataset>/review                     the reviewer's queue: submitted pictures of this dataset, oldest first
  /api/ws/<dataset>/review/<picture>           POST {decision: approve | reject, note}
  /api/workspaces/<ws>/activity                numbers per annotator from the activity log (a manager)

The task is the page's (X-Jelibox-Task). Deadlines are epoch seconds (the page converts the local time).
"""
import os

from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Route

from .. import tasks, workspace_manager as wm
from . import activity
from .assignments import EDITABLE, Assignments, summary
from .editing import EditError, Workspace, task_from
from .editor_api import body_of, fail, limit


def _saved(base_dir, workspace, task):
    folder = tasks.labels_dir(base_dir, task, workspace)
    return lambda name: os.path.exists(os.path.join(folder, os.path.splitext(name)[0] + ".txt"))


def _instance_of(workspace, name):
    """The dataset folder of the workspace that holds a picture (None if it is gone)."""
    for instance in wm.list_workspaces().get(workspace, []):
        if os.path.exists(os.path.join(wm.instance_path(instance), name)):
            return instance
    return None


def routes(guard, base_dir, store):
    access = guard.access

    def task_of(request):
        task = task_from(request) or tasks.DEFAULT
        if not tasks.valid(task):
            raise EditError("Unknown task.")
        return task

    async def call(request, work):
        user, error = guard(request)
        if error:
            return error
        try:
            return JSONResponse(await run_in_threadpool(work, user))
        except EditError as exc:
            return fail(str(exc), 404 if "does not exist" in str(exc) else 400)

    async def mine(request):
        def work(user):
            rows = []
            for workspace, roles in access.of_user(user["name"]).items():
                if "annotator" not in roles:
                    continue
                for item in Assignments(base_dir, workspace).read():
                    if str(item.get("annotator", "")).lower() != user["name"].lower():
                        continue
                    row = summary(item, _saved(base_dir, workspace, item["task"]))
                    left = [n for n, p in item["pictures"].items() if p.get("status") in EDITABLE] or list(item["pictures"])
                    row.update(workspace=workspace, instance=_instance_of(workspace, left[0]) if left else None)
                    rows.append(row)
            rows.sort(key=lambda r: (not r["counts"]["rejected"], r["deadline"]))
            return {"assignments": rows}
        return await call(request, work)

    async def listing(request):
        name = request.path_params["name"]
        data = await body_of(request) if request.method == "POST" else {}

        def work(user):
            task = task_of(request)
            book = Assignments(base_dir, name)
            if request.method == "POST":
                annotator = str(data.get("annotator", ""))
                if annotator.lower() not in {u.lower() for u in access.users_with(name, "annotator")}:
                    raise EditError("Choose an account with the annotator role in this workspace.")
                book.create(task, annotator, data.get("count"), data.get("deadline"), data.get("note"), user["name"])
            saved = _saved(base_dir, name, task)
            return {"assignments": [summary(a, saved) for a in book.read() if a.get("task") == task],
                    "annotators": access.users_with(name, "annotator"), "free": len(book.free_pictures(task))}
        return await call(request, work)

    async def item(request):
        name, assignment_id = request.path_params["name"], request.path_params["id"]
        data = await body_of(request) if request.method == "PUT" else {}

        def work(user):
            book = Assignments(base_dir, name)
            if request.method == "DELETE":
                book.cancel(assignment_id)
                return {"ok": True}
            if data.get("move_to"):
                target = str(data["move_to"])
                if target.lower() not in {u.lower() for u in access.users_with(name, "annotator")}:
                    raise EditError("Choose an account with the annotator role in this workspace.")
                return {"moved": book.move(assignment_id, target, user["name"])}
            book.extend(assignment_id, data.get("deadline"))
            return {"ok": True}
        return await call(request, work)

    async def submit(request):
        def work(user):
            ws = Workspace(base_dir, request.path_params["instance"], task_from(request))
            sent = Assignments(base_dir, ws.name).submit(user["name"], ws.task, _saved(base_dir, ws.name, ws.task))
            for name in sent:
                activity.append(base_dir, ws.name, ws.task, user["name"], name, "submit")
            return {"submitted": len(sent), "assigned": access.assigned(user, ws.name, ws.task)}
        return await call(request, work)

    async def review_queue(request):
        def work(user):
            ws = Workspace(base_dir, request.path_params["instance"], task_from(request))
            here = set(ws.images())
            log = activity.read(base_dir, ws.name, ws.task)
            rows = [dict(r, saved_by=activity.last_saver(log, r["picture"])[0])
                    for r in Assignments(base_dir, ws.name).queue(ws.task) if r["picture"] in here]
            return {"queue": rows}
        return await call(request, work)

    async def review_item(request):
        name = request.path_params["name"]
        data = await body_of(request)

        def work(user):
            ws = Workspace(base_dir, request.path_params["instance"], task_from(request))
            ws.path(name)
            decision = data.get("decision")
            if decision not in ("approve", "reject"):
                raise EditError("Approve or reject.")
            note = str(data.get("note") or "")
            annotator = Assignments(base_dir, ws.name).decide(name, ws.task, decision == "approve", note, user["name"])
            activity.append(base_dir, ws.name, ws.task, user["name"], name, decision, annotator=annotator,
                            **({"note": note[:500]} if decision == "reject" else {}))
            return {"ok": True, "annotator": annotator}
        return await call(request, work)

    async def team(request):
        name = request.path_params["name"]

        def work(user):
            return {"people": activity.team_stats(activity.read(base_dir, name, task_of(request)))}
        return await call(request, work)

    return [
        Route("/api/assignments/mine", mine),
        Route("/api/workspaces/{name}/assignments", listing, methods=["GET", "POST"]),
        Route("/api/workspaces/{name}/assignments/{id}", item, methods=["PUT", "DELETE"]),
        Route("/api/ws/{instance}/submit", submit, methods=["POST"]),
        Route("/api/ws/{instance}/review", review_queue),
        Route("/api/ws/{instance}/review/{name}", review_item, methods=["POST"]),
        Route("/api/workspaces/{name}/activity", team),
    ]
