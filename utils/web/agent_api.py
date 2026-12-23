"""
The agent API: /api/agent/... for the chat's Claude Code (a short-lived token, see agent_tokens.py) and the review routes
/api/ws/<dataset>/agent/... for the people who check what an agent did (a signed-in person only: an agent cannot
approve its own work).

What an agent can do
  look      list pictures, read annotations, get a picture / crop / contact sheet with the annotations drawn on
  find      suspects: boxes that look wrong from the annotations alone (agent_checks.py)
  write     only inside a RUN (agent_runs.py): start a run, save pictures through it, or let the Label Assistant do it
  never     delete, change classes or tags, train, export, touch users or settings
A token is limited to the workspaces it names and may be read-only.
"""

from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .. import assistant_modes, tasks, workspace_manager as wm
from .. import workspace_config as wcfg
from ..assistant_providers import AssistantError
from ..auto_annotate import run_batch
from . import agent_checks, agent_tools, agent_view, assistant
from .agent_runs import AgentRuns
from .agent_tokens import AgentTokens
from .editing import Conflict, EditError, Workspace, task_from


def fail(message, status=400, **extra):
    return JSONResponse({"error": message, **extra}, status_code=status)


async def body_of(request):
    try:
        data = await request.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _int(value, default, low=0, high=10 ** 9):
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


class Forbidden(EditError):
    pass


def routes(guard, jobs, base_dir, tokens):
    # ------------------------------------------------------------ plumbing
    async def call(request, work, *, write=False, human=False):
        """Check the call, open the dataset and run work(workspace, user) on a thread. `human` = a signed-in person only."""
        if human:
            user, error = guard(request)
        else:
            user, error = guard(request, agent=True, write=write)
        if error:
            return error
        try:
            ws = await run_in_threadpool(Workspace, base_dir, request.path_params["instance"], task_from(request))
            if user.get("agent") and not AgentTokens.allows(user["agent"], ws.name):
                return fail("This agent token may not use that workspace.", 403)
            result = await run_in_threadpool(work, ws, user)
        except Conflict as exc:
            return fail(str(exc), 409, conflict=True)
        except assistant.Busy as exc:
            return fail(str(exc), 409, busy=True)
        except (EditError, AssistantError) as exc:
            return fail(str(exc), 404 if "does not exist" in str(exc) else 400)
        return result if isinstance(result, (JSONResponse, Response)) else JSONResponse(result)

    # ------------------------------------------------------------ look
    async def workspaces(request):
        user, error = guard(request, agent=True)
        if error:
            return error

        def work():
            rows = []
            for name, instances in wm.list_workspaces().items():
                if user.get("agent") and not AgentTokens.allows(user["agent"], name):
                    continue
                if not user.get("agent") and not guard.access.can(user, name, "manage"):
                    continue
                for instance in instances:
                    for task in [t for t in wcfg.tasks_of(name) if t in tasks.READY]:
                        ws = Workspace(base_dir, instance, task)
                        images = ws.images()
                        rows.append({"instance": f"{instance}@{task}", "workspace": name, "task": task, "images": len(images),
                                     "annotated": len(ws.annotated()), "classes": ws.classes.get_classes(),
                                     "write": bool(user["agent"]["write"]) if user.get("agent") else True})
            return {"datasets": rows}
        return JSONResponse(await run_in_threadpool(work))

    async def images(request):
        q = request.query_params
        which = q.get("filter", "all")
        offset, limit = _int(q.get("offset"), 0), _int(q.get("limit"), 200, 1, 2000)

        def work(ws, user):
            names, done = ws.images(), set(ws.annotated())
            if which == "annotated":
                names = [n for n in names if n in done]
            elif which == "unannotated":
                names = [n for n in names if n not in done]
            elif which != "all":
                raise EditError("filter is all, annotated or unannotated.")
            has = [c for c in q.get("classes", "").split(",") if c]
            nums = {k: (_int(q.get(k), 0, 0) if q.get(k) not in (None, "") else None)
                    for k in ("min_boxes", "max_boxes", "min_side", "max_side")}
            if has or any(v is not None for v in nums.values()):
                names = agent_tools.filter_images(ws, names, has, **nums)
            return {"total": len(names), "offset": offset, "names": names[offset:offset + limit]}
        return await call(request, work)

    async def config(request):
        return await call(request, lambda ws, user: agent_tools.config(ws))

    async def duplicates(request):
        q = request.query_params

        def work(ws, user):
            names = ws.images()
            if q.get("filter") == "annotated":
                done = set(ws.annotated())
                names = [n for n in names if n in done]
            return agent_tools.find_duplicates(ws, names, _int(q.get("max_distance"), 4, 0, 20), _int(q.get("limit"), 50, 1, 500))
        return await call(request, work)

    async def run_diff(request):
        run, q = request.path_params["run"], request.query_params
        return await call(request, lambda ws, user: agent_tools.diff_run(
            ws, AgentRuns(ws), run, _int(q.get("offset"), 0), _int(q.get("limit"), 100, 1, 1000), q.get("all") != "1"))

    async def annotations(request):
        name = request.path_params["name"]
        return await call(request, lambda ws, user: ws.load(name))

    async def view(request):
        name, q = request.path_params["name"], request.query_params
        region = None
        if all(q.get(k) is not None for k in ("x1", "y1", "x2", "y2")):
            try:
                region = [float(q[k]) for k in ("x1", "y1", "x2", "y2")]
            except ValueError:
                return fail("x1, y1, x2, y2 are numbers (original pixels).")
        shown = q.get("boxes", "1") != "0"

        def work(ws, user):
            data = agent_view.view(ws, name, q.get("max", 1024), shown, region)
            return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        return await call(request, work)

    async def sheet(request):
        q = request.query_params
        names = [n for n in (q.get("names") or "").split(",") if n]

        def work(ws, user):
            data = agent_view.sheet(ws, names, q.get("cols", 4), q.get("cell", 256), q.get("boxes", "1") != "0")
            return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        return await call(request, work)

    async def suspects(request):
        q = request.query_params
        kinds = [k for k in (q.get("kinds") or "").split(",") if k] or None
        if kinds and any(k not in agent_checks.KINDS for k in kinds):
            return fail("kinds: " + ", ".join(agent_checks.KINDS))

        def work(ws, user):
            by_picture = {}
            for name in ws.annotated():
                try:
                    by_picture[name] = ws.load(name)["bboxes"]
                except EditError:
                    continue
            found = agent_checks.find(by_picture, kinds, limit=_int(q.get("limit"), 100, 1, 1000))
            return {"checked": len(by_picture), "suspects": found}
        return await call(request, work)

    # ------------------------------------------------------------ write, through a run
    async def start_run(request):
        data = await body_of(request)
        return await call(request, lambda ws, user: AgentRuns(ws).start(user["name"], data.get("note", "")), write=True)

    async def run_info(request):
        run = request.path_params["run"]
        q = request.query_params

        def work(ws, user):
            runs = AgentRuns(ws)
            out = runs.meta(run)
            if q.get("state"):
                out["pictures"] = runs.pictures(run, q["state"], _int(q.get("offset"), 0), _int(q.get("limit"), 100, 1, 1000))
            return out
        return await call(request, work)

    async def finish_run(request):
        run, data = request.path_params["run"], await body_of(request)
        return await call(request, lambda ws, user: AgentRuns(ws).finish(run, data.get("summary", "")), write=True)

    async def save(request):
        run, name, data = request.path_params["run"], request.path_params["name"], await body_of(request)
        return await call(request, lambda ws, user: AgentRuns(ws).save(
            run, name, data.get("bboxes", []), data.get("polygons", []), data.get("note", ""), data.get("label")), write=True)

    async def edits(request):
        run, data = request.path_params["run"], await body_of(request)
        return await call(request, lambda ws, user: AgentRuns(ws).edit(run, data.get("edits")), write=True)

    async def delete_images(request):
        run, data = request.path_params["run"], await body_of(request)
        return await call(request, lambda ws, user: AgentRuns(ws).propose_delete(run, data.get("names"), data.get("reason", "")), write=True)

    async def autoannotate(request):
        run, data = request.path_params["run"], await body_of(request)

        def work(ws, user):
            runs = AgentRuns(ws)
            if runs.meta(run).get("finished"):
                raise EditError("This run is finished. Start a new one.")
            # prompts go to YOLOE when that is the mode chosen on the front menu, else to YOLO-World
            newer = bool(data.get("prompts")) and assistant_modes.get_mode(ws.task) == assistant_modes.MODE_YOLOE
            ctx = assistant.Ctx(ws, mode=assistant_modes.MODE_YOLOE if newer
                                else assistant_modes.MODE_YOLO_WORLD if data.get("prompts") else None)
            block = "yoloe" if ctx.provider == wcfg.PROVIDER_YOLOE else "yolo_world"
            if data.get("prompts"):
                rows = [{"prompt": p.get("prompt"), "map_to": p.get("class")}
                        for p in data["prompts"] if isinstance(p, dict)]
                ctx.cfg[block]["target_classes"] = assistant._targets(rows, ctx.classes)
                ctx.provider = wcfg.PROVIDER_YOLOE if newer else wcfg.PROVIDER_YOLO_WORLD
            if data.get("confidence") is not None:
                ctx.cfg["confidence"] = assistant._conf(data["confidence"], ctx.cfg["confidence"])
            pending = assistant.needs_download(ctx)
            if pending and not data.get("confirm_download"):
                return JSONResponse({"error": pending["message"], "needs_confirm": pending}, status_code=409)
            keep_classes = [c for c in data.get("only_with_classes") or [] if isinstance(c, str)]
            replace = [c for c in data.get("replace_classes") or [] if isinstance(c, str)]
            unknown = [c for c in keep_classes + replace if c not in ctx.classes]
            if unknown:
                raise EditError(f"Unknown class: {unknown[0][:40]!r}.")
            only = data.get("only_unlabeled") is not False and not keep_classes and not replace
            if data.get("names"):
                names = [n for n in data["names"] if isinstance(n, str)]
                for n in names:
                    ws.path(n)
            else:
                names = ws.images()
            if only:
                done = set(ws.annotated())
                names = [n for n in names if n not in done]
            if keep_classes or replace:                     # replace_classes: those pictures have the classes to redo
                names = agent_tools.filter_images(ws, names, keep_classes + replace)
            if data.get("limit"):
                names = names[:_int(data["limit"], len(names), 1)]
            polygon = bool(data.get("polygon"))
            label = ", ".join(t["prompt"] for t in ctx.cfg[block]["target_classes"]) if data.get("prompts") else ctx.provider
            assistant.acquire(user["name"], "Auto-annotate (agent)")

            def job_fn(job):
                try:
                    def load(n):
                        found = ws.load(n)
                        return found["bboxes"], found["polygons"]

                    def put(n, shape, boxes, polys):
                        runs.save(run, n, boxes, polys, note=f"auto-annotate: {label}")
                    if replace:                             # drop those classes inside the run (reviewable), then infer again
                        for n in names:
                            found = ws.load(n)
                            boxes = [b for b in found["bboxes"] if b[4] not in replace]
                            polys = [p for p in found["polygons"] if p[1] not in replace]
                            if len(boxes) != len(found["bboxes"]) or len(polys) != len(found["polygons"]):
                                runs.save(run, n, boxes, polys, note=f"removed {', '.join(replace)} to redo")
                    predict = assistant.build_predictor(ctx, lambda text: job.progress(text=text), polygon=polygon)
                    job.progress(text="Annotating ...")
                    res = run_batch(
                        names, read_image=lambda n: assistant.read_bgr(ws.path(n)), predict=predict,
                        load_annotations=load, save_annotations=put, classes=ctx.classes, only_unlabeled=only,
                        progress=lambda d, t, n, r: job.progress(d, t, f"{n}   ({r.annotated} annotated)" if n else "Annotating ..."),
                        should_cancel=job.cancelled, save_empty=False)
                    return {"run": run, "pictures": len(names), "processed": res.processed, "annotated": res.annotated,
                            "added": res.added, "nothing_found": res.no_detection, "failed": len(res.failed),
                            "failed_examples": [[n, m] for n, m in res.failed[:10]], "cancelled": res.cancelled,
                            "seconds": round(res.seconds, 1), "summary": res.summary()}
                finally:
                    assistant._cleanup()
                    assistant.release()
            try:
                job = jobs.start("assist", "Auto-annotate (agent)", user["name"], job_fn)
            except Exception:
                assistant.release()
                raise
            return JSONResponse(job.public(), status_code=202)
        return await call(request, work, write=True)

    async def job(request):
        user, error = guard(request, agent=True)
        if error:
            return error
        found = jobs.get(request.path_params["id"])
        if found is None or not (user["admin"] or found.user == user["name"]):    # someone else's job: not there
            return fail("No such job.", 404)
        if request.method == "POST":
            found.cancel()
        return JSONResponse(found.public())

    # ------------------------------------------------------------ review (a person)
    async def review_runs(request):
        return await call(request, lambda ws, user: {"runs": AgentRuns(ws).runs()}, human=True)

    async def review_run(request):
        run, q = request.path_params["run"], request.query_params

        def work(ws, user):
            runs = AgentRuns(ws)
            out = runs.meta(run)
            out["pictures"] = runs.pictures(run, q.get("state") or None, _int(q.get("offset"), 0), _int(q.get("limit"), 200, 1, 2000))
            return out
        return await call(request, work, human=True)

    async def pending(request):
        return await call(request, lambda ws, user: {"pending": AgentRuns(ws).pending(), "deleting": sorted(AgentRuns(ws).deleting())}, human=True)

    async def decide(request):
        run, action, data = request.path_params["run"], request.path_params["action"], await body_of(request)
        names = data.get("names")
        if names is not None and not (isinstance(names, list) and all(isinstance(n, str) for n in names)):
            return fail("names is a list of picture names.")

        def work(ws, user):
            runs = AgentRuns(ws)
            if action == "accept":
                out = runs.accept(run, names, remember=lambda path, boxes, polys: assistant.sam_store(assistant.store_key(ws)).remember(path, boxes, polys))
            else:
                out = runs.revert(run, names)
            out["meta"] = runs.meta(run)
            return out
        return await call(request, work, human=True)

    a, r = "/api/agent", "/api/ws/{instance}/agent"
    return [
        Route(a + "/workspaces", workspaces),
        Route(a + "/ws/{instance}/images", images),
        Route(a + "/ws/{instance}/config", config),
        Route(a + "/ws/{instance}/duplicates", duplicates),
        Route(a + "/ws/{instance}/runs/{run}/diff", run_diff),
        Route(a + "/ws/{instance}/annotations/{name}", annotations),
        Route(a + "/ws/{instance}/view/{name}", view),
        Route(a + "/ws/{instance}/sheet", sheet),
        Route(a + "/ws/{instance}/suspects", suspects),
        Route(a + "/ws/{instance}/runs", start_run, methods=["POST"]),
        Route(a + "/ws/{instance}/runs/{run}", run_info),
        Route(a + "/ws/{instance}/runs/{run}/finish", finish_run, methods=["POST"]),
        Route(a + "/ws/{instance}/runs/{run}/annotations/{name}", save, methods=["PUT"]),
        Route(a + "/ws/{instance}/runs/{run}/edits", edits, methods=["POST"]),
        Route(a + "/ws/{instance}/runs/{run}/delete-images", delete_images, methods=["POST"]),
        Route(a + "/ws/{instance}/runs/{run}/autoannotate", autoannotate, methods=["POST"]),
        Route(a + "/jobs/{id}", job, methods=["GET", "POST"]),
        Route(r + "/runs", review_runs),
        Route(r + "/runs/{run}", review_run),
        Route(r + "/pending", pending),
        Route(r + "/runs/{run}/{action}", decide, methods=["POST"]),
    ]
