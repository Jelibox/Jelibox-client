"""
The Jelibox web application (Starlette). The API lives under /api and always answers JSON; the page is static.

Every /api call except login needs the session cookie. Calls that change something also need the header
`X-Jelibox: 1` (a form on another site cannot add it) and, when the browser sends an Origin, that Origin must be this
server. Blocking work (reading folders, counting files) runs in a thread so one slow request never stalls the rest.
"""
import os

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware

from .. import assistant_modes, tasks, workspace_counts, workspace_manager
from .. import workspace_config as wcfg
from . import (agent_api, analysis_api, assignments_api, chat_api, assistant_api, editor_api, export_api, stream_api, sysmon,
               workspaces_api)
from .editing import task_from
from .workspaces_api import change_lock
from .exporting import Downloads
from .streaming import Streams
from .training import TrainingManager
from .importing import Uploads
from .jobs import JobManager
from .access import OPEN, RULES, WS_RIGHTS, Access
from .agent_tokens import AgentTokens
from .chat_agent import Chats, Settings
from .users import LoginThrottle, UserError, UserStore

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
COOKIE = "jelibox_session"
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")


class SecurityHeaders(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/"):         # check for a newer file every time (a cheap 304): after an update
            response.headers.setdefault("Cache-Control", "no-cache")   # the browser must not keep running the old page's scripts
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        return response


def fail(message, status=400, **extra):
    return JSONResponse({"error": message, **extra}, status_code=status)


async def body_of(request):
    try:
        data = await request.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def create_app(users_path=None, base_dir=BASE_DIR):
    store = UserStore(users_path or os.path.join(base_dir, "configs", "_users.json"))
    agent_tokens = AgentTokens()
    access = Access(os.path.join(os.path.dirname(store.path), "_access.json"), base_dir)
    chats = Chats(Settings(os.path.join(os.path.dirname(store.path), "_claude.json")), agent_tokens, base_dir)
    throttle = LoginThrottle()
    jobs = JobManager()
    uploads = Uploads(os.path.join(base_dir, "temp", "uploads"))
    downloads = Downloads(os.path.join(base_dir, "temp", "downloads"))
    trainer = TrainingManager(base_dir)
    streams = Streams(base_dir)

    # ---------------------------------------------------------------- guards
    def user_of(request):
        return store.user_for_token(request.cookies.get(COOKIE))

    def guard(request, admin=False, agent=False, write=False):
        """(user, None) when the call may go on, else (None, the error response to send). An agent token
        (`Authorization: Bearer jb_...`) is only accepted where `agent` is set (the /api/agent routes), and needs a
        token that may write where `write` is set; it is not a session, so no cookie or X-Jelibox header is involved."""
        header = request.headers.get("authorization", "")
        if header.lower().startswith("bearer "):
            record = agent_tokens.verify(header[7:].strip())
            if record is None:
                return None, fail("This agent token is not valid (any more).", 401)
            if not agent or admin:
                return None, fail("An agent token can only use /api/agent.", 403)
            if write and not record["write"]:
                return None, fail("This agent token is read-only.", 403)
            return {"name": "agent:" + record["name"], "admin": False, "must_change": False, "agent": record}, None
        if request.method not in SAFE_METHODS:
            if request.headers.get("x-jelibox") != "1":
                return None, fail("Missing X-Jelibox header.", 403)
            origin = request.headers.get("origin")
            if origin and origin.split("://", 1)[-1] != request.headers.get("host"):
                return None, fail("Wrong origin.", 403)
        user = user_of(request)
        if user is None:
            return None, fail("Sign in first.", 401)
        if user["must_change"]:
            return None, fail("Choose a new password first.", 403, must_change=True)
        if admin and not user["admin"]:
            return None, fail("Only an administrator can do this.", 403)
        refused = check_rule(request, user)
        return (None, refused) if refused else (user, None)

    def check_rule(request, user):
        """The rights table of access.RULES for this route: None when the account may go on, else the error."""
        if user["admin"]:
            return None
        route = request.scope.get("route")
        rule = RULES.get((getattr(route, "path", None), request.method if request.method != "HEAD" else "GET"))
        if rule in ("signed", "handler"):
            return None
        if rule == "any_manager":
            return None if access.any_manager(user) else fail("Only a manager can do this.", 403)
        if rule in WS_RIGHTS:
            params = request.path_params
            name = params.get("name") if route.path.startswith("/api/workspaces/") else None
            name = name or workspace_manager.workspace_name_for(params.get("instance", ""))
            if access.can(user, name, rule):
                return None
            if not access.can(user, name, "view"):
                return fail("You have no access to this workspace.", 404)
            return fail({"annotate": "Your role in this workspace cannot annotate.", "review": "Only a reviewer can do this.",
                         "manage": "Only a manager of this workspace can do this."}[rule], 403)
        return fail("Only an administrator can do this.", 403)
    guard.access = access                                          # for the routes that find their workspace themselves

    def set_session(response, name):
        response.set_cookie(COOKIE, store.make_token(name), max_age=7 * 24 * 3600, httponly=True, samesite="strict",
                            path="/")

    # ---------------------------------------------------------------- session
    async def login(request):
        data = await body_of(request)
        name, password = str(data.get("username", "")).strip(), str(data.get("password", ""))
        key = ((request.client.host if request.client else "?"), name.lower())
        wait = throttle.wait(key)
        if wait:
            return fail(f"Too many wrong passwords. Try again in {wait} s.", 429, retry_after=wait)
        user = await run_in_threadpool(store.verify, name, password)
        if user is None:
            throttle.failed(key)
            return fail("Wrong user name or password.", 401)
        throttle.succeeded(key)
        response = JSONResponse({"user": with_roles(user)})
        set_session(response, user["name"])
        return response

    async def logout(request):
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE, path="/")
        return response

    def with_roles(user):
        """The account and its roles per workspace (the page shows what it may use)."""
        return {**user, "roles": access.of_user(user["name"]), "manager": access.any_manager(user)} if user else None

    async def me(request):
        return JSONResponse({"user": with_roles(user_of(request))})

    async def change_password(request):
        user = user_of(request)
        if user is None:
            return fail("Sign in first.", 401)
        if request.headers.get("x-jelibox") != "1":
            return fail("Missing X-Jelibox header.", 403)
        data = await body_of(request)
        if await run_in_threadpool(store.verify, user["name"], str(data.get("old", ""))) is None:
            return fail("The current password is wrong.", 400)
        try:
            await run_in_threadpool(store.set_password, user["name"], str(data.get("new", "")))
        except UserError as exc:
            return fail(str(exc))
        response = JSONResponse({"user": with_roles(store.get(user["name"]))})
        set_session(response, user["name"])                       # the old cookie died with the old epoch
        return response

    # ---------------------------------------------------------------- users (admin)
    async def users(request):
        user, error = guard(request, admin=True)
        if error:
            return error
        if request.method == "GET":
            return JSONResponse({"users": store.users()})
        data = await body_of(request)
        try:
            created = await run_in_threadpool(store.add, str(data.get("username", "")), str(data.get("password", "")),
                                              bool(data.get("admin")))
        except UserError as exc:
            return fail(str(exc))
        return JSONResponse({"user": created}, status_code=201)

    async def user_item(request):
        user, error = guard(request, admin=True)
        if error:
            return error
        name = request.path_params["name"]
        try:
            if request.method == "DELETE":
                if name.lower() == user["name"].lower():
                    return fail("You cannot delete your own account.")
                await run_in_threadpool(store.delete, name)
                await run_in_threadpool(access.forget_user, name)
            else:                                                  # reset: the person must pick a new one at next login
                data = await body_of(request)
                await run_in_threadpool(store.set_password, name, str(data.get("password", "")), True)
        except UserError as exc:
            return fail(str(exc))
        return JSONResponse({"ok": True})

    async def user_roles(request):
        """The roles of an account in every workspace (GET), or in one: {workspace, roles} (PUT)."""
        user, error = guard(request, admin=True)
        if error:
            return error
        name = request.path_params["name"]
        target = store.get(name)
        if target is None:
            return fail("That user does not exist.", 404)
        if request.method == "PUT":
            data = await body_of(request)
            workspace = str(data.get("workspace", ""))
            if workspace not in workspace_manager.list_workspaces():
                return fail("That workspace does not exist.")
            roles = data.get("roles") if isinstance(data.get("roles"), list) else []
            await run_in_threadpool(access.set_roles, target["name"], workspace, roles)
        return JSONResponse({"user": target["name"], "admin": target["admin"], "roles": access.of_user(target["name"]),
                             "workspaces": sorted(workspace_manager.list_workspaces())})

    # ---------------------------------------------------------------- workspaces
    def workspace_rows(user):
        rows = []
        listed = workspace_manager.list_workspaces()
        for name in access.visible(user, list(listed)):
            instances = listed[name]
            stats = workspace_counts.get_or_empty(name)
            rows.append({
                "name": name, "images": stats["images"], "counted": stats["counted"], "tasks": wcfg.tasks_of(name),
                "instances": [{"name": inst, "images": workspace_counts.instance_images(name, inst)}
                              for inst in instances],
                "roles": sorted(access.rights(user, name)),
            })
        return rows

    async def workspaces(request):
        user, error = guard(request)
        if error:
            return error
        return JSONResponse({"workspaces": await run_in_threadpool(workspace_rows, user)})

    async def recount(request):
        user, error = guard(request)
        if error:
            return error
        await run_in_threadpool(workspace_counts.recount_all)
        return JSONResponse({"workspaces": await run_in_threadpool(workspace_rows, user)})

    # ---------------------------------------------------------------- modes
    def modes_payload(task):
        return {"mode": assistant_modes.get_mode(task), "task": task,
                "modes": [{"id": m[0], "title": m[1], "summary": m[2], "needs": m[3]} for m in assistant_modes.MODES]}

    async def modes(request):
        user, error = guard(request)
        if error:
            return error
        task = task_from(request) or tasks.DEFAULT
        if not tasks.valid(task):
            return fail("Unknown task.")
        if request.method == "PUT":
            data = await body_of(request)
            try:
                assistant_modes.set_mode(str(data.get("mode", "")), task)
            except ValueError as exc:
                return fail(str(exc))
        return JSONResponse(modes_payload(task))

    # ---------------------------------------------------------------- tasks
    async def task_list(request):
        user, error = guard(request)
        if error:
            return error
        return JSONResponse({"tasks": [{"id": t, "title": title, "color": color, "ready": ready}
                                       for t, title, color, ready in tasks.TASKS]})

    async def copy_task(request):
        user, error = guard(request)
        if error:
            return error
        data = await body_of(request)
        task = str(data.get("task", ""))
        if task not in tasks.READY:
            return fail("That task is not available in this version.")
        name = request.path_params["name"]
        try:
            with change_lock:
                result = await run_in_threadpool(workspace_manager.copy_to_task, name, task, data.get("source"))
        except ValueError as exc:
            return fail(str(exc))
        return JSONResponse(result)

    # ---------------------------------------------------------------- page
    async def index(request):
        return FileResponse(os.path.join(STATIC_DIR, "index.html"), headers={"Cache-Control": "no-store"})

    async def not_found(request):
        return fail("Not found.", 404)

    async def system(request):
        user, error = guard(request)
        if error:
            return error
        return JSONResponse(await run_in_threadpool(sysmon.snapshot, base_dir))

    async def health(request):
        return JSONResponse({"ok": True, "name": "jelibox"})

    routes = [
        Route("/", index),
        Route("/api/health", health),
        Route("/api/system", system),
        Route("/api/login", login, methods=["POST"]),
        Route("/api/logout", logout, methods=["POST"]),
        Route("/api/me", me),
        Route("/api/password", change_password, methods=["POST"]),
        Route("/api/users", users, methods=["GET", "POST"]),
        Route("/api/users/{name}", user_item, methods=["DELETE", "POST"]),
        Route("/api/users/{name}/roles", user_roles, methods=["GET", "PUT"]),
        Route("/api/workspaces", workspaces),
        Route("/api/workspaces/recount", recount, methods=["POST"]),
        Route("/api/mode", modes, methods=["GET", "PUT"]),
        Route("/api/tasks", task_list),
        Route("/api/workspaces/{name}/tasks", copy_task, methods=["POST"]),
        *workspaces_api.routes(guard, jobs, uploads, base_dir),
        *analysis_api.routes(guard, jobs, base_dir),
        *editor_api.routes(guard, base_dir),
        *assignments_api.routes(guard, base_dir, store),
        *assistant_api.routes(guard, jobs, base_dir),
        *agent_api.routes(guard, jobs, base_dir, agent_tokens),
        *chat_api.routes(guard, base_dir, chats),
        *export_api.routes(guard, jobs, base_dir, downloads, trainer),
        *stream_api.routes(guard, jobs, base_dir, streams),
        Route("/api/{rest:path}", not_found),
        Mount("/static", StaticFiles(directory=STATIC_DIR), name="static"),
    ]
    app = Starlette(routes=routes, middleware=[Middleware(SecurityHeaders)])
    app.state.store = store
    app.state.access = access
    app.state.agent_tokens = agent_tokens
    app.state.chats = chats
    app.state.trainer = trainer
    app.state.jobs = jobs
    app.state.downloads = downloads
    app.state.streams = streams
    return app
