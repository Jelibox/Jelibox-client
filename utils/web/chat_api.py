"""
Claude Code in the page: /api/claude (is Claude Code installed and signed in on this server; the administrator picks the
model) and the chat /api/ws/<dataset>/chat. See chat_agent.py for what it can and cannot do.
"""
import os

from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from . import chat_agent
from .editing import EditError, Workspace, task_from


def fail(message, status=400, **extra):
    return JSONResponse({"error": message, **extra}, status_code=status)


async def body_of(request):
    try:
        data = await request.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def routes(guard, base_dir, chats):
    probe, settings = chats.probe, chats.settings

    async def status(request):
        """Anyone signed in sees whether Claude Code is ready; only an administrator changes the model."""
        user, error = guard(request, admin=request.method != "GET")
        if error:
            return error
        if request.method == "PUT":
            data = await body_of(request)
            try:
                await run_in_threadpool(settings.save, data.get("model"), data.get("code"), data.get("auto_hours"))
            except ValueError as exc:
                return fail(str(exc))
        state = await run_in_threadpool(probe.status, request.query_params.get("recheck") == "1" or request.method == "PUT")
        return JSONResponse({**state, "plan": await run_in_threadpool(chats.plan.get)})

    async def chat_of(request, ready=False):
        user, error = guard(request)
        if error:
            return None, error
        if ready:
            state = await run_in_threadpool(probe.status)
            if not state["installed"]:
                return None, fail("Claude Code is not installed on this server.", 409, not_ready=True)
            if not state["logged_in"]:
                return None, fail("Claude Code is not signed in on this server.", 409, not_ready=True)
        try:
            ws = await run_in_threadpool(Workspace, base_dir, request.path_params["instance"], task_from(request))
        except EditError as exc:
            return None, fail(str(exc), 404 if "does not exist" in str(exc) else 400)
        host, port = (request.scope.get("server") or ("127.0.0.1", 8420))[:2]
        return chats.get(user, ws, f"http://127.0.0.1:{port}"), None          # the mcp server runs on this machine

    async def view(request):
        chat, error = await chat_of(request)
        if error:
            return error
        try:
            since = int(request.query_params.get("since", 0))
        except ValueError:
            since = 0
        return JSONResponse(chat.view(since))

    async def send(request):
        chat, error = await chat_of(request, ready=True)
        if error:
            return error
        text = str((await body_of(request)).get("text", "")).strip()
        if not text:
            return fail("Write a message first.")
        try:
            chat.send(text[:8000])
        except RuntimeError as exc:
            return fail(str(exc), 409)
        return JSONResponse({"ok": True})

    async def stop(request):
        chat, error = await chat_of(request)
        if error:
            return error
        chat.stop()
        return JSONResponse({"ok": True})

    async def model(request):
        chat, error = await chat_of(request)
        if error:
            return error
        try:
            chat.set_model(str((await body_of(request)).get("model", "")).strip().lower().replace("default", ""))
        except ValueError as exc:
            return fail(str(exc))
        return JSONResponse({"ok": True})

    async def artifacts(request):
        user, error = guard(request)
        if error:
            return error
        return JSONResponse({"artifacts": await run_in_threadpool(chat_agent.list_artifacts, base_dir)})

    async def artifact(request):
        """One page Claude made, to be shown in a sandboxed iframe: scripts may run but it has no access to this site
        (no cookies, no API) and cannot load anything from the network."""
        user, error = guard(request)
        if error:
            return error
        name = request.path_params["name"]
        path = os.path.join(chat_agent.work_dirs(base_dir)[1], name)
        if not chat_agent.ARTIFACT.match(name) or not os.path.isfile(path):
            return fail("No such page.", 404)
        return FileResponse(path, media_type="text/html; charset=utf-8", headers={
            "Content-Security-Policy": "sandbox allow-scripts; default-src 'none'; img-src data: blob:; style-src 'unsafe-inline'; "
                                       "script-src 'unsafe-inline'; font-src data:; frame-ancestors 'self'",
            "X-Frame-Options": "SAMEORIGIN", "Cache-Control": "no-store"})

    async def reset(request):
        chat, error = await chat_of(request)
        if error:
            return error
        try:
            chat.reset()
        except RuntimeError as exc:
            return fail(str(exc), 409)
        return JSONResponse({"ok": True})

    c = "/api/ws/{instance}/chat"
    return [Route("/api/claude", status, methods=["GET", "PUT"]),
            Route(c, view), Route(c + "/send", send, methods=["POST"]),
            Route(c + "/stop", stop, methods=["POST"]), Route(c + "/reset", reset, methods=["POST"]),
            Route(c + "/model", model, methods=["POST"]),
            Route("/api/claude/artifacts", artifacts), Route("/api/claude/artifacts/{name}", artifact)]
