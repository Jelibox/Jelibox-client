"""
Who may do what (COLLAB_PLAN.md). Roles are given PER WORKSPACE by the super admin (the `admin` flag of an account),
like Discord roles: an account can hold several in one workspace and its rights are their union. An account with no
role in a workspace does not see it. The super admin needs no role and may do everything.

    configs/_access.json   {"grants": [{"user": "budi", "workspace": "cat", "roles": ["annotator", "reviewer"]}]}

Every route is listed in RULES (path template, method) -> what it needs; app.guard() checks it for every call, and a
route that is not listed is refused to everyone but the super admin (tests check that RULES covers every route):

    signed      any signed-in account (pages that need no workspace)
    any_manager a manager of at least one workspace (uploads, scans, the server folder browser ...)
    view / annotate / review / manage   that right in the workspace named by the path ({instance} or {name})
    handler     signed in; the route finds its workspace itself (a token, a job, the running training) and checks it
    admin       the super admin only

Picture level (the editor): a manager sees and edits every picture, a reviewer sees every picture, an annotator only
the pictures assigned to them in that task (assignments.py) and changes them while they are to do or rejected.
"""
import json
import os
import threading

ROLES = ("annotator", "reviewer", "manager")
ROLE_RIGHTS = {"annotator": {"view", "annotate"}, "reviewer": {"view", "review"},
               "manager": {"view", "annotate", "review", "manage"}}
WS_RIGHTS = ("view", "annotate", "review", "manage")

_I, _N = "/api/ws/{instance}", "/api/workspaces/{name}"
RULES = {
    ("/api/system", "GET"): "signed", ("/api/tasks", "GET"): "signed", ("/api/workspaces", "GET"): "signed",
    ("/api/mode", "GET"): "signed", ("/api/mode", "PUT"): "admin",
    ("/api/users", "GET"): "admin", ("/api/users", "POST"): "admin",
    ("/api/users/{name}", "DELETE"): "admin", ("/api/users/{name}", "POST"): "admin",
    ("/api/users/{name}/roles", "GET"): "admin", ("/api/users/{name}/roles", "PUT"): "admin",
    ("/api/workspaces/recount", "POST"): "any_manager",
    (_N + "/tasks", "POST"): "manage", (_N + "/stats", "GET"): "manage", (_N, "DELETE"): "admin",
    (_N + "/instances/{instance}", "DELETE"): "manage", (_N + "/analysis", "POST"): "manage",
    ("/api/analysis/{token}/view", "POST"): "handler", ("/api/analysis/{token}/examples", "POST"): "handler",
    ("/api/analysis/{token}/remove-small", "POST"): "handler",
    ("/api/jobs/{job_id}", "GET"): "handler", ("/api/jobs/{job_id}/cancel", "POST"): "handler",
    ("/api/folders", "GET"): "any_manager", ("/api/uploads", "POST"): "any_manager",
    ("/api/uploads/{upload_id}/file", "PUT"): "any_manager", ("/api/uploads/{upload_id}", "DELETE"): "any_manager",
    ("/api/scan", "POST"): "any_manager", ("/api/scan/start", "POST"): "any_manager", ("/api/import", "POST"): "handler",
    # the editor
    (_I, "GET"): "view", (_I + "/image/{name}", "GET"): "view", (_I + "/annotations/{name}", "GET"): "view",
    # saving: who may change WHICH picture is decided per picture (can_edit: own assigned, or a submitted one to review)
    (_I + "/annotations/{name}", "PUT"): "view", (_I + "/images/{name}", "DELETE"): "manage",
    (_I + "/tag/{name}", "PUT"): "manage", (_I + "/by-class", "GET"): "view", (_I + "/classes", "GET"): "view",
    (_I + "/classes", "POST"): "manage", (_I + "/classes/{class_name}", "DELETE"): "manage",
    (_I + "/skeleton", "GET"): "view", (_I + "/skeleton", "PUT"): "manage",
    # Label Assistant: Infer on the open picture for everyone who annotates, the rest for managers
    (_I + "/assistant", "GET"): "view", (_I + "/assistant", "PUT"): "manage", (_I + "/assistant/inspect", "POST"): "manage",
    (_I + "/assistant/references", "POST"): "manage", (_I + "/infer", "POST"): "annotate",
    (_I + "/autoannotate", "POST"): "manage",
    # Claude: its tools (a page user; agent tokens carry their own workspace list), its runs, the chat
    ("/api/agent/workspaces", "GET"): "any_manager", ("/api/agent/jobs/{id}", "GET"): "handler",
    ("/api/agent/jobs/{id}", "POST"): "handler",
    (_I + "/agent/runs", "GET"): "view", (_I + "/agent/runs/{run}", "GET"): "view", (_I + "/agent/pending", "GET"): "view",
    (_I + "/agent/runs/{run}/{action}", "POST"): "review",
    ("/api/claude", "GET"): "signed", ("/api/claude", "PUT"): "admin",
    ("/api/claude/artifacts", "GET"): "any_manager", ("/api/claude/artifacts/{name}", "GET"): "any_manager",
    # export, training, stream
    ("/api/assignments/mine", "GET"): "signed",
    (_N + "/assignments", "GET"): "manage", (_N + "/assignments", "POST"): "manage",
    (_N + "/assignments/{id}", "PUT"): "manage", (_N + "/assignments/{id}", "DELETE"): "manage",
    (_I + "/submit", "POST"): "annotate",
    (_I + "/review", "GET"): "review", (_I + "/review/{name}", "POST"): "review",
    (_N + "/activity", "GET"): "manage",
    ("/api/downloads/{token}", "GET"): "signed", ("/api/train", "GET"): "handler",
    ("/api/train/pause", "POST"): "handler", ("/api/train/finish-early", "POST"): "handler",
    ("/api/train/stop", "POST"): "handler", ("/api/train/dismiss", "POST"): "handler",
    ("/api/stream/upload", "PUT"): "any_manager", ("/api/stream/youtube", "POST"): "any_manager",
    ("/api/stream/clear-cache", "POST"): "any_manager", ("/api/stream/{sid}", "GET"): "any_manager",
    ("/api/stream/{sid}", "POST"): "any_manager", ("/api/stream/{sid}/stop", "POST"): "any_manager",
    ("/api/stream/{sid}/feed", "GET"): "any_manager",
}
for _path in ("/ws/{instance}/images", "/ws/{instance}/config", "/ws/{instance}/duplicates", "/ws/{instance}/runs/{run}/diff",
              "/ws/{instance}/annotations/{name}", "/ws/{instance}/view/{name}", "/ws/{instance}/sheet",
              "/ws/{instance}/suspects", "/ws/{instance}/runs/{run}"):
    RULES[("/api/agent" + _path, "GET")] = "manage"
for _path in ("/ws/{instance}/runs", "/ws/{instance}/runs/{run}/finish", "/ws/{instance}/runs/{run}/edits",
              "/ws/{instance}/runs/{run}/delete-images", "/ws/{instance}/runs/{run}/autoannotate"):
    RULES[("/api/agent" + _path, "POST")] = "manage"
RULES[("/api/agent/ws/{instance}/runs/{run}/annotations/{name}", "PUT")] = "manage"
for _path in ("/chat", "/chat/send", "/chat/stop", "/chat/reset", "/chat/model"):
    RULES[(_I + _path, "GET" if _path == "/chat" else "POST")] = "manage"
for _path, _methods in (("/export/dataset", ("GET", "POST")), ("/export/model", ("GET", "POST")), ("/augment/catalog", ("GET",)),
                        ("/augment/previews", ("POST",)), ("/augment/thumbnails", ("POST",)), ("/augment/sample", ("GET", "PUT")),
                        ("/train", ("GET", "POST")), ("/train/recount", ("POST",)), ("/train/resplit", ("POST",)),
                        ("/train/checkpoint", ("GET",)), ("/stream", ("GET",)), ("/stream/start", ("POST",))):
    for _m in _methods:
        RULES[(_I + _path, _m)] = "manage"
OPEN = {("/", "GET"), ("/api/health", "GET"), ("/api/login", "POST"), ("/api/logout", "POST"), ("/api/me", "GET"),
        ("/api/password", "POST"), ("/api/{rest:path}", "GET")}          # no account needed, or they check it themselves


class Access:
    def __init__(self, path, base_dir):
        self.path, self.base_dir = path, base_dir
        self.lock = threading.Lock()

    def _read(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return []
        grants = data.get("grants") if isinstance(data, dict) else None
        return [g for g in grants or [] if isinstance(g, dict) and isinstance(g.get("user"), str)
                and isinstance(g.get("workspace"), str) and isinstance(g.get("roles"), list)]

    def _write(self, grants):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"grants": grants}, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)

    # ---------------------------------------------------------------- reading
    def roles(self, user_name, workspace):
        """The roles of an account in a workspace (a set)."""
        key = str(user_name).lower()
        return {r for g in self._read() if g["user"].lower() == key and g["workspace"] == workspace
                for r in g["roles"] if r in ROLES}

    def of_user(self, user_name):
        """{workspace: [roles]} of an account."""
        key = str(user_name).lower()
        out = {}
        for g in self._read():
            if g["user"].lower() == key:
                roles = [r for r in ROLES if r in g["roles"]]
                if roles:
                    out[g["workspace"]] = roles
        return out

    def users_with(self, workspace, role):
        return sorted(g["user"] for g in self._read() if g["workspace"] == workspace and role in g["roles"])

    # ---------------------------------------------------------------- writing (super admin)
    def set_roles(self, user_name, workspace, roles):
        roles = [r for r in ROLES if r in set(roles or [])]
        with self.lock:
            grants = [g for g in self._read() if not (g["user"].lower() == str(user_name).lower() and g["workspace"] == workspace)]
            if roles:
                grants.append({"user": user_name, "workspace": workspace, "roles": roles})
            self._write(grants)

    def forget_user(self, user_name):
        with self.lock:
            self._write([g for g in self._read() if g["user"].lower() != str(user_name).lower()])

    def forget_workspace(self, workspace):
        with self.lock:
            self._write([g for g in self._read() if g["workspace"] != workspace])

    # ---------------------------------------------------------------- checks
    def rights(self, user, workspace):
        """The rights of a signed-in account in a workspace (a set; everything for the super admin)."""
        if user.get("admin"):
            return set(WS_RIGHTS)
        return set().union(*(ROLE_RIGHTS[r] for r in self.roles(user["name"], workspace)))

    def can(self, user, workspace, right):
        return right in self.rights(user, workspace)

    def any_manager(self, user):
        return bool(user.get("admin")) or any("manager" in roles for roles in self.of_user(user["name"]).values())

    def visible(self, user, workspaces):
        """The workspaces of a list this account sees."""
        if user.get("admin"):
            return list(workspaces)
        mine = self.of_user(user["name"])
        return [w for w in workspaces if w in mine]

    def assigned(self, user, workspace, task):
        """{picture: {"status", "note"}} of this account's assignments in a task."""
        from .assignments import Assignments
        return Assignments(self.base_dir, workspace).of(user["name"], task)

    def pictures(self, user, workspace, task):
        """None = every picture of the workspace, else the set of pictures this account may open (an annotator: the
        pictures assigned to them in this task)."""
        rights = self.rights(user, workspace)
        if "manage" in rights or "review" in rights:
            return None
        return set(self.assigned(user, workspace, task)) if "annotate" in rights else set()

    def can_edit(self, user, workspace, picture, task):
        """Saving a picture: a manager any; an annotator one of their own while it is to do or rejected; a reviewer one
        that waits for review (a correction before approving it)."""
        rights = self.rights(user, workspace)
        if "manage" in rights:
            return True
        from .assignments import EDITABLE, Assignments
        mine = self.assigned(user, workspace, task).get(picture) if "annotate" in rights else None
        if mine and mine.get("status") in EDITABLE:
            return True
        if "review" in rights:
            state = Assignments(self.base_dir, workspace).status_of(picture, task)
            return bool(state) and state.get("status") == "submitted"
        return False
