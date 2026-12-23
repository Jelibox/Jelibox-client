"""
Assignments (COLLAB_PLAN.md step 2): a manager hands a number of pictures of one task of a workspace to an annotator,
with a deadline. One file per workspace:

    annotations/assignments/<workspace>.json
    {"assignments": [{"id", "task", "annotator", "by", "created", "deadline" (epoch seconds), "note",
                      "pictures": {name: {"status": "todo" | "submitted" | "approved" | "rejected", "note": ""}}}]}

A picture is in at most one assignment of a task. The annotator sees only their pictures and changes them while they are
to do or rejected; Submit sends the saved ones for review (step 3 approves / rejects them). Passing the deadline only
marks the assignment late. No tkinter, no torch.
"""
import json
import os
import secrets
import threading
import time

from .. import tasks, workspace_manager as wm
from .editing import EditError, IMAGE_TYPES

EDITABLE = ("todo", "rejected")
STATUSES = ("todo", "submitted", "approved", "rejected")
MAX_PICTURES = 100000
_locks = {}
_guard = threading.Lock()


def path_for(base_dir, workspace):
    return os.path.join(base_dir, tasks.ANNOTATIONS, "assignments", workspace + ".json")


def _lock(path):
    with _guard:
        return _locks.setdefault(path, threading.Lock())


class Assignments:
    def __init__(self, base_dir, workspace):
        self.base_dir, self.workspace = base_dir, workspace
        self.path = path_for(base_dir, workspace)
        self.lock = _lock(self.path)

    # ---------------------------------------------------------------- file
    def read(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return []
        items = data.get("assignments") if isinstance(data, dict) else None
        return [a for a in items or [] if isinstance(a, dict) and isinstance(a.get("pictures"), dict)]

    def _write(self, items):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"assignments": items}, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path)

    def _find(self, items, assignment_id):
        for a in items:
            if a.get("id") == assignment_id:
                return a
        raise EditError("That assignment does not exist (any more).")

    # ---------------------------------------------------------------- what an annotator sees
    def of(self, user_name, task):
        """{picture: {"status", "note"}} of an annotator's assignments in one task."""
        key = str(user_name).lower()
        return {name: p for a in self.read() if a.get("task") == task and str(a.get("annotator", "")).lower() == key
                for name, p in a["pictures"].items()}

    # ---------------------------------------------------------------- what a manager does
    def free_pictures(self, task):
        """The pictures of the workspace (every dataset folder, in order) that have no label in this task and are in no
        assignment of this task: what a new assignment takes."""
        taken = {n for a in self.read() if a.get("task") == task for n in a["pictures"]}
        labels = tasks.labels_dir(self.base_dir, task, self.workspace)
        try:
            saved = {os.path.splitext(f)[0] for f in os.listdir(labels) if f.endswith(".txt")}
        except OSError:
            saved = set()
        out = []
        for instance in wm.list_workspaces().get(self.workspace, []):
            folder = wm.instance_path(instance)
            try:
                names = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_TYPES))
            except OSError:
                continue
            out += [n for n in names if n not in taken and os.path.splitext(n)[0] not in saved]
        return out

    def create(self, task, annotator, count, deadline, note, by):
        if not tasks.valid(task):
            raise EditError("Unknown task.")
        try:
            count, deadline = int(count), float(deadline)
        except (TypeError, ValueError):
            raise EditError("Give the number of pictures and the deadline.")
        if not 1 <= count <= MAX_PICTURES:
            raise EditError(f"An assignment has 1 to {MAX_PICTURES} pictures.")
        if deadline <= time.time():
            raise EditError("The deadline is already past.")
        with self.lock:
            free = self.free_pictures(task)
            if not free:
                raise EditError("Every picture of this task is labelled or assigned already.")
            items = self.read()
            item = {"id": secrets.token_hex(6), "task": task, "annotator": annotator, "by": by, "created": int(time.time()),
                    "deadline": int(deadline), "note": str(note or "")[:500],
                    "pictures": {n: {"status": "todo", "note": ""} for n in free[:count]}}
            items.append(item)
            self._write(items)
        return item

    def extend(self, assignment_id, deadline):
        try:
            deadline = float(deadline)
        except (TypeError, ValueError):
            raise EditError("Give the new deadline.")
        with self.lock:
            items = self.read()
            self._find(items, assignment_id)["deadline"] = int(deadline)
            self._write(items)

    def move(self, assignment_id, annotator, by):
        """The pictures still to do (or rejected) go to another annotator in a new assignment with the same deadline."""
        with self.lock:
            items = self.read()
            old = self._find(items, assignment_id)
            moving = {n: p for n, p in old["pictures"].items() if p.get("status") in EDITABLE}
            if not moving:
                raise EditError("Nothing is left to do in this assignment.")
            if str(annotator).lower() == str(old["annotator"]).lower():
                raise EditError("Choose another annotator.")
            for n in moving:
                del old["pictures"][n]
            items.append({"id": secrets.token_hex(6), "task": old["task"], "annotator": annotator, "by": by,
                          "created": int(time.time()), "deadline": old["deadline"], "note": old.get("note", ""),
                          "pictures": moving})
            if not old["pictures"]:
                items.remove(old)
            self._write(items)
        return len(moving)

    def cancel(self, assignment_id):
        """Drop an assignment: its pictures are free again (their labels stay)."""
        with self.lock:
            items = self.read()
            items.remove(self._find(items, assignment_id))
            self._write(items)

    def submit(self, user_name, task, saved):
        """The annotator's pictures that are to do / rejected and saved (`saved(name)`) go to review. Returns their names."""
        key, sent = str(user_name).lower(), []
        with self.lock:
            items = self.read()
            for a in items:
                if a.get("task") != task or str(a.get("annotator", "")).lower() != key:
                    continue
                for name, p in a["pictures"].items():
                    if p.get("status") in EDITABLE and saved(name):
                        p.update(status="submitted", submitted=int(time.time()))
                        sent.append(name)
            if sent:
                self._write(items)
        return sent

    # ---------------------------------------------------------------- review (step 3)
    def status_of(self, name, task):
        """{"status", "note", "annotator"} of a picture in its assignment of this task, or None."""
        for a in self.read():
            if a.get("task") == task and name in a["pictures"]:
                return {**a["pictures"][name], "annotator": a.get("annotator")}
        return None

    def queue(self, task):
        """The submitted pictures of a task, oldest first: [{"picture", "annotator", "submitted"}]."""
        rows = [{"picture": n, "annotator": a.get("annotator"), "submitted": p.get("submitted", 0)}
                for a in self.read() if a.get("task") == task for n, p in a["pictures"].items() if p.get("status") == "submitted"]
        return sorted(rows, key=lambda r: (r["submitted"], r["picture"]))

    def decide(self, name, task, approve, note, reviewer):
        """Approve a submitted picture, or reject it with a note (it goes back to its annotator)."""
        note = str(note or "").strip()[:500]
        if not approve and not note:
            raise EditError("Say what to fix: a rejected picture goes back to its annotator with your note.")
        with self.lock:
            items = self.read()
            for a in items:
                p = a["pictures"].get(name) if a.get("task") == task else None
                if p is None:
                    continue
                if p.get("status") != "submitted":
                    raise EditError("This picture is not waiting for review (any more).")
                p.update(status="approved" if approve else "rejected", note="" if approve else note,
                         reviewer=reviewer, decided=int(time.time()))
                self._write(items)
                return a.get("annotator")
        raise EditError("This picture is in no assignment.")

    def forget_pictures(self, names):
        """Pictures that were deleted leave their assignments."""
        names = set(names)
        with self.lock:
            items = self.read()
            changed = False
            for a in items:
                for n in names & set(a["pictures"]):
                    del a["pictures"][n]
                    changed = True
            if changed:
                self._write([a for a in items if a["pictures"]])

    def delete_all(self):
        try:
            os.remove(self.path)
        except OSError:
            pass


def summary(item, saved=None, now=None):
    """An assignment for the page: counts per status, how many are saved, late or not."""
    counts = {s: 0 for s in STATUSES}
    for p in item["pictures"].values():
        counts[p.get("status", "todo")] = counts.get(p.get("status", "todo"), 0) + 1
    open_left = counts["todo"] + counts["rejected"]
    out = {k: item.get(k) for k in ("id", "task", "annotator", "by", "created", "deadline", "note")}
    out.update(total=len(item["pictures"]), counts=counts,
               late=bool(open_left) and item.get("deadline", 0) < (now or time.time()))
    if saved is not None:
        out["saved"] = sum(1 for n, p in item["pictures"].items() if p.get("status") in EDITABLE and saved(n))
    return out
