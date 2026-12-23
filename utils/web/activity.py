"""
The activity log of a task of a workspace (COLLAB_PLAN.md step 3): one JSON line per save, submit, approve and reject.

    annotations/log/<workspace>/<task>.jsonl    {"t": epoch seconds, "user", "picture", "action", "objects"?, "note"?}

The reviewer sees who made a picture; the manager gets numbers per annotator (team_stats). Appending is all that
happens on a save, so the log costs nothing noticeable. No tkinter, no torch.
"""
import json
import os
import threading
import time

from .. import tasks

ACTIONS = ("save", "submit", "approve", "reject")
IDLE_GAP = 600              # seconds: a longer pause between two saves is a break, not work
_lock = threading.Lock()


def path_for(base_dir, workspace, task):
    return os.path.join(base_dir, tasks.ANNOTATIONS, "log", workspace, task + ".jsonl")


def append(base_dir, workspace, task, user, picture, action, **extra):
    """Write one line (never a reason to fail the work it records)."""
    line = {"t": round(time.time(), 1), "user": user, "picture": picture, "action": action, **extra}
    path = path_for(base_dir, workspace, task)
    try:
        with _lock:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"[activity] could not write {path}: {exc}")


def read(base_dir, workspace, task):
    out = []
    try:
        with open(path_for(base_dir, workspace, task), encoding="utf-8") as f:
            for raw in f:
                try:
                    line = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(line, dict) and line.get("action") in ACTIONS:
                    out.append(line)
    except OSError:
        pass
    return out


def last_saver(lines, picture):
    """(user, time) of the last save of a picture, or (None, None)."""
    for line in reversed(lines):
        if line["picture"] == picture and line["action"] == "save":
            return line.get("user"), line.get("t")
    return None, None


def team_stats(lines):
    """Per account: pictures saved, submitted, approved / rejected (decisions on their pictures), active hours (time
    between saves, pauses over IDLE_GAP left out), pictures per hour and the share rejected."""
    people, maker = {}, {}
    for line in sorted(lines, key=lambda l: l.get("t", 0)):
        user, action = line.get("user"), line["action"]
        if action in ("save", "submit"):
            p = people.setdefault(user, {"user": user, "saved": set(), "submitted": 0, "approved": 0, "rejected": 0,
                                         "seconds": 0.0, "last": None})
            if action == "save":
                p["saved"].add(line["picture"])
                if p["last"] is not None and 0 < line["t"] - p["last"] <= IDLE_GAP:
                    p["seconds"] += line["t"] - p["last"]
                p["last"] = line["t"]
                maker[line["picture"]] = user
            else:
                p["submitted"] += 1
                maker[line["picture"]] = user
        elif action in ("approve", "reject"):
            owner = people.get(maker.get(line["picture"]))
            if owner is not None:
                owner["approved" if action == "approve" else "rejected"] += 1
    rows = []
    for p in people.values():
        hours = p["seconds"] / 3600
        decided = p["approved"] + p["rejected"]
        rows.append({"user": p["user"], "saved": len(p["saved"]), "submitted": p["submitted"], "approved": p["approved"],
                     "rejected": p["rejected"], "hours": round(hours, 2),
                     "per_hour": round(len(p["saved"]) / hours, 1) if hours >= 0.05 else None,
                     "rejected_share": round(p["rejected"] / decided, 3) if decided else None})
    return sorted(rows, key=lambda r: r["user"] or "")
