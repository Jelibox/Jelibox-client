"""
Agent runs: everything an AI agent writes to a dataset goes through a run, so a person can review it and take it back.

A run is a folder  annotations/runs/<task>/<workspace>/<run id>/
    meta.json         who (the agent), why (its note), when, and the counts per review state
    p/<picture>.json  one file per picture the run touched: what was there BEFORE (so it can be put back), the version
                      the run left behind, and the review state: pending | accepted | reverted | changed
    pending/<picture> an empty marker while the picture waits for a review (so the editor finds them without reading
                      thousands of files)

Reverting puts the old annotations back, but only when nobody has edited the picture since the run wrote it ("changed":
a person's work is never overwritten). Accepting just closes the question. An agent's pictures are never fed to SAM 2 as
references until somebody accepted them.
"""
import json
import os
import re
import secrets
import time

from .. import tasks
from .editing import Conflict, EditError

_RUN = re.compile(r"^\d{9,12}-[0-9a-f]{4}$")
STATES = ("pending", "accepted", "reverted", "changed")
MAX_EDITS = 2000
MAX_DELETES = 5000
GROW = {"grow_up", "grow_down", "grow_left", "grow_right"}


def _read(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _num(item, key):
    try:
        value = float(item[key])
    except (KeyError, TypeError, ValueError):
        raise EditError(f"{item.get('op')} needs a number: {key}.")
    if value != value or value in (float("inf"), float("-inf")):
        raise EditError(f"{key} must be a finite number.")
    return value


def _apply(boxes, items):
    """The boxes after the operations. Several operations on one box are applied in order; delete and add come last."""
    boxes = [list(b) for b in boxes]
    drop, add = set(), []
    for item in items:
        op = item.get("op")
        if op == "add":
            box = item.get("box")
            if not isinstance(box, (list, tuple)) or len(box) != 5:
                raise EditError("add needs box: [x1,y1,x2,y2,class].")
            add.append(list(box))
            continue
        index = item.get("index")
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(boxes):
            raise EditError(f"No box number {index} (this picture has {len(boxes)}).")
        box = boxes[index]
        x1, y1, x2, y2 = box[:4]
        w, h = x2 - x1, y2 - y1
        if op == "delete":
            drop.add(index)
        elif op in GROW:
            f = _num(item, "factor")
            if f <= 0:
                raise EditError("factor must be above 0.")
            if op == "grow_up":
                box[1] = y2 - h * f
            elif op == "grow_down":
                box[3] = y1 + h * f
            elif op == "grow_left":
                box[0] = x2 - w * f
            else:
                box[2] = x1 + w * f
        elif op == "scale":
            f = _num(item, "factor")
            if f <= 0:
                raise EditError("factor must be above 0.")
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            box[:4] = [cx - w * f / 2, cy - h * f / 2, cx + w * f / 2, cy + h * f / 2]
        elif op == "shift":
            dx, dy = _num(item, "dx"), _num(item, "dy")
            box[:4] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
        elif op == "set_box":
            box[:4] = [_num(item, k) for k in ("x1", "y1", "x2", "y2")]
        elif op == "set_class":
            box[4] = str(item.get("class", ""))
        else:
            raise EditError(f"Unknown op {str(op)[:30]!r}: use grow_up|grow_down|grow_left|grow_right|scale|shift|set_box|set_class|delete|add.")
    return [b for i, b in enumerate(boxes) if i not in drop] + add


class AgentRuns:
    def __init__(self, ws):
        self.ws = ws
        self.root = tasks.runs_dir(ws.base_dir, ws.task, ws.name)

    # ---------------------------------------------------------------- paths
    def _dir(self, run_id):
        if not isinstance(run_id, str) or not _RUN.match(run_id):
            raise EditError("That run does not exist.")
        folder = os.path.join(self.root, run_id)
        if not os.path.isfile(os.path.join(folder, "meta.json")):
            raise EditError("That run does not exist.")
        return folder

    def _pic(self, folder, name):
        return os.path.join(folder, "p", name + ".json")

    def _rec(self, folder, name):
        return _read(self._pic(folder, name))

    def _marker(self, folder, name):
        return os.path.join(folder, "pending", name)

    # ---------------------------------------------------------------- runs
    def start(self, agent, note=""):
        run_id = f"{int(time.time())}-{secrets.token_hex(2)}"
        meta = {"id": run_id, "workspace": self.ws.name, "instance": self.ws.instance, "agent": str(agent)[:60],
                "note": str(note or "")[:500], "created": int(time.time()), "finished": None, "summary": "",
                "counts": {s: 0 for s in STATES}}
        with self.ws.lock:
            _write(os.path.join(self.root, run_id, "meta.json"), meta)
        return meta

    def meta(self, run_id):
        return _read(os.path.join(self._dir(run_id), "meta.json"))

    def finish(self, run_id, summary=""):
        with self.ws.lock:
            folder = self._dir(run_id)
            meta = _read(os.path.join(folder, "meta.json"))
            meta["finished"] = int(time.time())
            meta["summary"] = str(summary or "")[:2000]
            _write(os.path.join(folder, "meta.json"), meta)
        return meta

    def runs(self):
        """Every run of the workspace, newest first."""
        out = []
        try:
            ids = sorted(os.listdir(self.root), reverse=True)
        except OSError:
            return out
        for run_id in ids:
            try:
                meta = _read(os.path.join(self.root, run_id, "meta.json"))
            except (OSError, ValueError):
                continue
            meta["deleting"] = self._deleting_in(run_id)
            out.append(meta)
        return out

    def _deleting_in(self, run_id):
        folder, count = os.path.join(self.root, run_id, "pending"), 0
        try:
            for name in os.listdir(folder):
                with open(os.path.join(folder, name), "r") as f:
                    count += f.read(1) == "d"
        except OSError:
            pass
        return count

    def pending(self):
        """{picture: run id} for every picture still waiting for a review, over all runs."""
        found, here = {}, set(self.ws.images())          # a picture that is gone (deleted by another run) waits for nobody
        try:
            ids = sorted(os.listdir(self.root))
        except OSError:
            return found
        for run_id in ids:
            try:
                for name in os.listdir(os.path.join(self.root, run_id, "pending")):
                    if name in here:
                        found[name] = run_id
            except OSError:
                continue
        return found

    def pictures(self, run_id, state=None, offset=0, limit=200):
        folder = self._dir(run_id)
        try:
            names = sorted(f[:-5] for f in os.listdir(os.path.join(folder, "p")) if f.endswith(".json"))
        except OSError:
            names = []
        out = []
        for name in names:
            rec = _read(self._pic(folder, name))
            if state and rec["review"] != state:
                continue
            out.append({"name": name, "review": rec["review"], "note": rec.get("note", ""), "delete": bool(rec.get("delete"))})
        return {"total": len(out), "pictures": out[offset:offset + limit]}

    # ---------------------------------------------------------------- the agent writes
    def _set_review(self, folder, rec, state):
        meta_path = os.path.join(folder, "meta.json")
        meta = _read(meta_path)
        old = rec.get("review")
        if old in meta["counts"]:
            meta["counts"][old] = max(0, meta["counts"][old] - 1)
        meta["counts"][state] = meta["counts"].get(state, 0) + 1
        rec["review"] = state
        _write(meta_path, meta)
        marker = self._marker(folder, rec["name"])
        if state == "pending":
            os.makedirs(os.path.dirname(marker), exist_ok=True)
            with open(marker, "w") as f:
                f.write("d" if rec.get("delete") else "")
        else:
            try:
                os.remove(marker)
            except FileNotFoundError:
                pass
        _write(self._pic(folder, rec["name"]), rec)

    def save(self, run_id, name, bboxes, polygons, note="", label=None):
        """Write one picture for the run. The first time a picture is touched its old annotations are kept. Raises
        Conflict when a person edited it after the run's last write there."""
        ws = self.ws
        ws.path(name)
        with ws.lock:
            folder = self._dir(run_id)
            if _read(os.path.join(folder, "meta.json")).get("finished"):
                raise EditError("This run is finished. Start a new one.")
            path = self._pic(folder, name)
            rec = _read(path) if os.path.isfile(path) else None
            if rec is None:
                existed = os.path.exists(ws.label(name))
                current = ws.load(name) if existed else {"bboxes": [], "polygons": [], "label": None}
                rec = {"name": name, "before": {"existed": existed, "bboxes": current["bboxes"],
                                                "polygons": current["polygons"], "label": current.get("label")},
                       "after_version": None,
                       "review": None, "note": ""}
                version = None
            else:
                version = rec["after_version"]
                if rec["review"] != "pending":
                    raise EditError("That picture was already reviewed; a run cannot change it any more.")
            rec.pop("delete", None)                         # writing annotations withdraws a deletion proposal
            result = ws.save(name, bboxes, polygons, version=version, label=label)
            rec["after_version"] = result["version"]
            if note:
                rec["note"] = str(note)[:300]
            self._set_review(folder, rec, "pending")
            return {"version": result["version"], "review": "pending"}

    def deleting(self):
        """Names of the pictures an agent proposed to delete that still wait for the person (marker content "d")."""
        found, here = set(), set(self.ws.images())
        try:
            ids = sorted(os.listdir(self.root))
        except OSError:
            return found
        for run_id in ids:
            folder = os.path.join(self.root, run_id, "pending")
            try:
                for name in os.listdir(folder):
                    if name not in here:
                        continue
                    with open(os.path.join(folder, name), "r") as f:
                        if f.read(1) == "d":
                            found.add(name)
            except OSError:
                continue
        return found

    def propose_delete(self, run_id, names, reason=""):
        """PROPOSE deleting pictures (nothing is deleted now): the person's Accept deletes the file, its annotations and
        its label, Revert drops the proposal. A picture edited by anybody after the proposal is never deleted."""
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise EditError("names is a list of picture names.")
        if len(names) > MAX_DELETES:
            raise EditError(f"At most {MAX_DELETES} pictures per call.")
        ws, proposed, failed = self.ws, 0, []
        with ws.lock:
            folder = self._dir(run_id)
            if _read(os.path.join(folder, "meta.json")).get("finished"):
                raise EditError("This run is finished. Start a new one.")
            for name in names:
                try:
                    ws.path(name)
                    path = self._pic(folder, name)
                    rec = _read(path) if os.path.isfile(path) else None
                    if rec is None:
                        existed = os.path.exists(ws.label(name))
                        current = ws.load(name) if existed else {"bboxes": [], "polygons": []}
                        rec = {"name": name, "before": {"existed": existed, "bboxes": current["bboxes"],
                                                        "polygons": current["polygons"]},
                               "after_version": ws.version(name), "review": None, "note": ""}
                    elif rec["review"] != "pending":
                        raise EditError("already reviewed")
                    rec["delete"] = True
                    rec["note"] = ("delete: " + str(reason))[:300] if reason else "delete"
                    self._set_review(folder, rec, "pending")
                    proposed += 1
                except EditError as exc:
                    failed.append({"name": name, "why": str(exc)[:80]})
        return {"proposed": proposed, "failed": failed[:20], "note": "Nothing is deleted until the person accepts."}

    # ---------------------------------------------------------------- edits by operation
    def edit(self, run_id, edits):
        """Apply operations to saved boxes: [{name, index, op, ...}] or {name, op: "add", box: [x1,y1,x2,y2,class]}. The agent
        sends decisions, Jelibox computes the boxes. Indices are those of the picture BEFORE this call. Answers briefly:
        how many pictures changed and which failed (and why)."""
        if not isinstance(edits, list) or not edits:
            raise EditError("edits must be a list of {name, index, op, ...}.")
        if len(edits) > MAX_EDITS:
            raise EditError(f"At most {MAX_EDITS} edits per call; send the rest in another call.")
        by_name = {}
        for item in edits:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise EditError("Every edit needs a picture name.")
            by_name.setdefault(item["name"], []).append(item)
        done, failed, conflicts = 0, [], []
        for name, items in by_name.items():
            try:
                current = self.ws.load(name) if os.path.exists(self.ws.label(name)) else {"bboxes": [], "polygons": []}
                self.save(run_id, name, _apply(current["bboxes"], items), current["polygons"])
                done += 1
            except Conflict:
                conflicts.append(name)
            except EditError as exc:
                failed.append({"name": name, "why": str(exc)[:120]})
        return {"changed": done, "conflicts": conflicts, "failed": failed}

    # ---------------------------------------------------------------- the person decides
    def _targets(self, folder, names):
        if names is None:
            try:
                names = sorted(os.listdir(os.path.join(folder, "pending")))
            except OSError:
                names = []
        for name in names:
            path = self._pic(folder, name) if isinstance(name, str) and name == os.path.basename(name) else None
            if path and os.path.isfile(path):
                rec = _read(path)
                if rec["review"] == "pending":
                    yield rec

    def accept(self, run_id, names=None, remember=None):
        """Mark pictures as checked. `remember(path, bboxes, polygons)` hands each one to SAM 2 as a reference."""
        ws = self.ws
        done = deleted = 0
        with ws.lock:
            folder = self._dir(run_id)
            for rec in list(self._targets(folder, names)):
                if rec.get("delete"):
                    try:
                        if ws.version(rec["name"]) != rec["after_version"]:
                            raise Conflict("changed")
                        ws.delete_image(rec["name"])
                        self._set_review(folder, rec, "accepted")
                        done += 1
                        deleted += 1
                    except (Conflict, EditError):
                        self._set_review(folder, rec, "changed")
                    continue
                self._set_review(folder, rec, "accepted")
                done += 1
                if remember:
                    try:
                        found = ws.load(rec["name"])
                        remember(ws.path(rec["name"]), found["bboxes"], found["polygons"])
                    except Exception:
                        pass
        return {"accepted": done, "deleted": deleted}

    def revert(self, run_id, names=None):
        """Put the old annotations back on the pending pictures, unless somebody edited them since."""
        ws = self.ws
        reverted = skipped = 0
        with ws.lock:
            folder = self._dir(run_id)
            for rec in list(self._targets(folder, names)):
                name = rec["name"]
                try:
                    ws.path(name)
                    if ws.version(name) != rec["after_version"]:
                        raise Conflict("changed")
                    before = rec["before"]
                    if before["existed"]:
                        ws.save(name, before["bboxes"], before["polygons"], force=True, label=before.get("label"))
                    else:
                        for target in (ws.label(name),):
                            try:
                                os.remove(target)
                            except FileNotFoundError:
                                pass
                    self._set_review(folder, rec, "reverted")
                    reverted += 1
                except (Conflict, EditError):
                    self._set_review(folder, rec, "changed")
                    skipped += 1
        return {"reverted": reverted, "skipped_changed": skipped}
