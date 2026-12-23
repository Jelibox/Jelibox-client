"""
More cheap tools for the agent (no model, few tokens): what the workspace is set up to do, a filtered picture list, groups of
look-alike pictures, and what a run changed. The numbers come from here so the agent does not have to guess or script them.
"""
import os

import numpy as np

from . import agent_checks, assistant
from .editing import EditError

MAX_SCAN = 6000


def config(ws):
    """Classes, the Label Assistant settings in use and which model a no-prompt auto_annotate would use."""
    ctx = assistant.Ctx(ws)
    cfg = ctx.cfg
    model = ctx.custom_model_file()
    extra = {"skeleton": ws.skeleton()} if ws.task == "pose" else {}
    return {**extra, "dataset": ws.instance, "workspace": ws.name, "classes": ctx.classes, "mode": ctx.mode, "provider": ctx.provider,
            "confidence": cfg.get("confidence"),
            "own_model": os.path.basename(model) if model else None,
            "custom_model_classes": cfg.get("custom_model", {}).get("class_map"),
            "yolo_world": {"model": cfg["yolo_world"].get("model"), "prompts": cfg["yolo_world"].get("target_classes")},
            "note": "auto_annotate without prompts uses own_model (class ids map to classes by position); with prompts it uses YOLO-World."}


def filter_images(ws, names, classes=None, min_boxes=None, max_boxes=None, min_side=None, max_side=None):
    """Keep the pictures with a box of one of `classes`, a box count in range, or a longest side in range."""
    if len(names) > MAX_SCAN:
        raise EditError(f"That filter reads {len(names)} pictures; narrow it first (limit {MAX_SCAN}).")
    wanted = set(classes or [])
    keep = []
    for n in names:
        found = ws.load(n)
        count = len(found["bboxes"]) + len(found["polygons"])
        side = max(found["width"], found["height"])
        if wanted and not ({b[4] for b in found["bboxes"]} | {p[1] for p in found["polygons"]}) & wanted:
            continue
        if (min_boxes is not None and count < min_boxes) or (max_boxes is not None and count > max_boxes):
            continue
        if (min_side is not None and side < min_side) or (max_side is not None and side > max_side):
            continue
        keep.append(n)
    return keep


def _hash(path):
    """64-bit difference hash of a small grey copy: look-alike pictures differ in few bits."""
    import cv2
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if img is None:
        return None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def find_duplicates(ws, names, max_distance=4, limit=50):
    """Groups of look-alike pictures. distance = differing bits of 64 (0 = same picture; 4 or less = near copy)."""
    if len(names) > MAX_SCAN:
        raise EditError(f"{len(names)} pictures is too many at once (limit {MAX_SCAN}); pass names.")
    max_distance = max(0, min(int(max_distance), 20))
    hashes, bad = [], []
    for n in names:
        h = _hash(ws.path(n))
        (bad.append(n) if h is None else hashes.append((n, h)))
    arr = np.array([h for _, h in hashes], dtype=np.uint64)
    parent = list(range(len(hashes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    worst = {}
    for i in range(len(hashes)):
        x = arr[i + 1:] ^ arr[i]
        bits = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1) if len(x) else []
        for k in np.nonzero(np.asarray(bits) <= max_distance)[0]:
            j = i + 1 + int(k)
            parent[root(j)] = root(i)
            worst[(i, j)] = int(bits[k])
    groups = {}
    for i in range(len(hashes)):
        groups.setdefault(root(i), []).append(i)
    out = []
    for members in groups.values():
        if len(members) < 2:
            continue
        dist = max([d for (a, b), d in worst.items() if a in members and b in members] or [0])
        out.append({"pictures": [hashes[i][0] for i in members], "max_distance": dist})
    out.sort(key=lambda g: (-len(g["pictures"]), g["max_distance"]))
    return {"checked": len(hashes), "unreadable": bad[:10], "groups": len(out), "pictures_in_groups": sum(len(g["pictures"]) for g in out),
            "examples": out[:limit]}


def diff_boxes(before, after, iou=0.5):
    """What changed between two box lists: pairs (matched by overlap), class changes, added, removed."""
    pairs, used = [], set()
    for i, a in enumerate(before):
        best, score = None, 0.0
        for j, b in enumerate(after):
            if j in used:
                continue
            s = agent_checks._iou(a, b)
            if s > score:
                best, score = j, s
        if best is not None and score >= iou:
            used.add(best)
            pairs.append((i, best, score))
    matched_before = {i for i, _, _ in pairs}
    return {
        "kept": sum(1 for i, j, s in pairs if before[i][4] == after[j][4] and s >= 0.99),
        "moved": [{"box": i, "iou": round(s, 2)} for i, j, s in pairs if before[i][4] == after[j][4] and s < 0.99],
        "class_changed": [{"box": i, "from": before[i][4], "to": after[j][4]} for i, j, s in pairs if before[i][4] != after[j][4]],
        "removed": [i for i in range(len(before)) if i not in matched_before],
        "added": [j for j in range(len(after)) if j not in used],
    }


def diff_run(ws, runs, run_id, offset=0, limit=100, only_changes=True):
    """Per picture of a run: its boxes before and now, compared. Cheap: no pictures are read."""
    folder = runs._dir(run_id)
    rows, totals = [], {"pictures": 0, "kept": 0, "moved": 0, "class_changed": 0, "removed": 0, "added": 0}
    for item in runs.pictures(run_id, limit=10 ** 9)["pictures"]:
        rec = runs._rec(folder, item["name"])
        try:
            now = ws.load(item["name"])["bboxes"]
        except EditError:                                   # the picture is gone (a deletion was accepted)
            totals["pictures"] += 1
            continue
        d = diff_boxes(rec["before"]["bboxes"], now)
        totals["pictures"] += 1
        for k in ("kept",):
            totals[k] += d[k]
        for k in ("moved", "class_changed", "removed", "added"):
            totals[k] += len(d[k])
        if only_changes and not (d["moved"] or d["class_changed"] or d["removed"] or d["added"]):
            continue
        rows.append({"name": item["name"], "review": item["review"], **d})
    return {"totals": totals, "changed_pictures": len(rows), "pictures": rows[offset:offset + limit]}
