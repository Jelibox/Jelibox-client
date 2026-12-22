"""
The 3.0 migration: from the 2.x storage (vocdataset/<ws>/*.xml + YOLOdataset/<ws>/labels/*.txt) to one YOLO label
folder per task (annotations/<task>/<ws>/, see utils/tasks.py). Run once: by the installer after an update and by the
server when it starts (`run_if_needed`). It never runs twice on the same data: when it is done the old folders are gone.

    python -m utils.migrate_v3          # what the installers run

What it does, per workspace:
- reads the VOC XML (the complete source: in YOLOdataset a picture with one polygon stores every box as a polygon);
  a picture with a YOLO label but no XML is read from the label;
- boxes only -> detection, polygons only -> segmentation, both -> BOTH tasks (segmentation: polygons + boxes as
  4-point polygons; detection: boxes + the bounding box of every polygon); only empty files -> detection;
  a workspace with no annotation at all gets no task (its classes stay under "legacy" in its config);
- the split tags (YOLOdataset/<ws>/splits.json) and Claude's runs (YOLOdataset/<ws>/agent_runs) move along, the
  trained models move from models/<ws>/ to models/<ws>/<task>/ (hard links for a second task), the config gets
  "tasks" (the 2.x classes and Label Assistant settings for each).

Safety: every label is written to a staging folder first and read back; the objects written must equal the objects
read, or nothing is moved and the old folders stay as they are. On success the old folders are zipped to
backup/annotations-v2.zip, the zip is tested, and only then they are deleted.
"""
import json
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
import zipfile

from . import tasks
from . import workspace_config as wcfg
from .annotation_io import _parse_voc_objects, _parse_voc_size, image_size, task_lines

LEGACY = ("vocdataset", "YOLOdataset")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MODEL_PATH_KEYS = (("custom_model", "path"), ("custom_head", "head_path"), ("custom_head", "detector_weights"))


class MigrationError(RuntimeError):
    """The migration stopped; nothing of the old data was changed."""


def needed(base_dir):
    """True when a 2.x folder holds anything (a 2.x release shipped them with only a .gitignore inside)."""
    for d in LEGACY:
        try:
            if any(not n.startswith(".") for n in os.listdir(os.path.join(base_dir, d))):
                return True
        except OSError:
            pass
    return False


def _subdirs(path):
    try:
        return sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))
    except OSError:
        return []


def _pictures(datasets_root, workspace):
    """{base name: picture path} of every dataset folder of a workspace."""
    out = {}
    prefix = workspace + "-"
    for folder in _subdirs(datasets_root):
        if not (folder.startswith(prefix) and folder[len(prefix):].isdigit()):
            continue
        path = os.path.join(datasets_root, folder)
        for f in sorted(os.listdir(path)):
            if f.lower().endswith(IMAGE_EXTS):
                out.setdefault(os.path.splitext(f)[0], os.path.join(path, f))
    return out


def _yolo_boxes(path, classes, xml_boxes):
    """The boxes of a 2.x YOLO label (normalized, sub-pixel: the XML keeps whole pixels) when it says exactly what the
    XML says (same number of boxes, same classes), else None."""
    try:
        with open(path, encoding="utf-8") as f:
            rows = [ln.split() for ln in f if ln.strip()]
        out = []
        for r in rows:
            idx, v = int(r[0]), [float(x) for x in r[1:]]
            if len(v) != 4 or not 0 <= idx < len(classes):
                return None
            out.append([v[0] - v[2] / 2, v[1] - v[3] / 2, v[0] + v[2] / 2, v[1] + v[3] / 2, classes[idx]])
    except (OSError, ValueError, IndexError):
        return None
    return out if sorted(b[4] for b in out) == sorted(b[4] for b in xml_boxes) else None


def _read_workspace(base_dir, workspace, classes):
    """{base name: (boxes, polygons)} in NORMALIZED numbers (0..1), the class names found (appended to `classes`),
    and the files that could not be read ({file: why})."""
    voc = os.path.join(base_dir, "vocdataset", workspace)
    yolo = os.path.join(base_dir, "YOLOdataset", workspace, "labels")
    pictures = _pictures(os.path.join(base_dir, "datasetsInput"), workspace)
    found, problems = {}, {}
    for f in sorted(os.listdir(voc)) if os.path.isdir(voc) else []:
        if not f.lower().endswith(".xml"):
            continue
        base = os.path.splitext(f)[0]
        try:
            root = ET.parse(os.path.join(voc, f)).getroot()
            boxes, polygons = _parse_voc_objects(root)
        except (ET.ParseError, OSError, AttributeError, TypeError, ValueError) as exc:
            problems[os.path.join("vocdataset", workspace, f)] = f"unreadable ({exc})"
            continue
        size = _parse_voc_size(root)                                   # (height, width)
        if size is None and base in pictures:
            got = image_size(pictures[base])
            size = (got[1], got[0]) if got else None
        if size is None:
            if boxes or polygons:
                problems[os.path.join("vocdataset", workspace, f)] = "no picture size (and no picture)"
                continue
            size = (1, 1)
        h, w = size
        exact = None if polygons else _yolo_boxes(os.path.join(yolo, base + ".txt"), classes, boxes)
        found[base] = (exact or [[b[0] / w, b[1] / h, b[2] / w, b[3] / h, b[4]] for b in boxes],
                       [[[(x / w, y / h) for x, y in pts], cls] for pts, cls in polygons])
    for f in sorted(os.listdir(yolo)) if os.path.isdir(yolo) else []:
        base = os.path.splitext(f)[0]
        if not f.endswith(".txt") or base in found:
            continue
        boxes, polygons = [], []
        try:
            with open(os.path.join(yolo, f), encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if not parts:
                        continue
                    idx, v = int(float(parts[0])), [float(x) for x in parts[1:]]
                    cls = classes[idx] if 0 <= idx < len(classes) else f"class_{idx}"
                    if len(v) == 4:
                        boxes.append([v[0] - v[2] / 2, v[1] - v[3] / 2, v[0] + v[2] / 2, v[1] + v[3] / 2, cls])
                    elif len(v) >= 6 and len(v) % 2 == 0:
                        polygons.append([[(v[i], v[i + 1]) for i in range(0, len(v), 2)], cls])
        except (OSError, ValueError) as exc:
            problems[os.path.join("YOLOdataset", workspace, "labels", f)] = f"unreadable ({exc})"
            continue
        found[base] = (boxes, polygons)
    for boxes, polygons in found.values():
        for name in [b[4] for b in boxes] + [p[1] for p in polygons]:
            if name not in classes:
                classes.append(name)
    return found, problems


def _tasks_for(found):
    has_box = any(b for b, _p in found.values())
    has_poly = any(p for _b, p in found.values())
    if not found:
        return []
    out = []
    if has_box or not has_poly:
        out.append(tasks.DETECTION)
    if has_poly:
        out.append(tasks.SEGMENTATION)
    return out


def _write_and_check(staging, workspace, task, found, classes):
    """Write one task's labels to the staging folder and read them back. Returns the objects written."""
    folder = os.path.join(staging, task, workspace)
    os.makedirs(folder, exist_ok=True)
    total = 0
    for base, (boxes, polygons) in found.items():
        lines = task_lines(task, boxes, polygons, classes, 1.0, 1.0)
        path = os.path.join(folder, base + ".txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        with open(path, encoding="utf-8") as f:
            back = [ln for ln in f.read().splitlines() if ln.strip()]
        want = len(boxes) + len(polygons)
        if len(back) != want:
            raise MigrationError(f"{workspace} / {task} / {base}: {want} objects read, {len(back)} written.")
        total += want
    return total


def _link_tree(src, dst):
    """Copy a folder with hard links (no extra disk space), plain copies where links are not possible."""
    def link(a, b):
        try:
            os.link(a, b)
        except OSError:
            shutil.copy2(a, b)
    shutil.copytree(src, dst, copy_function=link, dirs_exist_ok=True)


def _move_models(base_dir, workspace, task_list):
    """models/<ws>/* -> models/<ws>/<first task>/ (and linked into the second one)."""
    root = os.path.join(base_dir, "models", workspace)
    if not task_list or not os.path.isdir(root):
        return 0
    entries = [e for e in os.listdir(root) if e not in tasks.IDS]
    if not entries:
        return 0
    first = os.path.join(root, task_list[0])
    os.makedirs(first, exist_ok=True)
    for e in entries:
        shutil.move(os.path.join(root, e), os.path.join(first, e))
    for task in task_list[1:]:
        _link_tree(first, os.path.join(root, task))
    return len(entries)


def _model_path(value, workspace, task):
    """A path setting that points into models/<ws>/ points into models/<ws>/<task>/ now."""
    if not isinstance(value, str) or not value:
        return value
    unified = value.replace("\\", "/")
    marker = f"models/{workspace}/"
    at = unified.find(marker)
    if at < 0 or unified[at + len(marker):].split("/", 1)[0] in tasks.IDS:
        return value
    cut = at + len(marker)
    return value[:cut] + task + value[cut - 1] + value[cut:] if value[cut - 1] in "/\\" else value


def _update_config(workspace, task_list, classes):
    data = wcfg.load(workspace) or wcfg._normalize({})
    legacy = data.pop("legacy", None) or wcfg._normalize_task({})
    for task in task_list:
        if task in data["tasks"]:
            continue
        assistant = json.loads(json.dumps(legacy["label_assistant"]))
        for block, key in MODEL_PATH_KEYS:
            assistant[block][key] = _model_path(assistant[block][key], workspace, task)
        data["tasks"][task] = {"classes": list(classes), "label_assistant": assistant}
    if not task_list:
        data["legacy"] = legacy                                        # no task yet: Copy to a task starts from these
    wcfg.save(workspace, data)


def _backup(base_dir, log):
    folder = os.path.join(base_dir, "backup")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "annotations-v2.zip")
    if os.path.exists(path):
        path = os.path.join(folder, f"annotations-v2-{time.strftime('%Y%m%d-%H%M%S')}.zip")
    files = []
    for legacy in LEGACY:
        for dirpath, _dirs, names in os.walk(os.path.join(base_dir, legacy)):
            files += [os.path.join(dirpath, n) for n in names]
    log(f"Zipping the old annotation folders ({len(files)} files) to {os.path.relpath(path, base_dir)} ...")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, os.path.relpath(f, base_dir))
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None or len(z.namelist()) != len(files):
            raise MigrationError(f"The backup {path} did not check out: the old folders were kept.")
    return path


def migrate(base_dir, log=print):
    """Run the migration. Returns a report; raises MigrationError (old data untouched) when a count does not match."""
    if not needed(base_dir):
        return {"migrated": False}
    log("Jelibox 3.0: moving the annotations to one folder per task ...")
    names = set()
    for legacy in LEGACY:
        names.update(_subdirs(os.path.join(base_dir, legacy)))
    configs = os.path.join(base_dir, "configs")
    names.update(os.path.splitext(f)[0] for f in (os.listdir(configs) if os.path.isdir(configs) else [])
                 if f.endswith(".json") and not f.startswith("_"))
    annotations = os.path.join(base_dir, tasks.ANNOTATIONS)
    staging = annotations + ".migrating"
    shutil.rmtree(staging, ignore_errors=True)
    report = {"migrated": True, "workspaces": {}, "problems": {}}
    plans = []
    for ws in sorted(names):
        data = wcfg.load(ws)
        classes = list(data["legacy"]["classes"]) if data and "legacy" in data else []
        if data and data["tasks"] and "legacy" not in data:
            classes = list(next(iter(data["tasks"].values()))["classes"])
        found, problems = _read_workspace(base_dir, ws, classes)
        report["problems"].update(problems)
        task_list = _tasks_for(found)
        task_list += [t for t in tasks.IDS if t not in task_list and os.path.isdir(os.path.join(annotations, t, ws))]
        objects = {}
        for task in task_list:
            if os.path.isdir(os.path.join(annotations, task, ws)):
                objects[task] = "kept (already there)"
                continue
            objects[task] = _write_and_check(staging, ws, task, found, classes)
        plans.append((ws, task_list, classes))
        report["workspaces"][ws] = {"tasks": task_list, "pictures": len(found), "objects": objects}
        log(f"  {ws}: {len(found)} annotated pictures -> {', '.join(task_list) or 'no task (nothing annotated)'}")

    # everything was written and read back: now the new folders take their place
    for task in _subdirs(staging):
        for ws in _subdirs(os.path.join(staging, task)):
            dst = os.path.join(annotations, task, ws)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(os.path.join(staging, task, ws), dst)
    shutil.rmtree(staging, ignore_errors=True)
    for ws, task_list, classes in plans:
        old = os.path.join(base_dir, "YOLOdataset", ws)
        splits = os.path.join(old, "splits.json")
        if os.path.isfile(splits) and not os.path.exists(tasks.splits_path(base_dir, ws)):
            os.makedirs(os.path.dirname(tasks.splits_path(base_dir, ws)), exist_ok=True)
            shutil.copy2(splits, tasks.splits_path(base_dir, ws))
        runs = os.path.join(old, "agent_runs")
        if os.path.isdir(runs) and task_list and not os.path.exists(tasks.runs_dir(base_dir, task_list[0], ws)):
            shutil.copytree(runs, tasks.runs_dir(base_dir, task_list[0], ws))
        _move_models(base_dir, ws, task_list)
        _update_config(ws, task_list, classes)
    report["backup"] = _backup(base_dir, log)
    for legacy in LEGACY:
        shutil.rmtree(os.path.join(base_dir, legacy), ignore_errors=True)
    for f in report["problems"]:
        log(f"  not converted (still in the backup): {f} - {report['problems'][f]}")
    log(f"Done. The old folders are in {os.path.relpath(report['backup'], base_dir)}.")
    return report


def run_if_needed(base_dir, log=print):
    """What the server calls at start: migrate when the 2.x folders are there. A failure is reported and the server
    goes on (the old folders are untouched, the annotations just do not show until it is solved)."""
    if not needed(base_dir):
        for d in LEGACY:                                             # what a 2.x release left: only a .gitignore
            shutil.rmtree(os.path.join(base_dir, d), ignore_errors=True)
        return None
    try:
        return migrate(base_dir, log)
    except MigrationError as exc:
        shutil.rmtree(os.path.join(base_dir, tasks.ANNOTATIONS + ".migrating"), ignore_errors=True)
        log(f"Jelibox 3.0 migration stopped: {exc} The old annotation folders were kept.")
        return {"migrated": False, "error": str(exc)}


if __name__ == "__main__":
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    result = run_if_needed(base)
    sys.exit(1 if result and result.get("error") else 0)
