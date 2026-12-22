"""How many pictures each workspace has, kept in `configs/_stats.json`.

Counting means listing the dataset folders and looking at every label file: seconds on a big workspace, and a minute
on a cold disk. The Train windows used to do it every time they opened. Now the numbers are written down here and
recounted ONLY when asked: the picker's **Refresh** button (every workspace; the ones that are gone are forgotten) or
the Refresh button of a Train window (that workspace). Nothing counts by itself. The training run still reads the
real files when it starts, so a stale number here never changes what is trained.

Per workspace: images (all pictures in its dataset folders, and per folder), counted (when), and per task ("tasks":
{task: ...}): labelled (pictures with at least one object), background (pictures saved with nothing in them), boxes
(per class), tags / tags_background (how many of the labelled / background pictures are tagged train, valid, test or
not at all: utils/split_tags.py). `get(workspace, task)` gives the numbers of one task as one flat dict.
"""
import json
import os
import random
import threading
import time

from . import head_data, split_tags, tasks
from . import workspace_config as wcfg
from . import workspace_manager as wm

_lock = threading.Lock()
FILE = "_stats.json"


def _path():
    return os.path.join(wm.CONFIGS_ROOT, FILE)


def _read():
    try:
        with open(_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        found = data.get("workspaces") if isinstance(data, dict) else None
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(workspaces):
    path = _path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"version": 1, "workspaces": workspaces}, f, indent=1)
        os.replace(path + ".tmp", path)
    except OSError:
        pass                                         # a read-only folder: the numbers are just not remembered


def labels_folder(workspace, task):
    return tasks.labels_dir(wm.BASE_DIR, task, workspace)


def compute(workspace, instances=None):
    """Count one workspace now, every task it has (reads its folders and label files)."""
    instances = wm.list_workspaces().get(workspace, []) if instances is None else instances
    per_instance = {name: wm.count_images(name) for name in instances}
    folders = [wm.instance_path(name) for name in instances]
    store = tags_of(workspace)
    per_task = {}
    for task in wcfg.tasks_of(workspace):
        pairs, empty = head_data.scan_labels(folders, labels_folder(workspace, task))
        classes = wcfg.get_classes(workspace, task) or []
        per_task[task] = {"labelled": len(pairs), "background": len(empty),
                          "boxes": head_data.class_counts(pairs, len(classes)),
                          "tags": store.counts([p[0] for p in pairs]), "tags_background": store.counts([p[0] for p in empty])}
    return {"images": sum(per_instance.values()), "instances": per_instance, "counted": time.time(), "tasks": per_task}


def tags_of(workspace):
    """The split tags of a workspace (annotations/splits/<workspace>.json, shared by its tasks)."""
    return split_tags.Tags(split_tags.path_for(wm.BASE_DIR, workspace))


def all_pictures(workspace):
    """Paths of EVERY picture of the workspace (all its dataset folders), in natural order, labelled or not."""
    out = []
    for name in wm.list_workspaces().get(workspace, []):
        folder = wm.instance_path(name)
        try:
            files = sorted((f for f in os.listdir(folder) if f.lower().endswith(head_data.IMAGE_EXTS)), key=split_tags.natural_key)
        except OSError:
            continue
        out.extend(os.path.join(folder, f) for f in files)
    return out


def resplit(workspace, train_pct=70, valid_pct=20, mix=False):
    """Re-split the workspace: every picture gets a new tag at the shares, in order or mixed. The old tags are replaced."""
    names = all_pictures(workspace)
    if len(names) < 3:
        raise ValueError("Need at least 3 pictures to split into train, valid and test.")
    return split_tags.resplit(tags_of(workspace), names, train_pct, valid_pct, mix, random.Random(time.time_ns()))


def get(workspace, task=None):
    """The stored numbers of a workspace (with those of `task` when given), or None when it was never counted (or the
    task was not there when it was)."""
    entry = _read().get(workspace)
    if not isinstance(entry, dict) or "counted" not in entry:
        return None
    flat = {k: v for k, v in entry.items() if k != "tasks"}
    if task is None:
        return flat
    found = (entry.get("tasks") or {}).get(task)
    return {**flat, **found} if isinstance(found, dict) else None


EMPTY = {"images": 0, "instances": {}, "labelled": 0, "background": 0, "boxes": [], "counted": None}


def get_or_empty(workspace, task=None):
    """The stored numbers, or zeros marked "counted": None when there are none. Nothing is ever counted here: the
    Train windows must open at once, so counting is only done on request (Refresh)."""
    return get(workspace, task) or dict(EMPTY)


def recount(workspace, task=None):
    """Count a workspace again (nothing is tagged here). Returns its numbers (those of `task` when given)."""
    stats = compute(workspace)
    with _lock:
        data = _read()
        data[workspace] = stats
        _write(data)
    return get(workspace, task) if task else stats


def forget(workspace):
    """Drop the stored numbers of a workspace (it was deleted: a new one with the same name must not inherit them)."""
    with _lock:
        data = _read()
        if data.pop(workspace, None) is not None:
            _write(data)


def recount_all(progress_cb=None):
    """Count every workspace that exists and write the result: workspaces that are gone disappear from the file.
    progress_cb(done, total, text) is called before each workspace."""
    groups = wm.list_workspaces()
    fresh = {}
    for done, (name, instances) in enumerate(groups.items()):
        if progress_cb:
            progress_cb(done, len(groups), f"Counting {name} ...")
        fresh[name] = compute(name, instances)
    with _lock:
        _write(fresh)
    if progress_cb:
        progress_cb(len(groups), len(groups), "Done")
    return fresh


def instance_images(workspace, instance):
    """Pictures in one dataset folder for the picker's list: the stored count, or None when it was not counted yet
    (no folder is listed to find out)."""
    stats = _read().get(workspace) or {}
    return (stats.get("instances") or {}).get(instance)
