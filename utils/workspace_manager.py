"""
Workspace discovery for Jelibox.

A "workspace" is a group of dataset folders inside datasetsInput that share
a common name prefix - e.g. weapon-1 and weapon-2 both belong to the
"weapon" workspace. This mirrors the workspace-name derivation used in
utils/config.py (load_workspace) so a workspace's class config
(configs/<name>.json) stays shared across all of its instances.

No tkinter or config imports here on purpose: this module is used by the
workspace picker screen, which must be safe to import before any dataset
instance folder has been chosen.
"""

import os
import shutil

from . import tasks, workspace_config

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASETS_ROOT = os.path.join(BASE_DIR, "datasetsInput")
CONFIGS_ROOT = os.path.join(BASE_DIR, "configs")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")


def workspace_name_for(folder_name):
    """Derive the workspace group name for a dataset instance folder name."""
    if "-" in folder_name:
        base, suffix = folder_name.rsplit("-", 1)
        if suffix.isdigit():
            return base
    return folder_name


def _instance_sort_key(name):
    if "-" in name:
        base, suffix = name.rsplit("-", 1)
        if suffix.isdigit():
            return (base, int(suffix))
    return (name, -1)


def list_workspaces():
    """
    Scan datasetsInput and group instance folders by workspace name.

    Returns a dict, ordered by workspace name, of:
        {workspace_name: [instance_folder_name, ...]}
    with instances sorted naturally (weapon-1, weapon-2, ..., weapon-10).
    """
    os.makedirs(DATASETS_ROOT, exist_ok=True)

    groups = {}
    for entry in sorted(os.listdir(DATASETS_ROOT)):
        if entry.startswith("."):
            continue
        full_path = os.path.join(DATASETS_ROOT, entry)
        if not os.path.isdir(full_path):
            continue
        group = workspace_name_for(entry)
        groups.setdefault(group, []).append(entry)

    return {
        group: sorted(instances, key=_instance_sort_key)
        for group, instances in sorted(groups.items())
    }


def instance_path(instance_name):
    """Absolute path to a dataset instance folder given its folder name."""
    return os.path.join(DATASETS_ROOT, instance_name)


def count_images(instance_name):
    """Quick image count for a dataset instance, used as a hint in the UI."""
    return count_images_in_folder(instance_path(instance_name))


def count_images_in_folder(folder):
    """Count image files directly inside an arbitrary folder (not necessarily
    a datasetsInput instance) - used to validate a folder before importing it."""
    try:
        return sum(
            1 for f in os.listdir(folder)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        )
    except OSError:
        return 0


def sanitize_workspace_name(name):
    """Normalize a user-typed workspace name: trim, and reject anything that
    would break the '<name>-<index>' folder convention or the filesystem."""
    name = (name or "").strip()
    if not name:
        raise ValueError("Enter a workspace name.")
    if not all(c.isalnum() or c in "_-" for c in name):
        raise ValueError("Workspace name can only contain letters, numbers, underscore (_), and dash (-).")
    if name[-1].isdigit() and "-" in name and name.rsplit("-", 1)[1].isdigit():
        raise ValueError("Workspace name can't end in \"-<number>\" - that suffix is added automatically per instance.")
    return name


def parse_classes_input(text):
    """
    Parse a '{cat, dog, rabbit}' style string into a validated list of class
    names. Raises ValueError with a user-facing message on invalid input.
    """
    text = (text or "").strip()
    if not (text.startswith("{") and text.endswith("}")):
        raise ValueError("Classes must be wrapped in curly braces, e.g. {cat, dog, rabbit}")

    inner = text[1:-1].strip()
    if not inner:
        raise ValueError("Enter at least one class name, e.g. {cat, dog, rabbit}")

    names = []
    seen = set()
    for raw in inner.split(","):
        name = raw.strip()
        if not name:
            raise ValueError("Found an empty class name - check for stray commas.")
        if len(name) > 32:
            raise ValueError(f"Class name '{name}' is too long (max 32 characters).")
        if not name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Class name '{name}' can only contain letters, numbers, underscore (_), and dash (-).")
        if name in seen:
            raise ValueError(f"Class '{name}' is listed more than once.")
        seen.add(name)
        names.append(name)

    return names


def existing_classes_for_workspace(workspace_name, task=tasks.DEFAULT):
    """Class list of a task from configs/<workspace_name>.json, else None."""
    return workspace_config.get_classes(workspace_name, task)


def _label_folders(workspace_name):
    """The label folder of every task (whether the workspace has it or not)."""
    return [tasks.labels_dir(BASE_DIR, t, workspace_name) for t in tasks.IDS]


def next_instance_name(workspace_name):
    """The next free '<workspace_name>-<N>' instance folder name."""
    max_idx = 0
    for inst in list_workspaces().get(workspace_name, []):
        if "-" in inst:
            base, suffix = inst.rsplit("-", 1)
            if suffix.isdigit():
                max_idx = max(max_idx, int(suffix))
    return f"{workspace_name}-{max_idx + 1}"


def workspace_stats(workspace_name):
    """Summary used for delete confirmations: instances, image count, and how many labels its tasks hold."""
    instances = list_workspaces().get(workspace_name, [])
    image_count = sum(count_images(inst) for inst in instances)
    label_count = 0
    for folder in _label_folders(workspace_name):
        label_count += len([f for f in os.listdir(folder) if f.endswith('.txt')]) if os.path.isdir(folder) else 0

    return {
        'instances': instances,
        'image_count': image_count,
        'label_count': label_count,
        'has_config': workspace_config.exists(workspace_name),
    }


def _image_basenames(folder):
    try:
        return {
            os.path.splitext(f)[0]
            for f in os.listdir(folder)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        }
    except OSError:
        return set()


def delete_instance(instance_name, progress_cb=None):
    """
    Permanently delete a single datasetsInput instance folder, plus the VOC
    XML / YOLO label files belonging *only* to images in that instance (any
    basename still present in another instance of the same workspace is left
    alone, in case two instances happen to share a filename).

    progress_cb(done, total, label), if given, is called after each removed
    file/folder.
    """
    folder = instance_path(instance_name)
    if not os.path.isdir(folder):
        raise ValueError(f"'{instance_name}' doesn't exist.")

    workspace_name = workspace_name_for(instance_name)
    own_basenames = _image_basenames(folder)

    other_basenames = set()
    for sibling in list_workspaces().get(workspace_name, []):
        if sibling != instance_name:
            other_basenames |= _image_basenames(instance_path(sibling))
    orphaned = own_basenames - other_basenames

    total = 1 + len(orphaned)
    done = 0

    shutil.rmtree(folder)
    done += 1
    if progress_cb:
        progress_cb(done, total, f"Removed {instance_name}")

    folders = _label_folders(workspace_name)
    for base in sorted(orphaned):
        for labels in folders:                               # the picture's label in every task
            label_path = os.path.join(labels, base + ".txt")
            if os.path.exists(label_path):
                os.remove(label_path)
        done += 1
        if progress_cb:
            progress_cb(done, total, "Removing annotations...")


def delete_workspace(workspace_name, progress_cb=None):
    """
    Permanently delete an entire workspace: every datasetsInput instance, the annotations of all its tasks (labels,
    split tags, Claude's runs) and its config. Trained models are left untouched.

    progress_cb(done, total, label), if given, is called after each step.
    """
    instances = list_workspaces().get(workspace_name, [])
    total = len(instances) + 3
    done = 0

    for inst in instances:
        folder = instance_path(inst)
        if os.path.isdir(folder):
            shutil.rmtree(folder)
        done += 1
        if progress_cb:
            progress_cb(done, total, f"Removed {inst}")

    for folder in _label_folders(workspace_name) + [tasks.runs_dir(BASE_DIR, t, workspace_name) for t in tasks.IDS]:
        if os.path.isdir(folder):
            shutil.rmtree(folder)
    done += 1
    if progress_cb:
        progress_cb(done, total, "Removed the annotations")

    splits = tasks.splits_path(BASE_DIR, workspace_name)
    if os.path.exists(splits):
        os.remove(splits)
    done += 1
    if progress_cb:
        progress_cb(done, total, "Removed the split tags")

    workspace_config.delete(workspace_name)
    done += 1
    if progress_cb:
        progress_cb(done, total, "Removed class config")


def create_workspace_instance(workspace_name, source_folder, classes=None, progress_cb=None):
    """
    Import an external folder of images as a new datasetsInput/<workspace>-<N>
    instance (images are copied in, one file at a time).

    If the workspace doesn't have a class config yet (configs/<workspace>.json),
    `classes` is written as its class list - a workspace's classes are shared
    across all of its instances, so an existing config is never overwritten
    here even if `classes` is given.

    progress_cb(done, total), if given, is called after each file is copied.

    Returns (instance_name, image_count). Raises ValueError on bad input.
    """
    if not source_folder or not os.path.isdir(source_folder):
        raise ValueError(f"'{source_folder}' is not a folder.")

    source_real = os.path.realpath(source_folder)
    root_real = os.path.realpath(DATASETS_ROOT)
    try:
        common = os.path.commonpath([source_real, root_real])
    except ValueError:
        common = None
    if common == root_real:
        raise ValueError(
            "This folder is already inside datasetsInput. "
            "Pick the original folder elsewhere on disk."
        )

    files = sorted(f for f in os.listdir(source_folder) if f.lower().endswith(IMAGE_EXTENSIONS))
    if not files:
        raise ValueError("No images found in that folder.")

    instance_name = next_instance_name(workspace_name)
    dest_folder = os.path.join(DATASETS_ROOT, instance_name)
    os.makedirs(dest_folder, exist_ok=True)

    for i, fname in enumerate(files, start=1):
        shutil.copy2(os.path.join(source_folder, fname), os.path.join(dest_folder, fname))
        if progress_cb:
            progress_cb(i, len(files))

    if classes and existing_classes_for_workspace(workspace_name) is None:
        workspace_config.set_classes(workspace_name, classes)

    return instance_name, len(files)


def copy_to_task(workspace_name, task, source=None, progress_cb=None):
    """Give a workspace another task (Copy to this task): no picture is copied, only its annotations are converted
    when that makes sense (detection <-> segmentation, pose -> its boxes), and the source task's classes and Label Assistant settings
    come along. A workspace with no task yet starts from its 2.x classes. Returns {"task", "labels", "classes"}."""
    from .annotation_io import convert_label_text
    has = workspace_config.tasks_of(workspace_name)
    if task in has:
        raise ValueError(f"{workspace_name} already has {tasks.title(task)} annotations.")
    if workspace_name not in list_workspaces():
        raise ValueError("That workspace does not exist.")
    source = source if source in has else (has[0] if has else None)
    classes = workspace_config.get_classes(workspace_name, source) if source else workspace_config.legacy_classes(workspace_name)
    assistant = workspace_config.get_assistant(workspace_name, source) if source else None
    shapes = (tasks.DETECTION, tasks.SEGMENTATION)
    written = 0
    if source in shapes + (tasks.POSE,) and task in shapes:                  # a Pose label gives its boxes
        src = tasks.labels_dir(BASE_DIR, source, workspace_name)
        dst = tasks.labels_dir(BASE_DIR, task, workspace_name)
        os.makedirs(dst, exist_ok=True)
        files = [f for f in os.listdir(src) if f.endswith(".txt")] if os.path.isdir(src) else []
        for i, f in enumerate(files):
            with open(os.path.join(src, f), encoding="utf-8") as fh:
                text = convert_label_text(fh.read(), task, source)
            with open(os.path.join(dst, f), "w", encoding="utf-8") as fh:
                fh.write(text)
            written += 1
            if progress_cb and i % 50 == 0:
                progress_cb(i, len(files), f"Converting annotations... {i}/{len(files)}")
    workspace_config.add_task(workspace_name, task, classes or [], assistant)
    return {"task": task, "labels": written, "classes": classes or []}
