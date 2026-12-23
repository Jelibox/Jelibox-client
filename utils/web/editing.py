"""
One dataset folder as the annotation editor sees it, for the web server. No tkinter, no `utils.config` globals: a
`Workspace` is built per request from the Jelibox folder and an instance name, so any number of workspaces and people
can be served at once. A Workspace is one TASK of a workspace (utils/tasks.py):

    datasetsInput/<instance>/                 the pictures (the editor lists .jpg .jpeg .png, sorted by name), shared
    annotations/<task>/<workspace>/           one YOLO label per picture (what the editor reads and writes)
    annotations/splits/<workspace>.json       train / valid / test of every picture, shared by the tasks

Annotations travel as plain lists in ORIGINAL picture pixels: bboxes [x1, y1, x2, y2, class], polygons
[[[x, y], ...], class]. In the Pose task a box has its keypoints as a 6th item, [[x, y, v], ...] in skeleton order
(v 0 missing, 1 hidden, 2 visible; utils/skeleton.py). Saving checks them (finite numbers, known classes, inside the picture) before anything is written.

Two people on the same picture: every annotation read returns a `version` (the label's date and size); a save that
carries an older one is refused with Conflict unless it is forced, so nobody silently overwrites someone else's work.
"""
import math
import os
import threading

from .. import annotation_io as aio
from .. import skeleton, split_tags, tasks, workspace_config, workspace_manager as wm
from ..class_manager import ClassManager

IMAGE_TYPES = (".jpg", ".jpeg", ".png")
MAX_OBJECTS = 5000
MAX_POINTS = 5000
MAX_MASKS = 200

_locks = {}
_locks_guard = threading.Lock()
_managers = {}                  # (jelibox folder, workspace, task) -> (stamp of its class file, ClassManager)


class EditError(ValueError):
    """A message that is safe to show to the person."""


class Conflict(EditError):
    """The picture's annotations changed since they were read."""


class Forbidden(EditError):
    """The account's role does not allow this (access.py)."""


def lock_for(workspace):
    with _locks_guard:
        return _locks.setdefault(workspace, threading.RLock())


def _stamp(workspace):
    try:
        return os.stat(workspace_config.config_path(workspace)).st_mtime_ns
    except OSError:
        return None


def class_manager(base_dir, workspace, task=tasks.DEFAULT):
    """The ClassManager of a task of a workspace, kept between requests and rebuilt when its config file changed on
    disk (another call edited it)."""
    key = (base_dir, workspace, task)
    with _locks_guard:
        hit = _managers.get(key)
    if hit and hit[0] is not None and hit[0] == _stamp(workspace):
        return hit[1]
    manager = ClassManager(workspace, base_dir, task)
    with _locks_guard:
        _managers[key] = (_stamp(workspace), manager)
    return manager


def _remember(base_dir, workspace, manager):
    with _locks_guard:
        _managers[(base_dir, workspace, manager.task)] = (_stamp(workspace), manager)


def task_from(request):
    """The task a page works in: the X-Jelibox-Task header (sent by api() in ui.js), else ?task= (links)."""
    return request.headers.get("x-jelibox-task") or request.query_params.get("task") or None


def image_size(path):
    """(width, height) of a picture as the editor shows it: EXIF rotation is applied, like cv2.imread and browsers do."""
    size = aio.image_size(path)
    if size:
        return size
    else:
        img = _read_bgr(path)
        if img is None:
            raise EditError("This picture cannot be read.")
        return int(img.shape[1]), int(img.shape[0])


def _read_bgr(path):
    import cv2
    import numpy as np
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except OSError:
        return None


def _number(value, what):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise EditError(f"{what} is not a number.")
    if not math.isfinite(number):
        raise EditError(f"{what} is not a finite number.")
    return number


def _point(point, width, height, what):
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        raise EditError(f"{what} is not a point.")
    x, y = _number(point[0], what), _number(point[1], what)
    return [min(max(x, 0.0), float(width)), min(max(y, 0.0), float(height))]


class Workspace:
    def __init__(self, base_dir, instance, task=None):
        """`task` = the task to work in; None = the workspace's first task (Claude's tools, older callers).
        Claude's tools address a task as "<instance>@<task>" (the dataset names list_datasets gives)."""
        instance, _, named = str(instance).partition("@")
        task = task or named or None
        name = wm.workspace_name_for(instance)
        if str(instance) not in wm.list_workspaces().get(name, []):
            raise EditError("That dataset does not exist.")
        has = workspace_config.tasks_of(name)
        if task is None:
            if not has:
                raise EditError(f"The workspace {name} has no task yet. Copy it to a task first.")
            task = has[0]
        if not tasks.valid(task):
            raise EditError("Unknown task.")
        if task not in tasks.READY:
            raise EditError(f"{tasks.title(task)} is not available in this version yet.")
        if task not in has:
            raise EditError(f"The workspace {name} has no {tasks.title(task)} annotations. Copy it to this task first.")
        self.base_dir, self.instance, self.name, self.task = base_dir, str(instance), name, task
        self.input = wm.instance_path(self.instance)
        self.labels = tasks.labels_dir(base_dir, task, name)
        self.models = tasks.models_dir(base_dir, name, task)
        self.tags = split_tags.Tags(split_tags.path_for(base_dir, name))      # train / valid / test of every picture of the workspace
        os.makedirs(self.labels, exist_ok=True)
        self.classes = class_manager(base_dir, name, task)
        if not self.classes.get_classes():                      # the desktop does the same: a workspace always has one
            self.classes.add_class("Object")
            _remember(base_dir, name, self.classes)
        self.lock = lock_for(name)
        self.only, self.may_edit, self.rights = None, None, None

    def limit_to(self, pictures, may_edit, rights=None):
        """What one account may see and save (access.py): `pictures` = None (all) or a set, `may_edit(name)`, and its
        rights in this workspace (the page shows only the buttons it may use)."""
        self.only, self.may_edit, self.rights = pictures, may_edit, rights
        return self

    # ---------------------------------------------------------------- pictures
    def images(self):
        names = sorted(f for f in os.listdir(self.input) if f.lower().endswith(IMAGE_TYPES))
        return names if self.only is None else [n for n in names if n in self.only]

    def path(self, name):
        """The file of a picture of this dataset. Anything that is not in the folder listing is refused, so no path
        from the browser can point elsewhere."""
        if not name or name != os.path.basename(name) or name not in set(self.images()):
            raise EditError("That picture does not exist.")
        return os.path.join(self.input, name)

    def label(self, name):
        return os.path.join(self.labels, os.path.splitext(name)[0] + ".txt")

    def annotated(self):
        """Names of the pictures that have been saved (they have a label, also an empty one)."""
        try:
            done = {os.path.splitext(f)[0] for f in os.listdir(self.labels) if f.endswith(".txt")}
        except OSError:
            return []
        return [n for n in self.images() if os.path.splitext(n)[0] in done]

    def pictures_by_class(self):
        """{class name: [pictures whose saved label has an object of that class]}, in picture order."""
        index = aio.label_class_index(self.labels, self.classes.get_classes())
        out = {}
        for n in self.images():
            for cls in index.get(os.path.splitext(n)[0], ()):
                out.setdefault(cls, []).append(n)
        return out

    def version(self, name):
        try:
            stat = os.stat(self.label(name))
        except OSError:
            return "0"
        return f"{stat.st_mtime_ns}-{stat.st_size}"

    def open_info(self, progress_cb=None):
        images = self.images()
        info = {"instance": self.instance, "workspace": self.name, "task": self.task, "images": images,
                "annotated": self.annotated(), "classes": self.class_info(), "tag_counts": self.tags.counts(images)}
        if self.task == tasks.POSE:
            info["skeleton"] = self.skeleton()
        if self.rights is not None:
            info["rights"] = sorted(self.rights)
        return info

    # ---------------------------------------------------------------- pose skeleton
    def skeleton(self):
        return workspace_config.get_skeleton(self.name)

    def kpts(self):
        """Keypoints per object (0 outside the Pose task)."""
        return len(self.skeleton()["keypoints"]) if self.task == tasks.POSE else 0

    def set_skeleton(self, names, edges, mirror):
        """Change the skeleton from the Skeleton window's texts. Points can be renamed and added at the end at any
        time (saved objects get the new ones as missing); fewer points only while nothing is saved with keypoints."""
        try:
            new = skeleton.from_form(names, edges, mirror)
        except ValueError as exc:
            raise EditError(str(exc))
        with self.lock:
            old = len(self.skeleton()["keypoints"])
            if len(new["keypoints"]) < old and self.has_objects():
                raise EditError(f"Saved objects have {old} keypoints, so the skeleton cannot get fewer. Rename points or "
                                f"add new ones at the end.")
            workspace_config.set_skeleton(self.name, new)
        return new

    def has_objects(self):
        """True when any saved label of this task holds an object."""
        try:
            with os.scandir(self.labels) as entries:
                return any(e.name.endswith(".txt") and e.stat().st_size > 0 for e in entries)
        except OSError:
            return False

    def set_tag(self, name, tag):
        """Tag a picture train / valid / test (None removes the tag). Returns the tag and the counts of this dataset."""
        self.path(name)
        try:
            self.tags.update({name: tag})
        except ValueError as exc:
            raise EditError(str(exc))
        except OSError as exc:
            raise EditError(str(exc))
        return {"tag": self.tags.tag_of(name), "counts": self.tags.counts(self.images())}

    # ---------------------------------------------------------------- annotations
    def load(self, name):
        path = self.path(name)
        width, height = image_size(path)
        label = None
        try:
            if self.task == tasks.CLASSIFICATION:
                boxes, polygons, label = [], [], aio.read_class(self.labels, name, self.classes.get_classes())
            else:
                boxes, polygons = aio.read_label(self.labels, name, self.classes.get_classes(), width, height,
                                                 self.task) or ([], [])
        except (OSError, UnicodeDecodeError):
            raise EditError("The annotation file of this picture is damaged.")
        if self.task == tasks.POSE:                                 # every box has exactly the skeleton's points
            k = self.kpts()
            boxes = [b[:5] + [(b[5] + [[0, 0, 0]] * k)[:k]] for b in boxes]
        return {"name": name, "width": width, "height": height, "version": self.version(name),
                "tag": self.tags.tag_of(name), "label": label or None,
                "bboxes": [list(b) for b in boxes],
                "polygons": [[[list(p) for p in pts], cls] for pts, cls in polygons]}

    def clean(self, bboxes, polygons, width, height):
        known = set(self.classes.get_classes())
        if not isinstance(bboxes, list) or not isinstance(polygons, list):
            raise EditError("The annotations must be two lists.")
        if len(bboxes) + len(polygons) > MAX_OBJECTS:
            raise EditError(f"A picture can hold at most {MAX_OBJECTS} annotations.")

        def cls_of(value):
            if not isinstance(value, str) or value not in known:
                raise EditError(f"Unknown class: {str(value)[:40]!r}. Reload the page: the classes changed.")
            return value

        k = self.kpts()
        out_boxes = []
        for box in bboxes:
            if not isinstance(box, (list, tuple)) or len(box) not in ((5, 6) if k else (5,)):
                raise EditError("A box needs x1, y1, x2, y2 and a class" + (" (and its keypoints)." if k else "."))
            x1, y1 = _point(box[0:2], width, height, "A box corner")
            x2, y2 = _point(box[2:4], width, height, "A box corner")
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            cls = cls_of(box[4])
            if x2 - x1 >= 1 and y2 - y1 >= 1:                  # nothing left of a box squeezed to a line
                out_boxes.append([x1, y1, x2, y2, cls] + ([self.clean_keypoints(box[5] if len(box) > 5 else [], k,
                                                                                  width, height)] if k else []))
        out_polygons = []
        for polygon in polygons:
            if not isinstance(polygon, (list, tuple)) or len(polygon) != 2 or not isinstance(polygon[0], (list, tuple)):
                raise EditError("A polygon needs its points and a class.")
            if not 3 <= len(polygon[0]) <= MAX_POINTS:
                raise EditError(f"A polygon needs 3 to {MAX_POINTS} points.")
            out_polygons.append([[_point(p, width, height, "A polygon point") for p in polygon[0]], cls_of(polygon[1])])
        return out_boxes, out_polygons

    @staticmethod
    def clean_keypoints(points, k, width, height):
        """Exactly `k` points [x, y, v] inside the picture; a missing point (v 0) is [0, 0, 0]."""
        if not isinstance(points, (list, tuple)) or len(points) > k:
            raise EditError(f"A box has more keypoints than the skeleton ({k}). Reload the page: the skeleton changed.")
        out = []
        for p in list(points) + [[0, 0, 0]] * (k - len(points)):
            if not isinstance(p, (list, tuple)) or len(p) != 3 or p[2] not in (0, 1, 2):
                raise EditError("A keypoint needs x, y and 0 (missing), 1 (hidden) or 2 (visible).")
            out.append(_point(p[:2], width, height, "A keypoint") + [int(p[2])] if p[2] else [0, 0, 0])
        return out

    def clean_masks(self, masks, width, height):
        if not masks:
            return []
        if not isinstance(masks, list) or len(masks) > MAX_MASKS:
            raise EditError("Too many ZeroFill regions.")
        cleaned = []
        for region in masks:
            if not isinstance(region, (list, tuple)) or not 3 <= len(region) <= MAX_POINTS:
                raise EditError("A ZeroFill region needs 3 or more points.")
            cleaned.append([_point(p, width, height, "A ZeroFill point") for p in region])
        return cleaned

    def burn_masks(self, name, regions):
        """Fill the regions with black in the picture FILE (what ZeroFill does when you leave the picture)."""
        import cv2
        import numpy as np
        path = self.path(name)
        image = _read_bgr(path)
        if image is None:
            raise EditError("This picture cannot be read.")
        for region in regions:
            cv2.fillPoly(image, [np.array(region, dtype=np.int32)], (0, 0, 0))
        ext = os.path.splitext(path)[1].lower()
        ok, buf = cv2.imencode(ext, image)
        if not ok:
            raise EditError("The picture could not be written.")
        tmp = path + ".tmp"
        buf.tofile(tmp)
        os.replace(tmp, path)

    def save(self, name, bboxes, polygons, masks=None, version=None, force=False, on_saved=None, label=None):
        """Write the picture's label for this task (and burn ZeroFill regions into the picture). Raises Conflict when
        `version` is not the current one and `force` is off. `on_saved(path, bboxes, polygons)` gets the cleaned lists
        once they are written (SAM 2 Dynamic learns from them)."""
        path = self.path(name)
        if self.may_edit is not None and not self.may_edit(name):
            raise Forbidden("Your role cannot change this picture.")
        with self.lock:
            if version is not None and not force and str(version) != self.version(name):
                raise Conflict("This picture was changed by someone else since you opened it.")
            width, height = image_size(path)
            if self.task == tasks.CLASSIFICATION:                   # one class for the whole picture, no shapes
                boxes, polygons = [], []
                if label not in (None, "") and label not in self.classes.get_classes():
                    raise EditError(f"Unknown class: {str(label)[:40]!r}. Reload the page: the classes changed.")
            else:
                boxes, polygons = self.clean(bboxes, polygons, width, height)
            regions = self.clean_masks(masks, width, height)
            if regions and self.rights is not None and "manage" not in self.rights:
                raise Forbidden("Only a manager can black out parts of a picture (ZeroFill changes the file).")
            if regions:
                self.burn_masks(name, regions)
            if self.task == tasks.CLASSIFICATION:
                aio.write_class(self.labels, name, label, self.classes.get_classes())
            else:
                aio.write_label(self.labels, name, self.task, width, height, boxes, polygons, self.classes.get_classes(),
                                self.kpts())
            if on_saved:
                on_saved(path, boxes, polygons)
            return {"version": self.version(name), "masks": len(regions), "annotated": len(self.annotated()),
                    "total": len(self.images())}

    def delete_image(self, name):
        """Delete the picture file and its label in EVERY task of the workspace (the picture is shared)."""
        path = self.path(name)
        with self.lock:
            labels = [os.path.join(tasks.labels_dir(self.base_dir, t, self.name), os.path.splitext(name)[0] + ".txt")
                      for t in tasks.IDS]
            for target in [path] + labels:
                try:
                    os.remove(target)
                except FileNotFoundError:
                    pass
        try:
            self.tags.update({name: None})
        except OSError:
            pass

    # ---------------------------------------------------------------- classes
    def class_info(self):
        colors = self.classes.get_colors()
        return [{"name": name, "color": "#%02x%02x%02x" % (colors[i][2], colors[i][1], colors[i][0])}
                for i, name in enumerate(self.classes.get_classes()) if i < len(colors)]

    def add_class(self, name):
        with self.lock:
            ok, message = self.classes.add_class(str(name or "").strip())
            _remember(self.base_dir, self.name, self.classes)
        if not ok:
            raise EditError(message)
        return message

    def delete_class(self, name):
        with self.lock:
            if len(self.classes.get_classes()) <= 1 and name in self.classes.get_classes():
                raise EditError("A workspace needs at least one class.")
            ok, message = self.classes.delete_class(str(name))
            _remember(self.base_dir, self.name, self.classes)
        if not ok:
            raise EditError(message)
        return message
