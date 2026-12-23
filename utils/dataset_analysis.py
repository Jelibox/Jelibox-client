"""
Dataset analysis (the numbers behind the Analyze Dataset dashboard). No matplotlib / Tk here, so it can be tested
anywhere and the window can import it cheaply.

Everything is read from the YOLO labels of one task (annotations/<task>/<workspace>/*.txt); the size of a labelled
image comes from its file header (the pixels are never decoded). A polygon counts through its bounding box. Resizing is only calculated: `view(...)`
turns every object's width / height into what it would be after the image is resized to the model's input size.

Letterbox (what Ultralytics does): scale = size / longest side, the rest is padded.
Stretch: the image is squeezed to size x size, so width and height scale separately.
"""
import os
from collections import Counter

SMALL_LIMIT = 32                      # px: an object with a side below this is flagged
COMPARE_SIZES = (320, 416, 512, 640, 800, 960, 1280)
LETTERBOX, STRETCH = "letterbox", "stretch"


class Analysis:
    def __init__(self, workspace):
        self.workspace = workspace
        self.instances = []           # [{"name", "images", "labelled"}]
        self.n_images = 0
        self.n_labelled = 0           # images with at least one object
        self.n_xml = 0                # label files read
        self.n_unmatched_xml = 0      # label files without an image in the workspace
        self.n_no_size = 0            # labels whose image could not be read (no size)
        self.labels_dir, self.task, self.names = "", "", []   # where the labels are, the task and its class list
        self.sizes = {}               # label file -> (image width, image height)
        self.classes = []             # names, most objects first
        self.cls = []                 # per object: class name
        self.w, self.h = [], []       # per object: width / height in the original image (px)
        self.iw, self.ih = [], []     # per object: size of its image (0 when the file has none)
        self.kind = []                # per object: "bbox" | "polygon"
        self.box = []                 # per object: x1, y1, x2, y2 in the original image (a polygon's bounding box)
        self.src = []                 # per object: the label file it came from
        self.inst = []                # per object: the dataset (instance) its picture is in
        self.folders = {}             # instance name -> picture folder
        self.image_sizes = Counter()  # (width, height) -> annotated images
        self.per_image = []           # objects in each labelled image

    @property
    def n_objects(self):
        return len(self.w)

    @property
    def n_unlabelled(self):
        return self.n_images - self.n_labelled

    def class_counts(self):
        counts = Counter(self.cls)
        return [(name, counts[name]) for name in self.classes]


def _image_names(folder):
    """{base name: picture path} of a folder."""
    from .workspace_manager import IMAGE_EXTENSIONS
    try:
        return {os.path.splitext(f)[0]: os.path.join(folder, f) for f in os.listdir(folder)
                if f.lower().endswith(IMAGE_EXTENSIONS)}
    except OSError:
        return {}


def read_label(path, image_path, classes, task=""):
    """(image width, image height, [(class, kind, x1, y1, x2, y2)]) of a YOLO label; sizes are 0 when the image cannot
    be read (then no object either: a YOLO label means nothing without the size). None when the file is unreadable."""
    from .annotation_io import image_size, parse_yolo
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError):
        return None
    size = image_size(image_path)
    if not size:
        return 0, 0, []
    iw, ih = size
    if task == "classification":                     # one class for the whole picture: one "object" of its size
        head = text.split()
        ok = head and head[0].isdigit() and int(head[0]) < len(classes)
        return iw, ih, [(classes[int(head[0])], "image", 0, 0, iw, ih)] if ok else []
    boxes, polygons = parse_yolo(text, classes, iw, ih, task)
    objects = [(b[4], "bbox", b[0], b[1], b[2], b[3]) for b in boxes]
    for pts, cls in polygons:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        objects.append((cls, "polygon", min(xs), min(ys), max(xs), max(ys)))
    return iw, ih, [o for o in objects if o[4] > o[2] and o[5] > o[3]]


def analyze(workspace, instance_folders, labels_dir, classes, task="", progress_cb=None):
    """Analysis of one task of a workspace. `instance_folders` = {instance name: image folder}, `labels_dir` = the
    task's label folder, `classes` = its class list. progress_cb(done, total, label) is called while files are read."""
    data = Analysis(workspace)
    data.folders = dict(instance_folders)
    data.labels_dir, data.task, data.names = labels_dir, task, list(classes)
    owner = {}                                        # image base name -> (instance, picture path)
    if progress_cb:
        progress_cb(0, 1, "Counting images...")
    for name, folder in instance_folders.items():
        stems = _image_names(folder)
        data.instances.append({"name": name, "images": len(stems), "labelled": 0})
        data.n_images += len(stems)
        for stem, path in stems.items():
            owner.setdefault(stem, (data.instances[-1], path))
    labels = sorted(f for f in os.listdir(labels_dir) if f.endswith(".txt")) if os.path.isdir(labels_dir) else []
    total = len(labels)
    for i, fname in enumerate(labels):
        if progress_cb and i % 25 == 0:
            progress_cb(i, total, f"Reading annotations... {i}/{total}")
        found = owner.get(os.path.splitext(fname)[0])
        if found is None:
            data.n_xml += 1
            data.n_unmatched_xml += 1
            continue
        instance, image_path = found
        parsed = read_label(os.path.join(labels_dir, fname), image_path, data.names, task)
        if parsed is None:
            continue
        data.n_xml += 1
        iw, ih, objects = parsed
        if not (iw > 0 and ih > 0):
            iw = ih = 0
            data.n_no_size += 1
        else:
            data.image_sizes[(int(iw), int(ih))] += 1
            data.sizes[os.path.join(labels_dir, fname)] = (iw, ih)
        if not objects:
            continue
        instance["labelled"] += 1
        data.n_labelled += 1
        data.per_image.append(len(objects))
        for cls, kind, x1, y1, x2, y2 in objects:
            w, h = x2 - x1, y2 - y1
            data.box.append((x1, y1, x2, y2))
            data.cls.append(cls)
            data.kind.append(kind)
            data.src.append(os.path.join(labels_dir, fname))
            data.inst.append(instance["name"])
            data.w.append(w)
            data.h.append(h)
            data.iw.append(iw)
            data.ih.append(ih)
    data.classes = [name for name, _ in Counter(data.cls).most_common()]
    if progress_cb:
        progress_cb(total, total, f"Reading annotations... {total}/{total}")
    return data


def view(data, size=None, mode=LETTERBOX):
    """{"cls", "w", "h"} numpy arrays of every object. With `size`, the width / height the object would have after
    its image is resized to size x size (objects whose image size is unknown are left out)."""
    import numpy as np
    cls = np.array(data.cls, dtype=object)
    w, h = np.array(data.w, float), np.array(data.h, float)
    if size is None:
        return {"cls": cls, "w": w, "h": h}
    iw, ih = np.array(data.iw, float), np.array(data.ih, float)
    known = (iw > 0) & (ih > 0)
    cls, w, h, iw, ih = cls[known], w[known], h[known], iw[known], ih[known]
    if mode == STRETCH:
        return {"cls": cls, "w": w * size / iw, "h": h * size / ih}
    scale = size / np.maximum(iw, ih)
    return {"cls": cls, "w": w * scale, "h": h * scale}


def smallest(v):
    """(w, h) of the object with the smallest area, or None."""
    import numpy as np
    if not len(v["w"]):
        return None
    i = int(np.argmin(v["w"] * v["h"]))
    return float(v["w"][i]), float(v["h"][i])


def small_summary(v, limit=SMALL_LIMIT):
    """What is under the limit: {"count", "percent", "by_class": [(class, count)], "smallest"} - None when nothing
    has a side below `limit`."""
    import numpy as np
    small = np.minimum(v["w"], v["h"]) < limit
    count = int(small.sum())
    if not count:
        return None
    by_class = Counter(v["cls"][small].tolist()).most_common()
    return {"count": count, "percent": 100.0 * count / len(small), "by_class": by_class, "smallest": smallest(v)}


def spread(values):
    """min / median / mean / max of a list of numbers (None for an empty one)."""
    import numpy as np
    if not len(values):
        return None
    a = np.asarray(values, float)
    return {"min": float(a.min()), "median": float(np.median(a)), "mean": float(a.mean()), "max": float(a.max())}


def compare(data, sizes=COMPARE_SIZES, mode=LETTERBOX, limit=SMALL_LIMIT):
    """One row per input size: the smallest object, the median shortest side, and how many are under the limit."""
    import numpy as np
    rows = []
    for size in sizes:
        v = view(data, size, mode)
        n = len(v["w"])
        short = np.minimum(v["w"], v["h"])
        rows.append({
            "size": size,
            "objects": n,
            "smallest": smallest(v),
            "median_side": float(np.median(short)) if n else None,
            "small": int((short < limit).sum()),
            "small_percent": 100.0 * float((short < limit).sum()) / n if n else 0.0,
        })
    return rows


# ---- removing the small objects from the dataset ----------------------------------------------------------------

def _scale_for(iw, ih, size, mode):
    """(sx, sy) from an image of iw x ih to the model input size, or None when the image size is unknown."""
    if size is None:
        return 1.0, 1.0
    if not (iw > 0 and ih > 0):
        return None
    if mode == STRETCH:
        return size / iw, size / ih
    return size / max(iw, ih), size / max(iw, ih)


def small_sources(data, size=None, mode=LETTERBOX, limit=SMALL_LIMIT):
    """The label files that hold at least one object with a side under `limit` in this view (original sizes, or after
    the calculated resize to `size`)."""
    import numpy as np
    w, h = np.array(data.w, float), np.array(data.h, float)
    iw, ih = np.array(data.iw, float), np.array(data.ih, float)
    known = (iw > 0) & (ih > 0)
    if size is None:
        sx = sy = np.ones(len(w))
    elif mode == STRETCH:
        sx, sy = size / np.where(known, iw, 1.0), size / np.where(known, ih, 1.0)
    else:
        sx = sy = size / np.maximum(np.where(known, iw, 1.0), np.where(known, ih, 1.0))
    small = (np.minimum(w * sx, h * sy) < limit) & (known if size is not None else True)
    seen, files = set(), []
    for flag, src in zip(small.tolist(), data.src):
        if flag and src not in seen:
            seen.add(src)
            files.append(src)
    return files


def _view_sides(data, size, mode):
    """(shortest side of every object in this view, factors x, factors y, known): the same numbers `view` uses."""
    import numpy as np
    w, h = np.array(data.w, float), np.array(data.h, float)
    iw, ih = np.array(data.iw, float), np.array(data.ih, float)
    known = (iw > 0) & (ih > 0)
    if size is None:
        sx = sy = np.ones(len(w))
    elif mode == STRETCH:
        sx, sy = size / np.where(known, iw, 1.0), size / np.where(known, ih, 1.0)
    else:
        sx = sy = size / np.maximum(np.where(known, iw, 1.0), np.where(known, ih, 1.0))
    return np.minimum(w * sx, h * sy), sx, sy, (known if size is not None else np.ones(len(w), bool))


def _picture_file(data, instance, src):
    """File name (with its extension) of the picture an annotation file belongs to, or None."""
    from .workspace_manager import IMAGE_EXTENSIONS
    stem = os.path.splitext(os.path.basename(src))[0]
    folder = data.folders.get(instance)
    if not folder:
        return None
    for ext in IMAGE_EXTENSIONS:
        for variant in (ext, ext.upper()):
            if os.path.isfile(os.path.join(folder, stem + variant)):
                return stem + variant
    return None


def examples(data, size=None, mode=LETTERBOX, limit=SMALL_LIMIT, count=6, seed=0):
    """Small objects to look at, so a number of pixels means something: {"flagged": bool, "total": int, "items": [...]}.
    The objects under `limit` in this view (the smallest ones overall when none is), spread from the smallest upwards
    for seed 0 and picked at random for another seed. Each item: dataset, picture, class, kind, box (original pixels),
    picture size, original and viewed width / height."""
    import random
    import numpy as np
    side, sx, sy, known = _view_sides(data, size, mode)
    order = [i for i in np.argsort(side, kind="stable").tolist() if known[i]]
    flagged = [i for i in order if side[i] < limit]
    pool = flagged or order
    if len(pool) > count:
        if seed:
            pool = sorted(random.Random(seed).sample(pool, count), key=lambda i: side[i])
        else:
            pool = [pool[int(round(k))] for k in np.linspace(0, len(pool) - 1, count)]
    items = []
    for i in pool:
        picture = _picture_file(data, data.inst[i], data.src[i])
        if picture is None:
            continue
        x1, y1, x2, y2 = data.box[i]
        items.append({"dataset": data.inst[i], "picture": picture, "class": data.cls[i], "kind": data.kind[i],
                      "box": [x1, y1, x2, y2], "image": [data.iw[i], data.ih[i]],
                      "original": [data.w[i], data.h[i]],
                      "viewed": [data.w[i] * float(sx[i]), data.h[i] * float(sy[i])]})
    return {"flagged": bool(flagged), "total": len(flagged) if flagged else len(order), "items": items}


def remove_small(data, size=None, mode=LETTERBOX, limit=SMALL_LIMIT, progress_cb=None):
    """Delete from the dataset every object with a side under `limit` in this view: each affected label of the
    analysed task is written again without them (with the class list the analysis read it with). Images are never
    touched. Returns {"objects", "files", "emptied"} (emptied = images left with no object at all)."""
    from .annotation_io import parse_yolo, write_label
    files = small_sources(data, size, mode, limit)
    removed = changed = emptied = 0
    for i, path in enumerate(files, start=1):
        if progress_cb:
            progress_cb(i - 1, len(files), f"Removing objects... {i}/{len(files)}")
        iw, ih = data.sizes.get(path, (0, 0))
        scale = _scale_for(iw, ih, size, mode)
        if scale is None or not iw:
            continue
        try:
            with open(path, encoding="utf-8") as f:
                boxes, polygons = parse_yolo(f.read(), data.names, iw, ih, data.task)
        except (OSError, UnicodeDecodeError):
            continue
        small = lambda w, h: min(w * scale[0], h * scale[1]) < limit
        kept_boxes = [b for b in boxes if not small(b[2] - b[0], b[3] - b[1])]
        kept_polys = [p for p in polygons
                      if not small(max(q[0] for q in p[0]) - min(q[0] for q in p[0]),
                                   max(q[1] for q in p[0]) - min(q[1] for q in p[0]))]
        gone = len(boxes) + len(polygons) - len(kept_boxes) - len(kept_polys)
        if not gone:
            continue
        write_label(os.path.dirname(path), os.path.basename(path), data.task, iw, ih, kept_boxes, kept_polys, data.names)
        removed += gone
        changed += 1
        if not kept_boxes and not kept_polys:
            emptied += 1
    if progress_cb:
        progress_cb(len(files), len(files), "Done")
    return {"objects": removed, "files": changed, "emptied": emptied}
