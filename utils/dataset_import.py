"""
Universal dataset importer for Jelibox.

Rather than building a format-specific importer (e.g. "Import from
Roboflow") that only understands one export layout, this scans an arbitrary
folder tree - recursively, regardless of how it's organized internally -
for images plus at most one annotation format:

  - Pascal VOC   (.xml)
  - YOLO         (.txt)
  - COCO         (.json)

...and converts whatever it finds into Jelibox's own storage for ONE task
(detection keeps boxes, segmentation polygons; see annotation_io.task_lines):

  datasetsInput/<workspace>-<N>/     the images (copied in)
  annotations/<task>/<workspace>/    YOLO .txt of the task imported into (utils/tasks.py)
  configs/<workspace>.json           class list of that task (only written if
                                      the workspace doesn't already have one)

A folder that mixes more than one annotation format is rejected - Jelibox
has no way to know which one is authoritative for a given image.

No tkinter/config imports here on purpose, same as workspace_manager - this
must be usable from the workspace picker before any workspace is open.
"""

import os
import json
import time
import shutil
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

from . import model_bundle, process_guard, skeleton, split_tags, tasks, workspace_config
from .workspace_manager import (
    DATASETS_ROOT, CONFIGS_ROOT, BASE_DIR, IMAGE_EXTENSIONS,
    next_instance_name, existing_classes_for_workspace, list_workspaces,
)
from .annotation_io import write_class, write_label

CLASS_LIST_FILENAMES = {"classes.txt", "obj.names"}
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg")
DEFAULT_SKIP_FRAMES = 10
MAX_SKIP_FRAMES = 10000


# ============================================================
#  Reading many files at once
# ============================================================
# A dataset of a few hundred thousand files, on a disk that answers one file at a time slowly (a network disk such as
# Kaggle's /kaggle/input, a USB drive), is read in a fraction of the time when many reads are open together: the waiting
# overlaps. The work per file is small, so threads are enough.

IO_WORKERS = 32
PARALLEL_MIN = 200                  # fewer items than this: no pool, same code path as before
PROGRESS_EVERY = 200


def _parallel(fn, items, progress=None, text="", workers=None):
    """[fn(item) for item in items], in that order, with many calls running at once. `progress(done, total, text)` is
    called now and then; whatever it raises (a cancelled job) stops the pool and is passed on."""
    items = list(items)
    total = len(items)
    results = []
    if total < PARALLEL_MIN:
        for i, item in enumerate(items, 1):
            results.append(fn(item))
            if progress:
                progress(i, total, text)
        return results
    pool = ThreadPoolExecutor(workers or IO_WORKERS)
    try:
        for i, result in enumerate(pool.map(fn, items), 1):
            results.append(result)
            if progress and (i % PROGRESS_EVERY == 0 or i == total):
                progress(i, total, text)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return results


def _free_bytes(folder):
    """Free bytes on the disk `folder` lives on (the nearest folder that exists is asked)."""
    folder = os.path.abspath(folder)
    while folder and not os.path.exists(folder):
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    try:
        return shutil.disk_usage(folder).free
    except OSError:
        return None


def estimate_bytes(paths, sample=300):
    """About how many bytes the files take: the size of an evenly spread sample times their number (asking a network
    disk for the size of every one of hundreds of thousands of files would itself take minutes)."""
    paths = list(paths)
    if not paths:
        return 0
    picked = paths[::max(1, len(paths) // sample)][:sample]
    sizes = []
    for p in picked:
        try:
            sizes.append(os.path.getsize(p))
        except OSError:
            pass
    return int(sum(sizes) / len(sizes) * len(paths)) if sizes else 0


SHRINK_DEFAULT_QUALITY = 85


def sanitize_shrink(value):
    """The "Reduce picture size" choice as {"max_side": int (0 = keep the size), "quality": int}, or None when it is off.
    ValueError with a message the user can act on."""
    if not value:
        return None
    try:
        max_side = int(value.get("max_side") or 0)
        quality = int(value.get("quality") or SHRINK_DEFAULT_QUALITY)
    except (AttributeError, TypeError, ValueError):
        raise ValueError("The picture size choice is not valid.")
    if max_side and not 64 <= max_side <= 16384:
        raise ValueError("The longest side must be from 64 to 16384 pixels.")
    if not 30 <= quality <= 100:
        raise ValueError("The JPEG quality must be from 30 to 100.")
    return {"max_side": max_side, "quality": quality}


def shrink_image(src, dst, max_side, quality):
    """Write `src` to `dst` with its longest side at most `max_side` (0 = unchanged) and JPEG quality `quality`, in the
    same file type. The picture is read the way the files are stored (the EXIF turn is NOT applied, so the size is the one
    PIL reports and the annotations were drawn on). Returns (width, height, new_width, new_height, bytes_written), or None
    when the picture was not written (unreadable, or the re-encoded file would not be smaller: the caller copies it)."""
    import cv2
    import numpy as np
    img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w)) if max_side else 1.0
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    ext = os.path.splitext(dst)[1].lower()
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 9]
    else:
        params = []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return None
    if (nw, nh) == (w, h) and buf.size >= os.path.getsize(src):
        return None                                         # nothing gained: keep the original file
    buf.tofile(dst)
    return w, h, nw, nh, int(buf.size)


def estimate_shrunk_bytes(paths, shrink, sample=24):
    """About how many bytes the pictures take once reduced: a few evenly spread pictures are really reduced (into a
    temporary folder) and their saving is applied to the estimate for all."""
    import tempfile
    paths = list(paths)
    full = estimate_bytes(paths)
    if not paths or not shrink:
        return full
    picked = paths[::max(1, len(paths) // sample)][:sample]
    before = after = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, p in enumerate(picked):
            try:
                out = os.path.join(tmp, f"{i}{os.path.splitext(p)[1]}")
                got = shrink_image(p, out, shrink["max_side"], shrink["quality"])
                size = os.path.getsize(p)
                before += size
                after += got[4] if got else size
            except OSError:
                pass
    return int(full * after / before) if before else full


def _scale_objects(boxes, polygons, sx, sy):
    """The boxes ([x1, y1, x2, y2, class]) and polygons ([points, class]) of a picture that was made smaller."""
    return ([[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy, b[4]]
             + ([[[p[0] * sx, p[1] * sy, p[2]] for p in b[5]]] if len(b) > 5 else []) for b in boxes],
            [[[(x * sx, y * sy) for x, y in p[0]], *p[1:]] for p in polygons])


def check_room_for_pictures(paths, destination, shrink=None):
    """ValueError, before anything is copied, when the pictures clearly do not fit on the disk of `destination`."""
    need = int((estimate_shrunk_bytes(paths, shrink) if shrink else estimate_bytes(paths)) * 1.05) + (200 << 20)
    free = _free_bytes(destination)
    if free is not None and need > free:
        hint = "Make them smaller still, free some space" if shrink else "Tick Reduce picture size, free some space"
        raise ValueError(f"The pictures need about {need / 1e9:.1f} GB on this computer's disk but only {free / 1e9:.1f} GB "
                         f"is free where Jelibox keeps its datasets. {hint}, or move Jelibox to a bigger disk.")


# ============================================================
#  Scanning
# ============================================================

def _walk_files(root_folder):
    for dirpath, _dirnames, filenames in os.walk(root_folder):
        for fname in filenames:
            yield os.path.join(dirpath, fname)


def _looks_like_coco(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and "images" in data and "annotations" in data


def scan_dataset_folder(root_folder, extra_folders=(), progress=None):
    """
    Recursively scan root_folder (and `extra_folders`: where its archives were unpacked) for images and annotation
    files, wherever they're nested. Returns:
      {
        'images': {basename: path},
        'voc': {basename: path},          # .xml
        'yolo': {basename: path},         # .txt, excluding class-list files
        'coco': [path, ...],              # .json that look like COCO
        'yolo_classes_file': path or None,  # classes.txt / obj.names / data.yaml
        'duplicates': int,                # images whose file name another image already has (only one is kept)
        'videos': [path, ...],            # video files; their frames are saved as pictures on import
        'model_folders': [(folder, marker), ...],  # model folders (model_bundle.py): they go to models/<workspace>
        'folder_tags': {basename: 'train' | 'valid' | 'test'},   # from the folders the pictures are in (train/, valid/, val/, test/)
        'split_manifest': path or None,   # a jelibox_splits.json (what an export of Jelibox writes)
      }
    """
    images, voc, yolo, coco = {}, {}, {}, []
    yolo_classes_file = None
    duplicates = 0
    videos = []
    folder_tags, manifest = {}, None            # train / valid / test: from the folder names, and from jelibox_splits.json
    class_folders = {}                          # Image Classification: the class a picture's folder names (cat/a.jpg)

    seen = 0
    for root, path in ((root, p) for root in (root_folder, *extra_folders) for p in _walk_files(root)):
        seen += 1
        if progress and seen % 2000 == 0:
            progress(0, 0, f"Listing the files ... {seen:,} found")
        fname = os.path.basename(path)
        base, ext = os.path.splitext(fname)
        ext = ext.lower()

        if ext in IMAGE_EXTENSIONS:
            if base in images:
                duplicates += 1
            images[base] = path
            part = split_tags.tag_from_path(os.path.relpath(path, root))
            if part:
                folder_tags[base] = part
            named = class_from_path(os.path.relpath(path, root))
            if named:
                class_folders[base] = named
        elif ext in VIDEO_EXTENSIONS:
            videos.append(path)
        elif ext == ".xml":
            voc[base] = path
        elif ext == ".txt":
            if fname.lower() in CLASS_LIST_FILENAMES:
                yolo_classes_file = path
            else:
                yolo[base] = path
        elif ext == ".json":
            if fname == split_tags.MANIFEST_NAME:
                manifest = manifest or path
            elif _looks_like_coco(path):
                coco.append(path)
        elif ext in (".yaml", ".yml") and yolo_classes_file is None:
            yolo_classes_file = path

    return {
        "images": images, "voc": voc, "yolo": yolo, "coco": coco,
        "yolo_classes_file": yolo_classes_file, "duplicates": duplicates, "videos": sorted(videos),
        "model_folders": model_bundle.find([root_folder, *extra_folders]),
        "folder_tags": folder_tags, "split_manifest": manifest, "class_folders": class_folders,
    }


NOT_A_CLASS = {"images", "imgs", "pictures", "photos", "data", "dataset"}


def class_from_path(relative_path):
    """The class a folder gives a picture for Image Classification (ImageNet / YOLO-cls layout: 'train/cat/a.jpg' ->
    cat, 'dog/b.jpg' -> dog): the nearest folder that is not a split (train / valid / test) or a generic name like
    images. None for a picture straight in the chosen folder."""
    parts = os.path.normpath(relative_path).replace("\\", "/").split("/")[:-1]
    for part in reversed(parts):
        low = part.strip().lower()
        if low and low not in split_tags._NAMES and low not in NOT_A_CLASS:
            return part.strip()
    return None


def import_classes(scan, labels_dir, class_order, rename_map, locked, skipped):
    """Image Classification labels from the folder names (written with the workspace's class numbers). Returns the class
    list (new classes added, in name order, unless the workspace is locked) and how many pictures got a class."""
    found = sorted({c for c in scan["class_folders"].values()}, key=str.lower)
    if not locked:
        class_order += [c for c in found if c not in class_order]
    annotated = 0
    for base, cls in scan["class_folders"].items():
        if base not in scan["images"]:
            continue
        if cls not in class_order:
            skipped[cls] = skipped.get(cls, 0) + 1
            continue
        write_class(labels_dir, rename_map.get(base, base) + os.path.splitext(scan["images"][base])[1], cls, class_order)
        annotated += 1
    return class_order, annotated


# ============================================================
#  Video files: every N-th frame becomes a picture
# ============================================================

def check_model_folder(scan, workspace_name):
    """ValueError when the model folder found in the scan cannot be installed into this workspace now."""
    if not scan["model_folders"]:
        return
    folder = scan["model_folders"][0][0]
    if not os.path.isfile(os.path.join(folder, "yolo_run", "resume_point.pt")):
        raise ValueError("The model folder in there has no checkpoint (yolo_run/resume_point.pt is missing).")
    running = process_guard.running_training(BASE_DIR)
    if running and running.get("workspace") == workspace_name:
        raise ValueError("A training is running in this workspace: stop it before a model folder is put in it.")


def install_model_folder(scan, workspace_name, task=tasks.DEFAULT):
    """Put the model folder of the scan (the most advanced one) into models/<workspace>/<task>; the summary, or None."""
    if not scan["model_folders"]:
        return None
    return model_bundle.install(scan["model_folders"][0][0], tasks.models_dir(BASE_DIR, workspace_name, task), workspace_name)


def sanitize_skip_frames(value):
    """The "Skip frames" number as an int (1 = keep every frame); ValueError with a message the user can act on."""
    try:
        skip = int(str(value).strip())
    except (TypeError, ValueError):
        skip = 0
    if not 1 <= skip <= MAX_SKIP_FRAMES:
        raise ValueError(f"Skip frames must be a whole number from 1 to {MAX_SKIP_FRAMES}.")
    return skip


def frames_to_save(total_frames, skip):
    """How many pictures a video of `total_frames` gives when every `skip`-th frame is kept (the first one is)."""
    return (total_frames + skip - 1) // skip if total_frames and total_frames > 0 else 0


def probe_videos(paths):
    """[{"path", "frames", "fps"}] for the video files, read from their headers (frames is 0 when unknown or when the
    file cannot be opened). Nothing is decoded."""
    import cv2
    found = []
    for path in paths:
        frames, fps = 0, 0.0
        cap = cv2.VideoCapture(path)
        try:
            if cap.isOpened():
                frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        finally:
            cap.release()
        found.append({"path": path, "frames": frames, "fps": fps})
    return found


def extract_frames(video_path, dest_folder, name_for, skip, tick=None):
    """Save every `skip`-th frame (the first, then each skip-th after it) of one video as a JPEG in `dest_folder`,
    named `name_for(frame_index)` + ".jpg". `tick(saved)` is called after each picture. Returns how many were saved.
    Raises ValueError when the video cannot be opened."""
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open the video {os.path.basename(video_path)} (is its codec supported?).")
    saved = index = 0
    try:
        while cap.grab():                                   # skipped frames are not even decoded to an image
            if index % skip == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if ok:
                        buf.tofile(os.path.join(dest_folder, name_for(index) + ".jpg"))   # also for non-ASCII paths
                        saved += 1
                        if tick:
                            tick(saved)
            index += 1
    finally:
        cap.release()
    return saved


def _yolo_rows(path):
    """[(class index, numbers)] of a YOLO label file."""
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                try:
                    rows.append((int(float(parts[0])), [float(v) for v in parts[1:]]))
                except ValueError:
                    continue
    except OSError:
        pass
    return rows


def scan_classes(scan, fmt, progress=None):
    """{class name: number of objects} that importing this scan would bring in (images that have an annotation
    file only), without writing anything. Used to warn before the import. The annotation files are read many at a
    time; `progress(done, total, text)` hears how far it is."""
    counts = {}
    if fmt == "voc":
        from .annotation_io import _parse_voc_objects

        def classes_of(item):
            try:
                boxes, polygons = _parse_voc_objects(ET.parse(item[1]).getroot())
            except (ET.ParseError, OSError, AttributeError, ValueError):
                return []
            return [b[4] for b in boxes] + [p[1] for p in polygons]
        items = [(base, path) for base, path in scan["voc"].items() if base in scan["images"]]
        for names in _parallel(classes_of, items, progress, "Reading the annotations"):
            for cls in names:
                counts[cls] = counts.get(cls, 0) + 1
    elif fmt == "yolo":
        names = _parse_yolo_class_names(scan["yolo_classes_file"])
        per_index = {}
        items = [path for base, path in scan["yolo"].items() if base in scan["images"]]
        for indexes in _parallel(lambda p: [idx for idx, _nums in _yolo_rows(p)], items, progress, "Reading the annotations"):
            for idx in indexes:
                per_index[idx] = per_index.get(idx, 0) + 1
        for idx in sorted(per_index):
            name = names[idx] if idx < len(names) else f"class_{idx}"
            counts[name] = counts.get(name, 0) + per_index[idx]
    elif fmt == "coco":
        for file_name, entry in _load_coco_files(scan["coco"]).items():
            if os.path.splitext(file_name)[0] in scan["images"]:
                for _bbox, _polygon, cls, _kpts in entry["objects"]:
                    counts[cls] = counts.get(cls, 0) + 1
    return counts


def sanitize_filename_prefix(prefix):
    """Validate a filename prefix (e.g. 'test-' -> test-1.jpg, test-2.jpg,
    ...). Empty/None means "keep original filenames", not an error."""
    prefix = (prefix or "").strip()
    if not prefix:
        return ""
    if not all(c.isalnum() or c in "_-" for c in prefix):
        raise ValueError("Prefix can only contain letters, numbers, underscore (_), and dash (-).")
    return prefix


def split_tags_of(scan):
    """{picture base name: tag} an imported folder brings: the jelibox_splits.json of an export, else the train / valid / test
    folder names - those only when they name at least two different parts (one folder called test alone proves nothing)."""
    names = set(scan["images"])
    if scan.get("split_manifest"):
        found = {b: t for b, t in split_tags.read_manifest(scan["split_manifest"]).items() if b in names}
        if found:
            return found
    folders = {b: t for b, t in (scan.get("folder_tags") or {}).items() if b in names}
    return folders if len(set(folders.values())) >= 2 else {}


def build_rename_map(image_bases, prefix):
    """
    {original_basename: new_basename} for every image, numbered in a stable
    (sorted) order - e.g. prefix 'test-' turns pic_a.jpg/pic_b.jpg into
    test-1.jpg/test-2.jpg, and the matching annotation files follow suit.
    Empty prefix means no renaming (identity map).
    """
    if not prefix:
        return {base: base for base in image_bases}
    return {base: f"{prefix}{i}" for i, base in enumerate(sorted(image_bases), start=1)}


def detect_dataset_format(scan):
    """
    Returns 'voc', 'yolo', 'coco', or None (images only). Raises ValueError
    if more than one annotation format is present in the same folder.
    """
    present = []
    if scan["voc"]:
        present.append(("voc", "Pascal VOC (.xml)"))
    if scan["yolo"]:
        present.append(("yolo", "YOLO (.txt)"))
    if scan["coco"]:
        present.append(("coco", "COCO (.json)"))

    if len(present) > 1:
        names = " and ".join(label for _key, label in present)
        raise ValueError(
            f"This folder contains more than one annotation format ({names}). "
            "A dataset can only use a single annotation format at a time - "
            "please import a folder that contains just one."
        )

    return present[0][0] if present else None


# ============================================================
#  Class name resolution
# ============================================================

def _parse_yolo_class_names(path):
    """Read class names (index order) from classes.txt / obj.names / a
    data.yaml|yml's `names:` field. Returns [] if unrecognized/unreadable."""
    if path is None:
        return []

    fname = os.path.basename(path).lower()
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return []

    if fname.endswith((".yaml", ".yml")):
        try:
            import yaml
            data = yaml.safe_load(text)
            names = data.get("names") if isinstance(data, dict) else None
            if isinstance(names, dict):
                return [names[k] for k in sorted(names, key=lambda k: int(k))]
            if isinstance(names, list):
                return [str(n) for n in names]
        except Exception:
            pass
        return []

    # classes.txt / obj.names: one class per line
    return [line.strip() for line in text.splitlines() if line.strip()]


def yolo_classes_resolved(scan):
    """True if a usable class-name source (classes.txt / obj.names /
    data.yaml) was found for a YOLO dataset. False means _import_yolo_annotations
    will fall back to generic names (class_0, class_1, ...) since the .txt
    labels only carry numeric indices, not names."""
    return bool(_parse_yolo_class_names(scan.get("yolo_classes_file")))


# ============================================================
#  Image size lookup
# ============================================================

def _image_size(path):
    """(width, height) of an image file, or None if it can't be read."""
    try:
        from PIL import Image
        with Image.open(path) as img:
            return img.size  # (w, h)
    except Exception:
        return None


# ============================================================
#  VOC import - already Jelibox's native annotation format, so this mostly
#  copies XML in (our loader already tolerates plain Pascal VOC bndboxes,
#  our own <type> tag, and Roboflow-style <polygon><x1/><y1/>...), then
#  backfills YOLO labels from it.
# ============================================================

def _import_voc_annotations(scan, task, labels_dir, class_order, rename_map, progress_cb, done, total,
                            locked=False, skipped=None, scales=None):
    from .annotation_io import _parse_voc_size, _parse_voc_objects

    class_set = set(class_order)
    fixed = set(class_order) if locked else None     # a workspace's own classes: nothing else is added
    annotated = 0
    if skipped is None:
        skipped = {}
    scales = scales or {}

    def say(text):
        return (lambda i, n, _t: progress_cb(done + i, total, f"{text} {i:,} / {n:,}")) if progress_cb else None

    # Pass 1: every class name mentioned - the class list has to be complete before any YOLO label (which stores classes
    # as an index) can be written. The files are read many at a time and only the names are kept (not the trees: a
    # dataset of a hundred thousand files would not fit in memory).
    matched = [(base, path) for base, path in scan["voc"].items() if base in scan["images"]]

    def classes_of(item):
        try:
            boxes, polygons = _parse_voc_objects(ET.parse(item[1]).getroot())
        except ET.ParseError:
            return None
        return [b[4] for b in boxes] + [p[1] for p in polygons]

    readable = []
    for item, names in zip(matched, _parallel(classes_of, matched, say("Reading the annotations:"), "")):
        if names is None:
            continue
        readable.append(item)
        for cls in names:
            if cls not in class_set and not locked:
                class_set.add(cls)
                class_order.append(cls)

    # Pass 2: write the XML and the YOLO label of every one (read again: the second read is usually served from the
    # operating system's memory).
    def convert(item):
        base, xml_path = item
        left_out = {}
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            return False, left_out
        boxes, polygons = _parse_voc_objects(root)
        size = _parse_voc_size(root)                 # (height, width) or None
        new_base = rename_map.get(base, base)
        if locked:
            boxes, polygons = _drop_unknown(boxes, polygons, fixed, left_out)
        if size is None:                             # a VOC file without a size: the picture tells it
            found = _image_size(scan["images"][base])
            size = (found[1], found[0]) if found else None
        scale = scales.get(base)
        if scale and size is not None:               # the picture was made smaller: the pixels move with it
            sx, sy, nw, nh = scale
            boxes, polygons = _scale_objects(boxes, polygons, sx, sy)
            size = (nh, nw)
        if size is None:
            return False, left_out
        h, w = size
        write_label(labels_dir, new_base + os.path.splitext(scan["images"][base])[1], task, w, h, boxes, polygons,
                    class_order)
        return True, left_out

    for ok, left_out in _parallel(convert, readable, say("Converting annotations:"), ""):
        annotated += 1 if ok else 0
        for cls, n in left_out.items():
            skipped[cls] = skipped.get(cls, 0) + n
    done += len(readable)

    return class_order, annotated, done


# ============================================================
#  YOLO import - normalized coords need image dimensions to convert back
#  to the absolute-pixel VOC XML Jelibox's editor expects.
# ============================================================

def _import_yolo_annotations(scan, task, labels_dir, class_order, rename_map, progress_cb, done, total,
                             locked=False, skipped=None, scales=None, pose=None):
    scales = scales or {}
    kpts, dims = (pose["k"], pose["dims"]) if pose else (0, 3)
    path = scan.get("yolo_classes_file") or ""
    box_only = not pose and path.lower().endswith((".yaml", ".yml")) and bool(_yaml_data(path).get("kpt_shape"))
    yolo_class_names = _parse_yolo_class_names(scan["yolo_classes_file"])
    if skipped is None:
        skipped = {}

    def say(text):
        return (lambda i, n, _t: progress_cb(done + i, total, f"{text} {i:,} / {n:,}")) if progress_cb else None

    matched = [(base, path) for base, path in scan["yolo"].items() if base in scan["images"]]

    # Figure out how many classes are actually referenced so unnamed ones
    # still get *some* usable name instead of failing the import outright.
    def highest(item):
        top = -1
        try:
            with open(item[1], "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if parts:
                        top = max(top, int(float(parts[0])))
        except (OSError, ValueError):
            pass
        return top

    max_idx = max([-1] + _parallel(highest, matched, say("Reading the annotations:"), ""))

    index_to_name = {}
    class_set = set(class_order)
    for i in range(max_idx + 1):
        name = yolo_class_names[i] if i < len(yolo_class_names) else f"class_{i}"
        index_to_name[i] = name
        if name not in class_set and not locked:
            class_set.add(name)
            class_order.append(name)

    def convert(item):
        base, txt_path = item
        left_out = {}
        img_path = scan["images"][base]
        size = _image_size(img_path)
        if size is None:
            return "unreadable", left_out
        w, h = size
        if base in scales:                           # made smaller: the numbers are fractions, so the new size is enough
            w, h = scales[base][2], scales[base][3]

        with open(txt_path, "r", encoding="utf-8") as f:
            raw_lines = [ln.split() for ln in f if ln.strip()]

        boxes, polygons = [], []
        for parts in raw_lines:
            try:
                idx = int(float(parts[0]))
                nums = [float(v) for v in parts[1:]]
            except ValueError:
                continue
            cls = index_to_name.get(idx, f"class_{idx}")
            if locked and cls not in class_set:
                left_out[cls] = left_out.get(cls, 0) + 1
                continue

            if pose and len(nums) >= 4:                # class cx cy w h  x y [v] ...
                cx, cy, bw, bh = nums[:4]
                rest = nums[4:]
                points = []
                for i in range(0, len(rest) - dims + 1, dims):
                    x, y = rest[i], rest[i + 1]
                    v = int(rest[i + 2]) if dims == 3 else (2 if x or y else 0)
                    points.append([x * w, y * h, v] if v in (1, 2) else [0, 0, 0])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, cls, points])
            elif len(nums) == 4 or (box_only and len(nums) > 4):   # a pose dataset into another task: its boxes
                cx, cy, bw, bh = nums[:4]
                abs_w, abs_h = bw * w, bh * h
                abs_cx, abs_cy = cx * w, cy * h
                x1, y1 = abs_cx - abs_w / 2, abs_cy - abs_h / 2
                boxes.append([x1, y1, x1 + abs_w, y1 + abs_h, cls])
            elif len(nums) >= 6 and len(nums) % 2 == 0:
                points = [(nums[i] * w, nums[i + 1] * h) for i in range(0, len(nums), 2)]
                polygons.append([points, cls])

        new_base = rename_map.get(base, base)
        # written again (not copied): the file's class numbers follow the SOURCE dataset's order,
        # the workspace's own class list decides here
        write_label(labels_dir, new_base + os.path.splitext(img_path)[1], task, w, h, boxes, polygons, class_order, kpts)
        return "ok", left_out

    annotated = 0
    for outcome, left_out in _parallel(convert, matched, say("Converting annotations:"), ""):
        annotated += 1 if outcome == "ok" else 0
        for cls, n in left_out.items():
            skipped[cls] = skipped.get(cls, 0) + n
    done += len(matched)

    return class_order, annotated, done


# ============================================================
#  COCO import - self-describing (categories are embedded), and boxes /
#  polygon segmentations are already in absolute pixel coordinates.
# ============================================================

def _load_coco_files(paths):
    """Merge one or more COCO JSON files into a single
    {image_file_name: {'width', 'height', 'objects': [(bbox_or_None, polygon_or_None, class_name, keypoints_or_None), ...]}}
    keypoints = [[x, y, v], ...] of a COCO keypoints annotation (its box is kept, not its outline)."""
    merged = {}
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        categories = {c["id"]: c["name"] for c in data.get("categories", [])}
        images_by_id = {img["id"]: img for img in data.get("images", [])}

        for ann in data.get("annotations", []):
            img = images_by_id.get(ann.get("image_id"))
            if img is None:
                continue
            file_name = os.path.basename(img.get("file_name", ""))
            if not file_name:
                continue

            entry = merged.setdefault(file_name, {
                "width": img.get("width"), "height": img.get("height"), "objects": []
            })
            cls = categories.get(ann.get("category_id"), str(ann.get("category_id")))

            seg = ann.get("segmentation")
            polygon = None
            if isinstance(seg, list) and seg and isinstance(seg[0], (int, float)):
                flat = seg
                polygon = [(flat[i], flat[i + 1]) for i in range(0, len(flat) - 1, 2)]
            elif isinstance(seg, list) and seg and isinstance(seg[0], list):
                flat = seg[0]
                polygon = [(flat[i], flat[i + 1]) for i in range(0, len(flat) - 1, 2)]
            # RLE segmentation (dict with 'counts') isn't supported - falls
            # back to the bbox below instead of being dropped entirely.

            flat = ann.get("keypoints")
            kpts = None
            if isinstance(flat, list) and len(flat) >= 3:
                kpts = [[flat[i], flat[i + 1], int(flat[i + 2])] if int(flat[i + 2]) in (1, 2) else [0, 0, 0]
                        for i in range(0, len(flat) - 2, 3)]
                polygon = None
            bbox = None
            if polygon is None and "bbox" in ann:
                x, y, bw, bh = ann["bbox"]
                bbox = (x, y, x + bw, y + bh)

            if bbox is not None or polygon is not None:
                entry["objects"].append((bbox, polygon, cls, kpts))

    return merged


def _import_coco_annotations(scan, task, labels_dir, class_order, rename_map, progress_cb, done, total,
                             locked=False, skipped=None, scales=None, pose=None):
    scales = scales or {}
    kpts = pose["k"] if pose else 0
    coco_data = _load_coco_files(scan["coco"])

    # Match COCO's file_name entries to the images we actually found, by
    # basename - COCO exports commonly nest images under images/<split>/.
    by_basename = {}
    for file_name, entry in coco_data.items():
        base = os.path.splitext(file_name)[0]
        if base in scan["images"]:
            by_basename[base] = entry

    class_set = set(class_order)
    for entry in by_basename.values():
        for _bbox, _polygon, cls, _kpts in entry["objects"]:
            if cls not in class_set and not locked:
                class_set.add(cls)
                class_order.append(cls)

    annotated = 0
    for base, entry in by_basename.items():
        img_path = scan["images"][base]
        w, h = entry.get("width"), entry.get("height")
        if not w or not h:
            size = _image_size(img_path)
            if size is None:
                done += 1
                if progress_cb:
                    progress_cb(done, total, f"Skipped unreadable image: {base}")
                continue
            w, h = size

        boxes, polygons = [], []
        for bbox, polygon, cls, points in entry["objects"]:
            if locked and cls not in class_set:
                skipped[cls] = skipped.get(cls, 0) + 1
                continue
            if polygon is not None:
                polygons.append([polygon, cls])
            elif bbox is not None:
                boxes.append([bbox[0], bbox[1], bbox[2], bbox[3], cls] + ([points or []] if pose else []))
        if base in scales:                           # made smaller: the pixels move with the picture
            sx, sy, w, h = scales[base]
            boxes, polygons = _scale_objects(boxes, polygons, sx, sy)

        new_base = rename_map.get(base, base)
        write_label(labels_dir, new_base + os.path.splitext(img_path)[1], task, w, h, boxes, polygons, class_order, kpts)
        annotated += 1

        done += 1
        if progress_cb:
            progress_cb(done, total, f"Converting annotations... {new_base}")

    return class_order, annotated, done


def _drop_unknown(boxes, polygons, fixed, skipped):
    """The boxes / polygons whose class is in `fixed`; the others are counted in `skipped` ({class: objects})."""
    keep_boxes, keep_polygons = [], []
    for b in boxes:
        if b[4] in fixed:
            keep_boxes.append(b)
        else:
            skipped[b[4]] = skipped.get(b[4], 0) + 1
    for p in polygons:
        if p[1] in fixed:
            keep_polygons.append(p)
        else:
            skipped[p[1]] = skipped.get(p[1], 0) + 1
    return keep_boxes, keep_polygons


# ============================================================
#  Pose: the keypoints of the dataset and the workspace's skeleton
# ============================================================

def _yaml_data(path):
    try:
        import yaml
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def pose_source(scan, fmt):
    """{"k", "dims", "skeleton"} of a YOLO pose / COCO keypoints dataset (kpt_shape, flip_idx and kpt_names from its
    data.yaml; the keypoint names and lines of a COCO category), or None when it has no keypoints."""
    if fmt == "yolo":
        path = scan.get("yolo_classes_file")
        data = _yaml_data(path) if path and path.lower().endswith((".yaml", ".yml")) else {}
        shape = data.get("kpt_shape")
        if isinstance(shape, list) and len(shape) == 2 and shape[1] in (2, 3) and int(shape[0]) > 0:
            k, dims = int(shape[0]), int(shape[1])
        else:                                                 # no data.yaml: read the shape from the first long line
            k = dims = 0
            for path in list(scan["yolo"].values())[:50]:
                lengths = [len(nums) for _idx, nums in _yolo_rows(path) if len(nums) > 4]
                if lengths:
                    n = lengths[0] - 4
                    k, dims = (n // 3, 3) if n % 3 == 0 else (n // 2, 2) if n % 2 == 0 else (0, 0)
                    break
            if not k:
                return None
        names = data.get("kpt_names")
        if isinstance(names, dict):
            names = [names[key] for key in sorted(names, key=lambda key: int(key))]
        flip = data.get("flip_idx") if isinstance(data.get("flip_idx"), list) else None
        return {"k": k, "dims": dims, "skeleton": skeleton.from_dataset(k, names, None, flip)}
    if fmt == "coco":
        for path in scan["coco"]:
            try:
                with open(path, encoding="utf-8") as f:
                    categories = json.load(f).get("categories") or []
            except (OSError, ValueError, AttributeError):
                continue
            for c in categories:
                names = c.get("keypoints") if isinstance(c, dict) else None
                if isinstance(names, list) and names:
                    edges = [[a - 1, b - 1] for a, b in (c.get("skeleton") or []) if isinstance(a, int) and isinstance(b, int)]
                    return {"k": len(names), "dims": 3, "skeleton": skeleton.from_dataset(len(names), names, edges)}
    return None


def _has_objects(labels_dir):
    try:
        with os.scandir(labels_dir) as entries:
            return any(e.name.endswith(".txt") and e.stat().st_size > 0 for e in entries)
    except OSError:
        return False


# ============================================================
#  Orchestrator
# ============================================================

def import_dataset(source_folder, workspace_name, prefix=None, progress_cb=None, classes=None,
                   skip_frames=DEFAULT_SKIP_FRAMES, extra_folders=(), shrink=None, split=None, task=tasks.DEFAULT):
    """
    Import an external folder (any layout, searched recursively) as a new
    datasetsInput/<workspace>-<N> instance, converting whichever single
    annotation format it contains (or none) into the YOLO labels of `task`
    (annotations/<task>/<workspace>/); a workspace without that task gets it.

    If `prefix` is given, every imported image (and its matching annotation
    file) is renamed to "<prefix><N>" in sorted order - e.g. prefix "test-"
    turns two images into test-1.jpg/test-2.jpg (and test-1.xml/test-1.txt
    etc. alongside them) instead of keeping their original filenames.

    progress_cb(done, total, label), if given, is called repeatedly while
    images are copied and annotations converted.

    `extra_folders` are folders unpacked from the archives found in source_folder (see archive_support): they are
    read together with it.

    Video files in the folder are cut into pictures: every `skip_frames`-th frame is saved as a JPEG next to the
    images (named `<video>_f<frame>.jpg`, or `<prefix><number>` when a prefix is given). The pictures have no
    annotations. The videos themselves are not copied.

    A workspace that already has classes keeps exactly those: annotations of any other class are left out and
    counted in the summary's "skipped". For a new workspace `classes` (optional) come first, in that order, and the
    classes found in the annotations are added after them.

    `shrink` ({"max_side", "quality"}, see sanitize_shrink) makes the pictures smaller while they are copied: the longest
    side is brought down to `max_side` and they are saved again at that JPEG quality; the annotations are written at the
    new size. The summary then has a "shrink" entry with the sizes before and after.

    Returns a summary dict. Raises ValueError on bad or conflicting input.
    """
    shrink = sanitize_shrink(shrink)
    if not source_folder or not os.path.isdir(source_folder):
        raise ValueError(f"'{source_folder}' is not a folder.")
    source_real = os.path.realpath(source_folder)
    root_real = os.path.realpath(DATASETS_ROOT)
    try:
        inside = os.path.commonpath([source_real, root_real]) == root_real
    except ValueError:
        inside = False
    if inside:
        raise ValueError("This folder is already inside datasetsInput. Pick the original folder elsewhere on disk.")

    prefix = sanitize_filename_prefix(prefix)  # raises ValueError on bad chars
    try:
        skip, skip_error = sanitize_skip_frames(skip_frames), None
    except ValueError as exc:                    # only matters when there are videos (the web page sends 0 when it hides the box)
        skip, skip_error = DEFAULT_SKIP_FRAMES, exc

    scan = scan_dataset_folder(source_folder, extra_folders, lambda d, n, text: progress_cb and progress_cb(d, n, text))
    if skip_error and scan["videos"]:
        raise skip_error
    if not scan["images"] and not scan["videos"]:
        if not scan["model_folders"]:
            raise ValueError("No images or videos found in that folder (all subfolders were searched).")
        if workspace_name not in list_workspaces():          # a model alone needs the workspace it belongs to
            raise ValueError("The folder holds a saved model but no pictures. Add the dataset's pictures in the same upload, "
                             "or use Add Instance on an existing workspace.")
        check_model_folder(scan, workspace_name)
        model = install_model_folder(scan, workspace_name, task)
        return {"instance_name": None, "image_count": 0, "frames": 0, "videos": 0, "video_errors": [], "skip_frames": skip,
                "annotated_count": 0, "format": None, "classes": [], "skipped": {}, "duplicates": 0, "model": model}
    check_model_folder(scan, workspace_name)
    if scan["model_folders"] and not classes and not existing_classes_for_workspace(workspace_name, task):
        classes = list(scan["model_folders"][0][1].get("classes") or []) or classes    # the saved run knows the class order

    # Image Classification takes the class from the folders; box files in the folder are not read
    fmt = None if task == tasks.CLASSIFICATION else detect_dataset_format(scan)  # raises on conflicting formats
    rename_map = build_rename_map(scan["images"].keys(), prefix)
    pose, new_skeleton = None, None
    if task == tasks.POSE:                                    # the points per object: the workspace's skeleton decides
        current = workspace_config.get_skeleton(workspace_name)
        found = pose_source(scan, fmt)
        if found and _has_objects(tasks.labels_dir(BASE_DIR, task, workspace_name)):
            if found["k"] != len(current["keypoints"]):
                raise ValueError(f"The dataset has {found['k']} keypoints per object, the skeleton of {workspace_name} has "
                                 f"{len(current['keypoints'])}. Import it into a new workspace.")
        elif found:
            new_skeleton = found["skeleton"]                  # a workspace without saved objects takes the dataset's
        pose = {"k": len((new_skeleton or current)["keypoints"]), "dims": found["dims"] if found else 3}

    check_room_for_pictures(scan["images"].values(), DATASETS_ROOT, shrink)       # before an empty instance folder is made

    instance_name = next_instance_name(workspace_name)
    dest_images = os.path.join(DATASETS_ROOT, instance_name)
    labels_dir = tasks.labels_dir(BASE_DIR, task, workspace_name)
    os.makedirs(dest_images, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    n_images = len(scan["images"])
    probes = probe_videos(scan["videos"]) if scan["videos"] else []
    expected_frames = sum(frames_to_save(p["frames"], skip) for p in probes)
    total = n_images + expected_frames + (len(scan["voc"]) or len(scan["yolo"]) or len(scan["coco"]) or 0)
    done = 0

    scales = {}                                     # picture -> (x factor, y factor, new width, new height), only those made smaller

    def copy_one(item):
        base, path = item
        dest = os.path.join(dest_images, rename_map.get(base, base) + os.path.splitext(path)[1])
        if shrink:
            before = os.path.getsize(path)
            got = shrink_image(path, dest, shrink["max_side"], shrink["quality"])
            if got:
                w, h, nw, nh, written = got
                if (nw, nh) != (w, h):
                    scales[base] = (nw / w, nh / h, nw, nh)
                return before, written
        shutil.copy2(path, dest)
        size = os.path.getsize(dest)
        return size, size

    sizes = _parallel(copy_one, scan["images"].items(),
                      (lambda i, n, _t: progress_cb(i, total, f"{'Reducing' if shrink else 'Copying'} images... {i:,} / {n:,}")) if progress_cb else None,
                      "", min(IO_WORKERS, max(2, (os.cpu_count() or 2) * 2)) if shrink else None)    # decoding pictures is CPU work and memory
    done += n_images

    existing = existing_classes_for_workspace(workspace_name, task)
    locked = bool(existing)
    frames_saved, videos_read, video_errors = 0, 0, []
    used_names = set(rename_map.get(b, b) for b in scan["images"])
    counter = {"n": n_images}
    for probe in probes:
        video = probe["path"]
        stem = os.path.splitext(os.path.basename(video))[0]
        expected = frames_to_save(probe["frames"], skip)

        def name_for(index, stem=stem):
            if prefix:
                counter["n"] += 1
                return f"{prefix}{counter['n']}"
            name = f"{stem}_f{index:06d}"
            while name in used_names:                       # same video name in two folders, or a clash with an image
                name += "_v"
            used_names.add(name)
            return name

        def tick(saved, expected=expected, video=video):
            if progress_cb:
                progress_cb(done + frames_saved + saved, total,
                            f"Extracting frames from {os.path.basename(video)}... {saved}" + (f"/{expected}" if expected else ""))

        try:
            saved = extract_frames(video, dest_images, name_for, skip, tick)
        except ValueError as exc:
            video_errors.append(str(exc))
            continue
        frames_saved += saved
        videos_read += 1
    done += frames_saved
    if not n_images and not frames_saved:
        shutil.rmtree(dest_images, ignore_errors=True)
        raise ValueError("No pictures could be read from the video files. " + " ".join(video_errors))

    class_order = list(existing) if locked else list(classes or [])
    skipped = {}
    annotated = 0

    if task == tasks.CLASSIFICATION:
        class_order, annotated = import_classes(scan, labels_dir, class_order, rename_map, locked, skipped)
    elif fmt == "voc":
        class_order, annotated, done = _import_voc_annotations(
            scan, task, labels_dir, class_order, rename_map, progress_cb, done, total, locked, skipped, scales)
    elif fmt == "yolo":
        class_order, annotated, done = _import_yolo_annotations(
            scan, task, labels_dir, class_order, rename_map, progress_cb, done, total, locked, skipped, scales, pose)
    elif fmt == "coco":
        class_order, annotated, done = _import_coco_annotations(
            scan, task, labels_dir, class_order, rename_map, progress_cb, done, total, locked, skipped, scales, pose)

    if not locked:                                            # also gives the workspace the task when it is new
        workspace_config.set_classes(workspace_name, class_order, task)
    if new_skeleton:
        workspace_config.set_skeleton(workspace_name, new_skeleton)

    brought = {rename_map.get(b, b): t for b, t in split_tags_of(scan).items()}
    store = split_tags.Tags(split_tags.path_for(BASE_DIR, workspace_name))
    if brought:                                               # the pictures keep the part they had (train / valid / test)
        store.update(brought)
    tagged = None
    if split:                                                 # the others get theirs now: every picture has a split from the start
        import random
        new = sorted((f for f in os.listdir(dest_images) if f.lower().endswith(IMAGE_EXTENSIONS)), key=split_tags.natural_key)
        tagged = split_tags.tag_new(store, new, split.get("train", 70), split.get("valid", 20), bool(split.get("mix")),
                                    random.Random(time.time_ns()))

    format_labels = {"voc": "Pascal VOC", "yolo": "YOLO", "coco": "COCO", None: None}
    return {
        "instance_name": instance_name,
        "image_count": n_images + frames_saved,
        "frames": frames_saved,
        "videos": videos_read,
        "video_errors": video_errors,
        "skip_frames": skip,
        "annotated_count": annotated,
        "format": format_labels[fmt],
        "classes": class_order,
        "skipped": skipped,
        "duplicates": scan["duplicates"],
        "model": install_model_folder(scan, workspace_name, task),
        "split_tags": tagged if tagged is not None else (split_tags.count(brought.values()) if brought else None),
        "split_from_folder": split_tags.count(brought.values()) if brought else None,
        "shrink": {**shrink, "resized": len(scales), "from_bytes": sum(s[0] for s in sizes), "to_bytes": sum(s[1] for s in sizes)} if shrink else None,
    }
