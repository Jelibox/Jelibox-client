"""
Pure annotation file helpers: the YOLO labels of a task (what Jelibox stores, see utils/tasks.py) and Pascal VOC XML
(read by the importer and the 3.0 migration, written for VOC / COCO exports), built from and parsed into plain lists.

No workspace state: the importer, the analysis, the migration and the web server all use these. Coordinates are in
ORIGINAL image pixels unless a function says normalized.
"""
import os
import xml.etree.ElementTree as ET
from xml.dom import minidom


def prettify_xml(elem):
    """Convert XML to pretty-printed string"""
    return minidom.parseString(ET.tostring(elem)).toprettyxml(indent="   ")

def build_voc_xml(img_name, img_shape, bboxes, polygons):
    """Build a Pascal VOC <annotation> element (Jelibox's schema: bbox/polygon
    objects, each with a <type>) from bboxes/polygons in ORIGINAL image
    coordinates. Pure - no config/state dependency, so it's reusable by the
    dataset importer as well as save_pascal_voc."""
    ann = ET.Element("annotation")
    ET.SubElement(ann, "folder").text = "dataset"
    ET.SubElement(ann, "filename").text = img_name
    size = ET.SubElement(ann, "size")
    ET.SubElement(size, "width").text = str(img_shape[1])
    ET.SubElement(size, "height").text = str(img_shape[0])
    ET.SubElement(size, "depth").text = str(img_shape[2] if len(img_shape) > 2 else 3)

    for bbox in bboxes:
        x1 = int(round(bbox[0]))
        y1 = int(round(bbox[1]))
        x2 = int(round(bbox[2]))
        y2 = int(round(bbox[3]))
        cls = bbox[4]
        obj = ET.SubElement(ann, "object")
        ET.SubElement(obj, "name").text = cls
        ET.SubElement(obj, "type").text = "bbox"
        bnd = ET.SubElement(obj, "bndbox")
        ET.SubElement(bnd, "xmin").text = str(max(0, x1))
        ET.SubElement(bnd, "ymin").text = str(max(0, y1))
        ET.SubElement(bnd, "xmax").text = str(max(0, x2))
        ET.SubElement(bnd, "ymax").text = str(max(0, y2))

    for polygon_data in polygons:
        points_orig = polygon_data[0]  # ORIGINAL coordinates (float)
        cls = polygon_data[1]

        obj = ET.SubElement(ann, "object")
        ET.SubElement(obj, "name").text = cls
        ET.SubElement(obj, "type").text = "polygon"

        poly_elem = ET.SubElement(obj, "polygon")
        for x, y in points_orig:
            x_int = int(round(x))
            y_int = int(round(y))
            pt = ET.SubElement(poly_elem, "point")
            ET.SubElement(pt, "x").text = str(max(0, x_int))
            ET.SubElement(pt, "y").text = str(max(0, y_int))

    return ann


def image_size(path):
    """(width, height) of a picture as the editor shows it (EXIF rotation applied, like cv2.imread and browsers do),
    read from the file header; None when PIL cannot read it."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            width, height = im.size
            try:
                orientation = im.getexif().get(274)
            except Exception:
                orientation = None
    except Exception:
        return None
    if orientation in (5, 6, 7, 8):
        width, height = height, width
    return int(width), int(height)


def _norm(v, size):
    return f"{max(0.0, min(1.0, v / size)):.6f}"


def _keypoints_text(points, kpts, w, h):
    """` x y v` of every keypoint (normalized), padded to `kpts` points; a missing one (v 0) is written 0 0 0."""
    points = list(points or [])
    out = []
    for i in range(max(kpts, len(points))):
        x, y, v = (list(points[i]) + [0, 0, 0])[:3] if i < len(points) else (0, 0, 0)
        v = int(v) if v in (0, 1, 2) else 0
        out.append(f" {_norm(x, w)} {_norm(y, h)} {v}" if v else " 0.000000 0.000000 0")
    return "".join(out)


def task_lines(task, bboxes, polygons, classes, w, h, kpts=0):
    """YOLO label lines of one picture for a task. Detection: boxes, and the bounding box of every polygon.
    Segmentation: polygons, and every box as a 4-point polygon (Ultralytics wants one kind per file).
    Pose: every box with its keypoints (box[5] = [[x, y, v], ...] in pixels, padded to `kpts` points).
    Objects of a class that is not in `classes` are left out."""
    lines = []
    if task == "pose":
        return _pose_lines(list(bboxes) + [[*poly_box(pts), cls] for pts, cls in polygons if pts], classes, w, h, kpts)
    if task == "segmentation":
        shapes = [([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], cls) for x1, y1, x2, y2, cls in bboxes]
        shapes += [(pts, cls) for pts, cls in polygons]
        for pts, cls in shapes:
            if cls in classes and len(pts) >= 3:
                lines.append(f"{classes.index(cls)} " + " ".join(f"{_norm(x, w)} {_norm(y, h)}" for x, y in pts))
        return lines
    boxes = list(bboxes) + [[*poly_box(pts), cls] for pts, cls in polygons if pts]
    for x1, y1, x2, y2, cls in boxes:
        if cls in classes:
            x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))       # the corners into the picture first: clamping
            y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))       # the centre and size apart would move the box
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            lines.append(f"{classes.index(cls)} {_norm(cx, w)} {_norm(cy, h)} {_norm(x2 - x1, w)} {_norm(y2 - y1, h)}")
    return lines


def _pose_lines(bboxes, classes, w, h, kpts):
    lines = []
    for box in bboxes:
        x1, y1, x2, y2, cls = box[:5]
        if cls in classes:
            x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
            y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
            lines.append(f"{classes.index(cls)} {_norm((x1 + x2) / 2, w)} {_norm((y1 + y2) / 2, h)} {_norm(x2 - x1, w)} "
                         f"{_norm(y2 - y1, h)}" + _keypoints_text(box[5] if len(box) > 5 else [], kpts, w, h))
    return lines


def poly_box(points):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def parse_yolo(text, classes, w, h, task=None):
    """(boxes, polygons) in picture pixels from YOLO label text: 5 numbers = a box, 7 or more = a polygon. Lines of an
    unknown class index or that do not parse are skipped. In the Pose task every line is a box followed by its
    keypoints, which come as box[5] = [[x, y, v], ...] (a missing point is [0, 0, 0])."""
    boxes, polygons = [], []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            idx, values = int(parts[0]), [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if not 0 <= idx < len(classes):
            continue
        cls = classes[idx]
        if task == "pose" and len(values) >= 4:
            cx, cy, bw, bh = values[:4]
            rest = values[4:]
            points = [[round(rest[i] * w, 2), round(rest[i + 1] * h, 2), int(rest[i + 2])] if int(rest[i + 2]) in (1, 2)
                      else [0, 0, 0] for i in range(0, len(rest) - 2, 3)]
            boxes.append([round((cx - bw / 2) * w, 2), round((cy - bh / 2) * h, 2),
                          round((cx + bw / 2) * w, 2), round((cy + bh / 2) * h, 2), cls, points])
        elif len(values) == 4:
            cx, cy, bw, bh = values
            boxes.append([round((cx - bw / 2) * w, 2), round((cy - bh / 2) * h, 2),
                          round((cx + bw / 2) * w, 2), round((cy + bh / 2) * h, 2), cls])
        elif len(values) >= 6 and len(values) % 2 == 0:
            polygons.append([[[round(values[i] * w, 2), round(values[i + 1] * h, 2)] for i in range(0, len(values), 2)], cls])
    return boxes, polygons


def read_label(labels_dir, img_name, classes, w, h, task=None):
    """(boxes, polygons) of a picture's label, or None when it has no label file."""
    path = os.path.join(labels_dir, os.path.splitext(img_name)[0] + ".txt")
    try:
        with open(path, encoding="utf-8") as f:
            return parse_yolo(f.read(), classes, w, h, task)
    except FileNotFoundError:
        return None


def write_label(labels_dir, img_name, task, w, h, bboxes, polygons, classes, kpts=0):
    """Write a picture's label for a task (an empty file when there is nothing: a background picture). `kpts` = the
    keypoints of the Pose skeleton (shorter keypoint lists are padded with missing points)."""
    os.makedirs(labels_dir, exist_ok=True)
    path = os.path.join(labels_dir, os.path.splitext(img_name)[0] + ".txt")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(task_lines(task, bboxes, polygons, classes, w, h, kpts)))
    os.replace(tmp, path)


def read_class(labels_dir, img_name, classes):
    """The class of a picture in an Image Classification label ("" = saved without a class), or None when it has no
    label file."""
    path = os.path.join(labels_dir, os.path.splitext(img_name)[0] + ".txt")
    try:
        with open(path, encoding="utf-8") as f:
            head = f.read().split()
    except FileNotFoundError:
        return None
    if head and head[0].isdigit() and int(head[0]) < len(classes):
        return classes[int(head[0])]
    return ""


def write_class(labels_dir, img_name, cls, classes):
    """Write a picture's Image Classification label: its class number, or an empty file for "no class"."""
    os.makedirs(labels_dir, exist_ok=True)
    path = os.path.join(labels_dir, os.path.splitext(img_name)[0] + ".txt")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(str(classes.index(cls)) if cls in classes else "")
    os.replace(tmp, path)


def pad_pose_text(text, kpts):
    """A Pose label with exactly `kpts` keypoints on every line (Ultralytics wants the kpt_shape of data.yaml): points
    the skeleton got after the line was saved are added as missing, extra ones are cut off."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        points = parts[5:5 + 3 * kpts]
        out.append(" ".join(parts[:5] + points + ["0.000000", "0.000000", "0"] * (kpts - len(points) // 3)))
    return "\n".join(out)


def convert_label_text(text, task, source=None):
    """A YOLO label converted to the format of `task`, in normalized numbers (no picture size needed): detection
    takes the bounding box of a polygon, segmentation turns a box into a 4-point polygon. A Pose label (`source`
    "pose") gives its boxes."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, v = parts[0], [float(x) for x in parts[1:]]
        if source == "pose":
            v = v[:4]
        if task == "segmentation" and len(v) == 4:
            cx, cy, w, h = v
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            v = [x1, y1, x2, y1, x2, y2, x1, y2]
        elif task == "detection" and len(v) >= 6:
            xs, ys = v[0::2], v[1::2]
            v = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
        out.append(cls + " " + " ".join(f"{max(0.0, min(1.0, x)):.6f}" for x in v))
    return "\n".join(out)


_LABEL_CACHE = {}   # label path -> ((mtime_ns, size), set of class indexes)


def label_class_index(labels_dir, classes):
    """{picture base name: set of class names} from the YOLO labels of a folder. Re-reads only files whose date or
    size changed."""
    try:
        files = [f for f in os.listdir(labels_dir) if f.endswith(".txt")]
    except OSError:
        return {}
    index = {}
    for f in files:
        path = os.path.join(labels_dir, f)
        try:
            st = os.stat(path)
        except OSError:
            continue
        stamp = (st.st_mtime_ns, st.st_size)
        hit = _LABEL_CACHE.get(path)
        if hit is None or hit[0] != stamp:
            ids = set()
            try:
                with open(path, encoding="utf-8") as fh:
                    for line in fh:
                        head = line.split(maxsplit=1)
                        if head and head[0].isdigit():
                            ids.add(int(head[0]))
            except OSError:
                pass
            hit = _LABEL_CACHE[path] = (stamp, ids)
        index[os.path.splitext(f)[0]] = {classes[i] for i in hit[1] if i < len(classes)}
    return index


def _parse_voc_size(root):
    """Extract (height, width) from an already-parsed VOC XML root, or None."""
    size = root.find("size")
    if size is None:
        return None
    try:
        w = int(float(size.find("width").text))
        h = int(float(size.find("height").text))
    except (AttributeError, TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return h, w


def _parse_voc_objects(root):
    """Extract (boxes, polygons) from an already-parsed VOC XML root.
    Same format handling as load_annotation_local, without the per-object
    logging - used for bulk backfill where thousands of files get parsed."""
    boxes = []
    polygons = []

    for obj in root.findall("object"):
        cls = obj.find("name").text

        poly_elem = obj.find("polygon")
        is_polygon = False
        points = []

        if poly_elem is not None:
            point_elems = poly_elem.findall("point")
            if point_elems:
                for point_elem in point_elems:
                    points.append((float(point_elem.find("x").text), float(point_elem.find("y").text)))
                is_polygon = len(points) >= 3

            if not is_polygon:
                roboflow_points = []
                i = 1
                while True:
                    xi_elem = poly_elem.find(f"x{i}")
                    yi_elem = poly_elem.find(f"y{i}")
                    if xi_elem is None or yi_elem is None:
                        break
                    roboflow_points.append((float(xi_elem.text), float(yi_elem.text)))
                    i += 1
                if len(roboflow_points) >= 3:
                    points = roboflow_points
                    is_polygon = True

        if is_polygon:
            polygons.append([points, cls])
        else:
            bb = obj.find("bndbox")
            if bb is not None:
                boxes.append([
                    int(round(float(bb.find("xmin").text))),
                    int(round(float(bb.find("ymin").text))),
                    int(round(float(bb.find("xmax").text))),
                    int(round(float(bb.find("ymax").text))),
                    cls
                ])

    return boxes, polygons
