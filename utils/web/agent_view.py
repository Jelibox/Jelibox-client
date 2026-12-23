"""
Pictures for an agent to LOOK at (they cost it tokens, so they are small and many fit in one): a whole picture, a crop
of it, or a contact sheet of many pictures, with the saved annotations drawn on. No web framework here, only OpenCV.
"""
import cv2
import numpy as np

from .editing import EditError, _read_bgr

MAX_SIDE = 2048
MAX_SHEET = 36


def _color(hex_color):
    h = (hex_color or "#ff8800").lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)           # BGR


def _palette(ws):
    return {c["name"]: _color(c["color"]) for c in ws.class_info()}


def _draw(image, found, palette, offset=(0, 0), scale=1.0, numbers=True):
    """Draw the boxes and polygons of ws.load() on `image` (already scaled by `scale`, cropped at `offset`)."""
    ox, oy = offset
    thick = max(1, int(round(min(image.shape[:2]) / 400)))
    font = max(0.35, min(image.shape[:2]) / 900)

    def pt(x, y):
        return int(round((x - ox) * scale)), int(round((y - oy) * scale))

    for i, box in enumerate(found["bboxes"]):
        x1, y1, x2, y2, cls = box[:5]
        color = palette.get(cls, (0, 136, 255))
        cv2.rectangle(image, pt(x1, y1), pt(x2, y2), color, thick)
        for k, (kx, ky, v) in enumerate(box[5] if len(box) > 5 else []):        # Pose: the keypoints, numbered
            if v:
                cv2.circle(image, pt(kx, ky), thick + 2, color, -1 if v == 2 else thick)
                if numbers:
                    cv2.putText(image, str(k), (pt(kx, ky)[0] + 3, pt(kx, ky)[1] - 3), cv2.FONT_HERSHEY_SIMPLEX,
                                font * 0.8, color, 1, cv2.LINE_AA)
        label = f"{i}:{cls}" if numbers else cls
        x, y = pt(x1, y1)
        cv2.putText(image, label, (x + 2, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, font, color, thick, cv2.LINE_AA)
    for j, (points, cls) in enumerate(found["polygons"]):
        color = palette.get(cls, (0, 136, 255))
        pts = np.array([pt(x, y) for x, y in points], dtype=np.int32)
        cv2.polylines(image, [pts], True, color, thick)
        label = f"p{j}:{cls}" if numbers else cls
        cv2.putText(image, label, (int(pts[0][0]) + 2, max(12, int(pts[0][1]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, font,
                    color, thick, cv2.LINE_AA)


def _jpeg(image):
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise EditError("The picture could not be encoded.")
    return buf.tobytes()


def _limit(value, default, low, high):
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


def view(ws, name, max_side=1024, boxes=True, region=None):
    """JPEG bytes of the picture (or of `region` = x1, y1, x2, y2 in original pixels), longest side <= max_side."""
    found = ws.load(name)
    image = _read_bgr(ws.path(name))
    if image is None:
        raise EditError("This picture cannot be read.")
    height, width = image.shape[:2]
    x1, y1, x2, y2 = 0, 0, width, height
    if region:
        x1, y1, x2, y2 = (int(round(float(v))) for v in region)
        x1, x2 = sorted((max(0, min(x1, width)), max(0, min(x2, width))))
        y1, y2 = sorted((max(0, min(y1, height)), max(0, min(y2, height))))
        if x2 - x1 < 4 or y2 - y1 < 4:
            raise EditError("The crop is too small.")
    crop = image[y1:y2, x1:x2]
    max_side = _limit(max_side, 1024, 64, MAX_SIDE)
    scale = min(1.0, max_side / max(crop.shape[:2]))
    if region and scale == 1.0 and max(crop.shape[:2]) < 256:           # a tiny crop is hard to see: show it larger
        scale = 256 / max(crop.shape[:2])
    if scale != 1.0:
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    if boxes:
        _draw(crop, found, _palette(ws), (x1, y1), scale)
    return _jpeg(crop)


def sheet(ws, names, cols=4, cell=256, boxes=True):
    """One JPEG with up to MAX_SHEET pictures side by side, each with its name; cheap to look at many at once."""
    names = list(names)[:MAX_SHEET]
    if not names:
        raise EditError("Give at least one picture.")
    cols = _limit(cols, 4, 1, 8)
    cell = _limit(cell, 256, 96, 512)
    rows = (len(names) + cols - 1) // cols
    canvas = np.full((rows * (cell + 18), cols * cell, 3), 245, dtype=np.uint8)
    palette = _palette(ws)
    for i, name in enumerate(names):
        found = ws.load(name)
        image = _read_bgr(ws.path(name))
        r, c = divmod(i, cols)
        top, left = r * (cell + 18), c * cell
        cv2.putText(canvas, name[:cell // 7], (left + 3, top + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1, cv2.LINE_AA)
        if image is None:
            continue
        scale = cell / max(image.shape[:2])
        small = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
                           interpolation=cv2.INTER_AREA)
        if boxes:
            _draw(small, found, palette, (0, 0), scale, numbers=False)
        canvas[top + 18:top + 18 + small.shape[0], left:left + small.shape[1]] = small
    return _jpeg(canvas)
