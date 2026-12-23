"""
Cheap checks that point an agent at the pictures worth looking at (no model, no picture reading): the annotations alone
tell a lot. Looking at every picture would cost an agent far more than it can afford; these narrow it down first.

  duplicate        two boxes of the same class that overlap almost completely
  class_conflict   two boxes of DIFFERENT classes on the same object
  tiny             a box with a side under `tiny` pixels
  sliver           a box far longer than it is wide (or the other way round)
  size_outlier     a box much larger or smaller than the usual box of its class
"""
import statistics

KINDS = ("duplicate", "class_conflict", "tiny", "sliver", "size_outlier")


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def find(boxes_by_picture, kinds=None, tiny=8, sliver=12.0, outlier=8.0, limit=100):
    """boxes_by_picture: {picture: [[x1, y1, x2, y2, class], ...]}. -> [{picture, kind, box, detail}], worst first."""
    kinds = set(kinds or KINDS)
    areas = {}
    for boxes in boxes_by_picture.values():
        for x1, y1, x2, y2, cls in (b[:5] for b in boxes):          # a Pose box has its keypoints after the class
            areas.setdefault(cls, []).append(max(1.0, (x2 - x1) * (y2 - y1)))
    typical = {cls: statistics.median(v) for cls, v in areas.items() if len(v) >= 10}
    out = []
    for name, boxes in boxes_by_picture.items():
        for i, a in enumerate(boxes):
            w, h = a[2] - a[0], a[3] - a[1]
            if "tiny" in kinds and min(w, h) < tiny:
                out.append({"picture": name, "kind": "tiny", "box": i, "score": tiny - min(w, h),
                            "detail": f"{a[4]} box is {w:.0f}x{h:.0f} px"})
            if "sliver" in kinds and min(w, h) > 0 and max(w, h) / min(w, h) > sliver:
                out.append({"picture": name, "kind": "sliver", "box": i, "score": max(w, h) / min(w, h),
                            "detail": f"{a[4]} box is {w:.0f}x{h:.0f} px"})
            if "size_outlier" in kinds and a[4] in typical:
                ratio = max(1.0, w * h) / typical[a[4]]
                if ratio > outlier or ratio < 1 / outlier:
                    out.append({"picture": name, "kind": "size_outlier", "box": i, "score": max(ratio, 1 / ratio),
                                "detail": f"{a[4]} box is {w:.0f}x{h:.0f} px, {ratio:.1f}x the usual {a[4]} area"})
            for j in range(i + 1, len(boxes)):
                b = boxes[j]
                overlap = _iou(a, b)
                if overlap < 0.85:
                    continue
                if a[4] == b[4] and "duplicate" in kinds:
                    out.append({"picture": name, "kind": "duplicate", "box": i, "score": overlap,
                                "detail": f"boxes {i} and {j} ({a[4]}) overlap {overlap:.0%}"})
                elif a[4] != b[4] and "class_conflict" in kinds:
                    out.append({"picture": name, "kind": "class_conflict", "box": i, "score": overlap,
                                "detail": f"boxes {i} ({a[4]}) and {j} ({b[4]}) are on the same object"})
    out.sort(key=lambda r: -r["score"])
    return [{k: v for k, v in r.items() if k != "score"} for r in out[:limit]]
