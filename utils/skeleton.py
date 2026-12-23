"""
The skeleton of a Pose workspace: the named keypoints every object has, the lines drawn between them and which point
becomes which when the picture is mirrored (Ultralytics' `flip_idx`). One skeleton per workspace, kept in
configs/<workspace>.json under tasks.pose.skeleton:

    {"keypoints": ["nose", ...], "edges": [[0, 1], ...], "flip_idx": [0, 2, 1, ...]}

A label line of the Pose task is `class cx cy w h  x y v  x y v ...` (YOLO pose, kpt_shape [K, 3]): v = 0 missing
(written as 0 0 0), 1 there but hidden (occluded), 2 visible. No tkinter, no torch.
"""

MAX_KEYPOINTS = 100

COCO_KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
                  "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
                  "right_knee", "left_ankle", "right_ankle"]
COCO_EDGES = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9],
              [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]]
COCO_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def coco():
    return {"keypoints": list(COCO_KEYPOINTS), "edges": [list(e) for e in COCO_EDGES], "flip_idx": list(COCO_FLIP)}


def normalize(raw):
    """A usable skeleton from whatever is stored (the COCO person template when there is none). Bad edges and flip
    entries are dropped; a flip list that is not a proper pairing becomes "no mirror" (every point stays itself)."""
    raw = raw if isinstance(raw, dict) else {}
    names = raw.get("keypoints")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n.strip() for n in names):
        return coco()
    names = [n.strip() for n in names][:MAX_KEYPOINTS]
    k = len(names)
    edges = []
    for e in raw.get("edges") or []:
        if (isinstance(e, (list, tuple)) and len(e) == 2 and all(isinstance(i, int) and 0 <= i < k for i in e)
                and e[0] != e[1] and [e[0], e[1]] not in edges):
            edges.append([e[0], e[1]])
    flip = raw.get("flip_idx")
    if not (isinstance(flip, list) and len(flip) == k and all(isinstance(i, int) and 0 <= i < k for i in flip)
            and all(flip[flip[i]] == i for i in range(k))):
        flip = list(range(k))
    return {"keypoints": names, "edges": edges, "flip_idx": list(flip)}


def from_form(names_text, edges_text, mirror_text):
    """A skeleton from the three text boxes of the Skeleton window: one keypoint name per line, one "a - b" line per
    edge, one "left - right" line per mirrored pair. Raises ValueError with a message for the person."""
    names = [n.strip() for n in str(names_text or "").splitlines() if n.strip()]
    if not names:
        raise ValueError("Give at least one keypoint name.")
    if len(names) > MAX_KEYPOINTS:
        raise ValueError(f"A skeleton can have at most {MAX_KEYPOINTS} keypoints.")
    if len(set(names)) != len(names):
        raise ValueError("Every keypoint needs its own name.")
    for n in names:
        if len(n) > 40 or any(c.isspace() for c in n) or "-" in n:
            raise ValueError(f"“{n[:40]}”: a keypoint name is one word without “-” (use _), 40 characters at most.")
    index = {n: i for i, n in enumerate(names)}

    def pairs(text, what):
        out = []
        for line in str(text or "").splitlines():
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split("-")]
            if len(parts) != 2 or parts[0] not in index or parts[1] not in index:
                raise ValueError(f"{what}: “{line.strip()[:60]}” is not two keypoint names joined by “-”.")
            if parts[0] == parts[1]:
                raise ValueError(f"{what}: “{line.strip()[:60]}” joins a keypoint to itself.")
            out.append([index[parts[0]], index[parts[1]]])
        return out

    edges = pairs(edges_text, "Lines")
    flip = list(range(len(names)))
    for a, b in pairs(mirror_text, "Mirror pairs"):
        if flip[a] != a or flip[b] != b:
            raise ValueError(f"Mirror pairs: {names[a]} or {names[b]} is already in another pair.")
        flip[a], flip[b] = b, a
    return normalize({"keypoints": names, "edges": edges, "flip_idx": flip})


def guess_flip(names):
    """flip_idx from the names: left_x <-> right_x (also "left" / "right" anywhere in the name)."""
    index = {n: i for i, n in enumerate(names)}
    flip = list(range(len(names)))
    for i, n in enumerate(names):
        if "left" in n:
            j = index.get(n.replace("left", "right"))
            if j is not None and flip[i] == i and flip[j] == j:
                flip[i], flip[j] = j, i
    return flip


def from_dataset(k, names=None, edges=None, flip_idx=None):
    """The skeleton of an imported dataset with `k` points: its names when it has them (else the COCO person for 17
    points, point_1 ... otherwise), its lines and mirror pairs when given (else guessed from the names)."""
    names = [str(n).strip().replace(" ", "_") for n in (names or [])]
    if len(names) != k or len(set(names)) != k or not all(names):
        names = list(COCO_KEYPOINTS) if k == len(COCO_KEYPOINTS) else [f"point_{i + 1}" for i in range(k)]
    if edges is None and names == COCO_KEYPOINTS:
        edges = COCO_EDGES
    return normalize({"keypoints": names, "edges": [list(e) for e in edges or []],
                      "flip_idx": list(flip_idx) if flip_idx else guess_flip(names)})


def to_form(sk):
    """The three texts of the Skeleton window for a skeleton."""
    names = sk["keypoints"]
    mirror = [f"{names[i]} - {names[j]}" for i, j in enumerate(sk["flip_idx"]) if i < j]
    return {"keypoints": "\n".join(names), "edges": "\n".join(f"{names[a]} - {names[b]}" for a, b in sk["edges"]),
            "mirror": "\n".join(mirror)}
