"""
Split tags: every picture of a workspace can carry the tag train, valid or test, so the same picture lands in the same
part every time the dataset is trained on or exported (like the tags on Roboflow).

The tags of a workspace live in YOLOdataset/<workspace>/splits.json ({"version": 1, "tags": {picture base name: tag}}),
next to the labels: they follow the workspace when it is moved and go when it is deleted. A picture without a tag is
"untagged": the first training or export that needs a split gives it one (to keep the parts at their shares) and
saves it, tags that exist are never changed by that.

An export also writes the split it used as `jelibox_splits.json` in its folder (`write_manifest`), and Add Workspace
reads it back (`read_manifest`), or, for a folder from another tool, the train / valid / test folder names
(`tag_from_path`).

No tkinter, no torch, no web: the desktop, the web server and the training process all use this file.
"""
import contextlib
import json
import os
import random
import threading
import time

TAGS = ("train", "valid", "test")
FILE_NAME = "splits.json"
MANIFEST_NAME = "jelibox_splits.json"
_NAMES = {"train": "train", "training": "train", "valid": "valid", "val": "valid", "validation": "valid",
          "test": "test", "testing": "test"}


def normalize(tag):
    """'train' / 'valid' / 'test' (also val, validation ...), None for an empty tag; ValueError for anything else."""
    if tag is None or tag == "":
        return None
    name = _NAMES.get(str(tag).strip().lower())
    if name is None:
        raise ValueError("A tag is train, valid or test.")
    return name


def key(name):
    """What a picture is known by: its file name without the folder and the extension (like its XML file)."""
    return os.path.splitext(os.path.basename(str(name)))[0]


def path_for(base_dir, workspace):
    return os.path.join(base_dir, "YOLOdataset", workspace, FILE_NAME)


def tag_from_path(relative_path):
    """The tag a folder name gives ('train/images/a.jpg' -> train, 'valid/a.jpg', 'images/val/a.jpg'), else None.
    `relative_path` is relative to the folder that was chosen, so a folder of the user's own named test above it
    does not count. The nearest folder wins."""
    parts = os.path.normpath(relative_path).replace("\\", "/").split("/")[:-1]
    for part in reversed(parts):
        name = _NAMES.get(part.strip().lower())
        if name:
            return name
    return None


_locks = {}
_locks_guard = threading.Lock()


def _thread_lock(path):
    with _locks_guard:
        return _locks.setdefault(os.path.abspath(path), threading.RLock())


class Tags:
    """The tags of one workspace (a file). Every call reads the file: another process (a training, another browser
    tab) may have changed it. A change is read-modify-write under a lock file, so two writers cannot lose each other."""

    def __init__(self, path):
        self.path = path

    def get(self):
        """{picture base name: tag}"""
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return {}
        raw = data.get("tags") if isinstance(data, dict) else None
        return {str(k): v for k, v in raw.items() if v in TAGS} if isinstance(raw, dict) else {}

    def tag_of(self, name):
        return self.get().get(key(name))

    @contextlib.contextmanager
    def _locked(self):
        lock_file = self.path + ".lock"
        with _thread_lock(self.path):
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            deadline = time.time() + 15
            while True:
                try:
                    os.close(os.open(lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                    break
                except FileExistsError:
                    try:
                        if time.time() - os.path.getmtime(lock_file) > 30:        # left behind by a process that died
                            os.remove(lock_file)
                            continue
                    except OSError:
                        pass
                    if time.time() > deadline:
                        raise OSError("The split tags are being changed by another program. Try again in a moment.")
                    time.sleep(0.05)
            try:
                yield
            finally:
                try:
                    os.remove(lock_file)
                except OSError:
                    pass

    def _write(self, tags):
        tmp = f"{self.path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "tags": tags}, f, separators=(",", ":"))
        os.replace(tmp, self.path)

    def update(self, changes):
        """Set (tag) or remove (None) the tags of several pictures at once. `changes` = {name or base name: tag|None}.
        Returns {train, valid, test} counts of the whole file."""
        clean = {key(k): normalize(v) for k, v in changes.items()}
        with self._locked():
            tags = self.get()
            for k, v in clean.items():
                if v is None:
                    tags.pop(k, None)
                else:
                    tags[k] = v
            self._write(tags)
        return count(tags.values())

    def clear(self, names=None):
        """Remove every tag, or only those of `names`."""
        if names is None:
            with self._locked():
                try:
                    os.remove(self.path)
                except OSError:
                    pass
            return
        self.update({n: None for n in names})

    def counts(self, names=None):
        """{train, valid, test, untagged}; with `names` only those pictures are looked at (the others of the file are ignored)."""
        tags = self.get()
        if names is None:
            return {**count(tags.values()), "untagged": 0}
        keys = list(dict.fromkeys(key(n) for n in names))
        out = count(tags[k] for k in keys if k in tags)
        out["untagged"] = sum(1 for k in keys if k not in tags)
        return out


def count(values):
    out = dict.fromkeys(TAGS, 0)
    for v in values:
        if v in out:
            out[v] += 1
    return out


# ------------------------------------------------------------------ giving tags to the untagged

def _spread(total, weights):
    """`total` shared out as whole numbers in proportion to `weights` (largest remainder); all to the first when no weight."""
    s = float(sum(weights))
    if total <= 0:
        return [0] * len(weights)
    if s <= 0:
        return [total] + [0] * (len(weights) - 1)
    raw = [total * w / s for w in weights]
    out = [int(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)[:total - sum(out)]:
        out[i] += 1
    return out


def plan(n_new, have, targets):
    """How many of `n_new` untagged pictures go to (train, valid, test), so the three parts get as near as they can to
    `targets` (the counts the shares ask for over ALL the pictures) given what is tagged already (`have` = [train, valid, test]).
    Parts that are short are filled first; what is left over is shared in the proportion of the targets."""
    lack = [max(0, t - h) for t, h in zip(targets, have)]
    if sum(lack) >= n_new:
        return _spread(n_new, lack)
    extra = _spread(n_new - sum(lack), targets)
    return [a + b for a, b in zip(lack, extra)]


def tag_untagged(store, names, targets_for, rng=None):
    """Give a tag to every picture of `names` that has none and save them. `targets_for(total)` -> (train, valid, test) counts
    for `total` pictures. The untagged are taken in the order of `names` (blocks: the first train, then valid, then test, so
    the near-duplicate frames of a video stay together), or mixed first when `rng` (an object with .shuffle) is given.
    Returns {train, valid, test, untagged: 0} over `names` after it."""
    keys = list(dict.fromkeys(key(n) for n in names))
    current = store.get()
    new = [k for k in keys if k not in current]
    if new:
        have = count(current[k] for k in keys if k in current)
        counts = plan(len(new), [have[t] for t in TAGS], targets_for(len(keys)))
        order = list(new)
        if rng is not None:
            rng.shuffle(order)
        changes, at = {}, 0
        for tag, n in zip(TAGS, counts):
            for k in order[at:at + n]:
                changes[k] = tag
            at += n
        store.update(changes)
    return store.counts(keys)


def shares_to_targets(train_pct, valid_pct):
    """The export's own rounding (the same as the exporters always used): counts of train / valid / test for `total`."""
    def targets(total):
        n_train = int(round(total * (train_pct / 100.0)))
        n_valid = int(round(total * (valid_pct / 100.0)))
        if n_train + n_valid > total:
            n_valid = max(0, total - n_train)
        return n_train, n_valid, total - n_train - n_valid
    return targets


def fractions_to_targets(val_fraction, test_fraction):
    """The training's rule (head_data.split_sizes): at least one picture to train and one to validate."""
    from . import head_data

    def targets(total):
        return head_data.split_sizes(total, val_fraction, test_fraction)
    return targets


def partition(items, name_of, store, train_pct, valid_pct, rng=None):
    """(train, valid, test): `items` sorted into the three parts by their tags; the untagged get theirs first (see tag_untagged)."""
    tag_untagged(store, [name_of(i) for i in items], shares_to_targets(train_pct, valid_pct), rng)
    tags = store.get()
    parts = {t: [] for t in TAGS}
    for item in items:
        parts[tags.get(key(name_of(item)), "train")].append(item)
    return parts["train"], parts["valid"], parts["test"]


def split_pairs(pairs, store):
    """(train, val, test) for a training: `pairs` = [(image path, label path)] sorted into the three parts by their tags.
    Nothing is tagged here: a picture without a tag (it came from an older version) trains. ValueError when there is
    nothing to validate on."""
    if len(pairs) < 2:
        raise ValueError("Need at least 2 labelled images to split into train and validation.")
    tags = store.get()
    parts = {t: [] for t in TAGS}
    for pair in pairs:
        parts[tags.get(key(pair[0]), "train")].append(pair)
    if not parts["train"]:
        raise ValueError("No picture is in the train part. Press Re-split in the Train window (or tag some pictures train in the editor), then try again.")
    if not parts["valid"]:
        raise ValueError("No picture is in the valid part, so the training has nothing to score itself on. Press Re-split in the "
                         "Train window (or tag some pictures valid in the editor), then try again.")
    return parts["train"], parts["valid"], parts["test"]


def natural_key(text):
    """Sort key that puts p2 before p10 (so a video's frames stay in order)."""
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def resplit(store, names, train_pct, valid_pct, mix=False, rng=None):
    """Give EVERY picture of `names` a new tag at the shares: the first ones train, then valid, then test (in the order of
    the names, so the near-duplicate frames of a video stay together), or mixed first with `mix`. Replaces the tags
    they had. Returns {train, valid, test}."""
    keys = list(dict.fromkeys(key(n) for n in names))
    if mix:
        (rng or random).shuffle(keys)
    counts = shares_to_targets(train_pct, valid_pct)(len(keys))
    changes, at = {}, 0
    for tag, n in zip(TAGS, counts):
        for k in keys[at:at + n]:
            changes[k] = tag
        at += n
    if changes:
        store.update(changes)
    return count(changes.values())


def tag_new(store, names, train_pct, valid_pct, mix=False, rng=None):
    """Give a tag to the pictures of `names` that have none (a new import), so the whole batch ends at the shares while the
    ones that came with a tag keep it. Returns {train, valid, test} over `names`."""
    tag_untagged(store, names, shares_to_targets(train_pct, valid_pct), (rng or random) if mix else None)
    tags = store.get()
    return count(tags[k] for k in dict.fromkeys(key(n) for n in names) if k in tags)


# ------------------------------------------------------------------ what an export says about its split

def write_manifest(target, parts, workspace=None):
    """Save the split of an export as <target>/jelibox_splits.json. `parts` = {train|valid|test: [picture file names]}."""
    data = {"format": "jelibox-splits", "version": 1}
    if workspace:
        data["workspace"] = workspace
    for tag in TAGS:
        data[tag] = sorted(dict.fromkeys(os.path.basename(str(n)) for n in parts.get(tag, [])))
    with open(os.path.join(target, MANIFEST_NAME), "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))


def read_manifest(path):
    """{picture base name: tag} from a jelibox_splits.json, {} when it is not one."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("format") != "jelibox-splits":
        return {}
    out = {}
    for tag in TAGS:
        for name in data.get(tag) or []:
            if isinstance(name, str):
                out[key(name)] = tag
    return out
