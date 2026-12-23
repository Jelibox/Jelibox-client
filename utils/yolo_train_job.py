"""
Full YOLO training (every layer, Ultralytics `YOLO.train`) for the Train window of the Custom Model mode.

It runs as its own process, like utils/head_train.py, so a long run never freezes the annotation window:

    python -m utils.yolo_train_job <job.json>          (run from the Jelibox folder; the GUI does this)

Progress goes to stdout as lines `@@ {json}` (events: status, start, epoch, done, error) that the window turns into
a per-epoch table; anything else printed is plain log text. Each `epoch` event carries what Ultralytics measured
after that epoch: the three training losses, precision, recall, mAP50 and mAP50-95.

The images are read from datasetsInput and copied only into a scratch train/val tree inside the run folder (what
Ultralytics needs: images/ and labels/ side by side), which is removed at the end. The split is by position, like
the head trainer: frames of a video are near-duplicates and a random split would flatter the scores.

"Finish early": the window creates the file named by `job["stop_file"]`. The next batch sees it and tells Ultralytics
to stop: it leaves the loop, validates, saves, and then runs its usual final evaluation of best.pt, so the run ends
properly instead of being killed.

GPUs: every GPU PyTorch can see is used (Ultralytics multi-GPU, one worker per GPU), with mixed precision (AMP) on. With
several GPUs the callbacks run in each worker, so only the first one reports; "Finish early" then takes effect at the
end of the running epoch (Ultralytics shares the stop between the workers there).

Going on later: after every saved epoch the job copies last.pt to resume_point.pt and keeps run_state.json up to date
(see run_state.py: running / paused / failed can be continued, finished / stopped cannot). A pause (the file named by
`job["pause_file"]`, or `job["pause_after_hours"]` running out) stops after the epoch in progress WITHOUT the final
evaluation that would strip the optimizer from the checkpoint. With `job["resume_from"]` (a resume_point.pt) the run goes
on from there with Ultralytics' own `resume`; `job["fixed_split"]` ({val: [file names], test: [...]}) keeps the same
pictures as validation and test.

Needs torch + ultralytics. Import this module only when a model is actually trained.
"""
import csv
import json
import os
import shutil
import signal
import sys
import time

from . import head_data, run_state, split_tags
from .annotation_io import pad_pose_text

PREFIX = "@@ "
RUN_NAME = "train_run"                  # <out_dir>/train_run/weights/best.pt, as in the plain Train button


def emit(event, **fields):
    print(PREFIX + json.dumps({"event": event, **fields}), flush=True)


def pick_device():
    """0 (the first NVIDIA GPU) when PyTorch can use one, "0,1,..." (all of them) when there are several, otherwise 'cpu'."""
    try:
        import torch
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        return "cpu"
    if count > 1:
        return ",".join(str(i) for i in range(count))
    return 0 if count else "cpu"


def gpu_count(device):
    """How many GPUs a device value means: 0 for the CPU, 1 for 0 / "cuda" / "1", 2 for "0,1" ..."""
    return 0 if str(device) == "cpu" else len(str(device).split(","))


def device_label(device):
    count = gpu_count(device)
    return "cpu" if count == 0 else "cuda" if count == 1 else f"cuda x{count}"


def _main_rank():
    """Several GPUs: Ultralytics starts one worker per GPU (RANK 0, 1 ...) and each runs our callbacks; only the first reports."""
    return int(os.environ.get("RANK", "-1")) in (-1, 0)


def _end_with_workers():
    """Linux, several GPUs: Ultralytics starts the workers as children of this process. Put them all in one process group
    that SIGTERM (Stop now, or Jelibox ending) kills at once, so no worker keeps the GPUs busy afterwards. (Windows: the
    window's taskkill /T and the job object already take the whole tree.)"""
    if os.name != "posix":
        return
    os.setpgrp()

    def kill_group(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        os.killpg(0, signal.SIGKILL)
    signal.signal(signal.SIGTERM, kill_group)


def _results_from_csv(save_dir):
    """Several GPUs: the callbacks ran in the workers, so the summary reads results.csv, which Ultralytics writes after every
    epoch. Returns (the last epoch's scores, best epoch, best fitness); the best epoch is the one with the best
    0.1 * mAP50 + 0.9 * mAP50-95, Ultralytics' own fitness for boxes."""
    rows = []
    try:
        with open(os.path.join(save_dir, "results.csv"), newline="", encoding="utf-8") as f:
            for raw in csv.DictReader(f):
                row = {str(k).strip(): v for k, v in raw.items()}
                rows.append(dict(epoch=int(float(row["epoch"])), map50=_metric(row, "metrics/mAP50(B)", "metrics/accuracy_top1"),
                                 map5095=_metric(row, "metrics/mAP50-95(B)", "metrics/accuracy_top5")))
    except (OSError, KeyError, ValueError):
        pass
    if not rows:
        return {}, 0, 0.0
    best = max(rows, key=lambda r: 0.1 * r["map50"] + 0.9 * r["map5095"])
    return rows[-1], best["epoch"], 0.1 * best["map50"] + 0.9 * best["map5095"]


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STOCK_DIR = os.path.join(BASE_DIR, "models", "_yolo_base")       # stock models (yolov8m.pt ...) downloaded once


def stock_weights_path(weights, base_dir=BASE_DIR):
    """Where a base model given by NAME lives (the old Jelibox folder copy counts too). A path, or a name that
    already exists as given, is returned unchanged."""
    weights = str(weights)
    if os.path.isabs(weights) or os.sep in weights or "/" in weights or os.path.isfile(weights):
        return weights
    old = os.path.join(base_dir, weights)
    return old if os.path.isfile(old) else os.path.join(base_dir, "models", "_yolo_base", weights)


def needs_download(weights, base_dir=BASE_DIR):
    """True when `weights` is a stock model name that is not on this computer yet."""
    weights = str(weights)
    if os.path.isabs(weights) or os.sep in weights or "/" in weights:
        return False
    return not os.path.isfile(stock_weights_path(weights, base_dir))


def load_yolo(weights):
    from ultralytics import YOLO
    if needs_download(weights):
        from ultralytics.utils.downloads import attempt_download_asset
        emit("download", text=f"Downloading {weights} (first use, once) ...")
        os.makedirs(STOCK_DIR, exist_ok=True)
        weights = str(attempt_download_asset(stock_weights_path(weights)))
        emit("status", text="Loading the model ...")
    else:
        weights = stock_weights_path(weights)
    return YOLO(weights)


def prepare_dataset(job, progress=None):
    """The legacy 5-tuple of `prepare` (see there)."""
    r = prepare(job, progress)
    return r["yaml"], r["scratch"], r["n_train"], r["n_val"], r["counts"]


def prepare(job, progress=None):
    """Copy the labelled images + their labels into <scratch>/{train,val}/{images,labels} and write data.yaml.
    With job["augment"] (an AugmentConfig as a dict) the training part also gets its augmented copies, made here with
    the same engine as Export Dataset; the validation and test parts only when the config's `splits` names them.
    job["background"] adds the pictures saved with no object in them (an empty label file) as background pictures: they
    are split and augmented like the others and teach the model what is not there.
    job["test_fraction"] (default 0) holds a test part back that training never sees; job["shuffle"] mixes the
    pictures before the split (by default the split is by position). With job["splits_file"] the split comes from the
    pictures' tags instead (split_tags): nothing is tagged here, a picture without a tag trains. Returns a dict: yaml, scratch, n_train (augmented
    copies included), n_val, n_test, counts (boxes per class in the training part). `progress(done, total, text)` is called after every picture."""
    say = progress or (lambda done, total, text: None)
    say(0, 0, "Step 1/3  Reading the labels ...")
    pairs, empty = head_data.scan_labels(job["images_folders"], job["labels_folder"])
    if len(pairs) < head_data.MIN_LABELLED:
        raise ValueError(f"Only {len(pairs)} labelled images; at least {head_data.MIN_LABELLED} are needed.")
    fingerprint_of = head_data.fingerprint(pairs, len(job["classes"]))     # the labelled pictures, before any background
    n_background = 0
    if job.get("background") and empty:                        # pictures saved with no object: negatives
        pairs = sorted(pairs + empty, key=lambda p: head_data._natural(os.path.basename(p[0])))
        n_background = len(empty)
    missing = 0
    if job.get("fixed_split"):                                 # a run that goes on keeps its validation / test pictures
        fixed = job["fixed_split"]
        train_pairs, val_pairs, test_pairs, missing = head_data.split_fixed(pairs, fixed.get("val") or [], fixed.get("test") or [])
        if not val_pairs or not train_pairs:
            raise ValueError("The pictures this run was validated on are not in the dataset (or nothing is left to train on), so "
                             "the run cannot go on with it. Upload the same dataset again, or start a new training.")
    elif job.get("splits_file"):                               # every picture keeps its tag (train / valid / test) between trainings
        train_pairs, val_pairs, test_pairs = split_tags.split_pairs(pairs, split_tags.Tags(job["splits_file"]))
    else:
        train_pairs, val_pairs, test_pairs = head_data.split_three(
            pairs, float(job.get("val_fraction", 0.2)), float(job.get("test_fraction", 0.0)), bool(job.get("shuffle")),
            job.get("split_seed"))
    classes = [str(c) for c in job["classes"]]
    scratch = job["scratch_dir"]
    shutil.rmtree(scratch, ignore_errors=True)                 # a stopped run leaves its copy behind
    if job.get("task") == "classify":
        return _prepare_classify(job, classes, scratch, train_pairs, val_pairs, test_pairs, say, fingerprint_of, missing)
    augmenter = _augmenter(job)
    kpt_shape = job.get("kpt_shape")                           # Pose: [keypoints, 3]
    written = {"train": 0, "val": 0, "test": 0}
    total, done = len(pairs), 0
    how = "copying and making augmented copies" if augmenter is not None else "copying"
    held = f", {len(test_pairs)} to test" if test_pairs else ""
    say(0, total, f"Step 2/3  Splitting: {len(train_pairs)} to train, {len(val_pairs)} to validate{held}")
    parts = [("train", train_pairs), ("val", val_pairs)] + ([("test", test_pairs)] if test_pairs else [])
    for split, items in parts:
        images = os.path.join(scratch, split, "images")
        labels = os.path.join(scratch, split, "labels")
        os.makedirs(images)
        os.makedirs(labels)
        for image, label in items:
            name = os.path.basename(image)
            stem = os.path.splitext(name)[0]
            if augmenter is None or augmenter.keeps_original(split):
                shutil.copy2(image, os.path.join(images, name))
                if kpt_shape:                                  # every line with exactly the skeleton's points
                    with open(label, encoding="utf-8") as f:
                        text = pad_pose_text(f.read(), kpt_shape[0])
                    with open(os.path.join(labels, stem + ".txt"), "w", encoding="utf-8") as f:
                        f.write(text)
                else:
                    shutil.copy2(label, os.path.join(labels, stem + ".txt"))
                written[split] += 1
            if augmenter is not None:
                written[split] += _write_copies(augmenter, image, label, images, labels, split, job.get("flip_idx"),
                                                kpt_shape[0] if kpt_shape else 0)
            done += 1
            if done == total or done % 5 == 0:
                part = {"train": "training", "val": "validation", "test": "test"}[split]
                say(done, total, f"Step 3/3  Preparing the pictures, {how}:  {done} / {total}  ({part} part)  -  "
                                 f"{written['train'] + written['val']} files written")
    yaml_path = os.path.join(scratch, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"train: {json.dumps(os.path.abspath(os.path.join(scratch, 'train', 'images')))}\n")
        f.write(f"val: {json.dumps(os.path.abspath(os.path.join(scratch, 'val', 'images')))}\n")
        if test_pairs:
            f.write(f"test: {json.dumps(os.path.abspath(os.path.join(scratch, 'test', 'images')))}" + chr(10))
        f.write(f"nc: {len(classes)}\n")
        f.write("names:\n" + "".join(f"  {i}: {json.dumps(name)}\n" for i, name in enumerate(classes)))
        if kpt_shape:
            f.write(f"kpt_shape: {json.dumps(list(kpt_shape))}\nflip_idx: {json.dumps(list(job.get('flip_idx') or range(kpt_shape[0])))}\n")
    return {"yaml": yaml_path, "scratch": scratch, "n_train": written["train"], "n_val": written["val"],
            "n_test": written["test"], "n_background": n_background,
            "counts": head_data.class_counts(train_pairs, len(classes)), "missing_split": missing, "dataset": fingerprint_of,
            "val_names": [os.path.basename(p[0]) for p in val_pairs], "test_names": [os.path.basename(p[0]) for p in test_pairs]}


def _prepare_classify(job, classes, scratch, train_pairs, val_pairs, test_pairs, say, fingerprint_of, missing):
    """Image Classification: <scratch>/<train|val|test>/<class>/<picture>, every class folder in every part (Ultralytics
    reads a part with its own folder list, so a missing class would shift the numbers). The model's class names are the
    folder names in alphabetical order: the assistant maps them back by NAME."""
    parts = [("train", train_pairs), ("val", val_pairs)] + ([("test", test_pairs)] if test_pairs else [])
    written = {"train": 0, "val": 0, "test": 0}
    total, done = sum(len(items) for _s, items in parts), 0
    for split, items in parts:
        for name in classes:
            os.makedirs(os.path.join(scratch, split, name), exist_ok=True)
        for image, label in items:
            rows = head_data.read_label_rows(label)
            if rows and 0 <= rows[0][0] < len(classes):
                shutil.copy2(image, os.path.join(scratch, split, classes[rows[0][0]], os.path.basename(image)))
                written[split] += 1
            done += 1
            if done == total or done % 20 == 0:
                say(done, total, f"Step 3/3  Sorting the pictures into class folders:  {done} / {total}")
    return {"yaml": scratch, "scratch": scratch, "n_train": written["train"], "n_val": written["val"],
            "n_test": written["test"], "n_background": 0,
            "counts": head_data.class_counts(train_pairs, len(classes)), "missing_split": missing, "dataset": fingerprint_of,
            "val_names": [os.path.basename(p[0]) for p in val_pairs], "test_names": [os.path.basename(p[0]) for p in test_pairs]}


def _augmenter(job):
    """The Augmenter for job["augment"], or None when the job has none (or it makes no copies)."""
    spec = job.get("augment")
    if not spec:
        return None
    from .augmentation import Augmenter, config_from_dict
    config = config_from_dict(spec)
    config.splits = tuple(dict.fromkeys(("train",) + tuple(config.splits)))        # training is always augmented
    return Augmenter(config) if config.enabled else None


def _write_copies(augmenter, image, label, images_dir, labels_dir, split="train", flip_idx=None, kpts=0):
    """Write the augmented copies of one training picture (labels moved with flips / turns); returns how many. Pose:
    `kpts` points per line, `flip_idx` swaps left and right in a mirrored copy."""
    from .augment_geometry import yolo_label_text
    from .augmentation import write_image
    stem, ext = os.path.splitext(os.path.basename(image))
    with open(label, encoding="utf-8") as f:
        text = f.read()
    if kpts:
        text = pad_pose_text(text, kpts)
        flip_idx = list(flip_idx or range(kpts))
    made = 0
    for suffix, picture, tf in augmenter.copies(image, split):
        try:
            write_image(os.path.join(images_dir, stem + suffix + ext), picture)
            with open(os.path.join(labels_dir, stem + suffix + ".txt"), "w", encoding="utf-8") as f:
                f.write(text if tf is None else yolo_label_text(text, tf, flip_idx if kpts else None))
            made += 1
        except (OSError, ValueError) as exc:
            print(f"Could not write the augmented copy of {stem}: {exc}", flush=True)
    return made


def _evaluate_test(job, yaml_path, best_path, n_test, device, emit):
    """Score the best model on the held-back test pictures; {} (and a log line) when that cannot be done."""
    if not os.path.isfile(best_path):
        return {}
    emit("status", text=f"Evaluating the best model on the {n_test} test pictures it has never seen ...")
    try:
        if gpu_count(device) > 1:                                # validation runs on one GPU
            device = int(str(device).split(",")[0])
        result = load_yolo(best_path).val(data=yaml_path, split="test", imgsz=int(job["imgsz"]), device=device,
                                          batch=int(job["batch"]), plots=False, workers=int(job.get("workers", 1)))
        if job.get("task") == "classify":                       # top-1 / top-5 accuracy, in the map50 / map5095 fields
            return {"test_images": n_test, "test_map50": float(result.top1), "test_map5095": float(result.top5)}
        box = result.box
        out = {"test_images": n_test, "test_map50": float(box.map50), "test_map5095": float(box.map),
               "test_precision": float(box.mp), "test_recall": float(box.mr)}
        if job.get("task") == "pose":
            out.update(test_pose_map50=float(result.pose.map50), test_pose_map5095=float(result.pose.map))
        return out
    except Exception as exc:
        print(f"The test evaluation failed: {exc}", flush=True)
        return {}


def _copy_resume_point(last, target):
    """last.pt -> resume_point.pt, whole or not at all (Ultralytics rewrites last.pt in place)."""
    tmp = target + ".part"
    shutil.copyfile(str(last), tmp)
    os.replace(tmp, target)


def _metric(metrics, *names):
    for name in names:
        if name in metrics and metrics[name] is not None:
            return float(metrics[name])
    return 0.0


def train(job, emit=emit):
    """Run one training job (a dict, see HeadTrainDialog.build_yolo_job). Returns the summary sent with `done`."""
    out = job["out_dir"]
    os.makedirs(out, exist_ok=True)
    classes = [str(c) for c in job["classes"]]
    imgsz = int(job["imgsz"])
    if imgsz < 32 or imgsz % 32:
        raise ValueError(f"Image size {imgsz} must be a multiple of 32.")
    device = job.get("device")
    if device is None:                                          # 0 is a real choice (the first GPU), so not `or`
        device = pick_device()
    gpus = gpu_count(device)
    batch = int(job["batch"])
    if gpus > 1:
        _end_with_workers()
        if batch % gpus or batch < gpus:                         # every GPU gets the same share of the batch
            batch = max(batch - batch % gpus, gpus)
            emit("status", text=f"{gpus} GPUs: the batch is set to {batch} so every GPU gets {batch // gpus}.")

    emit("status", text="Preparing the training images ...")
    prepared = prepare(job, lambda done, total, text: emit("prepare", done=done, total=total, text=text))
    yaml_path, scratch, counts = prepared["yaml"], prepared["scratch"], prepared["counts"]
    n_train, n_val, n_test = prepared["n_train"], prepared["n_val"], prepared["n_test"]
    n_background = prepared["n_background"]
    resume_from = job.get("resume_from")
    old_state = run_state.read(out) if resume_from else None
    if not resume_from:
        run_state.forget(out)
    try:
        if resume_from and not os.path.isfile(resume_from):
            raise ValueError("The checkpoint to go on from was not found.")
        different = head_data.same_dataset((old_state or {}).get("dataset"), prepared["dataset"]) if resume_from else None
        if different:
            raise ValueError(different)
        epochs = int((old_state or {}).get("epochs") or job["epochs"])
        done_before = int((old_state or {}).get("epoch") or 0)
        if prepared["missing_split"]:
            emit("status", text=f"{prepared['missing_split']} picture(s) this run validated on are not in the dataset any more.")
        run_state.write(out, status="running", reason="", workspace=job.get("workspace"), classes=classes, imgsz=imgsz, batch=batch,
                        epochs=epochs, epoch=done_before, started=time.time(),
                        split={"val": prepared["val_names"], "test": prepared["test_names"]},
                        augment=job.get("augment"), background=bool(job.get("background")), dataset=prepared["dataset"],
                        resumed=int((old_state or {}).get("resumed") or 0) + (1 if resume_from else 0))
        emit("status", text="Loading the model ...")
        model = load_yolo(resume_from or job["init_weights"])
        started = {"t": time.time()}
        best = {"fitness": -1.0, "epoch": 0, "last": {}}
        resume_file = run_state.resume_path(out)
        pause_file = job.get("pause_file")
        limit = float(job.get("pause_after_hours") or 0) * 3600
        clock = {"begin": time.time(), "save": time.time()}

        def on_train_start(trainer):
            clock["save"] = time.time()
            if not _main_rank():
                return
            emit("start", kind="yolo", train_images=n_train, val_images=n_val, test_images=n_test, background_images=n_background,
                 classes=classes, counts=counts,
                 epochs=epochs, device=device_label(device), batch=batch, imgsz=[imgsz, imgsz],
                 model=os.path.basename(str(resume_from or job["init_weights"])), freeze=int(job.get("freeze", 0)),
                 resumed_from=done_before if resume_from else 0)

        def on_model_save(trainer):
            """last.pt is written: keep a whole copy to go on from, and pause here when asked (or when the session's time is up)."""
            if not _main_rank():
                return
            epoch = int(trainer.epoch) + 1
            try:
                _copy_resume_point(trainer.last, resume_file)
                run_state.write(out, epoch=epoch)
                emit("checkpoint", epoch=epoch)
            except OSError as exc:
                print(f"Could not keep the checkpoint of epoch {epoch}: {exc}", flush=True)
            now = time.time()
            took, clock["save"] = now - clock["save"], now
            why = ""
            if pause_file and os.path.exists(pause_file):
                why = "paused on request"
            elif limit and now - clock["begin"] + took >= limit:
                why = "the session time ran out"
            if why and epoch < int(getattr(trainer, "epochs", epochs)):
                trainer.stop = True                              # ends after this epoch, without the final evaluation
                run_state.write(out, status="paused", reason=why)
                emit("status", text=f"Pausing after epoch {epoch} ({why}): the checkpoint is saved, the run can go on later.")

        finished = {"epoch": False}

        def on_train_epoch_end(trainer):
            finished["epoch"] = True

        def on_epoch_end(trainer):
            if not _main_rank():
                return
            # Ultralytics' final evaluation of best.pt calls this too (with epoch + 1): that is no epoch, only the
            # epochs that ended their training part (on_train_epoch_end just before) get a row
            if not finished["epoch"]:
                return
            finished["epoch"] = False
            metrics = dict(getattr(trainer, "metrics", None) or {})
            try:
                losses = trainer.label_loss_items(trainer.tloss, prefix="train")
            except Exception:
                losses = {}
            fitness = float(getattr(trainer, "fitness", 0.0) or 0.0)
            top = float(getattr(trainer, "best_fitness", fitness) or fitness)
            is_best = fitness >= top
            epoch = int(trainer.epoch) + 1
            if is_best:
                best["fitness"], best["epoch"] = fitness, epoch
            now = time.time()
            row = dict(epoch=epoch, epochs=int(getattr(trainer, "epochs", epochs)),
                       box_loss=_metric(losses, "train/box_loss"), cls_loss=_metric(losses, "train/cls_loss", "train/loss"),
                       dfl_loss=_metric(losses, "train/dfl_loss"),
                       precision=_metric(metrics, "metrics/precision(B)"), recall=_metric(metrics, "metrics/recall(B)"),
                       # a classifier has accuracies, not boxes: top-1 / top-5 travel in map50 / map5095
                       map50=_metric(metrics, "metrics/mAP50(B)", "metrics/accuracy_top1"),
                       map5095=_metric(metrics, "metrics/mAP50-95(B)", "metrics/accuracy_top5"),
                       # a pose model: its keypoint loss and the mAP of its keypoints (OKS)
                       pose_loss=_metric(losses, "train/pose_loss"), pose_map50=_metric(metrics, "metrics/mAP50(P)"),
                       pose_map5095=_metric(metrics, "metrics/mAP50-95(P)"),
                       fitness=fitness, best=is_best, seconds=now - started["t"])
            started["t"] = now
            best["last"] = row
            emit("epoch", **row)

        stop_file = job.get("stop_file")
        asked = {"early": False}

        def finish_early(trainer):
            """The user pressed Finish early: stop after this batch, validate, save, final evaluation."""
            if not asked["early"] and stop_file and os.path.exists(stop_file):
                asked["early"] = True
                trainer.stop = True
                if _main_rank():
                    emit("status", text="Finishing early: validating this epoch, then the final evaluation ...")

        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_model_save", on_model_save)
        model.add_callback("on_train_batch_end", finish_early)
        model.add_callback("on_train_epoch_end", on_train_epoch_end)
        model.add_callback("on_fit_epoch_end", on_epoch_end)
        model.add_callback("on_fit_epoch_end", finish_early)
        emit("status", text="Starting Ultralytics: it checks every picture and label first, which can take a minute "
                            "before the first epoch shows up ...")
        if resume_from:                                         # Ultralytics' own resume: epoch, optimizer, EMA, schedule
            model.train(resume=True, data=yaml_path, batch=batch, device=device, workers=int(job.get("workers", 1)),
                        save_dir=os.path.join(out, RUN_NAME), plots=False)
        else:
            model.train(data=yaml_path, epochs=epochs, imgsz=imgsz, batch=batch, optimizer="AdamW",
                        lr0=float(job["lr"]), weight_decay=float(job.get("weight_decay", 0.0005)),
                        freeze=int(job.get("freeze") or 0) or None, project=out, name=RUN_NAME,
                        exist_ok=True, device=device, amp=gpus > 0, workers=int(job.get("workers", 1)), plots=False)
        save_dir = str(getattr(getattr(model, "trainer", None), "save_dir", "") or os.path.join(out, RUN_NAME))
        best_path = os.path.join(save_dir, "weights", "best.pt")
        last, best_epoch, best_fitness = best["last"], best["epoch"], max(best["fitness"], 0.0)
        stopped = asked["early"]
        if gpus > 1 or resume_from:                             # the callbacks ran in the workers / saw only the last part
            last, best_epoch, best_fitness = _results_from_csv(save_dir)
            stopped = bool(stop_file and os.path.exists(stop_file)) if gpus > 1 else asked["early"]
        saved = run_state.read(out) or {}
        paused = saved.get("status") == "paused"
        epochs_done = int(last.get("epoch") or saved.get("epoch") or 0)
        test = _evaluate_test(job, yaml_path, best_path, n_test, device, emit) if n_test and not paused else {}
        summary = dict(**test, best_epoch=best_epoch, best_fitness=best_fitness, epochs_run=epochs_done,
                       stopped=stopped, paused=paused, out_dir=out, weights=best_path, has_model=os.path.isfile(best_path),
                       classes=classes, map50=last.get("map50"), map5095=last.get("map5095"))
        if not paused:
            run_state.write(out, status="stopped" if stopped else "finished",
                            reason="Finish early" if stopped else "all the epochs ran", epoch=epochs_done)
        emit("done", **summary)
        return summary
    except Exception as exc:                                    # cut off by an error: it can go on from the last saved epoch
        if (run_state.read(out) or {}).get("status") == "running":
            run_state.write(out, status="failed", reason=str(exc) or exc.__class__.__name__)
        raise
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m utils.yolo_train_job <job.json>")
        return 2
    with open(argv[0], "r", encoding="utf-8") as f:
        job = json.load(f)
    try:
        train(job)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        emit("error", message=str(exc) or exc.__class__.__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
