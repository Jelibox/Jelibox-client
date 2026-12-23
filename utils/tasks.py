"""
The four annotation tasks of Jelibox and where each keeps its files. A workspace can hold several tasks; its pictures
stay in datasetsInput/<workspace>-<n>/ (shared, never copied) and every task has its own labels (YOLO format):

    annotations/detection/<workspace>/<picture>.txt      class cx cy w h
    annotations/segmentation/<workspace>/<picture>.txt   class x1 y1 x2 y2 ... (a box is a 4-point polygon)
    annotations/classification/<workspace>/<picture>.txt class            (one class for the whole picture)
    annotations/splits/<workspace>.json                  train / valid / test of every picture, shared by the tasks
    models/<workspace>/<task>/                           the trained model of that task

An empty label file = a background picture (saved with nothing in it), no file = not annotated. Which tasks a
workspace has is kept in configs/<workspace>.json ("tasks", see workspace_config). No tkinter, no torch.
"""
import os

DETECTION = "detection"
SEGMENTATION = "segmentation"
POSE = "pose"
CLASSIFICATION = "classification"

# id, title, colour (tetradic: four hues about 90 degrees apart, white text passes WCAG AA), ready in this version
TASKS = [
    (DETECTION, "Object Detection", "#E03131", True),
    (SEGMENTATION, "Object Segmentation", "#1C7ED6", True),
    (POSE, "Pose", "#2F9E44", False),
    (CLASSIFICATION, "Image Classification", "#7048E8", True),
]
IDS = tuple(t[0] for t in TASKS)
READY = tuple(t[0] for t in TASKS if t[3])
DEFAULT = DETECTION
ANNOTATIONS = "annotations"


def valid(task):
    return task in IDS


def title(task):
    return next((t[1] for t in TASKS if t[0] == task), task)


def labels_dir(base_dir, task, workspace):
    return os.path.join(base_dir, ANNOTATIONS, task, workspace)


def splits_path(base_dir, workspace):
    return os.path.join(base_dir, ANNOTATIONS, "splits", workspace + ".json")


def runs_dir(base_dir, task, workspace):
    """Claude's runs (review / revert) of one task of a workspace."""
    return os.path.join(base_dir, ANNOTATIONS, "runs", task, workspace)


def models_dir(base_dir, workspace, task):
    return os.path.join(base_dir, "models", workspace, task)
