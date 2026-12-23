# Tasks plan (Jelibox 3.x)

Jelibox becomes task-based like Roboflow: Object Detection, Object Segmentation, Pose and Image Classification.
Decisions below were made by the maintainer (2026-12-23). Steps are released one by one.

## Decisions

- **One task at a time, chosen after sign-in.** A full-screen 2x2 picker: Detection (red `#E03131`), Segmentation
  (blue `#1C7ED6`), Pose (green `#2F9E44`), Classification (violet `#7048E8`): a tetradic scheme, saturated, white
  text at WCAG AA. The chosen task is highlighted and its colour follows into the header and sidebar; a header
  button goes back to the picker.
- **A workspace can hold several tasks.** Pictures stay in `datasetsInput/<ws>-<n>/` (never copied); every task has
  its own annotation folder, so Export, Train, Analyze, the Label Assistant and Claude only see the active task.
- **Sidebar split in two (horizontal):** top = workspaces that have the active task, bottom = the others (other
  tasks, or none). A bottom row has **Copy to this task**: it adds the task to that workspace and converts what makes
  sense (segmentation -> detection: polygon bounding boxes; pose -> detection: its boxes; detection -> segmentation:
  4-point polygons); classification and pose from another task start empty.
- **Storage (YOLO format, per task):**
  ```
  annotations/detection/<ws>/<picture>.txt      class cx cy w h
  annotations/segmentation/<ws>/<picture>.txt   class x1 y1 x2 y2 ...
  annotations/pose/<ws>/<picture>.txt           class cx cy w h  px py v ...
  annotations/classification/<ws>.csv           picture,class   (YOLO-cls folders = copies, so only at export)
  annotations/splits/<ws>.json                  split tags, ONE per picture for every task
  ```
  An empty label file = background (as today); no file = not annotated. Picture size comes from the picture header.
  Classes are per task (`configs/<ws>.json` -> `tasks.<task>.classes`; pose adds its skeleton). The Label Assistant
  mode is per task too.
- **`vocdataset/` and `YOLOdataset/` are retired.** VOC and COCO stay as Export formats; import still reads them.
- **Migration on update (3.0.0)**, run once by the server when it starts (`utils/migrate_v3.py`; an update restarts
  the server, and `python -m utils.migrate_v3` runs it by hand). The installers were not changed:
  read the VOC XML (the complete source: in `YOLOdataset` an image with one polygon stores every box as a 4-point
  polygon), fall back to the YOLO label only when an XML is missing. Boxes only -> detection; polygons only ->
  segmentation; mixed -> BOTH (segmentation: polygons + boxes as 4-point polygons; detection: boxes + polygon
  bounding boxes). Split tags and Claude review runs move along. Objects are counted before and after: on any
  mismatch it stops and leaves the old folders alone. On success both folders are zipped to
  `backup/annotations-v2.zip`, then deleted. Tested on a COPY of real data before it ships.

## Steps

1. **v2.2.0** - release what is done (per-picture split at import, Re-split, YOLOE mode) with the two YOLOE fixes:
   the confirmation names the ~600 MB text encoder, and the encoder is kept in `models/_yoloe`.
2. **v3.0.0** (released 2026-12-23) - storage per task (`utils/tasks.py` paths, `utils/annotation_io.py` YOLO read / write) + migration (`utils/migrate_v3.py`); every reader/writer moved off
   XML (editor save/version/ZeroFill, import, the three exporters, analysis + remove-small, counts, training prepare,
   SAM 2 references, auto-annotate, agent runs/review, MCP tools); task picker, split sidebar, Copy to this task;
   detection and segmentation fully working.
3. **v3.1.0** (released 2026-12-23; labels are one small file per picture holding the class number instead of
   one CSV, so versions, delete, counts and Claude's runs work as for the other tasks; CSV is an export format) - Image Classification: editor mode (number keys label and move on, "unlabeled" filter), import
   (folder per class, CSV), export (YOLO-cls folders with the split), `yolo11n-cls` training, class balance in
   Analyze, own-model assistant, Claude tools.
4. **v3.2.0** (released 2026-12-23; Copy here from another task starts Pose empty, Pose to detection keeps the
   boxes) - Pose: skeleton editor per workspace (COCO 17-point template), keypoint editor (click in order, drag,
   visible / occluded / missing), YOLO pose + COCO keypoints import/export (`kpt_shape`, `flip_idx`), augmentation
   that moves and flips keypoints, `yolo11n-pose` training, Ultralytics pose model as assistant.
