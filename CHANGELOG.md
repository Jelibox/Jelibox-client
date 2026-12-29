# Changelog

All notable changes to Jelibox are written here, newest first.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH`.

Add a line under **[Unreleased]** in every pull request that a user would notice.
`python tools/release.py` turns that section into a version when you cut a release (see [RELEASING.md](RELEASING.md)).

## [Unreleased]

## [4.2.0] - 2026-12-29

### Added

- **See how much of your Claude plan is used.** The Claude chat shows the share of the plan's current limit that is used next to the context size, `/usage` says it with the time it resets, and the **Claude Code** settings show it too. Claude Code reports it only while it works, so it is the state of Claude's last answer. The chat also says when the limit is near or reached.

### Fixed

- A stray "null" no longer shows in the **Claude Code** settings when Claude Code is ready.

## [4.1.1] - 2026-12-29

### Fixed

- **A long job for Claude no longer stops every 60 steps.** One message was capped at 60 steps and then waited for you to say "continue", and the page showed this pause as "Claude Code reported an error / stopped (exit 1)". Claude now goes on by itself after each 60 steps until the work is done, you press **Stop**, or 8 hours have passed since your message, so you can leave a job of a thousand pictures running. An administrator changes the hours (0 = the old pause) under **Users and roles > Claude Code**. A session longer than 12 hours also no longer loses access to the Jelibox tools. Every round counts against the Claude subscription; restarting or updating the Jelibox server still stops the work.

## [4.1.0] - 2026-12-23

### Changed

- **A calmer, clearer page.** Cool, light surfaces with white panels, and one teal for the main action and the current choice (a colour no task uses), so the other strong colours carry meaning only: the task's colour (a stripe along the top, chips, the task tiles, now with an icon each), green / amber / red for ok / warning / danger, and indigo for charts and progress. Red is no longer a filled button except to confirm a delete, so it is not mistaken for Object Detection's colour. The account's buttons (users and roles, password, theme, sign out) are in one menu under your name; selecting a workspace shows its datasets, numbers and buttons (Open, Analyze, Assignments); the editor's header fits one row with **Edit**, **Claude** and **Model** menus (keyboard shortcuts unchanged); its Information panel is a tidy list with a progress bar; a chosen box is drawn white on a dark halo instead of red; the picture sits on a neutral grey so its colours look true; every field, list and button looks the same everywhere.

## [4.0.0] - 2026-12-23

### Changed

- **Roles per workspace (breaking).** Accounts get roles per workspace from the administrator (Users > Roles): annotator, reviewer, manager, combined like Discord roles. An account sees only the workspaces it has a role in; one without any role sees "no access yet". **After the update, accounts that are not administrators have no role until the administrator gives them one.** Only the administrator makes new workspaces, deletes workspaces and changes the Label Assistant mode; the server checks every call.

### Added

- **Assignments with a deadline.** A manager gives an annotator a number of pictures of a task with a deadline and a note, and can extend, move or cancel it; late ones are marked red. Annotators see My assignments, only their own pictures in the editor, and Submit for review.
- **Review.** Reviewers (and managers) go through the submitted pictures with To review: correct, Approve (Y) or Reject with a note, which sends the picture back to its annotator.
- **Activity log and team numbers.** Every save, submit, approval and rejection is logged; the Assignments window shows per account the pictures saved, submitted, approved, rejected, hours worked and pictures per hour.

## [3.2.0] - 2026-12-23

### Added

- **Pose.** The fourth task: draw a box and click its points in order (Shift+click = hidden, N skips a point, right-click a point to hide or remove it, drag to move it). One skeleton per workspace (the Skeleton window: point names, lines, left / right mirror pairs; the 17 COCO person points to start with). Add Workspace reads YOLO pose and COCO keypoints and takes their skeleton, Export Dataset writes YOLO pose (kpt_shape, flip_idx) or COCO keypoints with mirrored copies swapping left and right, Train trains a -pose model and shows the keypoint mAP, Infer and Auto-annotate add boxes with their points, and Claude can write keypoints inside a run.

## [3.1.0] - 2026-12-23

### Added

- **Image Classification.** The third task: press 1-9 (or click a class) to give a picture its class and move on, 0 takes it off. Add Workspace reads the class from the folders (cat/a.jpg, train/dog/b.jpg), Export Dataset writes a folder per class (YOLO-cls / ImageNet) or a CSV, Train trains a -cls model and shows top-1 / top-5 accuracy, Infer and Auto-annotate classify with the trained (or a browsed) model, Analyze counts pictures per class, and Claude can set a picture's class inside a run.

### Fixed

- SAM 2 Dynamic: a saved picture became a reference of the right task again, and deleting a picture forgets it as a reference (both still used the 2.x key since 3.0.0).

## [3.0.0] - 2026-12-23

### Changed

- **Jelibox works by task now, like Roboflow.** After sign in you choose what to annotate: Object Detection or Object Segmentation (Pose and Image Classification are shown and come in a next version). The workspace list shows the workspaces of that task on top and the others below, with **Copy here** to give a workspace another task: its pictures are shared, never copied, and boxes / outlines are converted where that makes sense. Every task has its own annotations, classes, Label Assistant mode and trained model, so an export or a training never mixes two tasks. In Object Detection the editor draws boxes only.
- **New storage: `annotations/<task>/<workspace>/` (YOLO labels) replaces `vocdataset/` and `YOLOdataset/`.** The first start after the update moves everything by itself (boxes -> Object Detection, polygons -> Object Segmentation, both -> both), with split tags, Claude's runs and trained models (`models/<workspace>/<task>/`). Every object is counted before and after; only when they match are the old folders zipped to `backup/annotations-v2.zip` and deleted. VOC and COCO stay as export formats.

## [2.2.0] - 2026-12-23

### Added

- **YOLOE, a fifth Label Assistant mode.** Describe what to find in words like YOLO-World; the `yoloe-11s/m/l-seg` models also draw outlines in polygon mode. The model (30-100 MB) and its text encoder (about 600 MB) download once into `models/_yoloe` after you confirm; checked on a CPU with `yoloe-11s-seg`. The mode window now scrolls when there are more modes than fit.

### Changed

- **Every picture has a split from the moment it is added, and the Train window follows it.** Add Workspace (and the "+" on a workspace) now asks for the Train / Valid / Test shares (a colour bar, 70 / 20 / 10 by default, plus a Mix box) and tags every new picture right away; pictures that come with a split of their own (a Jelibox export, train / valid / test folders) keep it. The Train window no longer has a split bar, **Refresh** no longer tags anything and the training never tags: it uses the tags as they are, and a picture without one (from an older version) trains. The window shows the split now, and the new **Re-split** button gives every picture of the workspace a new split at shares you choose, in order or mixed. **Re-split replaces Mix picture and Reset tags.**

## [2.1.1] - 2026-12-14

### Changed

- **Mix picture replaces the "Mix the pictures before tagging them" box in the Train window.** The new **Mix picture** button next to **Reset tags** mixes the labelled pictures (and the background ones when that box is ticked) and tags ALL of them again at the Train / Valid / Test shares of the bar, in one go. The tags they had are replaced (it asks first). **Refresh** tags only the pictures that have none, in order.

## [2.1.0] - 2026-12-13

### Added

- **More tools for Claude, cheaper than guessing.** `get_workspace_config` (classes, mode, the model auto-annotate would use, confidence), `find_duplicates` (look-alike pictures by perceptual hash, with a distance), `diff_run` (per picture: boxes kept, moved, class changed, removed, added, from the annotations alone), `list_images` filters (class, number of boxes, size), and `auto_annotate` options `names_file`, `only_with_classes` and `replace_classes` (remove the boxes of a class inside the run and detect again in one call). `delete_images` lets Claude PROPOSE deleting pictures (duplicates, say): nothing is deleted until you press Accept in Review (the editor shows 'Claude proposes deleting this picture' with Delete / Keep it); a picture you edited meanwhile is never deleted.
- **Claude changes boxes by operation, not by rewriting them.** New tools `edit_boxes` (grow a box upward by a factor, shift, scale, set class, delete, add) and `apply_edits_file` (the same edits read from a JSON file Claude wrote with a script) send decisions instead of coordinates, so a long review job costs far fewer tokens. Everything is still one run you can review and revert; the answer is only how many pictures changed. Claude's instructions now also say to sort pictures by script or by `find_suspects` first, look only at the doubtful ones, and work in sessions of about 300 pictures.
- **Claude Code inside the page.** The editor's **Claude** button opens a chat where Claude Code annotates, looks for mistakes and runs the Label Assistant for you, with no terminal on the computer you browse from and no API key: it runs the Claude Code that is installed and signed in on the server (sign in once there). The button is locked (greyed out, with the reason as its tooltip) while Claude Code is not installed or not signed in on the server, and the server refuses the chat too. Slash commands (`/compact`, `/clear`, `/model`, `/artifacts`, `/help`), a context indicator, Claude Code's own auto-compact, and chats that are kept across restarts. Claude gets Jelibox's tools (`utils/mcp_server.py`) with a short-lived token for the workspace, and, unless an administrator switches "code" off (Users > Claude Code), Bash / Read / Write / Edit / Glob / Grep in `temp/claude-work`, plus self-contained HTML pages it can show in a sandboxed window (`temp/claude-work/artifacts`). Code mode is real command execution on the server for everyone signed in. Claude Code sends the text and pictures to Anthropic, which the docs now say.
- **Everything Claude writes is a run you can review and revert.** The editor's **Review** button, a check box above the split tag (Accept / Revert / Next) and the review dialog (accept or revert a run) show what Claude wrote; reverting puts the old annotations back, never over pictures you edited since, and Claude cannot approve its own work. Its pictures are not SAM 2 references until accepted; tags and classes are never changed.

## [2.0.0] - 2026-12-12

### Removed

- **The Tkinter desktop version.** Jelibox is the web version only now: `Annotator.py` and every window (the workspace picker, the annotation window, the Train, Export, Analyze and Label Assistant dialogs), Move Jelibox, the Streamlit stream page and the old training scripts are gone. Use the browser: http://localhost:8420.

### Changed

- **The installers install the web server always.** The question is now "start the web server when you sign in / when the computer boots?" (Yes adds the Startup shortcut / systemd user service, No removes it); the web packages are installed either way, and Python no longer needs Tkinter. The Desktop shortcut and the Application Menu entry now start the server if it is not running and open the page in your browser (`utils/open_web.py`).

## [1.9.0] - 2026-12-07

### Added

- **Analyze Dataset (web): "Show examples".** Shows real pictures with the small objects boxed (the whole picture and a zoomed view of the object), with their size in pixels, so a limit like 32 px means something. The objects are the ones under the small-object limit, from the smallest upwards (the smallest ones overall when none is under it); "Show other examples" picks others. Read-only.
- **Split tags: every picture keeps its train / valid / test part** (like the tags on Roboflow), so the split is the same in every training and every export. The tag is saved per picture in `YOLOdataset/<workspace>/splits.json`. A picture without a tag gets one the first time a training or an export needs a split (at the shares you chose, by position or mixed) and keeps it; pictures added later get theirs without moving the old ones. Ways to give a tag: the Train window (**Refresh** tags the pictures that have none, **Mix** makes that random, **Reset tags** takes them all off), a **Split tag** box above the classes in the annotation editor (web: Train / Valid / Test, the active one is the saved tag, click it again to remove it), or simply by training or exporting. The Train window and Export Dataset use the tags; the shares only decide for pictures that have none. A run that goes on keeps its own validation pictures as before. The Custom Model "head only" kind still splits the last pictures by position.
- **Export Dataset writes `jelibox_splits.json`** (which picture went to train / valid / test) in the export folder, and **Add Workspace reads it back**, so a dataset exported from one Jelibox keeps its split in another. A folder from another tool with `train/`, `valid/` (or `val/`) and `test/` folders (Roboflow, Ultralytics) gives the same tags from those folder names; a single folder called `test` alone is not taken for a split. The web page says so before adding.
- **Annotation editor (web): the size of every object.** The Information panel lists the width x height of each box and polygon of the open picture in original pixels (up to 40, plus the smallest shortest side).

## [1.8.0] - 2026-11-30

### Fixed

- **Auto-annotate all saves the pictures where nothing was found.** They were left without any file, so they never counted as labelled. A picture with no annotations and no detection is now saved empty (a background picture); one that already had annotations is still left alone.

### Added

- **Reduce picture size when adding a dataset** (web: a checkbox in Add Workspace). The pictures are re-saved at a lower JPEG quality while they are copied (85 by default) and, only if you choose it, with the longest side brought down to 1920 / 1280 / 1024 / 800 / 640 px (the default is **keep the size**; pictures already smaller than the limit keep their size). A picture whose re-saved file would not be smaller is copied as it is. The boxes and polygons are scaled with the pictures, for Pascal VOC, YOLO and COCO alike, and the XML is written at the new size. Your original files are not changed. The room check counts the reduced size (a few pictures are really reduced to measure it), and the result says "Pictures 21.0 GB → 6.2 GB". For a disk that is too small for the dataset as it is (a Kaggle notebook's 20 GB output folder, for example).
- **`JELIBOX_UNPACK_DIR`** (web server): where the archives of a folder on the server are unpacked, when the disk of the Jelibox folder is too small for the unpacked files (`JELIBOX_UNPACK_DIR=/tmp/jelibox-unpack python utils/server.py`).

## [1.7.1] - 2026-11-30

### Fixed

- **Web: a folder on the server that holds archives is now unpacked.** Add Workspace with **Folder on the server** only looked at loose files, so a folder made of `.zip` / `.rar` / `.7z` files (split ones too) answered "No images or videos found" or found no classes. The archives are now unpacked into `temp/archives/` (with an "Unpacking ..." line in the progress) and read together with the loose files; the scan and the import share one unpacking, the chosen folder and its archives are never changed, and the unpacked copy is removed when the import ends.

## [1.7.0] - 2026-11-30

### Changed

- **Adding a big dataset is much faster on slow disks.** The annotation files are read many at a time (32 at once) instead of one by one: reading the classes before the import, the two passes of the VOC / YOLO conversion and copying the pictures. A network disk such as Kaggle's `/kaggle/input` answers each file slowly but many at once, so a dataset of hundreds of thousands of files that took half an hour or more is read in a fraction of that (measured with 5 ms per file: 10.8 s one by one, 0.4 s many at a time). The result is the same files as before, in the same order. The VOC conversion also no longer keeps every file's XML tree in memory.
- **A progress bar and real counts in Add Workspace.** While a folder is read the dialog shows a bar and lines such as "Listing the files ... 6,000 found" and "Reading the annotations 12,000 / 170,000" with the time so far.

### Added

- **Skip the check, add now.** While a big folder is being read, a button stops the reading and starts the import straight away (it reads the folder itself and finds the classes while adding). Cancel stops the reading on the server too.
- **Disk space is checked before the pictures are copied.** Jelibox estimates the size of the pictures (a sample times their number) and refuses at once, with the numbers, when they clearly do not fit where it keeps its datasets, instead of failing hours later with a full disk.

## [1.6.1] - 2026-11-30

### Fixed

- **Adding a big dataset through a tunnel no longer ends in silence.** Unpacking a big `.zip` / `.rar` and reading its annotations happened inside ONE web request, and a tunnel or proxy in front of the server (Cloudflare, as in a Kaggle notebook) cuts a request after about 100 seconds: the page showed no classes and the "Reading the folder" line simply vanished, because the cut answer has an empty status text. Reading the folder is now a job (`POST /api/scan/start`) the page polls every 0.7 s, with a line that says what is happening ("Unpacking ...", "Reading the pictures and annotations ...") and the seconds so far; the import unpacks inside its own job too and no longer reads the whole dataset a second time before it starts; two requests for the same upload never unpack it twice; and a cut connection is now explained ("HTTP 524 ... the server may still be working") instead of showing nothing.

## [1.6.0] - 2026-11-26

### Added

- **A full training can be paused and resumed, also in another session.** Every full YOLO training now keeps `run_state.json` and `resume_point.pt` in `models/<workspace>/yolo_run/` (the copy of the checkpoint is made after every saved epoch) and records how it ended: *paused* (**Pause (continue later)** in the progress window, or the new **Pause after (hours)** setting, which stops after the last epoch that fits in a Kaggle session), *cut off* (the server stopped, the session ended, the power went), *failed*, or ended on purpose (*Finish early*, **Stop now**, all epochs run). Only the first three can go on: the Train window then shows a **Resume** card (ticked by default; the only settings are the batch size and the session limit) and goes on from the saved epoch with the same optimizer and learning-rate schedule, the same settings and the same validation and test pictures (their file names are in `run_state.json`; every other picture trains). The state also keeps the number of labelled pictures and annotations: when the dataset has a different count Resume is refused ("the dataset is not the one this run was trained with") even though the model is there. A new training asks before it deletes a saved run.
- **Carry a run to another session.** **Download checkpoint** (Train window) and **Keep a copy on this computer** (Chrome / Edge: the page rewrites one file on your computer after every epoch while it stays open, so a Kaggle session that ends takes nothing with it) make a `.zip` holding a *model folder*: `jelibox-model.json` plus the files that belong in `models/<workspace>`. Upload that folder or `.zip` with **Add Workspace** (together with the dataset, or alone into a workspace that exists): Jelibox recognises the marker, does not read it as a dataset and puts the files in `models/<workspace>`, then Resume is offered. A new workspace takes its classes from the folder when none are typed. The desktop installs such a folder too; resuming is in the web version's Train window.

### Fixed

- **A training started by the web server could be ended by the server itself.** On Linux the operating system ends a child process when the *thread* that started it ends, and a web server's worker threads come and go; the training is now started by one thread that lives as long as the server. (This is also why 8 tests of the web training had been failing on some machines.)

## [1.5.0] - 2026-11-25

### Added

- **Add Workspace opens archives.** `.zip`, `.rar` and `.7z` files found anywhere in the folder (desktop and web) are unpacked and read together with the loose files, so annotations in `annotations.rar` and pictures in `fire.part1.rar`, `fire.part2.rar` ... become one dataset. Split archives are recognised by their names (`name.part1.rar`, `name.rar` + `name.r00`, `name.7z.001`); a missing part is named in the message, a password-protected or damaged archive is reported, and archives inside archives are opened too (three levels). On the desktop the unpacked copy lives in `temp/archives/` until the window closes and the chosen folder is never touched; on the web the uploaded archive files are unpacked in the upload's staging folder and then deleted. The web upload picker accepts the new archive types. `requirements.txt` gains `py7zz`, a Python package that brings the 7-Zip program inside Jelibox's own environment (no system install, no administrator rights): run the installer again to get it.

### Changed

- **The Server resources panel shows every GPU.** With several GPUs (the two T4s of a Kaggle notebook) the GPU usage tile shows their average load and the GPU temperature tile the hottest one; the line under each names every GPU. It used to show the first GPU only, which looked like the second one was idle.

## [1.4.0] - 2026-11-25

### Changed

- **Training uses every GPU, with mixed precision.** Full YOLO training now runs on all the NVIDIA GPUs PyTorch can see (for example the two T4s of a Kaggle notebook) instead of only the first, and mixed precision (AMP) is on whenever a GPU is used (it was always off), which is faster and needs less GPU memory. With several GPUs the batch is rounded down to a multiple of their number so each gets the same share, the table still shows one row per epoch, and **Finish early** takes effect at the end of the running epoch. **Stop now** ends all the GPU workers (on Linux too). One GPU or the CPU: nothing changes except AMP. `requirements.txt` gains `cloudpickle`; run the installer again to get it (Ultralytics would otherwise install it at the first multi-GPU run).

## [1.3.0] - 2026-11-25

### Changed

- **The website says it is the official one.** The page at jelibox.github.io now carries "Official Jelibox Website" (title, top bar, footer) and names the only official download, `github.com/Jelibox/Jelibox-client`; the web app's sign-in page names it too. A copy of Jelibox from anywhere else is not ours.

### Added

- **Export Model can give you the trained `.pt` file itself.** A new first format, **PyTorch (.pt)**, in the app and in the web: no conversion, the model of the workspace is copied as `<workspace>.pt` (in the web your browser downloads it). Handy when Jelibox runs on a remote server such as a Kaggle notebook and the model has to come back to your computer.

## [1.2.0] - 2026-11-17

### Changed

- **The picture list can be limited to one class.** A **Class** box under the search field (app and web) lists only the pictures that have an object of that class, for example every picture with "person". It combines with the text search.
- A class name can now be up to 32 characters long (was 16), in the app and in the web.

## [1.1.1] - 2026-11-01

### Fixed
- **YouTube downloads need a JavaScript runtime, and the installers now provide one.** Without it YouTube answered "Requested format is not available". `requirements.txt` now has `yt-dlp[default]` and the Deno team's `deno` pip package (about 40 MB, inside Jelibox's own environment: no system install, PATH untouched; Windows x64, macOS, Linux x86_64 / arm64). Run the installer again to get it. The error text now explains this case.
- **After an update the browser could keep running the old web page.** Scripts and styles of the web version are now checked for a newer copy on every load (a cheap "not modified" answer when nothing changed), so a new button shows up without a hard refresh.

## [1.1.0] - 2026-11-01

### Added
- **Stream in the web version.** The Stream button is back in the browser editor: run your trained model on a video you upload or on a YouTube link (the server downloads it, up to 720p) and watch the detections live, with FPS, frames, detections and a confidence slider that works while it plays. Videos are kept in `temp/stream` on the server; **Clear cache** deletes them, together with the junk in `temp/` (unfinished downloads, uploads and exports nobody picked up), after listing what it will delete. Only YouTube links are accepted, and one model job (Stream, Infer, Auto-annotate) runs at a time.

### Fixed
- **Desktop Stream: a YouTube link is downloaded first and played from the file.** OpenCV cannot open the direct address yt-dlp finds, so a YouTube link never started. If YouTube refuses the download, the page now says why (update yt-dlp, or use a video file) instead of doing nothing, and a video that cannot be opened shows a message instead of looping.
- **Web: Repeat copied the wrong picture.** Repeat now always copies the picture you just left, like the desktop. It used to remember only the last picture that was actually saved, so after an assistant run left a picture empty, going back to the previous picture and forward again repeated the empty one.

### Changed
- An update never leaves the web server switched off: if an update stops half way (for example a failed PyTorch download), the web server that was running is started again, on Linux and on Windows. A finished update restarts it with the new code, as before.

## [1.0.2] - 2026-10-29

### Fixed
- Releases 1.0.0 and 1.0.1 were never published because two tests failed on Ubuntu (the tests, not the app). 1.0.2 is the first release of the web version that the one-line installers can download.

## [1.0.1] - 2026-10-29

### Fixed
- The Linux installer now retries the PyTorch download (5 times, 60 s timeout, like Windows) and stops with a clear message when `download.pytorch.org` cannot be reached, instead of carrying on without PyTorch.

## [1.0.0] - 2026-10-29

### Added
- **Jelibox now also runs as a web app.** Install it on one computer and open `http://localhost:8420` (or `http://<server address>:8420` from another device on the network): sign in (`admin` / `admin` the first time, then your own password; the admin adds users) and the whole workflow is in the browser: workspaces (upload a dataset or pick a folder on the server), the annotation editor, all four Label Assistant modes, Train, Analyze, Export Dataset and Export Model (downloaded to your device). Open Folder, Move Jelibox and Stream stay desktop-only. See "Web version" in the README.
- **The web page shows the server's resources.** CPU use, RAM use, CPU temperature, GPU use, GPU temperature and storage (the drive Jelibox is on, the others in the tooltip), refreshed every 2 seconds with a small history chart. Windows and Linux; a value the computer cannot report shows "n/a".
- **A new sign-in page.** A brand panel next to the form, a Show / Hide password button and a light / dark switch; the "choose a new password" page matches.
- **Analyze Dataset works in the web version too.** Select a workspace, press Analyze: the same numbers and charts as the desktop window (objects per class, size histograms, width x height, shortest side per class, image resolutions, resize table), the resize simulation, the small object limit and **Remove these objects**.
- **The one-line installers ask: app + web, or the app only.** Asked again on every install and update. "App + web" installs the web server's packages and starts the web server for you: on Windows from your Startup folder every time you sign in (no administrator rights), on Linux as a systemd user service. "App only" removes an earlier web server. `tools/web_service.ps1` / `tools/web_service.sh` start, stop and remove it by hand.

### Fixed
- **The training table no longer shows one epoch too many.** With a recent Ultralytics, a run of 2 epochs listed "epoch 3 / 2": Ultralytics' final check of the best model reports its metrics through the same callback as an epoch, and Jelibox counted it. The last row, the "last epoch" scores and `epochs_run` now only come from real epochs.
- **SAM 2 Dynamic starts again with the newest ultralytics.** It stopped with "Input and output must have the same number of spatial dimensions ... [1, 1024, 1024] ... (256, 256)" when learning from the first reference image, because recent ultralytics versions hand SAM 2 its masks with one dimension too many. Jelibox now flattens them before use, so it works with older and newer versions.

## [0.4.15] - 2026-10-28

### Fixed
- **YOLO-World now shows the progress window too on first use.** Only SAM 2 Dynamic and LocateAnything did; with YOLO-World the window froze while the model (and CLIP) downloaded. It now asks before downloading and shows the same "Label Assistant" window until the model is loaded.
- **The Train window now says when it downloads the base model.** A stock model (yolov8m.pt, yolo11s.pt ...) that is not on the computer used to be fetched silently while the window looked stuck. Now it asks first, stores the file once in `models/_yolo_base/` (no longer in the Jelibox folder; an old copy there is still used), and shows "Downloading the base model ..." with a moving bar.

## [0.4.14] - 2026-10-19

### Fixed
- **The base model list of the training window is complete again.** Since the Train windows were unified it offered only 7 models; it now lists every stock model: YOLO26, YOLO12, YOLO11, YOLOv10 and YOLOv8 in sizes n, s, m, l, x, YOLOv9 (t, s, m, c, e) for boxes, and the -seg versions of YOLO26, YOLO11, YOLOv9 and YOLOv8 for polygons (Browse custom model still takes any .pt).

## [0.4.13] - 2026-10-17

### Fixed
- **A training no longer outlives Jelibox.** Going back to the workspace list, closing the window or closing Jelibox used to leave the training process running (the GPU memory stayed full) and let you start a second one in another workspace. Now the training process is tied to Jelibox by the operating system (a job object on Windows, a parent-death signal on Linux), so it ends with it however Jelibox ends, even after a crash. Leaving while a training runs asks first ("Stop the training and leave? The best model so far is kept") and installs the best model before closing. Only one training runs at a time: starting another one, even from another workspace window, says which workspace is training. If an older Jelibox left a worker behind, end the `python.exe` that is using the GPU in Task Manager once.

### Changed
- **The Train windows open at once, and nothing counts by itself any more.** The number of pictures of every workspace is written down (`configs/_stats.json`: pictures, labelled, pictures with nothing in them, boxes per class) and is only counted again when you press **Refresh**: in the workspace list (every workspace; the ones that are gone are forgotten) or in the Train window (that workspace, with a busy button, the window stays alive). Until a workspace is counted the window says so and training still starts, because the training run reads the real files itself when it starts (its "Step 1/3"), so a number that is out of date never changes what is trained. The folder list shows "not counted" for folders that were not counted yet.
- **The same training settings in every mode.** The Train button of YOLO-World, LocateAnything and the other modes now opens the same window as Custom Model's full training: base model (or Browse), Continue from the model trained here before, image size, epochs, batch, learning rate, **weight decay**, freeze, the Train / Valid / Test split with the background box, and Augmentation. Custom Model only adds the Head only choice. The defaults are the same everywhere (split 70 / 20 / 10), and Continue is ticked by default when a trained model exists. The old settings window (and its Remove Model button) is gone; the previous model is still kept as `modelAssistant.prev.pt` when a new one replaces it.

## [0.4.12] - 2026-10-16

### Fixed
- **Pictures with nothing in them are no longer thrown away when training.** A full YOLO training used only the pictures that have at least one box, so the "null" pictures you saved empty were not in the split at all and the model never learned what is NOT there (a workspace of 10,250 pictures trained on 7,821). They are now used as background pictures: a **Use the N pictures with nothing in them as background** box (on by default when there are some) in both Train windows, counted in the Train / Valid / Test split, split and augmented like the rest, and written with an empty label. Pictures that were never annotated (no label file) are still left out, because they may contain objects. The first time, the label cache is rebuilt once (it now also remembers which files are empty).

## [0.4.11] - 2026-10-15

### Fixed
- **The Train windows no longer freeze ("not responding") on big datasets.** Counting the labelled pictures meant opening every label file, which took about a minute for 10,000 pictures on a cold disk, and the plain Train window did it again at every click in the augmentation picker. The result is now remembered (a `.label_cache.json` next to the labels folder, checked by file size and date), counted once per window, and warmed up in the background a moment after the annotation window opens. The window itself also opens in about half a second instead of eight: the boxes-per-class numbers come from the same cache instead of re-reading every label (and no longer again at every split change), and the "no GPU" check, which has to load PyTorch, runs aside and shows its line when ready.

## [0.4.10] - 2026-10-15

### Added
- **The Train / Valid / Test split is also in the plain Train button** (YOLO-World and the other modes): its Training Configuration window has the same colour bar, a held-back test part scored at the end, and the "Mix the pictures before splitting" option. The default stays the old 70 / 30 with no test part.
- **Augment the validation (and test) pictures too.** The augmentation picker has an **Also augment** row with "the validation pictures" and "the test pictures" (off by default, because scores measured on real pictures are the honest ones). It works in the full YOLO training window, in the plain Train window and in Export Dataset; training is always augmented.

## [0.4.9] - 2026-10-15

### Added
- **Train / Valid / Test split in the full YOLO training window**, the same colour bar as Export Dataset (drag the two handles or type the percentages, a chip per split with its picture count). The test part is held back: training never sees it, and when the run ends the best model is scored on it once (mAP50 and mAP50-95 are shown in the window). The split is by position by default (first pictures train, then validation, then test, so near-duplicate video frames do not leak between them); **Mix the pictures before splitting** makes it random. The head-only training keeps its validation box.

### Changed
- **The training window now shows the data preparation.** Before the first epoch it says what it is doing (Step 1/3 reading the labels, 2/3 splitting, 3/3 copying the pictures and making the augmented copies), with a progress bar, the number of pictures done and the time left, then "Starting Ultralytics ..." while it checks the pictures. The bar switches to epochs when training starts.

## [0.4.8] - 2026-10-15

### Added
- **Export Dataset redesigned.** One scrolling window with numbered sections: format and destination, **Train / Valid / Test split** (draggable colour bar, a chip per split with its picture count and percentage), **Preprocessing** and **Augmentation**, and a footer that always says what will be written ("Export: Train 1530 · Valid 437 · Test 218", augmented copies included).
- **Preprocessing** in Export Dataset: **Auto-Orient** (on by default: the EXIF rotation tag is dropped and the picture saved upright) and **Resize** (**Stretch to** W x H, **Fit within** W x H keeping the shape, or **Fit with black edges** to an exact W x H). The boxes and polygons are recalculated with the same matrix, for YOLO, Pascal VOC and COCO, and for the augmented copies too. Your original pictures are never changed.
- **Visual augmentation picker.** Every augmentation is a tile with a preview made from a picture of your workspace; click one to open its settings window with the original next to examples that follow the slider: Flip, 90° Rotate, Rotation, Shear, Grayscale, Hue, Saturation, Brightness, Exposure, Contrast, Blur, Motion Blur, Noise, Cutout and JPEG compression. **Outputs per training image** and **Keep the original as one of them** say how many pictures each training image becomes (with the original dropped, only the augmented pictures are written). The preview picture is the first picture of the workspace until you choose another with **Choose preview picture...**; the choice is kept in the workspace config and falls back to the first picture when the file is gone.
- **Augmentation while training.** The full YOLO training window (Custom Model mode) and the Training Configuration window of the plain Train button have an **Augmentation** button with the same picker, so you can train on an augmented version of your data without exporting it first. The copies are made from the training pictures only (never the validation ones) in the run's scratch folder and removed afterwards. Flip, Rotation, Shear, Hue, Saturation and Brightness are greyed out there with a note that Ultralytics already does them while it trains.

### Changed
- Rotation and flips are separate settings, rotation takes any angle up to the limit you set, and the canvas grows instead of cropping.

## [0.4.7] - 2026-10-13

### Added
- **Video files in Add Workspace / Add Instance.** When the chosen folder contains videos (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.m4v`, `.wmv`, `.flv`, `.mpg`, `.mpeg`), a new **Skip frames** box appears (10 by default) with a plain explanation and a live estimate ("about 30 picture(s) from 1 video(s)"). Jelibox saves one frame, skips the next N - 1, and so on: with 10 every 10th frame becomes a JPEG picture next to the images (`<video>_f<frame>.jpg`, or `<prefix><number>` when a prefix is set), so a 30 fps video gives 3 pictures per second; 1 keeps every frame. The pictures start without annotations, the videos themselves are not copied, and a video that cannot be read is reported while the rest still imports. A folder with only videos is accepted.

### Changed
- The Add Workspace window scrolls when it is taller than the screen (a 12-inch laptop); Cancel and Create stay visible.

## [0.4.6] - 2026-10-11

### Added
- **Finish early** in the training window (the head training, the full YOLO training and the plain Train button): it stops the training in the middle of the epoch in progress but ends it properly. The epoch is validated and saved, then Ultralytics runs its usual final evaluation of the best model, and the result is installed as after a normal run. The old Stop button is now **Stop now**: it ends the process at once (the best model so far is still kept).

### Fixed
- The training window cut off its buttons (Stop, Close) once the epoch table was added; the window now follows the size of its content, and the table and log are shorter on a small screen.

### Changed
- **The Train button of YOLO-World and the other modes now shows its progress in a window**, not in a terminal. It is the same window as the Custom Model's full training: a table with one row per epoch (box / cls / dfl loss, precision, recall, mAP50, mAP50-95, time), the best epoch, a progress bar, the time left and Stop. It does not lock the annotation window, so you can keep annotating while it trains. The best model is saved as `modelAssistant.pt` (the old one as `modelAssistant.prev.pt`) and selected as My trained model; the images are copied only into a scratch folder for the run and removed afterwards. The settings dialog before it is unchanged.

## [0.4.5] - 2026-10-11

### Added
- **Full YOLO training in the Custom Model mode.** The Train window now starts with a choice: **Head only** (as before) or **Full YOLO training**, which trains every layer with Ultralytics like the Train button of the other modes, with base model, square image size, epochs, batch, learning rate, freeze and an option to continue from the model trained here. The window shows a **table with one row per epoch** (box / cls / dfl loss, precision, recall, mAP50, mAP50-95, time) and the best epoch, a progress bar, the time left and Stop; the head run gets the same table. The best model is saved as `modelAssistant.pt` (the old one as `modelAssistant.prev.pt`) and selected as My trained model for YOLO-World mode.

### Fixed
- The plain **Train** button (YOLO-World and the other modes) no longer fails on a computer without an NVIDIA GPU: it trains on the CPU when PyTorch has no GPU.

## [0.4.4] - 2026-10-10

### Changed
- Screenshots in the README and on the website are now taken in a demo workspace (neutral workspace and image names).

## [0.4.3] - 2026-10-10

### Changed
- Change annotate.jpg

## [0.4.2] - 2026-10-10

### Changed
- **README and website rewritten** around what Jelibox does today: the four auto-label modes, importing any dataset, the Analyze dashboard, and augmented export to any drive, with new screenshots of each, a one-line install at the top of the README, a release badge, and a social preview image for shared links. The old annotation screenshot is replaced by a current one.

## [0.4.1] - 2026-10-10

### Added
- **Small object limit** in the Analyze Dataset window: a box next to the resize controls sets the size under which an object counts as small (32 px by default, 1-1024). The warning strip, the charts, the Resize table and **Remove these objects** all follow it, and the number is remembered for next time.

## [0.4.0] - 2026-10-10

### Changed
- **Import Dataset is now part of Add Workspace** (the Import Dataset button is gone, which frees room in the header). **Add Workspace** and the **+** on a workspace scan the chosen folder like Import Dataset did - every subfolder, images plus Pascal VOC, YOLO or COCO annotations (or images only) - and show what was found (images, format, classes) before anything is copied. There is a new optional **Filename prefix** field. A new workspace gets the classes found in the annotations as a starting point (still editable; the order you type comes first). An existing workspace keeps its classes: annotations of any other class are **skipped**, with an amber warning in the window before you press the button and a count afterwards. YOLO labels are now written again with the workspace's class numbers instead of being copied with the source dataset's numbers.
- **Export Dataset: choose where to save.** A new **Save to** row (Browse... / Default) lets you export to any folder, e.g. an HDD, so finished datasets are archived there instead of on the SSD. Into a chosen folder every export becomes a new `<workspace>-v<N>` folder (N = highest existing `<workspace>-v<number>` there + 1, starting at v1), never replacing or deleting anything; the choice is remembered, and if that folder is gone (an unplugged drive) the default folder is used instead, with a note in the window. Jelibox checks that the folder is writable and has room for the images before it starts. Without a chosen folder nothing changes: `export dataset/<workspace>/` as before.

### Added
- **Analyze Dataset**: click a workspace in the picker (its name is highlighted) and press **Analyze** for a dashboard window with charts: objects per class, images per dataset, image resolutions, objects per image, width / height histograms, a width x height scatter and the shortest side per class. Everything is read from the VOC XML files, no image is opened. A warning strip (not a dialog) appears when objects have a side under 32 px. **Simulate** calculates the same numbers for a model input size (640 or your own, letterbox or stretch) without resizing any image, and a table compares 320 to 1280. Charts use matplotlib (zoom, pan, save as PNG, tooltips on hover). A progress bar shows while the annotations are read. The warning strip has a **Remove these objects** button: after a warning (it changes and deletes objects in the current dataset - back it up first) it removes the flagged objects, measured at the original or the simulated size, from the VOC XML files and rewrites their YOLO labels; images are never touched.

## [0.3.0] - 2026-10-10

### Added
- **SAM 2 Dynamic mode** (the fourth mode): Ultralytics' `SAM2DynamicInteractivePredictor`, a training-free SAM 2 that learns from the images you annotate. Every image you annotate and leave becomes a reference; **Infer** (or `G`) then finds the same classes in the new image, as boxes or polygons following the Mode button. In polygon mode it learns from your polygons and answers with polygons, in box mode it learns from your boxes and answers with boxes, and it is shown every object of a class in a reference at once (boxes are first turned into the object's silhouette by SAM 2 itself, so loose boxes do not teach the background) (an unmarked object would be remembered as "not the object" and skipped later). Each image is remembered **once** (one record per image, replaced whole whenever you leave it again), the newest N are used (default 6), annotations the assistant made and you have not touched are never learned from, and the SAM 2 model (75-224 MB) is downloaded once into `models/_sam2/`. Its Label Assistant window picks the model, image size, number of references and minimum score, and can load your already-labeled images as references. **Train** explains that nothing needs training in this mode.
- **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`, and header buttons) for boxes, polygons, ZeroFill, deleting, class changes, **Repeat** and **Infer**. The record is per image and clears when you change image; while a polygon is half drawn, Undo takes back its last point.
- **Dataset augmentation** in **Export Dataset** (YOLO, Pascal VOC and COCO): brightness, contrast, saturation, hue, blur, noise, grayscale, JPEG compression, horizontal/vertical flip and rotation. Every effect has its own chance and strength limit, originals are always kept, Train is always augmented (Valid and Test are opt-in), and an optional seed makes an export repeatable. Flips and rotations move the boxes and polygons with the picture; rotation grows the canvas instead of cropping.
- A line now follows the cursor from the last point while you draw a polygon (segmentation and ZeroFill).
- **Open Folder** button in the workspace picker: opens the folder Jelibox is installed in.
- The one-line installers now say what they found: a fresh install, an update (`Found Jelibox v0.2.0 ... updating to v0.3.0`) or "already up to date" (`JELIBOX_FORCE=1` reinstalls anyway).
- **Four modes on a front menu** in the workspace picker (changeable with its Mode button): **YOLO-World** (the original Jelibox), **LocateAnything**, **Custom Model** and **SAM 2 Dynamic**. The chosen mode also drives the Label Assistant window, `G` and the new **Annotate all** button.
- **LocateAnything mode**: NVIDIA LocateAnything-3B through HF Transformers (`transformers==4.57.6`, `huggingface_hub<1.0`). List categories (English or Chinese), map them to workspace classes, choose decoding (hybrid / fast / slow), device, image size and passes. The model downloads on first use (about 7.2 GB, asked first) into `models/_huggingface`, its code is pinned to a reviewed commit, free memory is checked before loading, and it is never loaded in the other modes.
- **Custom Model mode**: a frozen YOLO detector (COCO person, bottle, ... - the classes are a setting) plus a head you trained that gives each box your own class (behavior, brand, ...). Needs `ultralytics>=8.4.68`; the checkpoint is read with `weights_only=True`.
- **Auto-annotate all images** (**Infer** → Full dataset, or `G`) for every mode, including YOLO-World: runs over the whole dataset folder with a progress bar, ETA and Stop, can skip images that already have annotations, and merges into existing annotations like `G` does.
- **Train a custom head**: in the Custom Model mode the Train button trains the head on the workspace's labels (detector frozen, never changed) behind a progress window, with a position-based train/validation split, 384×640 / 50 epochs / batch 16 as defaults, and installs the result as `models/<workspace>/head_best.pt`, already selected in Label Assistant.
- The Label Assistant windows scroll when they are taller than the screen (Save and Cancel stay visible).
- **Browse custom model** in the original mode: use any Ultralytics model (e.g. a fine-tuned YOLOv8m) from any folder, with its class names mapped to workspace classes; the workspace's own `modelAssistant.pt` keeps working as before. The Custom head mode got the same button for its detector weights (and the head button is now **Browse head**).
- `requirements.txt`: one list of packages for all four modes, installed by both installers; only PyTorch is chosen separately.

### Changed
- **ZeroFill** is now applied to the image file when you leave the image, not at once: it shows on screen immediately and can be undone until then. Closing the app discards masks that were not applied yet.
- **Infer** opens a window where you choose **Single image** (default) or **Full dataset**; `G` runs whichever is chosen (it used to be `G` = one image, `Shift+G` = all). The **Annotate all** button is gone, and **Infer** now sits with Label Assistant, Train and the export buttons.
- The annotation header now shrinks in steps (tighter buttons, then icons with tooltips) so every button stays reachable down to a 12-inch screen.
- Visibility panel: the class check boxes are lined up on the left.
- The **Custom head** mode is now called **Custom Model**, with a plainer description (the name `custom_head` stays inside the config files).
- Installers: Jelibox's Python is now **only** its own private copy. The system-wide Python fallback (python.org installer with `PrependPath`, apt/dnf/pacman Python packages, the deadsnakes PPA) and `JELIBOX_PYTHON=system` are gone, so installing Jelibox can no longer replace or shadow the Python you already use.
- Installers make sure **uv** is installed (using uv's official installer only when it is missing) instead of downloading a private copy into `.uv/`. Python is installed with `--no-bin` and not registered with Windows, and every environment command uses the environment's `python` by path (never `activate`), so `PATH` is not changed for Python.
- Windows: the installer is no longer restarted as administrator. Only the Visual C++ runtime installer is elevated, and only when the runtime is missing. Manual install no longer says "Run as administrator".
- Linux: `sudo` is only asked for when OpenCV's system libraries (libGL, GLib) are missing, and then the installer installs them itself.
- README and website describe these permissions accurately.

### Added
- The installers ask whether the computer has a **discrete NVIDIA GPU** (suggesting what they detected) and install the matching PyTorch: the CUDA build for yes, the CPU-only build for no. `JELIBOX_GPU=nvidia|cpu` skips the question. Before, any machine with `nvidia-smi` got CUDA, and on Linux the CPU path pulled PyPI's CUDA wheel with its several GB of NVIDIA libraries; now it uses PyTorch's CPU index.
- `JELIBOX_VERSION=main` makes the one-line installers install the latest development version instead of the newest release.
- **Move Jelibox** button in the workspace picker: moves the whole install (data included) to `<chosen folder>/Jelibox`, creates a new virtual environment with the same packages, and removes the old venv and folder.
- The one-line installers (`install.ps1`, `install.sh`) now ask where to install: Enter for the default (`Jelibox` in your user folder), `B` to pick a folder in a window, or type a path. `JELIBOX_HOME` still skips the question, and an existing install in the old default location is still updated in place.
- Groundwork for team collaboration (hidden unless `JELIBOX_COLLAB=1` or `"collab_enabled": true` in `configs/_app.json`): a per-installation device ID, a list of servers you can add, edit and remove from a ⚙ Server button in the workspace picker, and a separate private file for access keys. Jelibox still makes no network connections.

## [0.2.0] - 2026-10-04

### Added
- One-line install: `irm .../install.ps1 | iex` (Windows) and `curl .../install.sh | bash` (Linux), no git needed. Re-running updates in place and keeps your data.
- Windows installer installs the Visual C++ runtime automatically when it is missing.

### Fixed
- Windows installer works from folders whose path contains spaces.

## [0.1.0] - 2026-10-04

### Added
- **Label Assistant** (`G`): choose YOLO-World (8 models, text prompts mapped to your workspace classes) or your own trained model; predictions are merged into existing boxes and skip anything that overlaps.
- Per-workspace `configs/<workspace>.json` holding classes and assistant settings; the old `<workspace>.txt` class files are migrated automatically.
- Screen guard: Jelibox refuses non-desktop displays with a clear message and maximizes on desktops.
- Light (default) and dark themes with a toggle that restarts the window and resumes on the same image.
- Themed Windows title bar, Jelibox window/taskbar icon with hand-tuned small sizes.
- CLIP is installed by both installers (needed by YOLO-World).
- One-command test suite: `python tests/run.py`.
- Release tooling: `tools/release.py`, CI workflow, and `RELEASING.md`.

### Changed
- Boxify is now **Jelibox**: new name, icon, installers (`jelibox_*_installation`), launchers, and Linux virtual environment folder (`jelibox/`).
- New design system: warm cream neutrals, a single indigo accent, red only for danger; calm class colors.
- Header regrouped: quick actions next to Prev/Next, configuration buttons on the right; buttons follow a primary / secondary / danger hierarchy.
- "Toggle Text" is now "Hide label text" / "Show label text".
- The Force indicator moved to the status bar next to the mode pill.
- Redesigned the public site (`index.html`) and the Streamlit demo page.
- License changed from MIT to Apache 2.0.
- Deleting a class also removes the YOLO-World target classes that pointed at it.

### Removed
- The redundant top-right mode and "Text: ON" badges.
- The neon "cyber terminal" look.

[Unreleased]: https://github.com/Jelibox/Jelibox-client/compare/v4.2.0...HEAD
[4.2.0]: https://github.com/Jelibox/Jelibox-client/compare/v4.1.1...v4.2.0
[4.1.1]: https://github.com/Jelibox/Jelibox-client/compare/v4.1.0...v4.1.1
[4.1.0]: https://github.com/Jelibox/Jelibox-client/compare/v4.0.0...v4.1.0
[4.0.0]: https://github.com/Jelibox/Jelibox-client/compare/v3.2.0...v4.0.0
[3.2.0]: https://github.com/Jelibox/Jelibox-client/compare/v3.1.0...v3.2.0
[3.1.0]: https://github.com/Jelibox/Jelibox-client/compare/v3.0.0...v3.1.0
[3.0.0]: https://github.com/Jelibox/Jelibox-client/compare/v2.2.0...v3.0.0
[2.2.0]: https://github.com/Jelibox/Jelibox-client/compare/v2.1.1...v2.2.0
[2.1.1]: https://github.com/Jelibox/Jelibox-client/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/Jelibox/Jelibox-client/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/Jelibox/Jelibox-client/compare/v1.9.0...v2.0.0
[1.9.0]: https://github.com/Jelibox/Jelibox-client/compare/v1.8.0...v1.9.0
[1.8.0]: https://github.com/Jelibox/Jelibox-client/compare/v1.7.1...v1.8.0
[1.7.1]: https://github.com/Jelibox/Jelibox-client/compare/v1.7.0...v1.7.1
[1.7.0]: https://github.com/Jelibox/Jelibox-client/compare/v1.6.1...v1.7.0
[1.6.1]: https://github.com/Jelibox/Jelibox-client/compare/v1.6.0...v1.6.1
[1.6.0]: https://github.com/Jelibox/Jelibox-client/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/Jelibox/Jelibox-client/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/Jelibox/Jelibox-client/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/Jelibox/Jelibox-client/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/Jelibox/Jelibox-client/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/Jelibox/Jelibox-client/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/Jelibox/Jelibox-client/compare/v1.0.2...v1.1.0
[1.0.2]: https://github.com/Jelibox/Jelibox-client/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/Jelibox/Jelibox-client/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.15...v1.0.0
[0.4.15]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.14...v0.4.15
[0.4.14]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.13...v0.4.14
[0.4.13]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.12...v0.4.13
[0.4.12]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.11...v0.4.12
[0.4.11]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.10...v0.4.11
[0.4.10]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.9...v0.4.10
[0.4.9]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.8...v0.4.9
[0.4.8]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.7...v0.4.8
[0.4.7]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.6...v0.4.7
[0.4.6]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.5...v0.4.6
[0.4.5]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.4...v0.4.5
[0.4.4]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/Jelibox/Jelibox-client/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/Jelibox/Jelibox-client/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Jelibox/Jelibox-client/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Jelibox/Jelibox-client/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Jelibox/Jelibox-client/releases/tag/v0.1.0
