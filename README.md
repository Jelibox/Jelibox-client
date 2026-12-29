# Jelibox

**Soft to use. Sharp on every object.**

Jelibox is a private, local annotation tool for object detection and segmentation datasets. Import what you already have, label it with four kinds of AI help, see what it really contains in a built-in dashboard, and export it augmented, all on your own computer with no account and no upload (the optional Claude chat is the one exception, see below). It is a **web app**: install it on one computer and annotate from any browser on your network (the earlier desktop window, built with Tkinter, has been removed).

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Latest release](https://img.shields.io/github/v/release/Jelibox/Jelibox-client)](https://github.com/Jelibox/Jelibox-client/releases/latest)
[![Platform: Windows](https://img.shields.io/badge/platform-Windows-lightgrey)](jelibox_windows_installation.bat)
[![Platform: Linux](https://img.shields.io/badge/platform-Linux-lightgrey)](jelibox_linux_installation.bash)

[Website](https://jelibox.github.io/Jelibox-client/) | [Install in one line](#install-in-one-line) | [Web version](#web-version) | [What's new](CHANGELOG.md)

![Jelibox annotation interface](assets/annotate.jpg)

## Install in one line

**Windows** - open **PowerShell** and paste:

```powershell
irm https://raw.githubusercontent.com/Jelibox/Jelibox-client/main/install.ps1 | iex
```

**Linux** - open a terminal and paste:

```bash
curl -fsSL https://raw.githubusercontent.com/Jelibox/Jelibox-client/main/install.sh | bash
```

It downloads the newest release and gives Jelibox its own private Python (via uv), so yours is never touched. It asks whether the web server should start by itself when you sign in (Windows) or when the computer boots (Linux). Run the same command later to update; your datasets and models are never touched. Options, what it changes on your system, and the manual install are in [Installation](#installation).

## Why Jelibox

- **Private.** Images, labels and models stay on your machine. There is no account to create and nothing to upload, unless you use the optional Claude chat (Claude Code then sends text and pictures to Anthropic).
- **Five auto-label modes.** Zero-shot prompts (YOLO-World, or the newer YOLOE with outlines), NVIDIA LocateAnything-3B, a small head you train for your own classes (Custom Model), or SAM 2 learning from your own labels with no training (SAM 2 Dynamic).
- **Any dataset in, any dataset out.** Import Pascal VOC, YOLO or COCO folders; export YOLO, Pascal VOC or COCO with augmentation, to any drive.
- **Understand it before you train.** A dashboard of class counts, object sizes and image resolutions, with a warning for objects that will be too small for your model, and a simulation of what resizing to 640 px (or any size) does to them.
- **In your browser.** Put Jelibox on a strong PC and annotate from a laptop or a phone-sized screen, with a built-in view of the server's CPU, RAM, GPU and disk.
- **Light on your computer.** The CPU is enough to start; an NVIDIA GPU makes the heavy modes fast. The page fits a 12-inch laptop screen.

## Highlights

### Four ways to auto-label

Pick a mode on the front menu (and change it any time with the **Mode** button), then press **G** to label the current image, or choose **Full dataset** in the Infer window to label every image. [Modes](#modes) lists what each one needs.

| Mode | In one line |
| --- | --- |
| **YOLO-World** | Describe it in words, or use any Ultralytics model of your own. The YOLO-World model (and CLIP) downloads once, after you confirm. |
| **YOLOE** | Like YOLO-World (describe it in words), newer, and its `-seg` models also give outlines. Downloads once, after you confirm. |
| **LocateAnything** | NVIDIA LocateAnything-3B labels a whole folder from a list of categories. |
| **Custom Model** | A detector finds the objects, a small model you train gives each one your own class. |
| **SAM 2 Dynamic** | No training: SAM 2 learns from every image you annotate. |

### Bring any dataset in, safely

**Add Workspace** scans a folder and all its subfolders for images plus Pascal VOC, YOLO or COCO annotations (or images alone) and shows what it found before it copies anything. An optional filename prefix renames images and labels in order. Video files (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, ...) in the folder add a **Skip frames** box (10 by default): Jelibox saves one frame, skips the next N - 1, and so on, so every 10th frame becomes a picture (a 30 fps video gives 3 pictures per second; use 1 to keep every frame). The pictures start without annotations and the videos are not copied. **Archives** (`.zip`, `.rar`, `.7z`) anywhere in the folder are unpacked first and read together with the loose files, so pictures and annotations may come in separate archives. A split archive (`fire.part1.rar` + `fire.part2.rar` ..., `fire.rar` + `fire.r00` ..., `fire.7z.001` ...) is opened from its first part as long as all the parts are in the folder; if one is missing Jelibox says which. Password-protected archives are not supported. The unpacked copy sits in `temp/archives/` until the window closes or, in the web version (also for **Folder on the server**), until the import ends (the folder you chose is never changed). If the annotations use a class your workspace does not have, you are warned first and those objects are skipped instead of being mixed in. **Reduce picture size** (web version, a checkbox in the dialog) re-saves the pictures at a lower JPEG quality while they are copied (85 by default; the picture size stays unless you also pick a longest side of 1920 / 1280 / 1024 / 800 / 640 px) - with the boxes and polygons scaled to match (Pascal VOC, YOLO and COCO); it is for a disk that is too small for the dataset as it is, and your original files are not changed. Archives are unpacked next to Jelibox's own files: set the environment variable `JELIBOX_UNPACK_DIR` before starting the web server to unpack them on another disk.

<img src="assets/add-workspace.png" alt="The Add Workspace window with a scan result and a class warning" width="380">

### Know your dataset before you train on it

Select a workspace and press **Analyze** for a dashboard of objects per class, size histograms, a width x height scatter and image resolutions. A warning strip appears when objects are smaller than a limit you set (32 px by default). **Simulate** shows what your smallest objects become when every image is resized to a model input size such as 640 px, by calculation only (no image is copied or resized), and a table compares 320 to 1280 so you can choose the input size that fits. **Remove these objects** deletes the tiny ones from the dataset after a warning to back it up first.

![The Analyze Dataset dashboard](assets/dashboard.png)

### Export augmented, and keep it where you want

**Split tags.** Every picture carries the tag **train**, **valid** or **test**, so the same picture lands in the same part in every training and every export (like Roboflow). The tags are saved in `annotations/splits/<workspace>.json` and are the same for every task of the workspace. **Add Workspace asks for the split** (a colour bar, 70 / 20 / 10 by default, and a Mix box): every picture that comes in gets its part right then, in order (the first pictures train, then valid, then test, so the near-duplicate frames of a video stay together) or mixed. Pictures that arrive with a split of their own (a Jelibox export, or train / valid / test folders) keep it. You can also tag by hand: the web annotation editor has a **Split tag** box above the classes (Train / Valid / Test; the lit button is the saved tag, click it again to take it off). The Train window shows the split the pictures have now and **trains on it**; a picture without a split (from an older version) trains. **Re-split** gives every picture of the workspace a new split at the shares you choose, in order or mixed (the old tags are replaced, it asks first). Export Dataset uses the tags too, and its shares only decide for pictures that have none.

**Export Dataset** writes YOLO, Pascal VOC or COCO with a train / valid / test split, and the folder gets a `jelibox_splits.json` saying which picture went where: **Add Workspace** reads it back (or, for a folder from another tool, the `train/`, `valid/` and `test/` folder names), so a dataset keeps its split when it moves to another Jelibox. **Preprocessing** (Auto-Orient, Resize) and a visual **augmentation** picker work like Roboflow's: every augmentation (flip, 90° rotate, rotation, shear, grayscale, hue, saturation, brightness, exposure, contrast, blur, motion blur, noise, cutout, JPEG) is a tile with a preview from your own pictures, and clicking it opens a settings window with examples. Boxes and polygons move together with the picture, you choose how many outputs each training image becomes, and a seed makes it repeatable. The same picker is in the full YOLO **Train** window (**Model > Train** in the editor), so you can train on an augmented version without exporting (the augmentations Ultralytics already does are greyed out there). **Save to** lets you export to any folder, for example an HDD, so finished datasets stay off your SSD: each export becomes a new `<workspace>-v<N>` folder and nothing is ever overwritten.

<img src="assets/export.png" alt="The Export Dataset window with the Save to folder and the augmentation options" width="420">

## Web version

The web version is the whole annotation workflow in a browser. Install Jelibox on one computer (the *server*, ideally the one with the GPU), then open it from that computer or from any device on the same network:

```text
http://localhost:8420                 on the server itself
http://<address of the server>:8420   from a laptop or phone on the same network
```

The installer prints the address; the page after sign-in also works on a phone-sized screen. The **Jelibox** shortcut on your Desktop (Windows) or in the Application Menu (Linux) starts the server if it is not running and opens the page.

![The Jelibox sign-in page](assets/web-login.png)

**Sign in.** The first time, the user is `admin` and the password is `admin`; the page makes you choose a new password straight away. The admin adds other people under **Users and roles** (the account menu: your name, top right) and gives them **roles per workspace** there (see [Roles and assignments](#roles-and-assignments)): an account sees only the workspaces it has a role in, and one without any role sees "no access yet". Passwords are stored as PBKDF2 hashes in `configs/_users.json`, the roles in `configs/_access.json`.

**What works.**

| Area | In the browser |
| --- | --- |
| Workspaces | Add Workspace by **uploading** a folder, files or an archive (`.zip`, `.rar`, `.7z`, split ones too) from your device, or by choosing a folder that is already **on the server** (Pascal VOC, YOLO, COCO, images only, videos with Skip frames); add to or delete a workspace or dataset |
| Annotate | Boxes and polygons, zoom and pan (zooming out stops at the size of a freshly opened picture), classes, undo / redo, Repeat, ZeroFill, all the keyboard shortcuts, autosave, and a warning (keep mine / take theirs) if two people change the same picture |
| Label Assistant | All four [modes](#modes), **Infer** on one picture or the whole dataset, Auto-annotate with a Stop button |
| Train | Full YOLO training (on every GPU of the server, with mixed precision; and the head in Custom Model mode) with the epoch table, **Finish early**, **Stop now** and **Pause (continue later)** (a paused, cut-off or failed run is offered for **Resume** the next time, also after uploading its checkpoint into another session). Training belongs to the server: it goes on when you close the tab, and you can open the window again to see it |
| Analyze | The dashboard, the resize simulation, the small-object limit and **Remove these objects** |
| Export | Export Dataset (split, preprocessing, the augmentation picker) and Export Model (the trained `.pt` file as it is, or ONNX, TorchScript and more). The result is **downloaded to your device** (a folder as a `.zip`); nothing is kept on the server |
| Stream | Runs your trained model on a **video you upload** or a **YouTube link** and shows the detections live, with FPS, frames and detections. The video is kept in the server's `temp/stream` folder; **Clear cache** deletes the videos and the junk (see below) |
| Server resources | CPU use, RAM use, CPU temperature, GPU use, GPU temperature and storage of the server, refreshed every 2 seconds |

![The workspace page of the web version with the server resources](assets/web-workspaces.png)

**Good to know.**

- One training and one model job (Infer, Auto-annotate, a model download, a Stream) run at a time on the server; the page says who is using it. A Stream stops when you close its window, and by itself when nobody has looked at it for 45 seconds.
- **Stream and YouTube.** The server downloads the video first (up to 720p, one file) and plays that file: only YouTube links are accepted, so the server cannot be pointed at other computers. If YouTube refuses the download (HTTP 403, or it wants proof that the server is not a robot) the window says so, and passes on what yt-dlp reports. YouTube needs a JavaScript runtime to hand out formats (yt-dlp says so: "No supported JavaScript runtime", or "Requested format is not available"). The installers put one into Jelibox's own environment: the Deno team's `deno` pip package (about 40 MB, on Windows x64, macOS and Linux x86_64 / arm64) plus `yt-dlp-ejs`; nothing is installed system-wide and PATH is not touched. If you installed Jelibox before this, run the installer again. Otherwise update yt-dlp (`python -m pip install -U yt-dlp`) or upload the video file instead. See the [yt-dlp EJS page](https://github.com/yt-dlp/yt-dlp/wiki/EJS).
- **Clear cache** (in the Stream window) deletes every video in `temp/stream` (not the one that is playing) and the junk in `temp/`: unfinished downloads there, uploads nobody imported (older than 24 hours), exports nobody downloaded (older than 6 hours) and `server.log.old`. It never touches your datasets, annotations, models, `server.log` or the training lock, and it waits while an upload or a download is running. It lists what it will delete and asks first.
- Heavy work (import, export, training, auto-annotate) runs on the server and shows progress; closing the tab does not stop it.
- **Browse** buttons pick files on the *server* (a `.pt` model has to be on the server already; there is no upload of models from your device).
- GPU temperature and use need an NVIDIA GPU (`nvidia-smi`) or, on Linux, an AMD GPU. CPU temperature depends on the computer: Linux reads the kernel's sensors, Windows reads the thermal-zone counter, and a computer that does not report one shows **n/a**.

**Network and security.** The page uses plain HTTP, like most tools on a home or office network, so use it on a network you trust and do not open the port to the internet. Sign-in uses a session cookie that scripts cannot read, wrong passwords are slowed down, and every change must carry a header that other websites cannot send. To make the server reachable from this computer only, set `"web_host": "127.0.0.1"` in `configs/_app.json` (or start it with `--host 127.0.0.1`); `"web_port"` changes the port (8420).

**Reaching it from another device.** The server must allow the port through its firewall. The installer only prints the command, it never changes your firewall:

- Windows (PowerShell as administrator, once): `New-NetFirewallRule -DisplayName 'Jelibox Web' -Direction Inbound -Protocol TCP -LocalPort 8420 -Profile Private -Action Allow`
- Ubuntu with ufw: `sudo ufw allow 8420/tcp`; with firewalld: `sudo firewall-cmd --permanent --add-port=8420/tcp && sudo firewall-cmd --reload`

**Starting and stopping.** Answering *Yes* to the installer's question (start the web server when you sign in / when the computer boots) sets this up, without administrator rights:

- **Windows:** a shortcut named **Jelibox Web** in your Startup folder (Settings > Apps > Startup lists it) starts the server hidden every time you **sign in** to Windows. It does not start at boot: after a restart somebody has to sign in once, or turn on automatic sign-in. Its output is in `temp\server.log`.
- **Linux:** a systemd *user* service, `jelibox-web.service`. To start at boot without anyone signing in, Jelibox turns on `loginctl enable-linger` for your user: first without `sudo`, and only if your system refuses it asks for one `sudo` (say no and the server simply runs while you are signed in). Its output: `journalctl --user -u jelibox-web`.
- By hand, from the Jelibox folder: `venv\Scripts\python utils\server.py` (Windows) or `jelibox/bin/python -u utils/server.py` (Linux).
- The service scripts also work on their own: `powershell -ExecutionPolicy Bypass -File tools\web_service.ps1 -Action status` (or `install`, `remove`, `start`, `stop`) on Windows, `bash tools/web_service.sh status` (same words) on Linux.

Answering *No* (the installer asks again at every install and update) adds no startup entry and removes the one of an earlier install in that folder; the web packages are installed either way and the Jelibox shortcut starts the server when you open it.

## Claude Code inside Jelibox

Ask Claude Code to do annotation work for you and check the result afterwards: "annotate every motorcycle in this workspace", "find the mistakes in my annotations", "label the unlabelled pictures". Claude Code is already an agent: it decides the steps itself (look at pictures, find suspicious boxes, run the detector, save, check its own work) and Jelibox only gives it the tools.

**No terminal, no API key.** The editor has a **Claude** button: a chat where you ask and watch it work. It runs the **Claude Code that is installed and signed in on the server**, with your own Claude subscription: install Claude Code on the computer where Jelibox runs and sign in once there (run `claude`). After that, any browser on your network can use the chat and nothing is set up on those computers. **Until Claude Code is installed and signed in on the server, the button is locked.** Type **/** in the chat for commands: `/compact` (summarize the conversation to free context; Claude Code also compacts long chats by itself), `/clear` (new chat), `/model` (sonnet, opus, haiku or default for this chat), `/artifacts`, `/usage`, `/help`. **How much of your Claude plan is used** shows next to the chat's context size, with `/usage` and in the **Claude Code** settings (percentage of the current limit and when it resets): Claude Code reports it only while it works, so it is the state of Claude's last answer, not live; a warning is said in the chat when the limit is near or reached. The chat shows how much context is in use, and chats are kept (also after a restart). Claude works in rounds of 60 steps and goes on by itself after each round, so a long job (for example a thousand pictures) runs on while you are away: until it is done, you press **Stop**, or 8 hours have passed since your message (an administrator sets the hours in **Claude Code** settings under Users and roles; 0 = stop after every round and wait for "continue"). Every round counts against the subscription. The Jelibox server must stay on: restarting or updating it stops the work, and you say "continue" afterwards.

Claude Code can **list datasets and pictures, read annotations, look at a picture, a crop or a contact sheet** (many pictures in one image, the cheapest way to look), run **find suspects** (duplicate boxes, two classes on one object, tiny or sliver boxes, size outliers: no pictures needed), and annotate with Jelibox's own detector (**auto-annotate** with YOLO-World text prompts or the workspace's trained model: precise boxes, pictures with nothing found are left alone) or box by box. It can never delete datasets, train, export, or change classes, tags, users or settings through Jelibox.

**Code and pages.** Claude can also write and run code to help (analysis, converting, charts) with `temp/claude-work` as its working folder, and make a self-contained HTML page (a chart, a report) that the chat offers to open in a sandboxed window (`temp/claude-work/artifacts`; the page can run scripts but cannot reach this site or the network). **This is real code execution on the server, for every manager of a workspace (and the administrator)**, as the user that runs Jelibox: the folder is where Claude works, not a wall. The administrator can switch it off under **Users and roles > Claude Code**; then Claude has only Jelibox's annotation tools.

**Nothing Claude annotates is final.** Every annotation Claude saves through Jelibox goes into a *run* (who, why, when). In the editor the **Claude** menu counts the pictures waiting for your check (its **Claude's runs** lists the runs), the picture list marks them, and a box above the split tag offers **Accept**, **Revert** (the old annotations come back) and **Next**. The review dialog accepts or reverts a whole run at once. A picture you edited after Claude is never reverted over your work, Claude cannot approve its own run, and its pictures do not teach SAM 2 until you accepted them. Claude is told to change annotations only this way and to do a small preview first, to look at its own result, and to say what it is unsure about; with code switched on that rule is an instruction, not a lock. The model download of YOLO-World still needs your yes.

**Privacy and quota.** Claude Code sends what you type and the pictures Claude looks at to Anthropic, the work counts against that subscription, and everyone signed in to this Jelibox can use the chat.

## All features

- Local annotation workflow with no required cloud account
- A workspace list for switching between datasets
- Bounding box annotation for object detection and polygon annotation for segmentation, with undo / redo (`Ctrl+Z` / `Ctrl+Y`)
- Five auto-label modes chosen on a front menu: **YOLO-World**, **YOLOE**, **LocateAnything**, **Custom Model** and **SAM 2 Dynamic** - see [Modes](#modes)
- AI-assisted annotation with the **Infer** button (or `G`): on the current image, or on **every image of the dataset at once**
- **Add Workspace** imports whole dataset folders (Pascal VOC, YOLO, COCO, images only, or video files cut into pictures with a **Skip frames** setting) with an optional filename prefix
- **Analyze**: dataset dashboard, small-object warning with an adjustable limit, resize simulation, and removal of tiny objects
- **Export Dataset** to YOLO, Pascal VOC or COCO with optional augmentation and a **Save to** folder of your choice
- Model training from the annotation workspace, reading images straight from `datasetsInput/` (no duplicate copies)
- NVIDIA CUDA and CPU workflows, depending on the installed PyTorch build
- Class management, visibility toggles, image search, zoom, and multi-selection
- Repeat annotations from the previous image
- ZeroFill masking for removing sensitive image regions locally
- Light and dark themes
- Live video inference: the built-in **Stream** window (uploaded video or YouTube link)
- **Web version**: the same workflow in a browser, from any device on your network, with sign-in, users, downloads and a server resource monitor - see [Web version](#web-version)

## Modes

Every task has its own mode: the first time you open a task the mode of 2.x (or YOLO-World) is used, and the **Mode** button of the workspace list changes it for that task. In every mode, **Label Assistant** opens that mode's settings, **Infer** opens the *Infer window*, where you choose **Single image** (the default) or **Full dataset**, and `G` runs the label assistant with that choice. New annotations are always *merged* into what is already on an image: an existing annotation wins over an overlapping prediction, and running it twice never stacks duplicates. The full-dataset run has a Stop button, can skip images that are already labelled (default) and writes the label of every image it annotates.

| Mode | What it does | What it needs |
| --- | --- | --- |
| **YOLO-World** | The original Jelibox. Zero-shot: describe what to look for ("white horse") and map each phrase to one of your classes, or use your own model: the one you trained in the workspace, or **any Ultralytics model** (e.g. a fine-tuned YOLOv8m) chosen with **Browse custom model**. | YOLO-World downloads its model once (asks first). Your own model needs nothing. Runs on CPU. |
| **YOLOE** | Ultralytics' YOLOE (`yoloe-11s/m/l-seg`). Zero-shot like YOLO-World: list what to look for, map each phrase to one of your classes. In polygon mode it also returns the outline of every object, in box mode only the boxes. | The model (30-100 MB) and its text encoder (about 600 MB) download once into `models/_yoloe`, after you confirm. Works on a CPU. |
| **LocateAnything** | [nvidia/LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B) through HF Transformers. List categories (English or Chinese), map them to your classes, and it labels the whole folder in one pass. Settings: decoding (`hybrid` best recall / `fast` / `slow`), device, image size, passes. | About 7.2 GB download on first use (Jelibox asks first), about 9 GB of free RAM and, on a GPU, 8 GB of VRAM. 64-bit Windows or x86-64 Linux. |
| **Custom Model** | Teach Jelibox your own labels. It finds the objects (people, bottles, ...), then a small model that you train gives every one of them **your** class: sleeping / working, or Coca-Cola / Fanta / Sprite. | Train it once with **Model > Train** in the editor on images you already labeled (this makes `head_best.pt`), and the ultralytics version below. |
| **SAM 2 Dynamic** | No training. Annotate a few images and SAM 2 (through Ultralytics' `SAM2DynamicInteractivePredictor`) learns from every one of them, so it finds the same objects in the next image. | A SAM 2 model, downloaded once (75-224 MB). A GPU makes it fast; on a CPU it takes a few seconds per image. |

**Your own YOLO model (YOLO-World mode).** In Label Assistant choose *My trained model* and click **Browse custom model** to pick any Ultralytics `.pt` (detect or segment). Jelibox reads the model's class names and maps each one to a workspace class: same-name classes map by themselves, you choose the rest, and unmapped classes are skipped - so the model's class order does not have to match your workspace. The file stays where it is. Without Browse, the model you trained in the workspace (`models/<workspace>/modelAssistant.pt`) is used and its classes are matched by position in your class list, as before.

**LocateAnything details.** The model is downloaded to `models/_huggingface/` (inside the Jelibox folder; set `HF_HOME` to use your own cache), is loaded only when you first use it, and its code is pinned to a fixed, reviewed commit because loading it runs Python from its repository. The 3B model is never loaded at start-up and never in the other modes. Jelibox checks free memory before loading and refuses with a message instead of freezing the computer.

**Custom Model details.** Pick the checkpoint with **Browse head** in Label Assistant (put it in `models/<workspace>/` or browse to it). **Browse custom model** next to *Detector weights* chooses your own fine-tuned detector instead of the stock one; its class names then replace the COCO names in *Detect these classes*. A detector chosen this way must be the one the head was trained on (same architecture and layers), because the head reads its features. It carries its class names, the detector it was trained on (downloaded to `models/_detectors/` if missing), the neck layers it reads and the image size. Choose which detector classes to relabel (names or numbers: `person`, `bottle, cup`, `0, 39`) and map each head class to a workspace class (same-name classes map by themselves; unmapped ones are skipped). Needs `ultralytics>=8.4.68`. The checkpoint is read with `torch.load(weights_only=True)`, so a file that would run code is refused. The head training script it was ported from is in [`TOBEADDED/custom_dual_heads`](TOBEADDED/custom_dual_heads/README.md); its label format (`class cx cy w h`, one row per box) is exactly Jelibox's YOLO label format.

**Training your own model (Train button).** In this mode **Train** offers two kinds of training, chosen at the top of its window: **Head only** (the default, described next) and **Full YOLO training**, which trains every layer of a YOLO model with Ultralytics like the plain Train button in the other modes (see below). **Head only** trains a head instead of a whole YOLO model. Label the boxes of the thing the detector finds (a person, a bottle) with your own classes (sleeping / working, Coca-Cola / Fanta), then press Train: choose the detector (a stock name such as `yolov8m.pt`, or **Browse custom model**), the image size, epochs and batch. The defaults are 384×640 (height × width, keeps a 16:9 picture's proportions, e.g. standing vs sitting), 50 epochs, batch 16, class weights on. The *taps* (the detector's neck layers the head reads) are filled in from the detector name: `15, 18, 21` for yolov8 / yolov9, `16, 19, 22` for yolo11 / yolo26 - check them for any other model. The last 20 % of the images (by file name) are held out to validate: the split is by position, not random, because video frames are near-duplicates and a random split would flatter the score. Training runs in its own process behind a progress window (a table row per epoch with loss, validation accuracy and macro-F1, time left, **Finish early** and **Stop now**). The detector is never changed (its weights are checked before and after). When it ends, the best head is saved as `models/<workspace>/head_best.pt` (an older one is kept as `head_best.prev.pt`) and selected in Label Assistant, so `G` and the full-dataset run use it right away. The run's job file, log (`train.log`) and last head live in `models/<workspace>/head_run/`. On a computer without an NVIDIA GPU it runs on the CPU, which takes minutes per epoch. The Label Assistant and Train windows scroll when they are taller than the screen (Save / Start stay visible).

**Full YOLO training.** Choose *Full YOLO training (every layer)* in the Train window when you want the whole model to learn your classes, not just a head. Pick a base model (a stock name such as `yolo11s.pt`, or `-seg` for a polygon workspace, or **Browse custom model**), the square image size (640 by default), epochs, batch size, learning rate and **Freeze first layers** (0 trains every layer, 10 keeps the backbone). **Continue from the model trained here before** starts from `models/<workspace>/modelAssistant.pt`. The same window then shows a table with one row per epoch (box, cls and dfl loss, precision, recall, mAP50, mAP50-95, time), the best epoch in green, a progress bar with the time left, and two buttons: **Finish early** stops the training in the middle of the epoch in progress but ends it properly (that epoch is validated and saved, then Ultralytics runs its usual final evaluation), and **Stop now** kills it at once (the best model so far is still kept). The images are copied into a scratch train/val tree for the run (the last 20 % by file name validate, as above) and the copy is removed at the end. The best model is saved as `models/<workspace>/modelAssistant.pt` (an older one is kept as `modelAssistant.prev.pt`) and selected as **My trained model**; it is a normal YOLO model, so use it in **YOLO-World** mode (press **Mode**, choose YOLO-World, then press `G`). The run folder and log (`train.log`) are `models/<workspace>/yolo_run/`. A full training is much slower than the head: use an NVIDIA GPU if you can (it falls back to the CPU, with a warning, when there is none).

**Pause, resume and carrying a run to another session (web).** A session that is limited in time, such as a 12 hour Kaggle notebook, does not have to end a long training. Every full training writes `run_state.json` and `resume_point.pt` into `models/<workspace>/yolo_run/` and records *how* it ended: paused, cut off or failed runs can go on, runs you ended on purpose (**Finish early**, **Stop now**) or that ran all their epochs cannot. **Pause (continue later)** finishes the epoch in progress, saves and stops; **Pause after (hours)** in the setup does that by itself after the last epoch that fits the time you give (for example 11.5). Next time the Train window shows a **Resume** card, ticked by default: it goes on from the saved epoch with the same optimizer, learning-rate schedule and settings, and the same validation and test pictures (their file names are saved; every other picture trains). It needs the same dataset: Jelibox saves the number of labelled pictures and annotations, and when it is different Resume is refused (start a new training instead; **Continue from the model trained here before** is the way to train on from a model with a changed dataset).

To go on in a new session, **Download checkpoint** (or **Keep a copy on this computer** in Chrome or Edge, which rewrites one file after every epoch so a session that ends suddenly loses at most one epoch) gives a `.zip`, a *model folder* with a marker file inside. In the new session upload the dataset and that `.zip` together with **Add Workspace**: Jelibox sees the marker, puts the files in `models/<workspace>` instead of reading them as pictures, and Resume appears. The checkpoint is about two to three times the size of the model. 

**SAM 2 Dynamic details.** Draw the boxes (or polygons) on one or two images and move to the next image (`A` / `D`); every image you leave becomes a *reference*. Press **Infer** (or `G`) on a new image and SAM 2 finds the same classes there, as boxes or polygons depending on the **Mode** button. Each image is remembered **once**: it is one record keyed by the image, replaced whole whenever you leave it again, so going back and forth never counts an annotation twice. The newest references are used (6 by default, up to 20), annotations that the assistant made and you have not touched are not learned from, and a deleted image is forgotten. **Label Assistant** picks the model (`sam2.1_t` tiny ... `sam2.1_l` large, downloaded once into `models/_sam2/`), the image size, the number of references and the minimum score, and **Learn from my labeled images** loads the newest images you already labeled as references. References live in memory for the session. What SAM 2 is told follows the **Mode** button: in **polygon** mode it learns from your polygons and answers with polygons; in **box** mode it learns from your boxes (a polygon counts through its bounding box) and answers with boxes. A box is first turned into the object's silhouette by SAM 2 itself, so a box that also takes in a bit of background (a trouser hem around a boot) does not teach that background. For each class it is shown *every* object of that class in the reference image at once, because SAM 2 remembers whatever you did not mark as "not the object" - mark all the workers, not just one. SAM 2 keeps one object slot per class, so several objects of one class come back as pieces of one mask, and each separate piece becomes its own annotation. **Model > Train** has nothing to train in this mode.

**One environment for all five modes.** [`requirements.txt`](requirements.txt) holds every package except PyTorch, with only the limits that matter: `ultralytics>=8.4.68`, `transformers==4.57.6` (must stay below 5) and `huggingface_hub>=0.34.0,<1.0` (the range transformers 4.57.6 accepts), plus `peft`, `lmdb` and `decord`, which the model's own code imports. PyTorch is not pinned: both the CUDA 12.1 build (torch 2.5.1) and the current CPU build were checked with these packages. No separate environment is needed.

## Requirements

### Linux

- Debian/Ubuntu/Mint, Fedora/RHEL/CentOS, or Arch/Manjaro
- Nothing to install first: Jelibox installs [uv](https://docs.astral.sh/uv/) if it is missing and uses it to download its own private Python 3.12 into its folder. Your own Python is never touched and nothing is put on your `PATH` for it
- `curl` or `wget` (to download uv) and internet access during installation
- System graphics libraries for OpenCV (`libgl1` + `libglib2.0-0` / `mesa-libGL` + `glib2` / `mesa` + `glib2`) - already present on normal desktops. **Only if they are missing, the installer asks for your `sudo` password to install them** (nothing else needs `sudo`)
- An NVIDIA driver and `nvidia-smi` for the CUDA PyTorch path

### Windows

- 64-bit Windows is recommended
- Nothing to install first: Jelibox installs [uv](https://docs.astral.sh/uv/) if it is missing and uses it to download its own private Python 3.12 into its folder. Your own Python is never touched, never registered with Windows and nothing is put on your `PATH` for it
- Microsoft Visual C++ Redistributable (included in [`VC_redist/`](VC_redist/)). **Only if it is missing, Windows asks for administrator permission** to install it - just that one installer is elevated, everything else runs as your normal user
- Internet access during installation

The application can run on CPU. NVIDIA GPU support requires a compatible NVIDIA driver and a PyTorch build with CUDA support.

## Installation

### Quick install (recommended)

One command, no `git` needed. It checks whether Jelibox is already installed in the default folder: if not, it installs the newest release fresh; if it is, it updates it automatically.

**Windows** - open **PowerShell** and paste:

```powershell
irm https://raw.githubusercontent.com/Jelibox/Jelibox-client/main/install.ps1 | iex
```

**Linux** - open a terminal and paste:

```bash
curl -fsSL https://raw.githubusercontent.com/Jelibox/Jelibox-client/main/install.sh | bash
```

What happens:

- The installer first asks where to install. Press **Enter** for the default - a `Jelibox` folder in your user folder, next to Downloads/Documents/Pictures (`%USERPROFILE%\Jelibox` on Windows, `~/jelibox` on Linux) - press **B** to pick a folder in a window (Linux needs `zenity` or `kdialog` for that), or type a path. A `Jelibox` folder is created inside the folder you choose. An existing install in the old default location (`%LOCALAPPDATA%\Jelibox` / `~/.local/share/jelibox`) is found and updated in place without asking.
- The normal installer then runs, in this order: it makes sure **uv** is installed (if not, it runs uv's official installer: `irm https://astral.sh/uv/install.ps1 | iex` on Windows, `curl -LsSf https://astral.sh/uv/install.sh | sh` on Linux), lets uv download Jelibox's **own private Python 3.12** into the install folder (`.python/`), creates the virtual environment (`venv/` on Windows, `jelibox/` on Linux) from it, installs the dependencies and adds shortcuts.
- **Web server question:** the installer asks whether the [web server](#web-version) should start by itself every time you sign in on Windows or boot on Linux: **1 Yes** or **2 No**. Press **Enter** to repeat your last answer (the first time: yes). The question is asked again at every install and update, so you can switch: *No* stops and removes the startup entry, *Yes* adds it and starts the server. The web packages (`requirements-web.txt`) are installed either way. `JELIBOX_WEB=yes` or `JELIBOX_WEB=no` skips the question.
- **GPU question:** before downloading anything the installer asks whether this computer has a **discrete NVIDIA graphics card**. It suggests the answer it detected; press **Enter** to accept, or answer `Y` / `N`. *Yes* installs the CUDA build of PyTorch (about 2.5 GB, needs the NVIDIA driver); *No* installs the much smaller CPU-only build (no CUDA packages). AMD and Intel graphics cannot use CUDA, so answer *No* for them. To skip the question set `JELIBOX_GPU=nvidia` or `JELIBOX_GPU=cpu` first. Windows on ARM and Linux ARM are not asked (no CUDA build). To change your mind later, run the installer again (`JELIBOX_FORCE=1` if it says you are up to date) and answer differently.
- **What touches your system:** with *Yes* to the web server question, also one small startup entry for the web server: on Windows a shortcut in your Startup folder, on Linux a systemd user unit in `~/.config/systemd/user/` (plus `loginctl enable-linger`, see [Web version](#web-version)). Nothing else, and no firewall change. Besides that, only uv, installed for your user (`~/.local/bin` or `%USERPROFILE%\.local\bin`; uv's installer adds that folder to your `PATH`, and only that folder - it is not Python). Jelibox's Python is never installed system-wide, never added to `PATH`, never registered with Windows (`py -3.12` does not see it) and is only used by Jelibox, which runs it by its full path. The Python you already use is left alone.
- **Administrator rights:** Windows needs none, except to install the Visual C++ runtime when it is missing (just that installer asks for permission). Linux needs no `sudo`, except to install the OpenCV system libraries (`libGL`, GLib) when they are missing, and, with *Yes* to the web server question, one `sudo loginctl enable-linger` if your system does not let you turn it on yourself (the web server then also starts at boot; say no and it runs while you are signed in).
- **No uv access?** If the installer cannot download uv, install it yourself from <https://docs.astral.sh/uv/> (or set `JELIBOX_UV` to an existing `uv` executable) and run the installer again.
- **Updating:** run the same command again. It reports what it found (`Found Jelibox v0.1.0 ... updating to v0.2.0`), stops the web server first if one is running, updates in place (the server is started again with the new version, and also when the update stops half way, so an update never leaves it switched off), and never touches your datasets, models or configs. If you are already on the newest version it says so and stops (`JELIBOX_FORCE=1` reinstalls anyway). A folder that is a `git` checkout is left alone - use `git pull` there.
- **A specific version:** set `JELIBOX_VERSION` first, for example `$env:JELIBOX_VERSION="v0.1.0"` (PowerShell) or `JELIBOX_VERSION=v0.1.0 curl ... | bash`. Use `main` for the latest development version (changes not in a release yet). Other options: `JELIBOX_GPU` (`nvidia` or `cpu`, skips the GPU question), `JELIBOX_WEB` (`yes` or `no`, skips the web server question), `JELIBOX_HOME` (install location), `JELIBOX_NO_INSTALL=1` (download and unpack only) and `JELIBOX_FORCE=1` (reinstall even if current). If `uv` is already on your machine it is reused.
- **Want to read it before running it?** That is a good habit. The scripts are short: [`install.ps1`](install.ps1) and [`install.sh`](install.sh).
- **Uninstall:** if you installed the web version, first run the installer again and answer *No* to the web server question (or run `tools\web_service.ps1 -Action remove` / `bash tools/web_service.sh remove`) so the startup entry goes too. Then delete the install folder above, plus the Jelibox shortcuts (Desktop / application menu). The private Python lives inside that folder. The only thing left is uv, which you can keep for your own projects or remove as described at <https://docs.astral.sh/uv/>.

### Manual install (with git)

The steps below do the same thing by hand.

#### Linux

1. Install git (if you haven't install git)
```bash
sudo apt install git
```
2. Clone this repository
```bash
git clone https://github.com/Jelibox/Jelibox-client.git 
```
3. Add access to linux installation script
```bash
chmod +x jelibox_linux_installation.bash
```
4. Run Jelibox installation script
```bash
./jelibox_linux_installation.bash
```

The installer needs no `sudo` unless the OpenCV system libraries are missing (it then asks for your password at that step). It installs uv if needed, downloads Jelibox's private Python into `.python/`, creates the `jelibox/` virtual environment, installs dependencies, and creates a launcher (Application Menu and Desktop) that opens Jelibox in your browser.

#### Windows

1. Double-click [`jelibox_windows_installation.bat`](jelibox_windows_installation.bat). Do not run it as administrator: it asks Windows for permission itself, only to install the Visual C++ runtime, and only when it is missing.
2. Follow the installer prompts.
3. Open the generated `Jelibox.lnk` shortcut: it starts the web server if needed and opens Jelibox in your browser. The installer asks whether the web server should also start by itself at sign-in.

The Windows installer detects an NVIDIA GPU through `nvidia-smi` (with Windows device information as a fallback) only to suggest an answer; it then asks you whether this computer has a discrete NVIDIA GPU and installs the matching PyTorch build. GPU detection does not guarantee that the installed PyTorch package has CUDA enabled. The Linux installer asks the same question.

## Running Jelibox Manually

The web server, from the Jelibox folder: `venv\Scripts\python utils\server.py` (Windows) or `jelibox/bin/python -u utils/server.py` (Linux); then open <http://localhost:8420>. Options: `--port 9000`, `--host 127.0.0.1` (this computer only).

Use the environment's `python` by its path as shown (the shortcuts do the same) instead of activating it, so your own Python stays the one on `PATH`. The `python` commands in the troubleshooting section below mean this interpreter.

## Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `A` / `Left Arrow` | Previous image |
| `D` / `Right Arrow` | Next image |
| `Delete` | Delete the current image |
| `M` | Toggle bounding box and polygon mode |
| `B` | Force a new bounding box |
| `G` | Run the Label Assistant (Infer): on the current image or on the whole dataset, as chosen in the Infer window |
| `T` | Open the training workflow |
| `S` | Change the selected annotation class |
| `R` | Delete the selected annotation |
| `E` | Repeat annotations from the previous image |
| `Esc` | Cancel the current operation or exit |

In polygon mode, click to add points, double-click or press `Enter` to finish, and right-click a point to delete it.

## Tasks

After you sign in, Jelibox asks **what you want to annotate**: **Object Detection** (boxes), **Object Segmentation** (outlines), **Image Classification** (one class for the whole picture) and **Pose** (points on every object, such as the joints of a person). Everything you see then belongs to that task: the workspaces, the editor, the Label Assistant mode, Train, Export Dataset and Analyze. The colour of the task follows you in the header, and the task button there takes you back to the choice.

One workspace can hold several tasks. Its pictures stay in one place and are never copied; every task keeps its own annotations, classes and trained model, so a detection export never mixes with a segmentation one. The workspace list is split in two: on top the workspaces of the task you chose, below the others (other tasks, or not yet in a task). **Copy here** on one of those adds the task to it: no picture is copied, and its annotations come along where that makes sense (outlines become boxes for Object Detection, boxes become 4-point polygons for Object Segmentation). In Object Detection the editor draws boxes only; in Object Segmentation a box you draw is kept as a 4-point polygon.

**Image Classification.** Press `1`-`9` (or click a class) to give the open picture its class: it is saved and the next picture opens; `0` takes the class off. Add Workspace takes the class from the folder a picture is in (`cat/a.jpg`, `train/dog/b.jpg`: the YOLO-cls / ImageNet layout, train / valid / test folders give the split). Export Dataset writes a folder per class or a CSV, Train trains a `-cls` model (yolo11, yolo26, YOLOv8; Ultralytics augments it itself) and shows top-1 / top-5 accuracy, and once one is trained **Infer** and **Auto-annotate** classify pictures with it (or with any `-cls` model you browse to, its classes mapped by name) when it is sure enough. Analyze counts the pictures per class.

**Pose.** Every object is a box with its keypoints. Draw a box and click its points in the order the KEYPOINTS list shows (Shift+click puts a point that is there but hidden, `N` skips one that is not in the picture, `Esc` stops); drag a point to move it, right-click it to make it hidden and again to remove it, and `K` places the missing points of the selected box. **Skeleton** in the editor names the points, the lines drawn between them and the mirror pairs (left / right) a flip swaps; a new Pose task starts with the 17 points of a person (COCO). One skeleton serves every class of the workspace; points can be renamed or added at the end at any time, fewer points only while nothing is saved. Add Workspace reads YOLO pose labels (with the `data.yaml` that gives `kpt_shape`, `flip_idx` and the point names) and COCO keypoints, and a workspace without saved objects takes the dataset's skeleton. Export Dataset writes YOLO pose (`kpt_shape` and `flip_idx` in `data.yml`) or COCO keypoints, and a mirrored augmented copy swaps left and right points. Train trains a `-pose` model (yolo11, yolo26, YOLOv8) and shows the box and the keypoint mAP; **Infer** and **Auto-annotate** then add boxes with their points (or use any `-pose` model with as many points as the skeleton, such as `yolo11n-pose.pt` for people). **Copy here** from Pose to Object Detection keeps the boxes.

**Updating from 2.x.** The first start of 3.0 moves the annotations to the new folders by itself: a workspace with boxes becomes Object Detection, one with polygons Object Segmentation, one with both gets both (nothing is lost). Split tags, Claude's runs and trained models move along. Every object is counted before and after; only when the numbers match are `vocdataset/` and `YOLOdataset/` zipped to `backup/annotations-v2.zip` and deleted, otherwise they are left as they are and the server log says why.

## Roles and assignments

Roles work like Discord roles: the administrator (the `admin` account and any account made an administrator) gives an account one or more roles **per workspace** under **Users and roles > Roles** (the account menu), and its rights add up. The administrator needs no role and may do everything, and is the only one who makes accounts, new workspaces and deletes workspaces.

| | Annotator | Reviewer | Manager |
|---|---|---|---|
| Pictures in the editor | only those assigned to them | all | all |
| Annotate | their own, while to do or rejected | corrections while reviewing | everything |
| Submit for review / approve or reject | submit | approve, reject with a note | approve, reject |
| Assignments, classes, import, delete pictures, Train, Export, Analyze, Auto-annotate, Stream, Claude | - | - | yes |

Every rule is checked by the server on every call; the page only hides what a role cannot use.

**Assignments.** A manager selects a workspace and presses **Assignments**: choose an annotator, how many pictures and a deadline (and a note). The pictures are taken in order from those of the task that have no label and are in no other assignment. The list shows each assignment's progress and time left; one past its deadline turns red (nothing is locked), and the manager can **Extend** it, **Move** the pictures not done yet to another annotator, or **Cancel** it (its pictures are free again, what was saved stays). An annotator sees **My assignments** on the workspace page (rejected work first); the editor shows only their pictures, and **Submit for review** sends the ones they saved. A submitted picture is read-only for them.

**Review.** A reviewer or manager presses **To review (N)** in the editor: only the submitted pictures are listed, with who made them. Fix small things yourself and **Approve** (`Y`), or **Reject** with a note: the picture goes back to its annotator, marked ✗ with your note. Every save, submit, approve and reject is written to `annotations/log/<workspace>/<task>.jsonl`, and the **Team** part of the Assignments window shows per account the pictures saved, submitted, approved and rejected, the hours worked (time between saves; a pause over 10 minutes is left out) and pictures per hour.

**Updating to 4.0.** Accounts that are not administrators have **no role** after the update, so they see no workspace until the administrator gives them roles.

## Workspace Structure

Jelibox keeps data, annotations, and models separated by workspace and task. Images are
never copied - every task reads them straight from `datasetsInput/`:

```text
datasetsInput/<workspace>-<index>/        Input images for annotation (shared by all tasks of the workspace)
annotations/<task>/<workspace>/           YOLO .txt labels of one task (keyed by image filename)
annotations/splits/<workspace>.json       Split tags: the train / valid / test part of each picture, for every task
annotations/runs/<task>/<workspace>/      What Claude wrote, for review (see Claude)
models/<workspace>/<task>/                Trained YOLO models of a task (and your head checkpoints)
models/<workspace>/<task>/head_run/       Head training job, log and last head
models/_huggingface/                      LocateAnything-3B download (shared by all workspaces)
models/_detectors/                        Detector weights fetched for the Custom Model mode
configs/<workspace>.json                  The tasks of the workspace: classes and Label Assistant settings of each
configs/_users.json                       Web version: accounts (password hashes)
configs/_access.json                      Roles per workspace (see Roles and assignments)
annotations/assignments/<workspace>.json  Assignments: annotator, deadline, the status of every picture
annotations/log/<workspace>/<task>.jsonl  Activity log: saves, submits, approvals, rejections
backup/annotations-v2.zip                 The 2.x annotation folders, after the 3.0 update moved them
temp/downloads/                           Web version: exports waiting to be downloaded (removed after a few hours)
temp/stream/                              Videos uploaded or downloaded for Stream (Clear cache empties it)
```

`<task>` is `detection`, `segmentation`, `pose` or `classification`. A label holds one line per object in YOLO format (detection:
`class cx cy w h`; segmentation: `class x1 y1 x2 y2 ...`; pose: `class cx cy w h` and `x y v` per keypoint, v 0 missing, 1 hidden, 2 visible;
classification: just `class`, the picture's class number); an empty label is a picture saved with nothing in it
(background), no label a picture not annotated yet.

Example workspace with both tasks:

```text
datasetsInput/cat-2/
annotations/detection/cat/
annotations/segmentation/cat/
models/cat/detection/
configs/cat.json
```

## Annotation Formats

Jelibox supports:

- Bounding boxes for YOLO object detection datasets
- Polygons for segmentation workflows
- YOLO labels per task in `annotations/<task>/<workspace>/`, paired with images from `datasetsInput/` at training/export time
- Exports to YOLO, Pascal VOC XML and COCO JSON
- COCO JSON YOLO exports with bounding boxes and polygon segmentations
- Importing Pascal VOC, YOLO and COCO datasets (any folder layout) through **Add Workspace**

## Exporting a Dataset

Use the **Export Dataset** action in the application to export YOLO, Pascal VOC, or COCO data with train, validation, and test splits.

The web version always downloads the export to your device as a `.zip`; nothing is saved on the server.

COCO exports use this structure:

```text
<workspace>/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── annotations/
	├── instances_train.json
	├── instances_val.json
	└── instances_test.json
```

Every exporter reads images from all indexed folders matching `datasetsInput/<workspace>-<index>/` and the labels of the task you are in (`annotations/<task>/<workspace>/`); VOC and COCO are written from them.

The standalone YOLOX conversion utility can be run with:

```bash
python exportTools/export2YOLOX.py
```

## GPU and PyTorch Troubleshooting

Check the NVIDIA driver first:

```bash
nvidia-smi
```

Then check whether the active Python environment can use CUDA:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

`nvidia-smi` detecting a GPU does not mean that PyTorch has CUDA enabled. The driver, PyTorch build, CUDA runtime, and GPU architecture must be compatible.

For training failures caused by limited memory, try a smaller image size, a smaller batch size, a smaller model, or a smaller dataset split.

## Screenshots

![Jelibox annotation interface](assets/annotate.jpg)

![The Analyze Dataset overview](assets/dashboard-overview.png)

## Contributing

Issues, documentation improvements, bug fixes, and feature contributions are welcome.

```bash
git clone https://github.com/Jelibox/Jelibox-client.git
cd Jelibox-client
git checkout -b feature/your-feature-name
```

Before opening a pull request, test the installer or application flow affected by your change and describe the platform used.

## Testing

One command checks everything (no data of yours is touched - tests run in a temp workspace):

```bash
python tests/run.py            # repo hygiene + unit + integration + GUI
python tests/run.py --fast     # skip the GUI group (works without a display)
python tests/run.py --only unit,repo
python tests/run.py -k assistant -v
```

The web tests need `starlette` and `httpx` (installed with the web version) and are skipped without them.

Run it with the project's virtual environment (`venv\Scripts\python` on Windows, `jelibox/bin/python` on Linux). It uses only the standard `unittest` module, so there is nothing extra to install.

## License

Jelibox is released under the [Apache License 2.0](LICENSE).
