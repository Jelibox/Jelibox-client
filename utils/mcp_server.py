#!/usr/bin/env python3
"""
Jelibox's tools for Claude Code: an MCP server (stdio) that lets Claude look at a dataset and annotate it through the
Jelibox web server's /api/agent routes. Standard library only. The web server starts it by itself for the chat
(utils/web/chat_agent.py, with JELIBOX_URL and a short-lived JELIBOX_TOKEN); there is nothing to set up by hand.

Everything Claude writes goes into a RUN that a person reviews afterwards in the editor, and can take back.
"""
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

PROTOCOL = "2024-11-05"
NAME = "jelibox"

INSTRUCTIONS = """You are annotating a dataset in Jelibox for a person who will review your work afterwards.

How to work:
1. list_datasets first. Coordinates are ORIGINAL picture pixels: [x1, y1, x2, y2, class]. Classes are fixed; never invent one.
2. Looking costs tokens. Use contact_sheet (many pictures in one image) and find_suspects before opening single pictures, and look() with a crop for a detail.
3. All writing happens inside a run: start_run once per request, write only through save_annotations / auto_annotate, and call finish_run with an honest summary.
4. Prefer auto_annotate (a real detector: precise boxes) over drawing boxes by hand, then CHECK its result with contact_sheet and fix or remove what is wrong. Hand-drawn boxes from a model's eye are rough: say so.
5. Before a big run, do a PREVIEW of about 20 pictures (auto_annotate with limit), show the person what you did and ask before you run on the rest.
6. A person reviews every run afterwards (accept or revert). Say what you are unsure about, and which pictures to check first. Never say the work is verified: only the person can do that.
7. Pictures a person edited after your write are never overwritten; if save_annotations answers with a conflict, leave that picture.
8. Spend tokens only where your eyes are needed. To CHANGE boxes send decisions, not boxes: edit_boxes (operations such as grow_up with a factor, set_class, delete) or, for hundreds of pictures, write the decisions to a JSON file with a script and call apply_edits_file. Use save_annotations only for a picture you redraw completely.
9. Do not judge everything by eye. Let find_suspects, a script over get_annotations, or a small model sort the pictures first; look only at the doubtful ones (ordered by doubt), and look at similar neighbours (video frames, the same parked object) once, then share the decision. Where a geometric rule is clear, apply the rule without looking.
10. To remove pictures (duplicates) use find_duplicates, keep one of each group, and call delete_images with a reason. It only PROPOSES: the person's Accept deletes. Never delete by script or by hand.
11. Keep a long job in sessions of about 300 pictures: write what is done and the rules you decided into a checkpoint file in your working folder, so a new session can continue from it."""

TOOLS = [
    {"name": "list_datasets", "description": "The datasets this token may use, with picture counts, how many are annotated and the classes.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "list_images", "description": "Picture names of a dataset (sorted), optionally only the annotated or unannotated ones.",
     "inputSchema": {"type": "object", "required": ["dataset"], "properties": {
         "dataset": {"type": "string", "description": "e.g. person-1"},
         "filter": {"type": "string", "enum": ["all", "annotated", "unannotated"]},
         "offset": {"type": "integer"}, "limit": {"type": "integer", "description": "at most 2000"},
         "classes": {"type": "array", "items": {"type": "string"}, "description": "only pictures with a box of one of these classes"},
         "min_boxes": {"type": "integer"}, "max_boxes": {"type": "integer"},
         "min_side": {"type": "integer", "description": "longest side in pixels"}, "max_side": {"type": "integer"}}}},
    {"name": "get_annotations", "description": "The saved boxes [x1,y1,x2,y2,class] and polygons of one picture, in original pixels, with the picture size.",
     "inputSchema": {"type": "object", "required": ["dataset", "name"], "properties": {"dataset": {"type": "string"}, "name": {"type": "string"}}}},
    {"name": "look", "description": "A picture (or a crop of it, in original pixels) as an image, with the saved annotations drawn and numbered.",
     "inputSchema": {"type": "object", "required": ["dataset", "name"], "properties": {
         "dataset": {"type": "string"}, "name": {"type": "string"}, "x1": {"type": "number"}, "y1": {"type": "number"},
         "x2": {"type": "number"}, "y2": {"type": "number"}, "max_side": {"type": "integer", "description": "64-2048, default 1024"},
         "boxes": {"type": "boolean", "description": "draw the annotations (default true)"}}}},
    {"name": "contact_sheet", "description": "Up to 36 pictures in ONE image with their annotations: the cheapest way to look at many.",
     "inputSchema": {"type": "object", "required": ["dataset", "names"], "properties": {
         "dataset": {"type": "string"}, "names": {"type": "array", "items": {"type": "string"}},
         "cols": {"type": "integer"}, "cell": {"type": "integer", "description": "pixels per picture, 96-512"}, "boxes": {"type": "boolean"}}}},
    {"name": "find_suspects", "description": "Boxes that look wrong from the annotations alone (no tokens spent on pictures): duplicate, class_conflict, tiny, sliver, size_outlier.",
     "inputSchema": {"type": "object", "required": ["dataset"], "properties": {
         "dataset": {"type": "string"}, "kinds": {"type": "array", "items": {"type": "string"}}, "limit": {"type": "integer"}}}},
    {"name": "get_workspace_config", "description": "What this dataset's workspace is set up to do: classes, mode and provider, the model auto_annotate would use, the default confidence and the YOLO-World prompts. Read it instead of guessing from auto_annotate's behaviour.",
     "inputSchema": {"type": "object", "required": ["dataset"], "properties": {"dataset": {"type": "string"}}}},
    {"name": "find_duplicates", "description": "Groups of look-alike pictures (perceptual hash computed by Jelibox). max_distance = differing bits of 64: 0 identical, up to 4 near copies. Returns the groups; you decide what to do with them.",
     "inputSchema": {"type": "object", "required": ["dataset"], "properties": {
         "dataset": {"type": "string"}, "max_distance": {"type": "integer", "description": "0-20, default 4"},
         "limit": {"type": "integer", "description": "groups to list, default 50"}}}},
    {"name": "diff_run", "description": "What a run changed, per picture, computed from the annotations (no pictures read): boxes kept, moved (with IoU), class changed, removed, added; plus totals. Box numbers refer to the BEFORE list for kept/moved/class_changed/removed and to the NOW list for added.",
     "inputSchema": {"type": "object", "required": ["dataset", "run"], "properties": {
         "dataset": {"type": "string"}, "run": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"},
         "all": {"type": "boolean", "description": "also list pictures that did not change"}}}},
    {"name": "start_run", "description": "Start a run: the container for everything you write, which the person reviews and can revert. Say in the note what you were asked to do.",
     "inputSchema": {"type": "object", "required": ["dataset", "note"], "properties": {"dataset": {"type": "string"}, "note": {"type": "string"}}}},
    {"name": "save_annotations", "description": "Replace the annotations of one picture inside a run (the old ones are kept so the person can revert). bboxes: [[x1,y1,x2,y2,class]], polygons: [[[[x,y],...],class]]. In an Image Classification dataset (task classification) send label: the class of the whole picture, and bboxes: []. In a Pose dataset (task pose) a box has a 6th item, its keypoints [[x,y,v],...] in the order of the skeleton get_workspace_config shows (v 0 missing as [0,0,0], 1 hidden, 2 visible).",
     "inputSchema": {"type": "object", "required": ["dataset", "run", "name", "bboxes"], "properties": {
         "dataset": {"type": "string"}, "run": {"type": "string"}, "name": {"type": "string"},
         "bboxes": {"type": "array", "items": {"type": "array"}}, "polygons": {"type": "array", "items": {"type": "array"}},
         "label": {"type": "string", "description": "Image Classification only: the class of the picture"},
         "note": {"type": "string", "description": "why, e.g. 'partly hidden, unsure'"}}}},
    {"name": "edit_boxes", "description": "Change saved boxes by OPERATION instead of rewriting them: you send decisions, Jelibox computes the boxes (far fewer tokens than save_annotations). edits: [{name, index, op, ...}], index = the box number shown by look / get_annotations. ops: grow_up|grow_down|grow_left|grow_right (factor: new length = old x factor), scale (factor, around the centre), shift (dx, dy), set_box (x1,y1,x2,y2), set_class (class), delete, and {name, op:'add', box:[x1,y1,x2,y2,class]}. Up to 2000 edits per call; the answer is only {changed, conflicts, failed}.",
     "inputSchema": {"type": "object", "required": ["dataset", "run", "edits"], "properties": {
         "dataset": {"type": "string"}, "run": {"type": "string"}, "edits": {"type": "array", "items": {"type": "object"}}}}},
    {"name": "apply_edits_file", "description": "Like edit_boxes, but the edits are read from a JSON file you wrote with a script (a list of the same edit objects). Use it for hundreds of pictures: no thousands of tool calls, and everything is still one run the person can revert.",
     "inputSchema": {"type": "object", "required": ["dataset", "run", "path"], "properties": {
         "dataset": {"type": "string"}, "run": {"type": "string"}, "path": {"type": "string"}}}},
    {"name": "delete_images", "description": "PROPOSE deleting pictures (e.g. duplicates), inside a run. Nothing is deleted now: the person sees the proposals in Review and only their Accept deletes the picture, its annotations and its label (their Revert drops the proposal). Say in the reason why (e.g. 'duplicate of a.png, distance 0'). Keep one picture of each duplicate group.",
     "inputSchema": {"type": "object", "required": ["dataset", "run"], "properties": {
         "dataset": {"type": "string"}, "run": {"type": "string"}, "names": {"type": "array", "items": {"type": "string"}},
         "names_file": {"type": "string", "description": "a file (JSON list or one name per line) instead of names"},
         "reason": {"type": "string"}}}},
    {"name": "auto_annotate", "description": "Let Jelibox's detector (YOLO-World with your text prompts, or the workspace's own model when no prompts are given) annotate pictures inside a run. Precise boxes; pictures with nothing found are left alone. Use limit for a preview. Waits for the result.",
     "inputSchema": {"type": "object", "required": ["dataset", "run"], "properties": {
         "dataset": {"type": "string"}, "run": {"type": "string"},
         "prompts": {"type": "array", "description": "what to look for, e.g. [{\"prompt\": \"motorcycle\", \"class\": \"motor\"}] (class = a class of the dataset)",
                     "items": {"type": "object", "properties": {"prompt": {"type": "string"}, "class": {"type": "string"}}}},
         "confidence": {"type": "number", "description": "0.05-0.95"}, "limit": {"type": "integer"},
         "names": {"type": "array", "items": {"type": "string"}}, "only_unlabeled": {"type": "boolean", "description": "default true"},
         "names_file": {"type": "string", "description": "a file (JSON list or one name per line) instead of typing names"},
         "only_with_classes": {"type": "array", "items": {"type": "string"}, "description": "only pictures that already have one of these classes (also those that are annotated)"},
         "replace_classes": {"type": "array", "items": {"type": "string"}, "description": "remove the boxes of these classes inside the run, then detect again, in one call"},
         "polygon": {"type": "boolean"}, "confirm_download": {"type": "boolean", "description": "only after the person agreed to a model download"},
         "wait_seconds": {"type": "integer", "description": "default 120"}}}},
    {"name": "job_status", "description": "Progress or result of a job (auto_annotate returns its id when it takes longer than wait_seconds). cancel=true stops it.",
     "inputSchema": {"type": "object", "required": ["job"], "properties": {"job": {"type": "string"}, "cancel": {"type": "boolean"}, "wait_seconds": {"type": "integer"}}}},
    {"name": "run_status", "description": "A run's note, counts per review state (pending / accepted / reverted / changed) and, with state, its pictures.",
     "inputSchema": {"type": "object", "required": ["dataset", "run"], "properties": {
         "dataset": {"type": "string"}, "run": {"type": "string"}, "state": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}}},
    {"name": "finish_run", "description": "Close the run with an honest summary: what you did, what you are unsure about, which pictures to check first.",
     "inputSchema": {"type": "object", "required": ["dataset", "run", "summary"], "properties": {
         "dataset": {"type": "string"}, "run": {"type": "string"}, "summary": {"type": "string"}}}},
]


class ApiError(Exception):
    pass


class Api:
    def __init__(self, url, token, timeout=300):
        self.url, self.token, self.timeout = url.rstrip("/"), token, timeout

    def __call__(self, method, path, body=None):
        """(content type, bytes). ApiError carries the server's own message."""
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.url + path, data=data, method=method)
        request.add_header("Authorization", "Bearer " + self.token)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.headers.get("Content-Type", ""), response.read()
        except urllib.error.HTTPError as exc:
            try:
                message = json.loads(exc.read().decode("utf-8")).get("error") or exc.reason
            except Exception:
                message = exc.reason
            raise ApiError(f"{exc.code}: {message}")
        except (urllib.error.URLError, OSError) as exc:
            raise ApiError(f"Cannot reach Jelibox at {self.url}: {getattr(exc, 'reason', exc)}")


def _q(**params):
    return urllib.parse.urlencode({k: ("1" if v is True else "0" if v is False else v) for k, v in params.items() if v is not None})


def _read_names(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            names = json.load(f) if path.endswith(".json") else [line.strip() for line in f if line.strip()]
    except (OSError, ValueError) as exc:
        raise ApiError(f"Cannot read the names file: {exc}")
    if not isinstance(names, list):
        raise ApiError("The names file must be a JSON list or one name per line.")
    return names


def _enc(name):
    return urllib.parse.quote(str(name), safe="")


def text(value):
    return [{"type": "text", "text": value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))}]


def image(data):
    return [{"type": "image", "data": base64.b64encode(data).decode("ascii"), "mimeType": "image/jpeg"}]


class Tools:
    def __init__(self, api, sleep=time.sleep, clock=time.time):
        self.api, self.sleep, self.clock = api, sleep, clock

    def json(self, method, path, body=None):
        return json.loads(self.api(method, path, body)[1].decode("utf-8"))

    def run(self, name, args):
        fn = getattr(self, "t_" + name, None)
        if fn is None:
            raise ApiError(f"Unknown tool: {name}")
        return fn(**args)

    def base(self, dataset):
        return f"/api/agent/ws/{_enc(dataset)}"

    def t_list_datasets(self):
        return text(self.json("GET", "/api/agent/workspaces"))

    def t_list_images(self, dataset, filter=None, offset=None, limit=None, classes=None, min_boxes=None, max_boxes=None,
                      min_side=None, max_side=None):
        return text(self.json("GET", f"{self.base(dataset)}/images?" + _q(
            filter=filter, offset=offset, limit=limit, classes=",".join(classes) if classes else None, min_boxes=min_boxes,
            max_boxes=max_boxes, min_side=min_side, max_side=max_side)))

    def t_delete_images(self, dataset, run, names=None, names_file=None, reason=""):
        if names_file:
            names = _read_names(names_file)
        return text(self.json("POST", f"{self.base(dataset)}/runs/{_enc(run)}/delete-images", {"names": names, "reason": reason}))

    def t_get_workspace_config(self, dataset):
        return text(self.json("GET", f"{self.base(dataset)}/config"))

    def t_find_duplicates(self, dataset, max_distance=None, limit=None):
        return text(self.json("GET", f"{self.base(dataset)}/duplicates?" + _q(max_distance=max_distance, limit=limit)))

    def t_diff_run(self, dataset, run, offset=None, limit=None, all=None):
        return text(self.json("GET", f"{self.base(dataset)}/runs/{_enc(run)}/diff?" + _q(
            offset=offset, limit=limit, all="1" if all else None)))

    def t_get_annotations(self, dataset, name):
        return text(self.json("GET", f"{self.base(dataset)}/annotations/{_enc(name)}"))

    def t_look(self, dataset, name, x1=None, y1=None, x2=None, y2=None, max_side=None, boxes=None):
        query = _q(x1=x1, y1=y1, x2=x2, y2=y2, max=max_side, boxes=boxes)
        return image(self.api("GET", f"{self.base(dataset)}/view/{_enc(name)}?{query}")[1])

    def t_contact_sheet(self, dataset, names, cols=None, cell=None, boxes=None):
        query = _q(names=",".join(names), cols=cols, cell=cell, boxes=boxes)
        return image(self.api("GET", f"{self.base(dataset)}/sheet?{query}")[1])

    def t_find_suspects(self, dataset, kinds=None, limit=None):
        return text(self.json("GET", f"{self.base(dataset)}/suspects?" + _q(kinds=",".join(kinds) if kinds else None, limit=limit)))

    def t_start_run(self, dataset, note):
        return text(self.json("POST", f"{self.base(dataset)}/runs", {"note": note}))

    def t_save_annotations(self, dataset, run, name, bboxes, polygons=None, note="", label=None):
        return text(self.json("PUT", f"{self.base(dataset)}/runs/{_enc(run)}/annotations/{_enc(name)}",
                              {"bboxes": bboxes, "polygons": polygons or [], "note": note, "label": label}))

    def t_edit_boxes(self, dataset, run, edits):
        return text(self.json("POST", f"{self.base(dataset)}/runs/{_enc(run)}/edits", {"edits": edits}))

    def t_apply_edits_file(self, dataset, run, path):
        try:
            if os.path.getsize(path) > 8 * 1024 * 1024:
                raise ValueError("file is over 8 MB")
            with open(path, "r", encoding="utf-8") as f:
                edits = json.load(f)
        except (OSError, ValueError) as exc:
            raise ApiError(f"Cannot read the edits file: {exc}")
        if not isinstance(edits, list):
            raise ApiError("The file must hold a JSON list of edits.")
        total = {"changed": 0, "conflicts": [], "failed": []}
        for i in range(0, len(edits), 2000):               # the server takes 2000 per call
            part = self.json("POST", f"{self.base(dataset)}/runs/{_enc(run)}/edits", {"edits": edits[i:i + 2000]})
            total["changed"] += part.get("changed", 0)
            total["conflicts"] += part.get("conflicts", [])
            total["failed"] += part.get("failed", [])
        return text(total)

    def _wait(self, job, seconds):
        end = self.clock() + seconds
        while job["state"] == "running" and self.clock() < end:
            self.sleep(1.5)
            job = self.json("GET", f"/api/agent/jobs/{job['id']}")
        return job

    @staticmethod
    def _describe(job):
        if job["state"] == "running":
            return {"state": "running", "job": job["id"], "progress": f"{job['done']}/{job['total']}", "text": job["text"],
                    "hint": "Still running: call job_status with this job id."}
        if job["state"] == "error":
            return {"state": "error", "error": job["error"]}
        return {"state": job["state"], "result": job["result"]}

    def t_auto_annotate(self, dataset, run, wait_seconds=120, names_file=None, **options):
        if names_file:                                             # hundreds of names without typing them
            options["names"] = _read_names(names_file)
        job = self.json("POST", f"{self.base(dataset)}/runs/{_enc(run)}/autoannotate", options)
        return text(self._describe(self._wait(job, wait_seconds)))

    def t_job_status(self, job, cancel=False, wait_seconds=0):
        state = self.json("POST" if cancel else "GET", f"/api/agent/jobs/{_enc(job)}", {} if cancel else None)
        return text(self._describe(self._wait(state, wait_seconds)))

    def t_run_status(self, dataset, run, state=None, offset=None, limit=None):
        return text(self.json("GET", f"{self.base(dataset)}/runs/{_enc(run)}?" + _q(state=state, offset=offset, limit=limit)))

    def t_finish_run(self, dataset, run, summary):
        return text(self.json("POST", f"{self.base(dataset)}/runs/{_enc(run)}/finish", {"summary": summary}))


def handle(tools, message):
    """The JSON-RPC answer to one message, or None for a notification."""
    method, ident = message.get("method"), message.get("id")
    if ident is None:
        return None                                              # notifications/initialized and friends

    def ok(result):
        return {"jsonrpc": "2.0", "id": ident, "result": result}
    if method == "initialize":
        return ok({"protocolVersion": (message.get("params") or {}).get("protocolVersion") or PROTOCOL,
                   "capabilities": {"tools": {}}, "serverInfo": {"name": NAME, "version": "1"},
                   "instructions": INSTRUCTIONS})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": TOOLS})
    if method == "tools/call":
        params = message.get("params") or {}
        try:
            return ok({"content": tools.run(params.get("name"), params.get("arguments") or {}), "isError": False})
        except ApiError as exc:
            return ok({"content": text(str(exc)), "isError": True})
        except TypeError as exc:                                 # a missing or unknown argument
            return ok({"content": text(f"Bad arguments: {exc}"), "isError": True})
    return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"Unknown method: {method}"}}


def main():
    token = os.environ.get("JELIBOX_TOKEN", "")
    if not token:
        sys.stderr.write("JELIBOX_TOKEN is missing: this program is started by the Jelibox web server for its Claude chat.\n")
        return 2
    tools = Tools(Api(os.environ.get("JELIBOX_URL", "http://localhost:8420"), token))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            answer = handle(tools, json.loads(line))
        except ValueError:
            answer = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        if answer is not None:
            sys.stdout.write(json.dumps(answer) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
