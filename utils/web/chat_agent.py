"""
Claude Code inside the Jelibox page: a chat where the person asks for annotation work and Claude Code (the one
installed and signed in on THIS server, with the person's own Claude subscription) does it. No terminal on the computer
you browse from, no API key.

Each message starts `claude -p` on the server (a conversation goes on with --resume, so Claude Code keeps and
compacts its own context; `/compact` is passed to it). Claude Code gets Jelibox's tools (the MCP server,
utils/mcp_server.py, with a short-lived token for ONE workspace, memory only) and, while the administrator leaves "code"
on, Bash / Read / Write / Edit / Glob / Grep with temp/claude-work as its working folder. Annotations are changed only
through the Jelibox tools: into a run that the person reviews and can take back. With "code" off it has nothing else.

The one thing done in a terminal is the very first sign-in of Claude Code on the server (run `claude` there once).
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid

from .. import mcp_server

MODELS = {"": "Claude Code's default", "sonnet": "Sonnet", "opus": "Opus", "haiku": "Haiku (fastest, cheapest)"}
CODE_TOOLS = "Bash,Read,Write,Edit,Glob,Grep"
KEEP_EVENTS = 600
MAX_TURNS = 60
AUTO_HOURS = 8                      # default: go on by itself after MAX_TURNS for this long since the person's message
CONTINUE = ("Continue the task from where you stopped. (Jelibox sent this by itself: one message is limited to "
            f"{MAX_TURNS} steps and the person asked for the work to go on.)")
ARTIFACT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}\.html?$")

PROMPT = mcp_server.INSTRUCTIONS + """

You are chatting with the person inside the Jelibox page; they are looking at the dataset "{dataset}" (workspace "{workspace}").
Answer briefly, in the language they write in. Say what you are about to do before a big step, and when you wrote something,
end with what the person should check first. You cannot delete datasets, train or export: if asked, say that the person does that in the page."""

CODE_PROMPT = """
You may also write and run code to help (analysis, scripts, converting, charts):
- Your working folder is {work} . Keep your files there. Use {python} to run Python (it has numpy, opencv and pillow).
- ANNOTATIONS are changed ONLY with the Jelibox tools (save_annotations / auto_annotate inside a run), never by editing the files
  of the datasets (datasetsInput, annotations, configs) directly: the person can only review and revert what goes through a run.
  Read pictures with look / contact_sheet, or from the files if you need pixels.
- To show something to the person (a chart, a table, a report), write ONE self-contained HTML file (inline CSS and JS, no network) to
  {artifacts}/<name>.html . The chat then offers it to the person in a sandboxed window."""


def find_claude(override=""):
    """The Claude Code program: the saved path, PATH, or the places it installs itself (a service has a short PATH)."""
    if override and os.path.isfile(override):
        return override
    found = shutil.which("claude")
    if found:
        return found
    home = os.path.expanduser("~")
    for rel in ((".local", "bin", "claude.exe"), (".local", "bin", "claude"), (".claude", "local", "claude"),
                (".npm-global", "bin", "claude")):
        path = os.path.join(home, *rel)
        if os.path.isfile(path):
            return path
    for path in (os.path.join(os.environ.get("APPDATA", ""), "npm", "claude.cmd"), "/usr/local/bin/claude", "/opt/homebrew/bin/claude"):
        if path and os.path.isfile(path):
            return path
    return None


def _flags():
    return {"creationflags": 0x08000000} if os.name == "nt" else {}           # no console window on Windows


def work_dirs(base_dir):
    work = os.path.join(base_dir, "temp", "claude-work")
    return work, os.path.join(work, "artifacts")


class Settings:
    """configs/_claude.json: {"model": ..., "code": true/false, "auto_hours": 0-48, "path": ...}."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

    def _read(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def model(self):
        model = self._read().get("model", "")
        return model if model in MODELS else ""

    def code(self):
        return self._read().get("code", True) is not False

    def auto_hours(self):
        """How long Claude goes on by itself after the step limit of a message (0 = stop and wait for 'continue')."""
        try:
            hours = float(self._read().get("auto_hours", AUTO_HOURS))
        except (TypeError, ValueError):
            return AUTO_HOURS
        return min(max(hours, 0.0), 48.0)

    def program(self):
        return find_claude(self._read().get("path", ""))

    def save(self, model=None, code=None, auto_hours=None):
        if model is not None and model not in MODELS:
            raise ValueError("Unknown model.")
        if auto_hours is not None:
            try:
                auto_hours = float(auto_hours)
            except (TypeError, ValueError):
                raise ValueError("Hours must be a number.") from None
            if not 0 <= auto_hours <= 48:
                raise ValueError("Hours must be between 0 and 48.")
        with self.lock:
            data = self._read()
            if model is not None:
                data["model"] = model
            if code is not None:
                data["code"] = bool(code)
            if auto_hours is not None:
                data["auto_hours"] = auto_hours
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(data, f)


class PlanUsage:
    """How much of the Claude plan's limit is used, as Claude Code last reported it (`rate_limit_event` in its
    stream: status allowed / allowed_warning / rejected, utilization 0-1, resetsAt in epoch seconds). Claude Code
    only says so while it works, so this is "as of the last message", kept in temp/claude-chat/plan-usage.json."""

    def __init__(self, base_dir):
        self.path = os.path.join(base_dir, "temp", "claude-chat", "plan-usage.json")
        self.lock = threading.Lock()

    def get(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def update(self, info):
        """Keep a reported state; returns (before, after) so the chat can say when it crosses a warning."""
        if not isinstance(info, dict) or info.get("status") not in ("allowed", "allowed_warning", "rejected"):
            return None, None
        after = {"status": info["status"], "seen": int(time.time())}
        for key, name in (("utilization", "used"), ("resetsAt", "resets_at")):
            value = info.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                after[name] = value
        if isinstance(info.get("rateLimitType"), str):
            after["window"] = info["rateLimitType"]
        with self.lock:
            before = self.get()
            try:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                tmp = self.path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(after, f)
                os.replace(tmp, self.path)
            except OSError:
                pass
        return before, after


def plan_text(usage):
    """One line about the plan for a note in the chat."""
    used = f"{round(usage['used'] * 100)}% used" if "used" in usage else "most of it used"
    when = time.strftime(" (resets %a %H:%M)", time.localtime(usage["resets_at"])) if usage.get("resets_at") else ""
    if usage["status"] == "rejected":
        return f"The Claude plan's limit is reached{when}. Claude cannot go on until it resets."
    return f"The Claude plan's limit is nearly reached: {used}{when}."


class Probe:
    """Is Claude Code installed here, and signed in? (`claude auth status`, asked at most every 20 seconds)"""

    def __init__(self, settings, prefix=None):
        self.settings, self.prefix = settings, prefix
        self.cache = (0, None)

    def command(self):
        if self.prefix:
            return list(self.prefix)
        program = self.settings.program()
        return [program] if program else None

    def status(self, force=False):
        now = time.time()
        if not force and self.cache[1] is not None and now - self.cache[0] < 20:
            return {**self.cache[1], **self._settings()}
        cmd = self.command()
        out = {"installed": bool(cmd), "logged_in": False, "account": "", "models": MODELS}
        if cmd:
            try:
                done = subprocess.run(cmd + ["auth", "status"], capture_output=True, text=True, timeout=20, **_flags())
                info = json.loads(done.stdout or "{}")
                out["logged_in"] = bool(info.get("loggedIn"))
                out["account"] = str(info.get("email") or info.get("authMethod") or "")
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        self.cache = (now, out)
        return {**out, **self._settings()}

    def _settings(self):
        return {"model": self.settings.model(), "code": self.settings.code(), "auto_hours": self.settings.auto_hours()}


def _text_of(content):
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content or [] if isinstance(p, dict) and p.get("type") == "text")


def list_artifacts(base_dir):
    folder = work_dirs(base_dir)[1]
    try:
        names = [n for n in os.listdir(folder) if ARTIFACT.match(n) and os.path.isfile(os.path.join(folder, n))]
    except OSError:
        return []
    names.sort(key=lambda n: os.path.getmtime(os.path.join(folder, n)), reverse=True)
    return [{"name": n, "time": int(os.path.getmtime(os.path.join(folder, n))), "size": os.path.getsize(os.path.join(folder, n))} for n in names]


class Chat:
    """One conversation (a person + a dataset). `claude -p` runs on its own thread; the page polls `events`.
    The events and the Claude Code session id are kept in a file, so the chat is still there after a restart."""

    def __init__(self, probe, settings, base_dir, url, token, system, state_file=None, renew=None, plan=None):
        self.probe, self.settings, self.base_dir, self.url, self.token, self.system = probe, settings, base_dir, url, token, system
        self.state_file, self.renew = state_file, renew       # renew(old token) -> a new one (a token lives 12 hours)
        self.plan = plan                                        # PlanUsage, shared by every chat (one Claude account)
        self.session, self.started = str(uuid.uuid4()), False
        self.events, self.base = [], 0
        self.running, self.stop_flag, self.proc = False, False, None
        self.usage = {"input": 0, "output": 0, "cache_read": 0}
        self.context = 0                    # tokens in Claude's context after its last answer
        self.model = None                   # set by /model for this chat (None = the administrator's choice)
        self.lock = threading.RLock()
        self._load()

    # -- keep the chat across restarts
    def _load(self):
        try:
            with open(self.state_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.session, self.started = data["session"], bool(data["started"])
            self.events, self.base = data["events"][-KEEP_EVENTS:], int(data.get("base", 0))
            self.usage, self.context, self.model = data["usage"], int(data.get("context", 0)), data.get("model")
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def _save(self):
        if not self.state_file:
            return
        try:
            os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
            tmp = self.state_file + ".tmp"
            with self.lock, open(tmp, "w", encoding="utf-8") as f:
                json.dump({"session": self.session, "started": self.started, "events": self.events, "base": self.base,
                           "usage": self.usage, "context": self.context, "model": self.model}, f)
            os.replace(tmp, self.state_file)
        except OSError:
            pass

    # -- events the page shows
    def add(self, kind, **data):
        with self.lock:
            self.events.append({"kind": kind, "t": int(time.time()), **data})
            if len(self.events) > KEEP_EVENTS:
                drop = len(self.events) - KEEP_EVENTS
                del self.events[:drop]
                self.base += drop

    def view(self, since=0):
        with self.lock:
            start = max(0, since - self.base)
            return {"events": self.events[start:], "next": self.base + len(self.events), "running": self.running,
                    "usage": dict(self.usage), "context": self.context, "model": self.model or self.settings.model(),
                    "code": self.settings.code(), "plan": self.plan.get() if self.plan else None}

    # -- control
    def send(self, text):
        with self.lock:
            if self.running:
                raise RuntimeError("Claude is still working on the last message.")
            self.running, self.stop_flag = True, False
            self.add("user", text=text)
        threading.Thread(target=self._run, args=(text,), daemon=True, name="jelibox-chat").start()

    def stop(self):
        self.stop_flag = True
        proc = self.proc
        if proc is not None and proc.poll() is None:
            proc.terminate()

    def reset(self):
        with self.lock:
            if self.running:
                raise RuntimeError("Stop Claude first.")
            self.session, self.started, self.context = str(uuid.uuid4()), False, 0
            self.add("reset")
        self._save()

    def set_model(self, model):
        if model not in MODELS:
            raise ValueError("Unknown model (" + ", ".join(m for m in MODELS if m) + ", or default).")
        with self.lock:
            self.model = model or None
            self.add("note", text="Model for this chat: " + (MODELS[model] if model else "the default"))
        self._save()

    # -- one message = one `claude -p`
    def system_prompt(self):
        work, artifacts = work_dirs(self.base_dir)
        code = CODE_PROMPT.format(work=work, artifacts=artifacts, python=sys.executable) if self.settings.code() else \
            "\nYou have only the Jelibox tools: you cannot run code or write files."
        return self.system + code

    def command(self, mcp_file):
        code = self.settings.code()
        allowed = "mcp__jelibox," + CODE_TOOLS if code else "mcp__jelibox"
        cmd = list(self.probe.command()) + [
            "-p", "--output-format", "stream-json", "--verbose",
            "--tools", CODE_TOOLS if code else "",
            "--strict-mcp-config", "--mcp-config", mcp_file,
            "--allowedTools", allowed,
            "--setting-sources", "",
            "--append-system-prompt", self.system_prompt(),
            "--max-turns", str(MAX_TURNS)]
        cmd += ["--resume", self.session] if self.started else ["--session-id", self.session]
        model = self.model if self.model is not None else self.settings.model()
        if model:
            cmd += ["--model", model]
        return cmd

    def _run(self, text):
        """One message of the person. When Claude stops at the step limit, it is sent CONTINUE by itself (same session)
        until it ends, the person presses Stop, or `auto_hours` have passed since the message."""
        began, rounds = time.time(), 1
        try:
            while self._round(text) == "max_turns" and not self.stop_flag:
                hours = self.settings.auto_hours()
                if not hours:
                    self.add("note", text=f"Paused after {MAX_TURNS} steps. Say 'continue' to go on.")
                    break
                if time.time() - began >= hours * 3600:
                    self.add("note", text=f"Paused: Claude has worked {hours:g} hours since your message (the limit is in "
                                          "the Claude Code settings). Say 'continue' to go on.")
                    break
                rounds += 1
                self.add("note", text=f"{MAX_TURNS} steps done: going on by itself (round {rounds}).")
                self._save()
                text = CONTINUE
            if self.stop_flag and (not self.events or self.events[-1].get("text") != "Stopped."):
                self.add("note", text="Stopped.")
        finally:
            with self.lock:
                self.running = False
            self._save()

    def _round(self, text):
        """One `claude -p`. Returns "max_turns" when it stopped at the step limit."""
        outcome = None
        private = os.path.join(self.base_dir, "temp", "claude-chat")          # the token file: outside Claude's working folder
        work, artifacts = work_dirs(self.base_dir)
        os.makedirs(private, exist_ok=True)
        os.makedirs(artifacts, exist_ok=True)
        mcp_file = os.path.join(private, self.session + ".mcp.json")
        err_file = os.path.join(private, self.session + ".err")
        began = time.time() - 1
        try:
            if not self.probe.command():
                self.add("error", text="Claude Code is not installed on this server. Install it there and sign in once (run `claude` in a terminal on the server).")
                return
            if self.renew:
                self.token = self.renew(self.token)
            fd = os.open(mcp_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)      # the token: readable by this user only
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"mcpServers": {"jelibox": {
                    "command": sys.executable, "args": [os.path.join(self.base_dir, "utils", "mcp_server.py")],
                    "env": {"JELIBOX_URL": self.url, "JELIBOX_TOKEN": self.token}}}}, f)
            command = self.command(mcp_file)
            self.started = True
            with open(err_file, "w", encoding="utf-8") as err:
                self.proc = subprocess.Popen(
                    command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, cwd=work,
                    text=True, encoding="utf-8", errors="replace", **_flags())
                if self.stop_flag:                                    # Stop pressed while this round was starting
                    self.proc.terminate()
                try:
                    self.proc.stdin.write(text)                       # the message goes in on stdin: it can never be taken for an option
                    self.proc.stdin.close()
                except OSError:
                    pass
                result = None
                for line in self.proc.stdout:
                    result = self._event(line) or result
                code = self.proc.wait()
                self.proc.stdout.close()
            if self.stop_flag:
                self.add("note", text="Stopped.")
            elif result is not None and result.get("max_turns"):
                outcome = "max_turns"
            elif result is None or (code != 0 and not result.get("ok")):
                self.add("error", text=self._failure(err_file, code))
            for item in list_artifacts(self.base_dir):                     # what Claude made for the person to look at
                if item["time"] >= began:
                    self.add("artifact", name=item["name"])
        except Exception as exc:                                       # never let the thread die silently
            self.add("error", text=f"{type(exc).__name__}: {exc}")
        finally:
            self.proc = None
            for path in (mcp_file, err_file):
                try:
                    os.remove(path)
                except OSError:
                    pass
        return outcome

    @staticmethod
    def _failure(err_file, code):
        try:
            with open(err_file, "r", encoding="utf-8", errors="replace") as f:
                tail = f.read().strip()[-400:]
        except OSError:
            tail = ""
        if "login" in tail.lower() or "authenticate" in tail.lower():
            return "Claude Code is not signed in on this server. Run `claude` there once and sign in."
        return f"Claude Code stopped (exit {code}). {tail}".strip()

    def _event(self, line):
        """One line of Claude Code's stream. Returns {"ok": bool} for the final 'result' line."""
        try:
            data = json.loads(line)
        except ValueError:
            return None
        kind = data.get("type")
        if kind == "assistant":
            message = data.get("message") or {}
            use = message.get("usage") or {}
            if use:                                                   # what Claude holds in mind right now
                self.context = (use.get("input_tokens") or 0) + (use.get("cache_read_input_tokens") or 0) + (use.get("cache_creation_input_tokens") or 0)
            for block in message.get("content") or []:
                if block.get("type") == "text" and block.get("text", "").strip():
                    self.add("claude", text=block["text"])
                elif block.get("type") == "tool_use":
                    args = block.get("input") if isinstance(block.get("input"), dict) else {}
                    shown = {k: v for k, v in args.items() if k not in ("bboxes", "polygons", "content")}
                    if "bboxes" in args:
                        shown["bboxes"] = f"{len(args['bboxes'])} box(es)"
                    if "content" in args:
                        shown["content"] = f"{len(str(args['content']))} characters"
                    self.add("tool", name=block.get("name", "").replace("mcp__jelibox__", ""), args=shown)
        elif kind == "user":
            content = (data.get("message") or {}).get("content")
            for block in content if isinstance(content, list) else []:
                if block.get("type") == "tool_result" and block.get("is_error"):
                    self.add("tool_error", name="", text=_text_of(block.get("content"))[:300])
        elif kind == "system":
            if data.get("subtype") == "status" and data.get("status") == "compacting":
                self.add("note", text="Compacting the context ...")
            elif data.get("subtype") == "compact_boundary":
                meta = data.get("compact_metadata") or {}
                before, after = meta.get("pre_tokens"), meta.get("post_tokens")
                self.context = after or self.context
                how = "automatically" if meta.get("trigger") == "auto" else "as asked"
                self.add("note", text=f"Context compacted {how}" + (f": {before:,} to {after:,} tokens." if before and after else "."))
        elif kind == "rate_limit_event" and self.plan:
            before, after = self.plan.update(data.get("rate_limit_info"))
            if after and after["status"] != "allowed" and (before or {}).get("status") != after["status"]:
                self.add("note", text=plan_text(after))
        elif kind == "result":
            use = data.get("usage") or {}
            with self.lock:
                self.usage["input"] += (use.get("input_tokens") or 0) + (use.get("cache_creation_input_tokens") or 0)
                self.usage["output"] += use.get("output_tokens") or 0
                self.usage["cache_read"] += use.get("cache_read_input_tokens") or 0
            if data.get("subtype") == "error_max_turns":                # the step limit, not an error (Claude Code marks it is_error)
                return {"ok": True, "max_turns": True}
            if data.get("is_error"):
                self.add("error", text=str(data.get("result") or "Claude Code reported an error."))
            return {"ok": not data.get("is_error")}
        return None


class Chats:
    """The chats, one per (person, dataset). Their text and Claude Code session are kept in temp/claude-chat/state."""

    def __init__(self, settings, tokens, base_dir, probe=None):
        self.settings, self.tokens, self.base_dir = settings, tokens, base_dir
        self.probe = probe or Probe(settings)
        self.plan = PlanUsage(base_dir)
        self.items = {}
        self.lock = threading.Lock()

    def state_file(self, ident):
        digest = hashlib.sha1("\0".join(ident).encode("utf-8")).hexdigest()[:20]
        return os.path.join(self.base_dir, "temp", "claude-chat", "state", digest + ".json")

    def get(self, user, ws, url):
        ident = (user["name"], ws.name, ws.instance)
        with self.lock:
            chat = self.items.get(ident)
            if chat is None:
                name, workspaces = f"Claude Code for {user['name']}", [ws.name]

                def renew(old, name=name, workspaces=workspaces):
                    self.tokens.forget(old)
                    return self.tokens.internal(name, workspaces)
                chat = Chat(self.probe, self.settings, self.base_dir, url, self.tokens.internal(name, workspaces),
                            PROMPT.format(dataset=ws.instance, workspace=ws.name),
                            self.state_file(ident), renew, self.plan)
                self.items[ident] = chat
            chat.url = url
            return chat
