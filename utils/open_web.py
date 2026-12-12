#!/usr/bin/env python3
"""
Open Jelibox in the browser (what the Desktop shortcut / Application Menu entry runs). If the web server is not
answering yet it is started first, in the background, and this waits until the page is up.

    python utils/open_web.py
"""
import os
import socket
import subprocess
import sys
import time
import webbrowser

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)
os.chdir(parent_dir)

WAIT_SECONDS = 60


def is_up(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def start_server():
    """Server in its own process, no console window, outliving this script."""
    cmd = [sys.executable, os.path.join(parent_dir, "utils", "server.py")]
    if os.name == "nt":
        exe = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
        if os.path.exists(exe):
            cmd[0] = exe
        flags = 0x00000008 | 0x00000200 | 0x08000000       # DETACHED_PROCESS | NEW_PROCESS_GROUP | NO_WINDOW
        return subprocess.Popen(cmd, cwd=parent_dir, creationflags=flags, close_fds=True,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return subprocess.Popen(cmd, cwd=parent_dir, start_new_session=True, close_fds=True,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    from utils import app_settings
    port = int(app_settings.get("web_port", 8420))
    if not is_up(port):
        start_server()
        end = time.time() + WAIT_SECONDS
        while time.time() < end and not is_up(port):
            time.sleep(0.5)
    webbrowser.open(f"http://localhost:{port}")


if __name__ == "__main__":
    main()
