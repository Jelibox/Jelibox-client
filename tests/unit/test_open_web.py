import os
import socket
import unittest
from unittest import mock

from tests.helpers import REPO


class OpenWebTests(unittest.TestCase):
    def test_is_up_tells_a_listening_port_from_a_free_one(self):
        from utils import open_web
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        try:
            self.assertTrue(open_web.is_up(port))
        finally:
            srv.close()
        self.assertFalse(open_web.is_up(port))

    def test_a_running_server_is_not_started_again(self):
        from utils import open_web
        with mock.patch.object(open_web, "is_up", return_value=True), \
                mock.patch.object(open_web, "start_server") as start, \
                mock.patch.object(open_web.webbrowser, "open") as opened:
            open_web.main()
        start.assert_not_called()
        self.assertTrue(opened.call_args[0][0].startswith("http://localhost:"))

    def test_a_stopped_server_is_started_and_waited_for(self):
        from utils import open_web
        answers = iter([False, False, True])
        with mock.patch.object(open_web, "is_up", side_effect=lambda port: next(answers)), \
                mock.patch.object(open_web, "start_server") as start, \
                mock.patch.object(open_web.time, "sleep"), \
                mock.patch.object(open_web.webbrowser, "open") as opened:
            open_web.main()
        start.assert_called_once()
        opened.assert_called_once()


class InstallersOpenTheBrowserTests(unittest.TestCase):
    def test_the_shortcuts_run_open_web_and_nothing_wants_tkinter(self):
        for name in ("jelibox_windows_installation.bat", "jelibox_linux_installation.bash"):
            with open(os.path.join(REPO, name), encoding="utf-8") as f:
                text = f.read()
            self.assertIn("open_web.py", text, name)
            self.assertNotIn("Annotator.py", text, name)
            self.assertNotIn("tkinter", text.lower(), name)


if __name__ == "__main__":
    unittest.main()
