import json
import os
import tempfile
import unittest

from utils import app_settings


class AppSettingsTests(unittest.TestCase):
    def setUp(self):
        self._old = app_settings._PATH
        self.tmp = tempfile.mkdtemp()
        app_settings._PATH = os.path.join(self.tmp, "configs", "_app.json")

    def tearDown(self):
        app_settings._PATH = self._old

    def test_default_when_missing(self):
        self.assertEqual(app_settings.get("theme", "light"), "light")

    def test_roundtrip_and_keys_are_independent(self):
        app_settings.set("theme", "dark")
        app_settings.set("resume", {"folder": "x", "image": "y.jpg"})
        self.assertEqual(app_settings.get("theme"), "dark")
        self.assertEqual(app_settings.get("resume")["image"], "y.jpg")
        app_settings.set("resume", None)
        self.assertIsNone(app_settings.get("resume"))
        self.assertEqual(app_settings.get("theme"), "dark")

    def test_corrupt_file_falls_back_to_default(self):
        os.makedirs(os.path.dirname(app_settings._PATH), exist_ok=True)
        with open(app_settings._PATH, "w") as f:
            f.write("{oops")
        self.assertEqual(app_settings.get("theme", "light"), "light")
