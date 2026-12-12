import unittest


class WorkspaceManagerTests(unittest.TestCase):
    def test_sanitize_workspace_name(self):
        from utils.workspace_manager import sanitize_workspace_name as s
        self.assertEqual(s("  weapon  "), "weapon")
        self.assertEqual(s("my_ws-v2"), "my_ws-v2")
        for bad in ("", "   ", "a b", "a/b", "name-3", "x.y"):
            with self.assertRaises(ValueError, msg=bad):
                s(bad)

    def test_parse_classes_input(self):
        from utils.workspace_manager import parse_classes_input as p
        self.assertEqual(p("{cat, dog, rabbit}"), ["cat", "dog", "rabbit"])
        for bad in ("", "cat, dog", "{}", "{cat, cat}", "{cat,,dog}"):
            with self.assertRaises(ValueError, msg=bad):
                p(bad)

    def test_workspace_name_for(self):
        from utils.workspace_manager import workspace_name_for as w
        self.assertEqual(w("weapon-1"), "weapon")
        self.assertEqual(w("siteSafety-24"), "siteSafety")
        self.assertEqual(w("my-project"), "my-project")
