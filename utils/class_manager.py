"""
The classes of one task of a workspace: loading, adding and deleting them, with their colours. Deleting a class
rewrites the task's YOLO labels (its objects go, the later class numbers move down by one).
"""
import colorsys
import os
import random
from typing import List, Tuple

from . import tasks, workspace_config


class ClassManager:
    def __init__(self, workspace_name: str, base_dir: str, task: str = tasks.DEFAULT):
        self.workspace_name, self.task = workspace_name, task
        self.labels_folder = tasks.labels_dir(base_dir, task, workspace_name)
        self.classes: List[str] = []
        self.removed_targets: List[str] = []  # assistant targets dropped by the last save
        self.colors: List[Tuple[int, int, int]] = []
        self._load_classes()
        self._generate_colors()

    def _load_classes(self):
        self.classes = workspace_config.get_classes(self.workspace_name, self.task) or []

    def _save_classes(self):
        self.removed_targets = workspace_config.set_classes(self.workspace_name, self.classes, self.task)

    # Calm, distinguishable class colors (RGB) - used for the first classes;
    # beyond these, colors are generated.
    CLASS_PALETTE = ["#E5566D", "#E0A030", "#3FB8A0", "#4A9FE0",
                     "#8B7BE8", "#E8804A", "#7BB661", "#D9709F"]

    def _generate_colors(self):
        """Class colors: the fixed calm palette first, generated colors after (BGR, like OpenCV)."""
        self.colors = []
        random.seed(42)
        n = len(self.classes)
        for i in range(min(n, len(self.CLASS_PALETTE))):
            h = self.CLASS_PALETTE[i].lstrip('#')
            r, g, b = (int(h[k:k + 2], 16) for k in (0, 2, 4))
            self.colors.append((b, g, r))
        for i in range(len(self.CLASS_PALETTE), n):
            h = (i * 0.61803398875) % 1.0                 # hues spread by the golden angle
            s = random.uniform(0.75, 0.95)                # strong colours
            v = random.uniform(0.45, 0.75)                # not too light
            r, g, b = colorsys.hsv_to_rgb(h, s, v)
            self.colors.append((int(b * 255), int(g * 255), int(r * 255)))

    def add_class(self, class_name: str) -> Tuple[bool, str]:
        """Add a class at the end. Returns (success, message)."""
        if not class_name.replace('_', '').replace('-', '').isalnum():
            return False, "Class name can only contain letters, numbers, underscore (_) and dash (-)"
        if not class_name.strip():
            return False, "Class name cannot be empty"
        if class_name in self.classes:
            return False, f"Class '{class_name}' already exists"
        if len(class_name) > 32:
            return False, "Class name is too long (max 32 characters)"
        self.classes.append(class_name)
        self._save_classes()
        self._generate_colors()
        return True, f"Class '{class_name}' successfully added"

    def delete_class(self, class_name: str) -> Tuple[bool, str]:
        """Delete a class and its objects from every label of this task. Returns (success, message)."""
        if class_name not in self.classes:
            return False, f"Class '{class_name}' not found"
        old_index = self.classes.index(class_name)
        self.classes.remove(class_name)
        self._save_classes()
        self._generate_colors()
        updated = self._update_label_files(old_index)
        message = f"Class '{class_name}' deleted. Updated {updated} label files"
        if self.removed_targets:
            message += f". Removed {len(self.removed_targets)} Label Assistant target class(es): {', '.join(self.removed_targets)}"
        return True, message

    def _update_label_files(self, deleted_index: int) -> int:
        """Drop the deleted class's lines and move the later class numbers down by one. Returns files changed."""
        if not os.path.isdir(self.labels_folder):
            return 0
        updated = 0
        for label_file in os.listdir(self.labels_folder):
            if not label_file.endswith('.txt'):
                continue
            path = os.path.join(self.labels_folder, label_file)
            try:
                with open(path, encoding="utf-8") as f:
                    lines = f.read().splitlines()
                out, changed = [], False
                for line in lines:
                    parts = line.split()
                    if not parts or not parts[0].isdigit():
                        continue
                    idx = int(parts[0])
                    if idx == deleted_index:
                        changed = True
                        continue
                    if idx > deleted_index:
                        parts[0], changed = str(idx - 1), True
                    out.append(" ".join(parts))
                if changed:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write("\n".join(out))
                    updated += 1
            except (OSError, ValueError) as e:
                print(f"[ClassManager] Error updating {label_file}: {e}")
        return updated

    def get_classes(self) -> List[str]:
        return self.classes.copy()

    def get_colors(self) -> List[Tuple[int, int, int]]:
        return self.colors.copy()

    def get_class_index(self, class_name: str) -> int:
        """Index of a class, -1 if not found."""
        try:
            return self.classes.index(class_name)
        except ValueError:
            return -1

    def refresh(self):
        self._load_classes()
        self._generate_colors()
