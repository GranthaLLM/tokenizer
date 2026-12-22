"""Checkpoints for one run of expand.py, so a stopped or preempted machine continues where it left off."""
import os
import time
from pathlib import Path

import torch


class Checkpoint:
    def __init__(self, path, settings, every_minutes):
        """Loads path if it exists, and refuses one written under other settings."""
        self.path, self.settings, self.every = Path(path), settings, every_minutes * 60
        self.saved_at = time.monotonic()
        self.state = None
        if self.path.exists():
            self.state = torch.load(self.path, map_location="cpu", weights_only=False)
            if self.state["settings"] != settings:
                raise SystemExit(f"{self.path} is of a run with other settings ({self.state['settings']}): delete it to start over")

    def due(self):
        return time.monotonic() - self.saved_at >= self.every

    def save(self, **state):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        torch.save({"settings": self.settings, **state}, tmp)
        # atomic, so that a kill mid-write leaves the previous checkpoint
        os.replace(tmp, self.path)
        self.saved_at = time.monotonic()
