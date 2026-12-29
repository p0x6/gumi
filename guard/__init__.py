"""Owner guard: decides whether, how much and how long a Mac may serve.

Pure decision core: core.py (no macOS calls; fully tested on Linux).
macOS layer:       macos.py (UNTESTED ON A MAC).
"""
from .config import GuardConfig
from .core import (Guard, Event, decide, replay, STAGE_SERVING, STAGE_NO_INTAKE,
                   STAGE_STANDBY, STAGE_UNLOADED, STAGE_EXIT, STAGE_NAMES)

__all__ = ["Guard", "GuardConfig", "Event", "decide", "replay", "STAGE_SERVING", "STAGE_NO_INTAKE",
           "STAGE_STANDBY", "STAGE_UNLOADED", "STAGE_EXIT", "STAGE_NAMES"]
