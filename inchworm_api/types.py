"""Shared enums and dataclasses used by every backend and by behaviors/."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class Foot(str, Enum):
    EE1 = "ee1"
    EE2 = "ee2"


class Direction(str, Enum):
    """Heading relative to the pivot foot's frame (+x = forward)."""
    FORWARD = "forward"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"


class StepType(Enum):
    """Mirrors STEP_TYPE in smac6.0-worm general_func_IW.py."""
    STEP = 1
    PLACE = 2
    GRAB = 3
    STEP_W_BLOCK = 4


@dataclass(frozen=True)
class WormState:
    joint_angles: Tuple[float, ...]      # radians, order: wrist1, hand1, top, hand2, wrist2
    pivot_foot: Foot                     # foot currently anchored to ground/block
    held_block: Optional[str] = None     # block id held by the free foot, if any