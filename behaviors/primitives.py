"""Small reusable moves built from WormInterface calls."""

from inchworm_api import Foot, WormInterface
from inchworm_api.frames import Vec3


def move_via_above(worm: WormInterface, start: Vec3, goal: Vec3) -> bool:
    """Lift to start+above, travel to goal+above, lower to goal (clearance path)."""
    raise NotImplementedError


def engage_pivot(worm: WormInterface, foot: Foot) -> None:
    """Grip `foot`, release the other, and call worm.set_pivot(foot)."""
    raise NotImplementedError


def rotate_in_place(worm: WormInterface, delta: float) -> bool:
    """Swing the held block/free foot about the pivot using wrist1."""
    raise NotImplementedError