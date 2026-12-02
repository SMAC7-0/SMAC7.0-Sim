"""Small reusable moves built from WormInterface calls."""

from typing import Optional

from inchworm_api import Foot, WormInterface
from inchworm_api.frames import Vec3


def _do(ok, step: str) -> None:
    if not ok:
        raise RuntimeError(f"failed to {step}")

def pick(worm: WormInterface, top: Vec3, block_id: Optional[str] = None,
         hover: float = 1.0, clearance: float = 0.04) -> None:
    """top = block top-face centre in block units (pivot frame)."""
    x, y, z = top
    foot = worm.free_foot
    # block_face = 
    _do(worm.move_foot_to((x, y, z + hover)), "move above block")
    _do(worm.align_gripper(0.0), "align to grid") # will be replaced with block face alignment later
    _do(worm.move_foot_to((x, y, z + clearance)), "lower onto block")
    held = worm.close_gripper(foot)
    _do(block_id is None or held == block_id, f"grab {block_id}")
    _do(worm.move_foot_to((x, y, z + hover + 0.5)), "lift block")

def place(worm: WormInterface, target: Vec3, hover: float = 1.0, clearance: float = 0.04, retreat: bool = False) -> None:
    """target = top face of the destination cell (the gripper holds the block's top face)."""
    x, y, z = target
    foot = worm.free_foot
    _do(worm.move_foot_to((x, y, z + hover)), "move above target")
    _do(worm.align_gripper(0.0), "align to grid")
    _do(worm.move_foot_to((x, y, z + clearance)), "lower block")
    worm.open_gripper(foot)
    if retreat:
        _do(worm.move_foot_to((x, y, z + hover)), "clear the placed block")

def rotate_in_place(worm: WormInterface, delta: float, max_swing: float = 3.1) -> None:
    """Swing the free foot (and held block) about the pivot.
    Clamped just under 180 deg (the old servo range tops out near +179.6 deg);
    the next move_foot_to finishes any last degrees by IK."""
    wrist = "wrist1" if worm._pivot == Foot.EE1 else "wrist2"
    delta = max(-max_swing, min(max_swing, delta))
    _do(worm.rotate_joint(wrist, delta), f"rotate {wrist}")

def engage_pivot(worm: WormInterface, foot: Foot) -> None:
    """Make `foot` the anchored pivot (sim: kinematic pin; hardware: grips it, releases the other)."""
    worm.set_pivot(foot)