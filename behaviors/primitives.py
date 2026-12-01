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
    _do(worm.move_foot_to((x, y, z + hover)), "move above block")
    if block_id is not None:
        _do(worm.align_to_block(block_id), "align to block")
    _do(worm.move_foot_to((x, y, z + clearance)), "lower onto block")
    held = worm.close_gripper(Foot.EE2)
    _do(block_id is None or held == block_id, f"grab {block_id}")
    _do(worm.move_foot_to((x, y, z + hover + 0.5)), "lift block")

def place(worm: WormInterface, target: Vec3, hover: float = 1.0, clearance: float = 0.04) -> None:
    """target = top face of the destination cell (the gripper holds the block's top face)."""
    x, y, z = target
    _do(worm.move_foot_to((x, y, z + hover)), "move above target")
    _do(worm.move_foot_to((x, y, z + clearance)), "lower block")
    worm.open_gripper(Foot.EE2)
    _do(worm.move_foot_to((x, y, z + hover)), "clear the placed block")

def rotate_in_place(worm: WormInterface, delta: float, max_swing: float = 3.1) -> None:
    """Swing the free foot (and held block) about the pivot with wrist1.
    Clamped just under 180 deg (the old servo range tops out near +179.6 deg);
    the next move_foot_to finishes any last degrees by IK."""
    delta = max(-max_swing, min(max_swing, delta))
    _do(worm.rotate_joint("wrist1", delta), "rotate wrist1")
