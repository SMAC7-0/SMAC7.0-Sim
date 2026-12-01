"""SimWorm: WormInterface over MujocoWorm + Arm + SimBridge.

Hides SimBridge (hardware has no bridge). Converts block units -> meters and
interpolates joint motion over `duration`.
"""

from typing import List, Optional, Tuple

import mujoco
import numpy as np

from inchworm_api import Foot, WormInterface, WormState
from inchworm_api.frames import Vec3, HOME
from inchworm_sim.bridge import SimBridge
from inchworm_sim.physics.inchworm_ctrl import Arm
from inchworm_sim.physics.mujoco_inchworm import MujocoWorm

def mount_foot_on_block(model, data, block_id: str = "block7", foot: str = "ee1", face: str = "pz") -> None:
    """Shift the foot's body so its grab site sits on the block's top-face site."""
    mujoco.mj_forward(model, data)
    target = data.site_xpos[model.site(f"{block_id}_{face}").id].copy()
    current = data.site_xpos[model.site(f"{foot}_grab").id].copy()
    model.body_pos[model.body(foot).id] += target - current   # parent is the world, so a world delta is fine
    mujoco.mj_forward(model, data)

class SimWorm(WormInterface):
    BLOCK_EDGE = 0.0742
    GRAB_CLEARANCE = 0.003

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 bridge: SimBridge, viewer: Optional[object] = None, mount_blocks: Optional[Tuple[str, str]] = None) -> None:
        self.model, self.data, self.bridge = model, data, bridge
        self.worm = bridge.worm
        if mount_blocks is not None: # set the inchworm's ee1 foot starting position
            mount_foot_on_block(model, data, mount_blocks[0], foot="ee1")
        self.arm = Arm(model, data, viewer=viewer, physics_step=bridge.step)
        mujoco.mj_forward(model, data)
        self._pivot = Foot.EE1
        home = None
        if mount_blocks is not None:
            home = self._place_ee2_on(mount_blocks[1])
        self._home_world = home if home is not None else data.site_xpos[model.site("ee2_grab").id].copy()
        
    def _place_ee2_on(self, block_id: str) -> None:
        """Use IK (not body shifting) to put ee2_grab on a block's top face, yaw-aligned."""
        mujoco.mj_forward(self.model, self.data)
        target = self.data.site_xpos[self.model.site(f"{block_id}_pz").id].copy()
        if not self.arm.move_to(target):
            raise RuntimeError(f"ee2 could not reach {block_id}")
        self.align_to_block(block_id)                       
        if not self.arm.move_to(target):                    # correct for any yaw misalignment caused by the wrist2 rotation
            raise RuntimeError(f"ee2 could not re-seat on {block_id}")
        if not self.arm.move_to(target):
            raise RuntimeError(f"ee2 could not re-seat on {block_id}")
        return target
        
    def _to_world(self, p: Vec3) -> np.ndarray:
        """Convert block units (pivot frame) to MuJoCo world meters."""
        return self._home_world + (np.asarray(p, dtype=float) - np.asarray(HOME)) * self.BLOCK_EDGE

    def _to_block(self, w: np.ndarray) -> Vec3:
        """Convert MuJoCo world meters to block units (pivot frame)."""
        p = (np.asarray(w, dtype=float) - self._home_world) / self.BLOCK_EDGE + np.asarray(HOME)
        return tuple(float(v) for v in p)

    def send_joint_positions(self, thetas: List[float], duration: float = 1.0) -> None: ...
    def read_joint_positions(self) -> List[float]: 
        return self.worm.read_joint_positions()
    def get_foot_position(self) -> Vec3:
        return self._to_block(self.data.site_xpos[self.model.site("ee2_grab").id])
    def close_gripper(self, foot: Foot) -> Optional[str]: # -> bridge.grab_nearest_block
        if foot != Foot.EE2:
            raise NotImplementedError("ee1 gripper not modeled yet")
        return self.bridge.grab_nearest_block("ee2")
    def open_gripper(self, foot: Foot) -> None:             # -> bridge.release_held_block
        if foot != Foot.EE2:
            raise NotImplementedError("ee1 gripper not modeled yet")
        self.bridge.release_held_block("ee2")
    def set_pivot(self, foot: Foot) -> None: ...                # TODO: needs ee1 gripper + Arm IK from either foot
    def move_foot_to(self, target: Vec3, duration: float = 1.5) -> bool: # -> Arm.move_to
        return self.arm.move_to(self._to_world(target))
    def align_to_block(self, block_id: str, face: str = "pz", tol: float = np.radians(3.0), max_iters: int = 6) -> bool:
        wrap = lambda a: float((a + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        tilt, yaw = self.bridge.face_misalignment("ee2", block_id, face)
        print(f"align_to_block: before: tilt {np.degrees(tilt):.1f} deg, yaw {np.degrees(yaw):.1f} deg")
        gain = None                                   # how much yaw changes per radian of wrist2
        probe = np.radians(10.0)
        for _ in range(max_iters):
            if abs(yaw) < tol:
                break
            if gain is None:
                if not self.arm.rotate("wrist2", float(probe)):
                    return False
                _, new_yaw = self.bridge.face_misalignment("ee2", block_id, face)
                gain = wrap(new_yaw - yaw) / probe
                print(f"align_to_block: measured yaw gain {gain:+.2f}")
                if abs(gain) < 0.3:
                    print("align_to_block: wrist2 barely changes yaw; check joint axis/tilt")
                    return False
                yaw = new_yaw
                continue
            delta = float(np.clip(-yaw / gain, -np.pi / 4, np.pi / 4))
            if not self.arm.rotate("wrist2", delta):
                return False
            _, yaw = self.bridge.face_misalignment("ee2", block_id, face)
        tilt, yaw = self.bridge.face_misalignment("ee2", block_id, face)
        print(f"align_to_block: after: tilt {np.degrees(tilt):.1f} deg, yaw {np.degrees(yaw):.1f} deg")
        return abs(yaw) < tol
    def rotate_joint(self, joint: str, delta: float, duration: float = 1.0) -> bool: # -> Arm.rotate
        rate = abs(delta) / max(duration / self.model.opt.timestep, 1.0)
        return self.arm.rotate(joint, delta, rate)
    def get_state(self) -> WormState: 
        held = self.worm.held_blocks["ee2"]
        return WormState(
            tuple(self.read_joint_positions()),
            self._pivot,
            held[0] if held else None,
        )