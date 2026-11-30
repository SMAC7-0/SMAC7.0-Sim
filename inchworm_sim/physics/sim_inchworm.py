"""SimWorm: WormInterface over MujocoWorm + Arm + SimBridge.

Hides SimBridge (hardware has no bridge). Converts block units -> meters and
interpolates joint motion over `duration`.
"""

from typing import List, Optional

import mujoco
import numpy as np

from inchworm_api import Foot, WormInterface, WormState
from inchworm_api.frames import Vec3, HOME
from inchworm_sim.bridge import SimBridge
from inchworm_sim.physics.inchworm_ctrl import Arm
from inchworm_sim.physics.mujoco_inchworm import MujocoWorm


class SimWorm(WormInterface):
    BLOCK_EDGE = 0.0742
    GRAB_CLEARANCE = 0.003

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 bridge: SimBridge, viewer: Optional[object] = None) -> None:
        self.model, self.data, self.bridge = model, data, bridge
        self.worm = bridge.worm
        self.arm = Arm(model, data, viewer=viewer, physics_step=bridge.step)
        mujoco.mj_forward(model, data)
        self._home_world = data.site_xpos[model.site("ee2_grab").id].copy()  # set HOME (1,0,0) == where ee2_grab is at startup
        self._pivot = Foot.EE1

    def _to_world(self, p: Vec3) -> np.ndarray:
        """Convert block units (pivot frame) to MuJoCo world meters."""
        return self._home_world + (np.asarray(p, dtype=float) - np.asarray(HOME)) * self.BLOCK_EDGE

    def _to_block(self, w: np.ndarray) -> Vec3:
        """Convert MuJoCo world meters to block units (pivot frame)."""
        p = (np.asarray(w, dtype=float) - self._home_world) / self.BLOCK_EDGE + np.asarray(HOME)
        return tuple(float(v) for v in p)

    def send_joint_positions(self, thetas: List[float], duration: float = 1.0) -> None: ...
    def read_joint_positions(self) -> List[float]: ...
    def close_gripper(self, foot: Foot) -> Optional[str]: ...   # -> bridge.grab_nearest_block
    def open_gripper(self, foot: Foot) -> None: ...             # -> bridge.release_held_block
    def set_pivot(self, foot: Foot) -> None: ...                # TODO: needs ee1 gripper + Arm IK from either foot
    def move_foot_to(self, target: Vec3, duration: float = 1.5) -> bool: # -> Arm.move_to
        return self.arm.move_to(self._to_world(target))
    def rotate_joint(self, joint: str, delta: float, duration: float = 1.0) -> bool: ...  # -> Arm.rotate
    def get_state(self) -> WormState: ...