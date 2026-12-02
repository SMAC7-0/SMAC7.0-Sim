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

def mount_foot_on_block(model, data, block_id="block1", foot="ee1", face="pz") -> None:
    mujoco.mj_forward(model, data)
    target = data.site_xpos[model.site(f"{block_id}_{face}").id].copy()
    current = data.site_xpos[model.site(f"{foot}_grab").id].copy()
    adr = model.jnt_qposadr[model.joint("root").id]
    data.qpos[adr:adr + 3] += target - current       # root position is in world coordinates
    mujoco.mj_forward(model, data)

class SimWorm(WormInterface):
    BLOCK_EDGE = 0.0742
    GRAB_CLEARANCE = 0.003
    FOOT_JOINTS = {"ee1": "wrist1", "ee2": "wrist2"}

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
        self.align_gripper(0.0)                       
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
        return self._to_block(self.data.site_xpos[self.model.site(f"{self.free_foot.value}_grab").id])
    
    def close_gripper(self, foot: Foot) -> Optional[str]: 
        return self.bridge.grab_nearest_block(foot.value)
    
    def open_gripper(self, foot: Foot) -> None:
        self.bridge.release_held_block(foot.value)

    def set_pivot(self, foot: Foot) -> None:
        if foot not in (Foot.EE1, Foot.EE2):
            raise ValueError(f"invalid pivot foot {foot}")
        self._pivot = foot
        self.arm.set_anchor(f"{foot.value}_grab")

    def move_foot_to(self, target: Vec3, duration: float = 1.5) -> bool: # -> Arm.move_to
        return self.arm.move_to(self._to_world(target))
    
    def align_gripper(self, yaw: float = 0.0, tol: float = np.radians(3.0), max_iters: int = 6) -> bool:
        foot = self.free_foot.value
        wrist = self.FOOT_JOINTS[foot]
        i = ["wrist1", "hand1", "top", "hand2", "wrist2"].index(wrist)
        wrap = lambda a: float((a + np.pi / 4) % (np.pi / 2) - np.pi / 4)

        def error() -> float:
            mujoco.mj_forward(self.model, self.data)
            g = self.data.site_xmat[self.model.site(f"{foot}_grab_pz").id].reshape(3, 3)
            return wrap(yaw - np.arctan2(g[1, 0], g[0, 0]))

        def best_delta(err: float, gain: float) -> Optional[float]:
            """Smallest wrist turn that aligns the grid (equivalent every 90 deg) and stays in range."""
            q, lo, hi = self.arm.joint_positions[i], self.arm.lower_limits[i], self.arm.upper_limits[i]
            options = [-err / gain + k * np.pi / 2 for k in (-2, -1, 0, 1, 2)]
            reachable = [d for d in options if lo <= q + d <= hi]
            return min(reachable, key=abs) if reachable else None

        err = error()
        print(f"align_gripper: {foot} before: yaw error {np.degrees(err):.1f} deg, "
              f"{wrist} at {np.degrees(self.arm.joint_positions[i]):.0f} deg")
        gain, probe = None, np.radians(10.0)
        for _ in range(max_iters):
            if abs(err) < tol:
                break
            if gain is None:                              # measure how much wrist motion changes the error
                step = probe if self.arm.joint_positions[i] + probe <= self.arm.upper_limits[i] else -probe
                if not self.arm.rotate(wrist, float(step)):
                    return False
                new = error()
                gain = wrap(new - err) / step
                print(f"align_gripper: measured gain {gain:+.2f}")
                if abs(gain) < 0.3:
                    return False
                err = new
                continue
            delta = best_delta(err, gain)
            if delta is None:
                print(f"align_gripper: no turn of {wrist} aligns the grid within its range")
                return False
            if not self.arm.rotate(wrist, float(delta)):
                return False
            err = error()
        print(f"align_gripper: {foot} after: yaw error {np.degrees(err):.1f} deg")
        return abs(err) < tol
    
    def rotate_joint(self, joint: str, delta: float, duration: float = 1.0) -> bool:
        if abs(delta) < 1e-6:
            return True
        rate = abs(delta) / max(duration / self.model.opt.timestep, 1.0)
        return self.arm.rotate(joint, delta, rate)
    
    def get_state(self) -> WormState: 
        held = self.worm.held_blocks[self.free_foot.value]
        return WormState(
            tuple(self.read_joint_positions()),
            self._pivot,
            held[0] if held else None,
        )