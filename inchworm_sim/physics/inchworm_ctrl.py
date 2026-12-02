"""MuJoCo end-effector movement helpers for the inchworm arm."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Callable, Optional

import mujoco
import numpy as np

ARM_JOINTS = ("wrist1", "hand1", "top", "hand2", "wrist2")
PhysicsStep = Callable[[], None]


class Arm:
    """Drive the five arm joints toward Cartesian end-effector targets."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        viewer: Optional[object] = None,
        anchor_site: Optional[str] = "ee1_grab",
        physics_step: Optional[PhysicsStep] = None,
        marker_site: Optional[str] = None,
    ) -> None:
        self.model = model
        self.data = data
        self.viewer = viewer
        self.physics_step = physics_step
        self.marker_site = marker_site

        joint_ids = [model.joint(name).id for name in ARM_JOINTS]
        self.actuator_ids = [model.actuator(n).id for n in
                     ("wrist1_act", "hand1_act", "top_act", "hand2_act", "wrist2_act")]
        self.qpos_addresses = np.array(
            [model.jnt_qposadr[joint_id] for joint_id in joint_ids]
        )
        self.dof_addresses = np.array(
            [model.jnt_dofadr[joint_id] for joint_id in joint_ids]
        )
        self.lower_limits = model.jnt_range[joint_ids, 0]
        self.upper_limits = model.jnt_range[joint_ids, 1]
        self.joint_positions = data.qpos[self.qpos_addresses].copy()

        mujoco.mj_forward(model, data)

        # sets anchor_site_id, free_site_id, anchor_p, anchor_R
        root_id = model.joint("root").id
        self.root_qpos = model.jnt_qposadr[root_id]
        self.root_dof = model.jnt_dofadr[root_id]
        self.hold_axis = np.array([0.0, 0.0, 1.0])     
        self.set_anchor(anchor_site)                   

    def set_anchor(self, anchor_site: str) -> None:
        """Pin this foot's current world pose; the other foot becomes the free one."""
        free_site = "ee2_grab" if anchor_site == "ee1_grab" else "ee1_grab"
        mujoco.mj_forward(self.model, self.data)
        self.anchor_site_id = self.model.site(anchor_site).id
        self.free_site_id = self.model.site(free_site).id
        self.anchor_p = self.data.site_xpos[self.anchor_site_id].copy()
        self.anchor_R = self.data.site_xmat[self.anchor_site_id].reshape(3, 3).copy()

    def _pin_root(self) -> None:
        """Place the free root so the anchor site sits exactly on its stored world pose."""
        d, a = self.data, self.root_qpos
        d.qpos[a:a + 3] = 0.0
        d.qpos[a + 3:a + 7] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_kinematics(self.model, d)
        p_rel = d.site_xpos[self.anchor_site_id].copy()
        R_rel = d.site_xmat[self.anchor_site_id].reshape(3, 3).copy()
        R_root = self.anchor_R @ R_rel.T
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R_root.reshape(9))
        d.qpos[a:a + 3] = self.anchor_p - R_root @ p_rel
        d.qpos[a + 3:a + 7] = quat
        d.qvel[self.root_dof:self.root_dof + 6] = 0.0
        mujoco.mj_kinematics(self.model, d)

    def _sync_viewer(self) -> bool:
        if self.viewer is None:
            return True

        viewer = self.viewer
        with viewer.lock():
            if getattr(viewer.user_scn, "ngeom", 0) > 0:
                viewer.user_scn.geoms[0].pos[:] = self.data.site_xpos[self.free_site_id]
            if (
                self.marker_site is not None
                and getattr(viewer.user_scn, "ngeom", 0) > 1
            ):
                marker_id = self.model.site(self.marker_site).id
                viewer.user_scn.geoms[1].pos[:] = self.data.site_xpos[marker_id]

        viewer.sync()
        time.sleep(self.model.opt.timestep)
        return viewer.is_running()

    def tick(self) -> bool:
        self.data.qpos[self.qpos_addresses] = self.joint_positions
        self.data.ctrl[self.actuator_ids] = self.joint_positions
        self.data.qvel[self.dof_addresses] = 0.0
        self._pin_root()
        if self.physics_step is None:
            mujoco.mj_step(self.model, self.data)
        else:
            self.physics_step()
        self._pin_root()
        return self._sync_viewer()

    def _residual(self, q: np.ndarray, target: np.ndarray) -> np.ndarray:
        self.data.qpos[self.qpos_addresses] = q
        self._pin_root()
        pos = self.data.site_xpos[self.free_site_id]
        axis = self.data.site_xmat[self.free_site_id].reshape(3, 3)[:, 2]
        return np.concatenate((target - pos, np.cross(axis, self.hold_axis)))

    def move_to(self, target, step=0.001, rot_step=0.02, tolerance=0.003,
                max_iterations=3000, damping=1e-3, eps=1e-5) -> bool:
        """Move the free foot to a target while keeping it level (numeric Jacobian)."""
        target = np.asarray(target, dtype=float)
        if target.shape != (3,):
            raise ValueError("target must contain three coordinates")
        if step <= 0 or rot_step <= 0 or tolerance <= 0 or damping <= 0:
            raise ValueError("movement parameters must be positive")
        for _ in range(max_iterations):
            e = self._residual(self.joint_positions, target)
            distance, angle = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
            if distance < tolerance and angle < 0.03:
                return True
            J = np.empty((6, len(self.joint_positions)))
            for i in range(J.shape[1]):
                q = self.joint_positions.copy(); q[i] += eps
                J[:, i] = (self._residual(q, target) - e) / eps
            if distance > step: e[:3] *= step / distance
            if angle > rot_step: e[3:] *= rot_step / angle
            delta = -J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
            self.joint_positions = np.clip(self.joint_positions + delta, self.lower_limits, self.upper_limits)
            if not self.tick():
                return False
        limits = [n for n, q, lo, hi in zip(ARM_JOINTS, self.joint_positions, self.lower_limits, self.upper_limits)
                  if q <= lo + 1e-3 or q >= hi - 1e-3]
        print(f"move_to failed: {distance * 1000:.1f} mm, {np.degrees(angle):.1f} deg off; joints (deg): "
            + ", ".join(f"{n} {np.degrees(q):.0f} [{np.degrees(lo):.0f}, {np.degrees(hi):.0f}]"
                    for n, q, lo, hi in zip(ARM_JOINTS, self.joint_positions, self.lower_limits, self.upper_limits)))
        return False

    def rotate(self, joint: str, delta: float, rate: float = 0.003) -> bool:
        """Rotate one named joint by ``delta`` radians within its limits."""
        if joint not in ARM_JOINTS:
            raise ValueError(f"unknown arm joint {joint!r}")
        if rate <= 0:
            raise ValueError("rate must be positive")

        index = ARM_JOINTS.index(joint)
        goal = float(
            np.clip(
                self.joint_positions[index] + delta,
                self.lower_limits[index],
                self.upper_limits[index],
            )
        )
        while abs(goal - self.joint_positions[index]) > 1e-4:
            self.joint_positions[index] += np.clip(
                goal - self.joint_positions[index], -rate, rate
            )
            if not self.tick():
                return False
        return True

    def hold(self, seconds: float = 1.0) -> bool:
        """Hold the current pose for the requested duration."""
        if seconds < 0:
            raise ValueError("seconds must not be negative")
        for _ in range(int(seconds / self.model.opt.timestep)):
            if not self.tick():
                return False
        return True
