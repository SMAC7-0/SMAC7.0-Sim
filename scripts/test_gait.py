
"""Hardcoded alternating-anchor inchworm demo."""

from pathlib import Path
import time
import numpy as np

import mujoco
import mujoco.viewer


ROOT = Path(__file__).resolve().parent.parent
SCENE_PATH = ROOT / "models" / "moving-demo-scene.xml"

WALK = True

JOINT_NAMES = ("wrist1", "hand1", "top", "hand2", "wrist2")
ACTUATOR_NAMES = (
    "wrist1_act",
    "hand1_act",
    "top_act",
    "hand2_act",
    "wrist2_act",
)

# Keep your existing configurations.
EXTENDED = [0.0, -0.30, 0.60, -0.30, 0.0]
CONTRACTED = [0.0, 0.30, -0.60, 0.30, 0.0]

PHASE_DURATION = 2.0
NUMBER_OF_CYCLES = 4

# Floor settings.
FLOOR_Z = 0.0
SITE_CLEARANCE = 0.01
LOWERING_DURATION = 1.5

# Minimum distance between EE1 and EE2 grab sites.
MIN_END_SEPARATION = 0.08


def smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def interpolate(start, end, t):
    s = smoothstep(t)
    return [
        a + (b - a) * s
        for a, b in zip(start, end)
    ]


def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    qpos_addresses = [
        model.jnt_qposadr[model.joint(name).id]
        for name in JOINT_NAMES
    ]

    actuator_ids = [
        model.actuator(name).id
        for name in ACTUATOR_NAMES
    ]

    root_id = model.joint("root").id
    root_qpos = model.jnt_qposadr[root_id]
    root_dof = model.jnt_dofadr[root_id]

    ee1_site_id = model.site("ee1_grab").id
    ee2_site_id = model.site("ee2_grab").id

    def get_joint_positions():
        return [
            float(data.qpos[address])
            for address in qpos_addresses
        ]

    def get_site_position(site_id):
        return data.site_xpos[site_id].copy()

    def pin_root(position, quaternion):
        data.qpos[root_qpos:root_qpos + 3] = position
        data.qpos[root_qpos + 3:root_qpos + 7] = quaternion
        data.qvel[root_dof:root_dof + 6] = 0.0
        mujoco.mj_forward(model, data)

    def lower_site_to_floor(site_id, viewer, duration):
        """
        Move the root vertically until the selected grab site
        is at the floor height.
        """
        mujoco.mj_forward(model, data)

        start_z = float(data.qpos[root_qpos + 2])
        site_z = float(data.site_xpos[site_id][2])

        target_z = (
            start_z + FLOOR_Z + SITE_CLEARANCE - site_z
        )

        steps = max(1, int(duration / model.opt.timestep))

        print(
            f"Lowering site {model.site(site_id).name} "
            f"to floor height."
        )

        for i in range(steps):
            t = (i + 1) / steps
            s = smoothstep(t)

            data.qpos[root_qpos + 2] = (
                start_z + (target_z - start_z) * s
            )

            data.qvel[root_dof:root_dof + 6] = 0.0

            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)

    def choose_return_target():
        """
        Find the furthest point toward CONTRACTED that keeps
        EE1 and EE2 at least MIN_END_SEPARATION apart.

        EE2 remains the fixed reference point.
        """
        start = get_joint_positions()

        saved_qpos = data.qpos.copy()
        saved_qvel = data.qvel.copy()

        anchor_position = get_site_position(ee2_site_id)

        root_quaternion = data.qpos[
            root_qpos + 3:root_qpos + 7
        ].copy()

        selected_target = None
        selected_fraction = None

        # Try the full contraction first, then progressively
        # shorter movements.
        fractions = np.linspace(1.0, 0.0, 21)

        for fraction in fractions:
            candidate = [
                a + (b - a) * fraction
                for a, b in zip(start, CONTRACTED)
            ]

            data.qpos[:] = saved_qpos

            for address, value in zip(qpos_addresses, candidate):
                data.qpos[address] = value

            data.qpos[
                root_qpos + 3:root_qpos + 7
            ] = root_quaternion

            mujoco.mj_forward(model, data)

            # Translate the root to keep EE2 stationary.
            current_ee2 = get_site_position(ee2_site_id)
            correction = anchor_position - current_ee2

            data.qpos[root_qpos:root_qpos + 3] += correction

            mujoco.mj_forward(model, data)

            ee1_position = get_site_position(ee1_site_id)
            ee2_position = get_site_position(ee2_site_id)

            separation = np.linalg.norm(
                ee1_position - ee2_position
            )

            if separation >= MIN_END_SEPARATION:
                selected_target = candidate
                selected_fraction = fraction
                break

        # Restore the actual simulation state.
        data.qpos[:] = saved_qpos
        data.qvel[:] = saved_qvel
        mujoco.mj_forward(model, data)

        if selected_target is None:
            raise RuntimeError(
                "Could not find a return configuration with "
                "the required end separation. Reduce "
                "MIN_END_SEPARATION or adjust the joint poses."
            )

        print(
            f"EE1 return movement: {selected_fraction:.0%} "
            f"of full contraction."
        )

        return selected_target

    def move_phase(target, anchor, viewer):
        """
        Move the joints while keeping one end stationary.

        anchor='ee1': hold the root fixed.
        anchor='ee2': hold ee2_grab fixed.
        """

        # Release previous anchor and bring the new anchor
        # down to the floor.
        if anchor == "ee1":
            anchor_site_id = ee1_site_id
        else:
            anchor_site_id = ee2_site_id

        lower_site_to_floor(
            anchor_site_id,
            viewer,
            duration=0.35
        )

        start = get_joint_positions()
        steps = max(1, int(PHASE_DURATION / model.opt.timestep))

        anchor_position = get_site_position(anchor_site_id)

        phase_root_quat = data.qpos[
            root_qpos + 3:root_qpos + 7
        ].copy()

        phase_root_pos = data.qpos[
            root_qpos:root_qpos + 3
        ].copy()

        print(f"Moving with {anchor.upper()} anchored.")

        for i in range(steps):
            t = (i + 1) / steps
            targets = interpolate(start, target, t)

            data.ctrl[actuator_ids] = targets

            mujoco.mj_step(model, data)

            if anchor == "ee1":
                # EE1 is attached to the floor.
                pin_root(phase_root_pos, phase_root_quat)

            else:
                # Keep EE2's grab site fixed in world coordinates.
                data.qpos[
                    root_qpos + 3:root_qpos + 7
                ] = phase_root_quat

                mujoco.mj_forward(model, data)

                current_position = get_site_position(ee2_site_id)
                correction = anchor_position - current_position

                root_position = data.qpos[
                    root_qpos:root_qpos + 3
                ].copy()

                pin_root(
                    root_position + correction,
                    phase_root_quat
                )

            viewer.sync()
            time.sleep(model.opt.timestep)

        # Report the final separation.
        mujoco.mj_forward(model, data)

        separation = np.linalg.norm(
            get_site_position(ee1_site_id)
            - get_site_position(ee2_site_id)
        )

        print(f"Final EE separation: {separation:.3f} m")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.21, 0.09, 0.20]
        viewer.cam.distance = 1.35
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -25

        if not WALK:
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
            return

        # Lower EE1 to the floor before starting.
        lower_site_to_floor(
            ee1_site_id,
            viewer,
            duration=LOWERING_DURATION
        )

        for cycle in range(NUMBER_OF_CYCLES):
            if not viewer.is_running():
                break

            print(f"\n--- Inchworm cycle {cycle + 1} ---")

            # 1. EE1 holds the floor; EE2 moves forward.
            move_phase(
                EXTENDED,
                anchor="ee1",
                viewer=viewer
            )

            if not viewer.is_running():
                break

            # 2. EE2 takes the floor; EE1 moves forward,
            # stopping short of EE2.
            return_target = choose_return_target()

            move_phase(
                return_target,
                anchor="ee2",
                viewer=viewer
            )

        print("Stepping demo finished.")

        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
