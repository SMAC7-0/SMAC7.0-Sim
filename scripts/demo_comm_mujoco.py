"""Place a supply block and watch the simulated UART handshake recolor blocks.

Gray is SUPPLY, yellow UNPLACED, blue PLACING, and green STRUCTURE; a block
flashes white whenever it transmits a frame. Press 7 to toggle the state
colors and 8 to toggle the flashes; ``--no-comm-vis`` starts with both off.

This is the reference for adding comms to a demo: build the ``SimBridge``,
wrap it in ``SMACEnv``, and keep using ``bridge.step`` / ``Arm`` as before.
"""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from inchworm_sim.bridge import BLOCK_EDGE, SimBridge, create_temporary_scene
from inchworm_sim.core.comm import MapLayout
from inchworm_sim.core.world_grid import WorldGrid
from inchworm_sim.env import SMACEnv
from inchworm_sim.physics.inchworm_ctrl import Arm
from inchworm_sim.scene_layout import MULTI_BLOCK_DEMO_BLOCKS, ORIGIN_OFFSET

ROOT = Path(__file__).resolve().parent.parent
SEED_BLOCK = "block1"
SUPPLY_BLOCK = "block5"
MAP_SIZE = (8, 8, 4)
MAP_ORIGIN = (0, 0, 0)
NEW_BLOCK_RETRY_TICKS = 500
HANDSHAKE_SETTLE_TIME = 0.5  # seconds
SNAPSHOT_TIMEOUT = 10.0  # seconds
SLOW_MOVE = {
    "step": 0.0005,
    "rot_step": 0.01,
    "tolerance": 0.0015,
    "max_iterations": 6000,
}


def _require_movement(result: bool, action: str) -> None:
    if not result:
        raise RuntimeError(f"arm failed to {action}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--no-comm-vis",
        action="store_true",
        help="start with comm state colors and transmit flashes off",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_path = create_temporary_scene(
        MULTI_BLOCK_DEMO_BLOCKS,
        ROOT / "models" / "scene.xml",
        origin_offset=ORIGIN_OFFSET,
    )
    try:
        model = mujoco.MjModel.from_xml_path(str(scene_path))
        data = mujoco.MjData(model)
        
        root = model.jnt_qposadr[model.joint("root").id]
        data.qpos[root:root + 3] = (0.2113, 0.0913, -0.053)   # the old ee1 start position
        data.qpos[root + 3:root + 7] = (1, 0, 0, 0)           # the old orientation (no yaw)
        mujoco.mj_forward(model, data)
        
        world_grid = WorldGrid(block_edge=BLOCK_EDGE, origin_offset=ORIGIN_OFFSET)
        bridge = SimBridge(model, data, world_grid, tuple(MULTI_BLOCK_DEMO_BLOCKS))
        env = SMACEnv(
            model,
            data,
            bridge,
            supply_blocks=(SUPPLY_BLOCK,),
            show_colors=not args.no_comm_vis,
            show_flashes=not args.no_comm_vis,
            map_layout=MapLayout(size=MAP_SIZE, origin=MAP_ORIGIN),
            new_block_retry_ticks=NEW_BLOCK_RETRY_TICKS,
        )
        print(
            f"SEED: {SEED_BLOCK} | SUPPLY: {SUPPLY_BLOCK} | "
            f"links={len(env.bus.links) // 2}"
        )

        with mujoco.viewer.launch_passive(
            model, data, key_callback=env.on_key
        ) as viewer:
            env.attach_viewer(viewer)
            arm = Arm(
                model,
                data,
                viewer,
                physics_step=bridge.step,
                marker_site=f"{SUPPLY_BLOCK}_pz",
            )
            _require_movement(arm.hold(1.0), "settle")

            target_site = model.site(f"{SUPPLY_BLOCK}_pz").id
            mujoco.mj_forward(model, data)
            target_position = data.site_xpos[target_site].copy()
            ee_position = data.site_xpos[model.site("ee2_grab").id].copy()
            target_coord = world_grid.blocks_by_id[SUPPLY_BLOCK].grid_pos

            print(f"Moving to {SUPPLY_BLOCK}...")
            _require_movement(
                arm.move_to(
                    np.array(
                        (ee_position[0], ee_position[1], target_position[2] + 0.10)
                    )
                ),
                "move up",
            )
            _require_movement(
                arm.move_to(target_position + np.array((0.0, 0.0, 0.10))),
                "move over the supply block",
            )
            _require_movement(
                arm.move_to(target_position + np.array((0.0, 0.0, 0.003))),
                "move down onto the supply block",
            )

            held_block = bridge.grab_nearest_block("ee2")
            if held_block != SUPPLY_BLOCK:
                raise RuntimeError(
                    f"expected to grab {SUPPLY_BLOCK}, got {held_block!r}"
                )
            held_face = bridge.worm.held_blocks["ee2"][1]

            print(
                f"COMM: 0xFA block location {target_coord} -> {SUPPLY_BLOCK}.{held_face}"
            )
            env.announce_target(target_coord)
            _require_movement(arm.hold(HANDSHAKE_SETTLE_TIME), "wait for 0xFA")
            print("COMM: 0xFB being placed")
            env.send_being_placed()
            _require_movement(arm.hold(HANDSHAKE_SETTLE_TIME), "wait for 0xFB")
            print(f"COMM: {SUPPLY_BLOCK} is {env.block_states()[SUPPLY_BLOCK].name}")

            _require_movement(arm.hold(0.3), "stabilize the grabbed block")
            print(f"Swinging {SUPPLY_BLOCK} sideways...")
            _require_movement(
                arm.move_to(target_position + np.array((0.0, 0.0, 0.12))),
                "lift the grabbed block",
            )
            mujoco.mj_forward(model, data)
            return_position = data.site_xpos[model.site("ee2_grab").id].copy()
            _require_movement(arm.rotate("wrist1", np.pi / 2), "swing sideways")
            _require_movement(
                arm.move_to(return_position, **SLOW_MOVE),
                "return to the lifted position",
            )
            _require_movement(
                arm.move_to(
                    np.array(
                        (
                            return_position[0],
                            return_position[1],
                            target_position[2] + 0.003,
                        )
                    ),
                    **SLOW_MOVE,
                ),
                "lower the grabbed block",
            )

            snapshots_before = env.snapshots_received
            placed_cell = bridge.release_held_block("ee2")
            if placed_cell is None:
                raise RuntimeError(f"bridge did not release {SUPPLY_BLOCK}")

            elapsed = 0.0
            while (
                env.snapshots_received == snapshots_before
                and elapsed < SNAPSHOT_TIMEOUT
            ):
                if not arm.tick():
                    return
                elapsed += model.opt.timestep
            if env.snapshots_received == snapshots_before:
                print(f"COMM TIMEOUT: no 0xFC snapshot after {SNAPSHOT_TIMEOUT:.1f} s")
            else:
                x, y, z = env.layout.to_map_index(target_coord)
                print(
                    f"COMM: inchworm received snapshot after {elapsed:.3f} s; "
                    f"cell {target_coord} = {env.latest_snapshot[x][y][z]}"
                )

            _require_movement(
                arm.move_to(return_position, **SLOW_MOVE),
                "move away from the placed block",
            )
            states = {
                block_id: state.name for block_id, state in env.block_states().items()
            }
            print(f"COMM STATES: {states}")

            while viewer.is_running():
                env.step()
                viewer.sync()
                time.sleep(model.opt.timestep)
    finally:
        scene_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
