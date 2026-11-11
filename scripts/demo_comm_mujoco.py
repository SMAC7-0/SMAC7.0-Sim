"""Place a supply block and watch the simulated UART handshake recolor blocks.

Gray is SUPPLY, yellow UNPLACED, blue PLACING, and green STRUCTURE; a block
flashes white whenever it transmits a frame.
"""

import time
from pathlib import Path
from typing import Dict

import mujoco
import mujoco.viewer
import numpy as np

from inchworm_sim.bridge import BLOCK_EDGE, SimBridge, create_temporary_scene
from inchworm_sim.core.block_agent import BlockAgent, BlockState
from inchworm_sim.core.comm import CommBusManager, MapCell, MapGrid, MapLayout
from inchworm_sim.core.inchworm_agent import InchwormAgent
from inchworm_sim.core.world_grid import WorldGrid
from inchworm_sim.physics.comm_visualizer import MuJoCoVisualObserver
from inchworm_sim.physics.inchworm_ctrl import Arm
from inchworm_sim.scene_layout import MULTI_BLOCK_DEMO_BLOCKS, ORIGIN_OFFSET

ROOT = Path(__file__).resolve().parent.parent
SEED_BLOCK = "block1"
SUPPLY_BLOCK = "block5"
INCHWORM_ID = 1
MAP_SIZE = (8, 8, 4)
MAP_ORIGIN = (0, 0, 0)
# 9600 baud moves about 960 bytes/s, roughly 2 bytes per 2 ms physics step.
BYTES_PER_TICK = 2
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


def build_seed_map(world_grid: WorldGrid, layout: MapLayout) -> MapGrid:
    """Return the preloaded seed map; a diagnostic shortcut, not a global planner."""
    seed_map = layout.empty_map(MapCell.NOT_WALKABLE)
    for x in range(layout.size[0]):
        for y in range(layout.size[1]):
            seed_map[x][y][0] = MapCell.WALKABLE
    for block_id, grid_block in world_grid.blocks_by_id.items():
        x, y, z = layout.to_map_index(grid_block.grid_pos)
        if block_id == SUPPLY_BLOCK:
            seed_map[x][y][z] = MapCell.SUPPLY_DEPOT
            continue
        seed_map[x][y][z] = MapCell.NOT_WALKABLE
        above = (grid_block.grid_pos[0], grid_block.grid_pos[1], grid_block.grid_pos[2] + 1)
        if z + 1 < layout.size[2] and world_grid.is_empty(above):
            seed_map[x][y][z + 1] = MapCell.WALKABLE
    return seed_map


def main() -> None:
    scene_path = create_temporary_scene(
        MULTI_BLOCK_DEMO_BLOCKS,
        ROOT / "models" / "scene.xml",
        origin_offset=ORIGIN_OFFSET,
    )
    try:
        model = mujoco.MjModel.from_xml_path(str(scene_path))
        data = mujoco.MjData(model)
        world_grid = WorldGrid(block_edge=BLOCK_EDGE, origin_offset=ORIGIN_OFFSET)
        bridge = SimBridge(model, data, world_grid, tuple(MULTI_BLOCK_DEMO_BLOCKS))

        layout = MapLayout(size=MAP_SIZE, origin=MAP_ORIGIN)
        seed_map = build_seed_map(world_grid, layout)
        block_agents: Dict[str, BlockAgent] = {}
        for block_id in MULTI_BLOCK_DEMO_BLOCKS:
            if block_id == SUPPLY_BLOCK:
                agent = BlockAgent(
                    block_id, layout, new_block_retry_ticks=NEW_BLOCK_RETRY_TICKS
                )
            else:
                agent = BlockAgent(
                    block_id,
                    layout,
                    BlockState.STRUCTURE,
                    seed_map=seed_map,
                    coord=world_grid.blocks_by_id[block_id].grid_pos,
                    new_block_retry_ticks=NEW_BLOCK_RETRY_TICKS,
                )
            block_agents[block_id] = agent
        inchworm = InchwormAgent(INCHWORM_ID, layout)

        bus = CommBusManager(world_grid, bytes_per_tick=BYTES_PER_TICK)
        for agent in block_agents.values():
            bus.register_block(agent)
        bus.register_inchworm(inchworm)
        bus.rebuild_links()
        print(f"SEED: {SEED_BLOCK} | SUPPLY: {SUPPLY_BLOCK} | links={len(bus.links) // 2}")

        with mujoco.viewer.launch_passive(model, data) as viewer:
            observer = MuJoCoVisualObserver(
                model,
                block_agents,
                lock=viewer.lock,
                initial_states={
                    block_id: agent.state for block_id, agent in block_agents.items()
                },
            )
            bus.add_observer(observer)

            def tick() -> None:
                bus.step()
                for agent in block_agents.values():
                    agent.step_comm()
                observer.update(model.opt.timestep)
                bridge.step()

            arm = Arm(
                model,
                data,
                viewer,
                physics_step=tick,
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
                    np.array((ee_position[0], ee_position[1], target_position[2] + 0.10))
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
                raise RuntimeError(f"expected to grab {SUPPLY_BLOCK}, got {held_block!r}")
            held_face = bridge.worm.held_blocks["ee2"][1]
            bus.rebuild_links()
            bus.attach_inchworm(inchworm.agent_id, SUPPLY_BLOCK, held_face)

            print(f"COMM: 0xFA block location {target_coord} -> {SUPPLY_BLOCK}.{held_face}")
            inchworm.send_block_location(target_coord)
            _require_movement(arm.hold(HANDSHAKE_SETTLE_TIME), "wait for 0xFA")
            print("COMM: 0xFB being placed")
            inchworm.send_being_placed()
            _require_movement(arm.hold(HANDSHAKE_SETTLE_TIME), "wait for 0xFB")
            print(f"COMM: {SUPPLY_BLOCK} is {block_agents[SUPPLY_BLOCK].state.name}")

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

            placed_cell = bridge.release_held_block("ee2")
            if placed_cell is None:
                raise RuntimeError(f"bridge did not release {SUPPLY_BLOCK}")
            if placed_cell != target_coord:
                print(
                    f"COMM WARNING: {SUPPLY_BLOCK} placed at {placed_cell}, "
                    f"but announced {target_coord}"
                )
            bus.rebuild_links()

            snapshot = None
            elapsed = 0.0
            while snapshot is None and elapsed < SNAPSHOT_TIMEOUT:
                if not arm.tick():
                    return
                snapshot = inchworm.poll_map_snapshot()
                elapsed += model.opt.timestep
            if snapshot is None:
                print(f"COMM TIMEOUT: no 0xFC snapshot after {SNAPSHOT_TIMEOUT:.1f} s")
            else:
                x, y, z = layout.to_map_index(target_coord)
                print(
                    f"COMM: inchworm received snapshot after {elapsed:.3f} s; "
                    f"cell {target_coord} = {snapshot[x][y][z]}"
                )
            bus.detach_inchworm(inchworm.agent_id)

            _require_movement(
                arm.move_to(return_position, **SLOW_MOVE),
                "move away from the placed block",
            )
            states = {block_id: agent.state.name for block_id, agent in block_agents.items()}
            print(f"COMM STATES: {states}")

            while viewer.is_running():
                tick()
                viewer.sync()
                time.sleep(model.opt.timestep)
    finally:
        scene_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
