
"""Tests the SimWorm class and sim_inchworm.py doing the same thing as demo_grab_multi.py with some variations in position and function calling. All actions are the same"""

import time
import mujoco, mujoco.viewer
from pathlib import Path
from inchworm_api import Foot
from inchworm_sim.core.world_grid import WorldGrid
from inchworm_sim.bridge import BLOCK_EDGE, SimBridge, create_temporary_scene
from inchworm_sim.scene_layout import WALK_DEMO_BLOCKS, ORIGIN_OFFSET
from inchworm_sim.physics.sim_inchworm import SimWorm
from behaviors.transfer_block import Transfer, run
from behaviors.primitives import pick, place
from inchworm_sim.env import SMACEnv
from inchworm_sim.core.comm import MapLayout

ROOT = Path(__file__).resolve().parent.parent

def require(ok: bool, action: str) -> None:
    if not ok:
        raise RuntimeError(f"failed to {action}")

import numpy as np

def set_viewer_camera(viewer, pos, xyaxes, distance=2.0):
    pos = np.array(pos, dtype=float)

    right = np.array(xyaxes[:3], dtype=float)
    up = np.array(xyaxes[3:], dtype=float)

    right /= np.linalg.norm(right)
    up /= np.linalg.norm(up)

    z_axis = np.cross(right, up)
    z_axis /= np.linalg.norm(z_axis)

    forward = -z_axis

    azimuth = np.degrees(
        np.arctan2(z_axis[1], z_axis[0])
    )

    elevation = -np.degrees(
        np.arcsin(z_axis[2])
    )

    lookat = pos + forward * distance

    viewer.cam.lookat[:] = lookat
    viewer.cam.distance = distance
    viewer.cam.azimuth = azimuth
    viewer.cam.elevation = elevation


scene = create_temporary_scene(WALK_DEMO_BLOCKS, ROOT / "models" / "scene.xml", origin_offset=ORIGIN_OFFSET)

try:
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)

    world_grid = WorldGrid(
        block_edge=BLOCK_EDGE,
        origin_offset=ORIGIN_OFFSET
    )

    bridge = SimBridge(
        model,
        data,
        world_grid,
        tuple(WALK_DEMO_BLOCKS)
    )

    env = SMACEnv(
        model,
        data,
        bridge,
        supply_blocks=("block7",),
        show_colors=True,
        show_flashes=True,
        map_layout=MapLayout(
            size=(12, 12, 4),
            origin=(0, 0, 0)
        )
    )

    with mujoco.viewer.launch_passive(model, data, key_callback=env.on_key) as viewer:
        env.attach_viewer(viewer)

        worm = SimWorm(
            model,
            data,
            bridge,
            viewer,
            mount_blocks=("block1", "block2")
        )

        set_viewer_camera(
            viewer,
            pos=[0.447, -1.700, 0.691],
            xyaxes=[
                1.000, 0.026, 0.000,
                -0.008, 0.288, 0.958
            ],
            distance=2.0
        )

        require(worm.arm.hold(3.0), "settle")

        # walk
        hover = 1.0
        clearance = 0.04

        mujoco.mj_forward(model, data)

        def walk_path(walk_path):
            for block in walk_path:
                mujoco.mj_forward(model, data)

                x, y, z = worm._to_block(data.site_xpos[model.site(f"{block}_pz").id])
                require(worm.move_foot_to((x, y, z + hover)), "move above block")
                require(worm.align_gripper(0.0), "align to grid")
                require(worm.move_foot_to((x, y, z + clearance)), "lower onto block")
                require(worm.arm.hold(0.5), "settle on block")

                worm.set_pivot(Foot.EE2 if worm._pivot == Foot.EE1 else Foot.EE1)
                require(worm.arm.hold(0.5), "settle after pivot switch")

                print("foot at", worm.get_foot_position())

        def walk_path_with_block(walk_path, carrying_foot):
            for block in walk_path:
                block_shift = 1.0 if worm.free_foot == carrying_foot else 0.0
                mujoco.mj_forward(model, data)

                x, y, z = worm._to_block(data.site_xpos[model.site(f"{block}_pz").id])
                require(worm.move_foot_to((x, y, z + block_shift + hover)), "move above block while carrying")

                # Do not realign the gripper holding the block.
                require(worm.align_gripper(0.0), "align gripper")

                require(worm.move_foot_to((x, y, z + block_shift + clearance)), "lower onto block while carrying")
                require(worm.arm.hold(0.5), "settle while carrying")

                worm.set_pivot(Foot.EE2 if worm._pivot == Foot.EE1 else Foot.EE1)
                require(worm.arm.hold(0.5), "settle after pivot switch")

                print("carrying foot:", carrying_foot, "free foot:", worm.free_foot)

        # walk to end of path
        WALK_PATH1 = ["block4", "block3", "block6", "block5"]
        walk_path(WALK_PATH1)

        # pick up and place block 7 on block 6
        top1 = worm._to_block(data.site_xpos[model.site("block7_pz").id])
        target = worm._to_block(data.site_xpos[model.site("block6_pz").id])

        target_world = world_grid.grid_to_world(world_grid.blocks_by_id["block7"].grid_pos)
        target_coord = world_grid.world_to_grid(target_world + np.array([0.0, 0.0, BLOCK_EDGE]))

        ok = run(worm, [
            Transfer(
                pickup=top1,
                dropoff=(target[0], target[1], target[2] + 1.0),
                block_id="block7",
                retreat=False,
                target_coord=target_coord
            ),
        ], env=env)

        print("done:", ok, "foot at", worm.get_foot_position())

        # go back to start and show 3 dimensional pick and place
        worm.set_pivot(Foot.EE2 if worm._pivot == Foot.EE1 else Foot.EE1)
        require(worm.arm.hold(0.5), "settle after pivot switch")

        WALK_PATH2 = ["block3", "block4", "block2", "block3"]
        walk_path(WALK_PATH2)

        # Environmental change: block1 becomes available supply material.
        env.make_supply("block1")

        # pick up block1 and carry it to block7
        mujoco.mj_forward(model, data)

        top2 = worm._to_block(data.site_xpos[model.site("block1_pz").id])

        # pick up block1
        pick(worm, top2, block_id="block1")
        print("Picked up block1")

        # Record the physical foot holding the block.
        carrying_foot = worm.free_foot

        # walk while carrying block1
        WALK_PATH3 = ["block2", "block5", "block3", "block7", "block5"]
        walk_path_with_block(WALK_PATH3, carrying_foot)

        # place block1 beside block7
        mujoco.mj_forward(model, data)

        target = worm._to_block(data.site_xpos[model.site("block6_pz").id])
        target_dropoff = (target[0], target[1] + 1.0, target[2])

        # Ensure the carrying foot is the free foot used by place().
        placement_pivot = Foot.EE2 if carrying_foot == Foot.EE1 else Foot.EE1
        if worm._pivot != placement_pivot:
            worm.set_pivot(placement_pivot)
            require(worm.arm.hold(0.5), "settle before placement")

        # Convert the placement position into a world-grid coordinate.
        target_world = worm._to_world(target_dropoff)
        target_coord = world_grid.world_to_grid(target_world)

        env.announce_target(target_coord)
        require(worm.arm.hold(0.5), "settle before placing block1")

        place(worm, target_dropoff, retreat=True), "place block1"

        while worm.arm.tick():
            env.step()

finally:
    scene.unlink(missing_ok=True)