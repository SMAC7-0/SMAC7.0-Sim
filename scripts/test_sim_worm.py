"""Tests the SimWorm class and sim_inchworm.py doing the same thing as demo_grab_multi.py with some variations in position and function calling. All actions are the same"""
import time
import mujoco, mujoco.viewer
from pathlib import Path
from inchworm_api import Foot
from inchworm_sim.core.world_grid import WorldGrid
from inchworm_sim.bridge import BLOCK_EDGE, SimBridge, create_temporary_scene
from inchworm_sim.scene_layout import WALK_DEMO_BLOCKS, WORM_DEMO_BLOCKS, ORIGIN_OFFSET
from inchworm_sim.physics.sim_inchworm import SimWorm
from behaviors.transfer_block import Transfer, transfer_block, pick, place, run

ROOT = Path(__file__).resolve().parent.parent

def require(ok: bool, action: str) -> None:
    if not ok:
        raise RuntimeError(f"failed to {action}")

import numpy as np
def set_viewer_camera(viewer, pos, xyaxes, distance=2.0):
    pos = np.array(pos, dtype=float)

    right = np.array(xyaxes[:3], dtype=float)
    up = np.array(xyaxes[3:], dtype=float)

    # Normalize camera axes
    right /= np.linalg.norm(right)
    up /= np.linalg.norm(up)

    # Camera's local positive Z axis
    z_axis = np.cross(right, up)
    z_axis /= np.linalg.norm(z_axis)

    # Camera forward direction
    forward = -z_axis

    # Calculate azimuth and elevation
    azimuth = np.degrees(
        np.arctan2(z_axis[1], z_axis[0])
    )

    elevation = -np.degrees(
        np.arcsin(z_axis[2])
    )

    # Calculate the target point
    lookat = pos + forward * distance

    viewer.cam.lookat[:] = lookat
    viewer.cam.distance = distance
    viewer.cam.azimuth = azimuth
    viewer.cam.elevation = elevation


# scene = create_temporary_scene(WORM_DEMO_BLOCKS, ROOT / "models" / "scene.xml", origin_offset=ORIGIN_OFFSET)
scene = create_temporary_scene(WALK_DEMO_BLOCKS, ROOT / "models" / "scene.xml", origin_offset=ORIGIN_OFFSET)
try:
    model = mujoco.MjModel.from_xml_path(str(scene)); data = mujoco.MjData(model)
    bridge = SimBridge(model, data, WorldGrid(block_edge=BLOCK_EDGE, origin_offset=ORIGIN_OFFSET), tuple(WALK_DEMO_BLOCKS))
    with mujoco.viewer.launch_passive(model, data) as viewer:
        RANGES = {"wrist1": (-3.1, 3.1), "hand1": (-2.38, 2.35), "top": (-0.56, 2.50),
                "hand2": (-2.38, 2.35), "wrist2": (-3.1, 3.1)}
        for name, (lo, hi) in RANGES.items():
            model.jnt_range[model.joint(name).id] = (lo, hi)
            
        worm = SimWorm(model, data, bridge, viewer, mount_blocks=("block1", "block2"))
        set_viewer_camera(
            viewer,
            pos=[0.447, -1.700, 0.691],
            xyaxes=[
                1.000, 0.026, 0.000,
                -0.008, 0.288, 0.958
            ],
            distance=2.0
        )
        
        require(worm.arm.hold(1.0), "settle")

        # walk
        WALK_PATH = ["block4", "block3", "block6", "block5", "block8", "block7", "block10", "block9"]
        hover = 1.0
        clearance = 0.04

        mujoco.mj_forward(model, data)

        for block in WALK_PATH:
            x, y, z = worm._to_block(data.site_xpos[model.site(f"{block}_pz").id])
            require(worm.move_foot_to((x, y, z + hover)), "move above block")
            require(worm.align_gripper(0.0), "align to grid") 
            require(worm.move_foot_to((x, y, z + clearance)), "lower onto block")
            require(worm.arm.hold(0.5), "settle on block")
            worm.set_pivot(Foot.EE2 if worm._pivot == Foot.EE1 else Foot.EE1)
            require(worm.arm.hold(0.5), "settle after pivot switch")
            print("foot at", worm.get_foot_position())



        # # pick up block with ee2
        # mujoco.mj_forward(model, data)
        top1 = worm._to_block(data.site_xpos[model.site("block11_pz").id])
        target = worm._to_block(data.site_xpos[model.site("block10_pz").id])

        # pick(worm, top1, "block4")
        # place(worm, (0.0, 1.0, top1[2]), retreat=False)
        # print("foot at", worm.get_foot_position())

        # # switch pivot to ee2 and pick up block with ee1
        # worm.set_pivot(Foot.EE2)
        # require(worm.arm.hold(0.5), "settle after pivot switch")

        # top2 = worm._to_block(data.site_xpos[model.site("block3_pz").id])
        # pick(worm, top2, "block3")
        # place(worm, (0.0, -1.0, top2[2]), retreat=False)
        # print("foot at", worm.get_foot_position())

        # # switch back to ee1
        # worm.set_pivot(Foot.EE1)
        # require(worm.arm.hold(0.5), "settle after pivot switch")

        # top3 = worm._to_block(data.site_xpos[model.site("block2_pz").id])
        # pick(worm, top3, "block2")
        # place(worm, (0.0, 1.0, top3[2]+1.0), retreat=True)
        # print("foot at", worm.get_foot_position())

        ok = run(worm, [
            Transfer(pickup=top1, dropoff=(target[0], target[1], target[2]+1.0), block_id="block11", retreat=True),
        ])
        print("done:", ok, "foot at", worm.get_foot_position())

        while worm.arm.tick():
            pass
finally:
    scene.unlink(missing_ok=True)