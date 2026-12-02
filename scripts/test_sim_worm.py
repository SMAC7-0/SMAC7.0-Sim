"""Tests the SimWorm class and sim_inchworm.py doing the same thing as demo_grab_multi.py with some variations in position and function calling. All actions are the same"""
import time
import mujoco, mujoco.viewer
from pathlib import Path
from inchworm_api import Foot
from inchworm_sim.core.world_grid import WorldGrid
from inchworm_sim.bridge import BLOCK_EDGE, SimBridge, create_temporary_scene
from inchworm_sim.scene_layout import WORM_DEMO_BLOCKS, ORIGIN_OFFSET
from inchworm_sim.physics.sim_inchworm import SimWorm
from behaviors.pick_rotate_place import Transfer, pick_rotate_place_once, pick, place, run

ROOT = Path(__file__).resolve().parent.parent

def require(ok: bool, action: str) -> None:
    if not ok:
        raise RuntimeError(f"failed to {action}")


scene = create_temporary_scene(WORM_DEMO_BLOCKS, ROOT / "models" / "scene.xml", origin_offset=ORIGIN_OFFSET)
try:
    model = mujoco.MjModel.from_xml_path(str(scene)); data = mujoco.MjData(model)
    bridge = SimBridge(model, data, WorldGrid(block_edge=BLOCK_EDGE, origin_offset=ORIGIN_OFFSET), tuple(WORM_DEMO_BLOCKS))
    with mujoco.viewer.launch_passive(model, data) as viewer:
        RANGES = {"wrist1": (-3.1, 3.1), "hand1": (-2.38, 2.35), "top": (-0.56, 2.50),
                "hand2": (-2.38, 2.35), "wrist2": (-3.1, 3.1)}
        for name, (lo, hi) in RANGES.items():
            model.jnt_range[model.joint(name).id] = (lo, hi)
            
        worm = SimWorm(model, data, bridge, viewer, mount_blocks=("block1", "block2"))

        # # set camera
        # viewer.cam.lookat[:] = [0.070, -0.046, 0.009]
        # viewer.cam.distance = 2.0
        # viewer.cam.azimuth = 240.0
        # viewer.cam.elevation = -23.5
        
        require(worm.arm.hold(1.0), "settle")

        # pick up block with ee2
        mujoco.mj_forward(model, data)
        top = worm._to_block(data.site_xpos[model.site("block4_pz").id])

        pick(worm, top, "block4")
        place(worm, (0.0, 1.0, top[2]), retreat=False)
        print("foot at", worm.get_foot_position())

        # switch pivot to ee2 and pick up block with ee1
        worm.set_pivot(Foot.EE2)
        require(worm.arm.hold(0.5), "settle after pivot switch")

        top = worm._to_block(data.site_xpos[model.site("block3_pz").id])
        pick(worm, top, "block3")
        place(worm, (0.0, -1.0, top[2]), retreat=False)
        print("foot at", worm.get_foot_position())

        # switch back to ee1
        worm.set_pivot(Foot.EE1)
        require(worm.arm.hold(0.5), "settle after pivot switch")

        top = worm._to_block(data.site_xpos[model.site("block2_pz").id])
        pick(worm, top, "block2")
        place(worm, (0.0, 1.0, top[2]+1.0), retreat=True)
        print("foot at", worm.get_foot_position())



        # ok = run(worm, [
        #     Transfer(pickup=top3, dropoff=(0.0, 1.0, top3[2]), block_id="block3"),
        # ])
        # print("done:", ok, "foot at", worm.get_foot_position())

        while worm.arm.tick():
            pass
finally:
    scene.unlink(missing_ok=True)