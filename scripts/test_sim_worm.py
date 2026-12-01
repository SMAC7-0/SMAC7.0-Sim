"""Tests the SimWorm class and sim_inchworm.py doing the same thing as demo_grab_multi.py with some variations in position and function calling. All actions are the same"""
import time
import mujoco, mujoco.viewer
from pathlib import Path
from inchworm_api import Foot
from inchworm_sim.core.world_grid import WorldGrid
from inchworm_sim.bridge import BLOCK_EDGE, SimBridge, create_temporary_scene
from inchworm_sim.scene_layout import WORM_DEMO_BLOCKS, ORIGIN_OFFSET
from inchworm_sim.physics.sim_inchworm import SimWorm
from behaviors.pick_rotate_place import Transfer, pick_rotate_place_once, run

ROOT = Path(__file__).resolve().parent.parent
TARGET_BLOCK = "block3"

def require(ok: bool, action: str) -> None:
    if not ok:
        raise RuntimeError(f"failed to {action}")


scene = create_temporary_scene(WORM_DEMO_BLOCKS, ROOT / "models" / "scene.xml", origin_offset=ORIGIN_OFFSET)
try:
    model = mujoco.MjModel.from_xml_path(str(scene)); data = mujoco.MjData(model)
    bridge = SimBridge(model, data, WorldGrid(block_edge=BLOCK_EDGE, origin_offset=ORIGIN_OFFSET), tuple(WORM_DEMO_BLOCKS))
    with mujoco.viewer.launch_passive(model, data) as viewer:
        worm = SimWorm(model, data, bridge, viewer, mount_blocks=("block1", "block2"))
        require(worm.arm.hold(1.0), "settle")

        # pick up block with ee2
        mujoco.mj_forward(model, data)
        top = worm._to_block(data.site_xpos[model.site(f"{TARGET_BLOCK}_pz").id])
        ok = pick_rotate_place_once(
            worm, Transfer(pickup=top, dropoff=(0.0, 1.0, top[2]), block_id=TARGET_BLOCK))
        print("done:", ok, "foot at", worm.get_foot_position())

        while viewer.is_running():
            bridge.step(); viewer.sync(); time.sleep(model.opt.timestep)
finally:
    scene.unlink(missing_ok=True)