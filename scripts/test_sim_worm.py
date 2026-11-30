import mujoco, mujoco.viewer
from pathlib import Path
from inchworm_sim.core.world_grid import WorldGrid
from inchworm_sim.bridge import BLOCK_EDGE, SimBridge, create_temporary_scene
from inchworm_sim.scene_layout import MULTI_BLOCK_DEMO_BLOCKS, ORIGIN_OFFSET
from inchworm_sim.physics.sim_inchworm import SimWorm

ROOT = Path(__file__).resolve().parent.parent
scene = create_temporary_scene(MULTI_BLOCK_DEMO_BLOCKS, ROOT / "models" / "scene.xml", origin_offset=ORIGIN_OFFSET)
try:
    model = mujoco.MjModel.from_xml_path(str(scene)); data = mujoco.MjData(model)
    bridge = SimBridge(model, data, WorldGrid(block_edge=BLOCK_EDGE, origin_offset=ORIGIN_OFFSET), tuple(MULTI_BLOCK_DEMO_BLOCKS))
    with mujoco.viewer.launch_passive(model, data) as viewer:
        worm = SimWorm(model, data, bridge, viewer)
        for target in [(1.5, 0, 0), (1, 0.5, 0), (1, 0, 1)]:  # forward, left, up
            print(target, worm.move_foot_to(target), worm._to_block(data.site_xpos[model.site("ee2_grab").id]))
finally:
    scene.unlink(missing_ok=True)