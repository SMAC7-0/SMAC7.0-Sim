Directory structure:
└── smac7-0-smac7.0-sim/
    ├── README.md
    ├── MUJOCO_LOG.TXT
    ├── pyproject.toml
    ├── behaviors/
    │   ├── __init__.py
    │   ├── gait.py
    │   ├── primitives.py
    │   └── transfer_block.py
    ├── docs/
    │   ├── design.md
    │   ├── directorymap.md
    │   └── helpfulnotes.md
    ├── inchworm_api/
    │   ├── __init__.py
    │   ├── frames.py
    │   ├── interface.py
    │   └── types.py
    ├── inchworm_hw/
    │   ├── __init__.py
    │   └── hardware.py
    ├── inchworm_sim/
    │   ├── __init__.py
    │   ├── env.py
    │   ├── scene_layout.py
    │   ├── bridge/
    │   │   ├── __init__.py
    │   │   ├── coords.py
    │   │   ├── faces.py
    │   │   ├── scene_builder.py
    │   │   └── sim_bridge.py
    │   ├── core/
    │   │   ├── __init__.py
    │   │   ├── block_agent.py
    │   │   ├── comm.py
    │   │   ├── inchworm_agent.py
    │   │   └── world_grid.py
    │   └── physics/
    │       ├── __init__.py
    │       ├── inchworm_ctrl.py
    │       ├── mujoco_block.py
    │       ├── mujoco_inchworm.py
    │       └── sim_inchworm.py
    ├── models/
    │   ├── block.xml
    │   ├── inchworm.xml
    │   ├── moving-demo-scene.xml
    │   └── scene.xml
    └── scripts/
        ├── demo_grab_multi.py
        ├── generate_multi_block_scene.py
        ├── load_scene.py
        ├── test_build_goal_struct.py
        ├── test_gait.py
        ├── test_grab.py
        └── test_sim_worm.py