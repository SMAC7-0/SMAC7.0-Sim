# SMAC 7.0 Simulator: AI Onboarding & Context Guide

## 1. Project Overview

Symbiotic Multi-Agent Construction (SMAC) 7.0 is a decentralized swarm-robotics system for autonomous modular construction. The system has two interdependent components:

- **Smart Blocks:** Modular building cubes that act as shared physical memory, processing and communicating data to adjacent blocks and robots.
- **Inchworm Robots:** 5-DOF manipulators that navigate the structure and place blocks.

This repository is migrating the legacy Ursina-based simulator to the **MuJoCo** physics engine so that joint limits, gravity, collisions, and other real-world physical constraints are represented by the simulator. The swarm should collaboratively build a target structure from local information (cell weights) propagated through physical UART-like block-to-block connections, rather than relying on a centralized global map.

Before changing behavior, read the relevant design notes in [docs/design.md](../docs/design.md), the layer and weld rules in [docs/context/architecture_guidelines.md](../docs/context/architecture_guidelines.md), the conventions in [docs/context/style_guide.md](../docs/context/style_guide.md), and the existing implementation. Preserve observable simulator behavior unless the task explicitly changes it.

Docs layout: top-level `docs/*.md` files are for humans. Keep them short, and never link to `docs/context/`. Longer specs, conventions, and rationale go in `docs/context/`.

## 2. Strict Architectural Rules

The codebase is intentionally divided so that high-level decision-making can eventually be deployed to physical microcontrollers:

1. **`inchworm_sim/core/` — logical brains**
   - Contains hardware-agnostic algorithms, logical grid state, agent state, and message queues.
   - Files in this directory **must never import `mujoco`** or depend on MuJoCo model/data objects.
   - Keep coordinate, validity, communication, and agent logic testable without opening a viewer or requiring a physics engine.
2. **`inchworm_sim/physics/` — MuJoCo bridge**
   - Is the hardware/simulator abstraction layer.
   - MuJoCo imports and manipulation of `MjModel`, `MjData`, actuators, welds, poses, sites, and velocities belong here.
   - Translate physical events into logical `core/` updates through explicit interfaces; do not leak MuJoCo objects into core APIs.

When adding a feature, decide which layer owns it before editing. If logic can run on a microcontroller, it belongs in `core/`; if it reads or changes simulated bodies, joints, sites, or constraints, it belongs in `physics/`.

## 3. Repository Layout

```text
SMAC7.0-Sim/
├── models/
│   ├── scene.xml                   # Base environment; scene_builder adds blocks at runtime
│   ├── block.xml                   # One-block reference; runtime scenes generate instances
│   └── inchworm.xml                # 5-DOF inchworm kinematic tree and ee2_grab_{site} sites
├── inchworm_sim/
│   ├── env.py                      # SMACEnv: drop-in comms (agents, bus, visualizer) for any SimBridge
│   ├── scene_layout.py             # Starting block layouts
│   ├── core/                       # Hardware-agnostic logic; no MuJoCo imports
│   │   ├── world_grid.py           # Logical 3D grid and validity rules
│   │   ├── comm.py                 # UART framing, crc16, ports, CommBusManager, NetworkObserver
│   │   ├── block_agent.py          # BlockState and the Block_Code_v2 handshake state machine
│   │   └── inchworm_agent.py       # Inchworm-side 0xEF/0xFA/0xFB/0xFE senders and snapshot parsing
│   ├── physics/                    # MuJoCo adapters and arm motion
│   │   ├── comm_visualizer.py      # MuJoCoVisualObserver: block colors by comm state
│   │   ├── inchworm_ctrl.py        # Arm motion (Jacobian steps); never imports core
│   │   ├── mujoco_block.py         # Block adapter and face-site lookup
│   │   └── mujoco_inchworm.py      # Inchworm adapter and joint/gripper state
│   └── bridge/                     # Grid ↔ MuJoCo contract
│       ├── faces.py                # Canonical face names, normals, and opposites
│       ├── coords.py               # BLOCK_EDGE and XML-generation conversions
│       ├── scene_builder.py        # Generates block bodies, face sites, and welds
│       └── sim_bridge.py           # MuJoCo/logical-grid coordination and welds
├── scripts/
│   ├── test_build_goal_struct.py   # Interactive building demo
│   ├── test_grab.py                # Grab behavior demo
│   ├── demo_grab_multi.py          # Scripted grab, swing, and place through SimBridge
│   ├── demo_comm_mujoco.py         # Block5 handoff with live UART handshake coloring
│   ├── udp_receiving_mode.py       # Mirror physical Pico states from UDP (--self-test)
│   ├── load_scene.py               # View the multi-block layout
│   ├── generate_multi_block_scene.py  # Write an example generated scene XML
│   └── run_gait.py                 # Walking/gait demo (empty placeholder)
└── docs/
    ├── design.md                   # Design notes, conventions, and open questions
    ├── testing.md                  # How to run unit tests, Ruff, and demos
    ├── helpfulnotes.md             # MuJoCo notes
    ├── context/
    │   ├── architecture_guidelines.md  # Layer ownership and attachment rules
    │   ├── style_guide.md              # Code style
    │   ├── communication.md            # Simulated UART protocol and handshakes
    │   └── future_todos.md             # Remaining decentralized-algorithm objectives
    └── images/                     # Coordinate, face-site, and hardware reference images
```

## 4. Key Technical Concepts

### Coordinate Systems and Six-Face Convention

- Logical grid coordinates are integer tuples `(x, y, z)`.
- The Z axis is up; valid construction cells have `z >= 0`.
- A block edge is `0.0742` meters (just under 3 inches).
- `WorldGrid.origin_offset` maps grid coordinates to MuJoCo world coordinates. Use `WorldGrid.grid_to_world()` and `WorldGrid.world_to_grid()` rather than duplicating conversion math.
- Faces use exactly: `"px"`, `"nx"`, `"py"`, `"ny"`, `"pz"`, and `"nz"`. Import `FACES`, `OPPOSITE_FACE`, and `HORIZONTAL_FACES` from `inchworm_sim/bridge/faces.py`; do not redefine them.
- The same tokens are the MuJoCo site suffixes (`block{id}_px`, `ee2_grab_nz`), so build names directly from the face with no translation table.

### Grabbing, Placing, and Welds

- Each block face has exactly one site, `block{id}_{px|nx|py|ny|pz|nz}`, in the block's own frame. Structural block-to-block welds and gripper welds both use it; do not add per-block grab sites.
- MuJoCo site welds force both site frames to coincide (no `relpose` offset is allowed or honored). Face-specific rotation therefore lives on the gripper: `models/inchworm.xml` defines `ee2_grab_{px|nx|py|ny|pz|nz}` at the `ee2_grab` position, each rotated so that block face points into the gripper. Weld `ee2_block{id}_{site}_weld` joins `ee2_grab_{site}` to `block{id}_{site}`. `ee2_grab` stays the arm control point and nearest-face reference.
- `SimBridge._align_grab_face()` poses the block rigidly (position and quaternion) onto the per-face gripper site before the weld activates, and `SimBridge.step()` repeats that alignment after every `mj_step` for held blocks. The soft weld alone lags the kinematically driven arm, so do not remove the per-step alignment.
- Do not use `physics-B2`'s single body-to-body weld (`ee2_block{id}_weld`) for grabbing. See [docs/context/architecture_guidelines.md](../docs/context/architecture_guidelines.md).
- When a gripper activates a weld, `physics/sim_bridge.py` interpolates the weld `solref` from the soft setting to the hard setting over `0.10` seconds. Preserve this ramp: instantly activating a hard constraint can create violent physics impulses and unstable/NaN simulation states.
- Placement must be validated by `WorldGrid` before the physics state is committed.
- A successfully placed block is snapped to the logical cell center, its velocity is cleared, its quaternion is upright (`[1, 0, 0, 0]`), and the bridge keeps it aligned with the logical cell as required by the current implementation.
- Keep MuJoCo forward/step calls and constraint updates in `physics/sim_bridge.py`; keep placement policy in `core/world_grid.py`.

### WorldGrid Validity Rules

- A target cell must be in bounds and empty.
- With vertical-support validation enabled, a block may be placed on the ground (`z == 0`) or only where a block supports it directly below at `nz`.
- With surrounded-removal validation enabled, a block cannot be removed when all four horizontal neighbors (`px`, `nx`, `py`, `ny`) surround it.
- In the interactive build demo, removing a block clears it from the logical grid and teleports its preloaded physical body to `DEPOT_POSITION = (0, 0, -10)` until it is reused. Blocks are not dynamically instantiated or destroyed during that workflow.
- Respect the existing `ValidityConfig` switches and status/error behavior when extending these rules.

## 5. Current Development Priorities

1. **Interactive crosshair raycasting:** `scripts/test_build_goal_struct.py` uses center-screen camera raycasting for interactive placement/removal because the standard MuJoCo Python passive viewer does not expose GLFW mouse-click callbacks. Keep input handling in the script/viewer layer and route world changes through the bridge/grid APIs.
2. **Decentralized communication:** `core/comm.py`, `core/block_agent.py`, and `core/inchworm_agent.py` implement Prototype v1 of the simulated UART network. It uses the Block_Code_v2 handshakes and still relies on map snapshots and full-structure change floods. Next, replace those with local cell weights that guide inchworms toward missing blocks or available materials, without introducing a centralized path planner. See [docs/context/future_todos.md](../docs/context/future_todos.md). Keep `crc16`, `pack_frame`, and `ByteStreamParser` copyable to the Picos: stdlib and integer/`bytes` operations only.

## 6. Development and Validation

The package metadata currently supports Python `>=3.9`; do not assume Python 3.12 or Python 3.10-only syntax unless `pyproject.toml` is updated. Create and activate the documented environment, then install editable development dependencies:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
```

Use the smallest relevant demo for runtime validation:

```powershell
python scripts/test_grab.py
python scripts/demo_grab_multi.py
python scripts/test_build_goal_struct.py
```

Run Ruff on changed Python files or the package when making Python changes:

```powershell
ruff check inchworm_sim scripts
```

There is currently no configured pytest suite. Do not invent a test command that is not supported by the repository. For pure `core/` logic, prefer adding focused unit tests that do not import MuJoCo if a test framework is introduced.

Although `core/` must remain free of MuJoCo imports, it currently imports NumPy in `world_grid.py`. Treat removal of heavy dependencies from `core/` as future portability work, not as an existing rule, and check the deployment target before introducing additional dependencies.

## 7. Change Conventions

- Make small, focused changes and preserve existing public names and behavior.
- Use type hints and the existing dataclass/enumeration patterns where applicable.
- Do not add a MuJoCo dependency to `core/`; the runtime dependency is already declared in `pyproject.toml`.
- Validate inputs explicitly and preserve the repository's exception behavior; do not silently ignore invalid coordinates, faces, block IDs, or missing MuJoCo sites.
- Keep model XML names synchronized with adapter lookups. When changing a site, body, joint, or actuator name, update every corresponding Python reference and relevant demo.
- Avoid global maps or centralized planners in communication/pathfinding work unless the task explicitly requests a temporary diagnostic tool.
- Update [docs/design.md](../docs/design.md) when changing coordinate conventions, validity rules, layer ownership, or other architecture decisions.
