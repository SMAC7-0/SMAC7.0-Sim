# SMAC 7.0 Simulator Code Style Guide

How to write code in `SMAC7.0-Sim`. This guide covers Python source, MJCF model names, and scripts. Layer ownership and attachment semantics are defined in [architecture_guidelines.md](architecture_guidelines.md); design decisions and open questions live in [design.md](../design.md). When this guide and the architecture guidelines disagree, the architecture guidelines win.

## Contents

1. [Guiding Principles](#1-guiding-principles)
2. [Directory Structure and Boundaries](#2-directory-structure-and-boundaries)
3. [Naming Conventions](#3-naming-conventions)
4. [Formatting and Syntax](#4-formatting-and-syntax)
5. [Types, Data Structures, and Constants](#5-types-data-structures-and-constants)
6. [Docstrings and Comments](#6-docstrings-and-comments)
7. [State Management and Data Flow](#7-state-management-and-data-flow)
8. [MuJoCo Rules](#8-mujoco-rules)
9. [Error Handling and Logging](#9-error-handling-and-logging)
10. [Testing Standards](#10-testing-standards)
11. [Scripts and Demos](#11-scripts-and-demos)

---

## 1. Guiding Principles

1. **The brain must run without the simulator.** Code in `inchworm_sim/core/` is meant to be ported to microcontrollers in the smart blocks and inchworms. If it imports `mujoco`, or needs a viewer to run, it is in the wrong layer.
2. **One authority per concern.** `WorldGrid` decides placement and converts between grid and world coordinates. `SimBridge` turns welds on and off. Face names, face-to-site mappings, and physical dimensions each live in one place. Import them; do not redefine them.
3. **Local information over global knowledge.** Swarm behavior comes from block-to-block messages and propagated cell weights. Do not add a centralized planner or global map unless the task is an explicitly temporary diagnostic.
4. **Physical stability over shortcuts.** Weld ramps, per-step alignment, and pose snapping exist because simpler approaches produced impulses, lag, or NaN states. Keep them, and measure before you replace them.
5. **Readable and explicit over clever.** Validate inputs, name every constant, and write one clear loop instead of a dense comprehension that needs a comment to explain it.

## 2. Directory Structure and Boundaries

```text
SMAC7.0-Sim/
├── inchworm_sim/
│   ├── core/                    # LOGICAL LAYER: no mujoco imports, no MjModel/MjData/ids
│   │   ├── world_grid.py        # WorldGrid, GridBlock, CellStatus, ValidityConfig
│   │   ├── comm.py              # UART framing, crc16, ports, CommBusManager, NetworkObserver
│   │   ├── block_agent.py       # BlockState and smart-block message routing
│   │   └── inchworm_agent.py    # Inchworm-side UART messages
│   ├── physics/                 # PHYSICS LAYER: MuJoCo adapters and arm motion
│   │   ├── comm_visualizer.py   # MuJoCoVisualObserver (block colors by comm state)
│   │   ├── mujoco_block.py      # MujocoBlock adapter
│   │   ├── mujoco_inchworm.py   # MujocoWorm adapter (joints, grippers)
│   │   └── inchworm_ctrl.py     # Arm motion (Jacobian steps); never imports core
│   ├── bridge/                  # Grid ↔ MuJoCo contract
│   │   ├── faces.py             # FACES, OPPOSITE_FACE, HORIZONTAL_FACES, FaceName
│   │   ├── coords.py            # BLOCK_EDGE, XML-generation conversions
│   │   ├── scene_builder.py     # Generates block bodies, face sites, and welds
│   │   └── sim_bridge.py        # SimBridge: the only weld authority
│   ├── scene_layout.py          # Starting block layouts (edit this, not generated XML)
│   └── env.py                   # SMACEnv: drop-in comms for any SimBridge
├── models/                      # Hand-written MJCF: scene.xml, inchworm.xml, block.xml
├── assets/meshes/               # STL meshes (original/ and simplified visual/)
├── scripts/                     # Runnable demos; entry points only
└── docs/                        # Design, architecture, and this guide
```

### Import rules

| From | May import | Must not import |
| --- | --- | --- |
| `core/` | stdlib, `numpy`, other `core/` modules | `mujoco`, anything in `physics/` |
| `physics/` (except `inchworm_ctrl.py`) | `mujoco`, `numpy`, `core/` | `scripts/` |
| `physics/inchworm_ctrl.py` | `mujoco`, `numpy` | `inchworm_sim.core`, `WorldGrid` |
| `scripts/` | anything in `inchworm_sim` | other scripts |

**Do** keep `core/` signatures in logical terms:

```python
def place_block(self, block_id: str, coord: GridCoord, ...) -> GridBlock:
```

**Don't** leak simulator objects into `core/`:

```python
# core/world_grid.py
import mujoco

def place_block(self, data: mujoco.MjData, body_id: int) -> None:
```

To decide where a new feature goes, ask: *could this run on a microcontroller?* If yes, it goes in `core/`. If it reads or writes bodies, joints, sites, actuators, or equality constraints, it goes in `physics/`.

Treat NumPy in `core/` as an existing dependency, not something to expand. Check the deployment target before adding another third-party dependency to `core/`.

## 3. Naming Conventions

### Python

| Element | Convention | Examples |
| --- | --- | --- |
| Packages and modules | `snake_case`, a noun naming the concept | `world_grid.py`, `sim_bridge.py`, `mujoco_block.py` |
| MuJoCo adapters | `mujoco_<thing>.py` containing `Mujoco<Thing>` | `mujoco_block.py` -> `MujocoBlock` |
| Classes | `PascalCase` | `WorldGrid`, `SimBridge`, `GridBlock` |
| Enums | `PascalCase` class, `UPPER_SNAKE` members | `CellStatus.SEED_BLOCK` |
| Functions and methods | `snake_case`, starting with a verb | `place_block`, `grab_nearest_block`, `get_face_world_pos` |
| Private helpers | Leading underscore | `_align_grab_face`, `_coord`, `_nearest_cell` |
| Boolean queries | `is_`/`has_`/`in_` prefix | `is_empty`, `is_valid_placement`, `in_bounds`, `_has_site` |
| Validation reasons | `<action>_validation_error` returning `Optional[str]` | `placement_validation_error` |
| Module constants | `UPPER_SNAKE` | `BLOCK_EDGE`, `OPPOSITE_FACE`, `DEPOT_POSITION` |
| Class constants | `UPPER_SNAKE` class attribute | `MujocoWorm.JOINT_NAMES` |
| Type aliases | `PascalCase` | `GridCoord`, `PhysicsStep` |
| Variables | `snake_case`, with units or frames when ambiguous | `grid_coord`, `gripper_position`, `local_face_quat` |

Use the project vocabulary consistently:

- **`coord`** is always an integer grid triple. **`pos`/`position`** is always a world-space float vector in meters.
- **`face`** is one of `"px"`, `"nx"`, `"py"`, `"ny"`, `"pz"`, `"nz"`, typed as `FaceName`. The same token is the MuJoCo site suffix, so there is no translation step. Don't introduce `"+x"`-style aliases.
- **`block_id`** is a body name string such as `"block5"`. Integer MuJoCo indexes are called **`body_id`**, **`site_id`**, **`weld_id`**, or **`joint_id`**. Never reuse `block_id` for an integer.
- **`gripper`** is `"ee1"` or `"ee2"`.

Spell out names rather than abbreviating (`position_error`, not `pe`). Standard math and MuJoCo short forms are fine: `quat`, `qpos`, `qvel`, `xmat`.

Make new class names match their module. The existing `MujocoWorm` class in `mujoco_inchworm.py` is a known mismatch; don't copy that pattern.

### MJCF names

MJCF names are an API: Python code looks them up by string. Generated names must follow these patterns exactly:

| Object | Pattern | Example |
| --- | --- | --- |
| Block body | `block{N}` | `block5` |
| Block face site | `{block_id}_{site}` | `block5_pz` |
| Gripper control site | `{gripper}_grab` | `ee2_grab` |
| Per-face gripper site | `{gripper}_grab_{site}` | `ee2_grab_px` |
| Grab weld | `{gripper}_{block_id}_{site}_weld` | `ee2_block5_pz_weld` |
| Structural weld | `{block_a}_{block_b}_{site_a}_{site_b}_weld` | `block1_block2_px_nx_weld` |
| Actuator | `{joint}_act` | `wrist1_act` |

`{site}` is always a face token from `bridge/faces.py`. If you rename a body, site, joint, actuator, or equality, update every Python lookup, generator, and demo in the same change.

Build names in one place, from the mappings:

```python
# Do
for face in FACES:
    model.site(f"{block_id}_{face}")

# Don't
for face in ("px", "nx", "py", "ny", "pz", "nz"):
    model.site(block_id + "_" + face)
```

## 4. Formatting and Syntax

### Tooling

- **Formatter:** Black, run on save through `.vscode/settings.json`, with default settings: 88-character lines and double quotes. Run `black inchworm_sim scripts` before you finish if your editor doesn't format on save.
- **Linter:** Ruff with default rules. Every Python change must pass:

```powershell
ruff check inchworm_sim scripts
```

Don't fight the formatter by hand-aligning code or adding `# fmt: off` without a reason that holds up in review.

### Python version

`pyproject.toml` declares `requires-python = ">=3.9"`. Don't use:

- `match` statements (3.10)
- `X | Y` unions in annotations evaluated at runtime (3.10); use `Optional[X]` / `Union[X, Y]`
- `typing.Self`, `ExceptionGroup`, `tomllib` (3.11)

You may use `from __future__ import annotations` (as `sim_bridge.py` and `inchworm_ctrl.py` do), built-in generics such as `list[int]`, and `str.removesuffix`.

### Layout

- Order each module as: docstring, imports, type aliases, constants, classes and functions.
- Use double quotes for strings and f-strings for interpolation. Use `!r` when quoting user-supplied values in messages: `f"invalid face {face!r}"`.
- Use trailing commas in multi-line calls and signatures so Black keeps one argument per line.
- Prefer early returns over nested `if`/`else`:

```python
# Do
held = self.worm.held_blocks.get(gripper)
if held is None:
    return None
block_id, face = held

# Don't
held = self.worm.held_blocks.get(gripper)
if held is not None:
    block_id, face = held
    ...
else:
    return None
```

### Imports

Order imports in four groups, with one blank line between groups:

1. `from __future__ import annotations`
2. Standard library
3. Third-party (`mujoco`, `numpy as np`)
4. Project imports: absolute `inchworm_sim...` imports across packages, then relative imports within the same package

```python
from __future__ import annotations

import re
from typing import Optional, Tuple

import mujoco
import numpy as np

from inchworm_sim.core.world_grid import WorldGrid

from .mujoco_block import MujocoBlock
```

- Import NumPy as `np`. Import `mujoco` as a module (`mujoco.mj_step`), not with `from mujoco import *`.
- Use `TYPE_CHECKING` blocks to break import cycles that only exist for annotations, as `mujoco_inchworm.py` does for `SimBridge`.
- No wildcard imports, and no unused imports (Ruff flags these).

## 5. Types, Data Structures, and Constants

### Type hints

Annotate every function signature, including `-> None`. Annotate attributes whose type isn't obvious from the assignment:

```python
self.blocks_by_id: Dict[str, GridBlock] = {}
self.held_blocks: Dict[str, Optional[Tuple[str, str]]] = {"ee2": None}
```

Use shared aliases instead of repeating tuple types. Import `GridCoord` from `inchworm_sim.core.world_grid`, and don't declare it again in new modules.

### Data structures

- Use `@dataclass` for plain state records (`GridBlock`, `ValidityConfig`). Use `field(default_factory=...)` for mutable defaults.
- Use `IntEnum` for status codes that are stored in NumPy arrays or sent over the wire (`CellStatus`).
- Use tuples for fixed-size values such as coordinates, quaternions, and `solref` pairs. Use `np.ndarray` for world-space vectors you do math on.
- Return copies of simulator buffers (`self.data.xpos[body_id].copy()`), never views that change under the caller after the next `mj_step`.

### Constants and magic numbers

Give every physical quantity a name and a unit:

```python
# Do
self.grab_distance = 0.03            # meters
self.weld_ramp_time = 0.10           # seconds
DEPOT_POSITION = np.array((0.0, 0.0, -10.0), dtype=float)

if distance >= self.grab_distance:
    ...

# Don't
if distance >= 0.03:
    ...
```

- Shared values have one definition. `BLOCK_EDGE` lives in `bridge/coords.py`. `FACES`, `OPPOSITE_FACE`, and `HORIZONTAL_FACES` live in `bridge/faces.py`, and both layers import them from there.
- Use the conventional identity values directly: `(1.0, 0.0, 0.0, 0.0)` for an upright quaternion, `0.5` for a cell center, `/ 2.0` for a half edge.
- Tunable behavior (validity switches, grab reach, ramp timing) belongs in a config dataclass or a named instance attribute, not in a literal inside a method.

## 6. Docstrings and Comments

- Every module, class, and public function gets a one-line docstring in the imperative mood ending with a period: `"""Return whether a coordinate lies inside the configured grid."""`
- Private helpers get a docstring when their behavior isn't obvious from the name.
- Name the units, frame, or return contract when the signature doesn't make it clear: `"""Return the first placement rule failure, or ``None`` if valid."""`
- Use comments only for constraints the code can't show: why an order matters, why a value was chosen, or which physical behavior depends on it.

```python
# Do
# NumPy stores status values by x, y, then z.
self.grid = np.full((size_x, size_y, size_z), CellStatus.EMPTY, dtype=np.int8)

# Don't
# set the grid
self.grid = np.full((size_x, size_y, size_z), CellStatus.EMPTY, dtype=np.int8)
```

- Don't leave commented-out code, notes addressed to reviewers, or history ("changed from 0.002 because..."). Put history in [design.md](../design.md) or [architecture_guidelines.md](architecture_guidelines.md).
- When you change a coordinate convention, validity rule, naming pattern, or layer ownership, update the relevant doc in the same change.

## 7. State Management and Data Flow

### Who owns what

| State | Owner | Everyone else |
| --- | --- | --- |
| Cell occupancy, face connections, validity | `WorldGrid` | Read through its query methods |
| Grid <-> world conversion at runtime | `WorldGrid.grid_to_world()` / `world_to_grid()` | Never reimplement the math |
| Weld activation and `solref` | `SimBridge` | Call `grab_nearest_block()` / `release_held_block()` |
| Joint targets and arm motion | `MujocoWorm`, `inchworm_ctrl.Arm` | Advance time through the `physics_step` callback |
| Simulation time (`mj_step`) | `SimBridge.step()` | Scripts call `bridge.step()`, not `mj_step` directly |
| Starting layouts | `scene_layout.py` | Generated XML is temporary |

### Flow

```text
script / viewer input
        │
        ▼
   SimBridge  ──────────── validate & update ────────────▶  WorldGrid
        │                                                      (core)
        ▼
 MujocoBlock / MujocoWorm  ──▶  MjModel / MjData
```

- Commands flow downward: scripts call the bridge, and the bridge asks `WorldGrid` before changing physics state. Placement is validated *before* the block is snapped, welded, or committed.
- `core/` never calls back into `physics/`. Physical events reach `core/` as plain values (strings, integer coordinates, floats).
- Keep the order of operations that the architecture guidelines document for grab, release, and `step()`. Changing that order is an architecture change, not a refactor.
- Keep the redundant indexes in sync inside the same method. `WorldGrid` keeps `grid`, `blocks`, and `blocks_by_id` consistent and links both sides of every face connection. New indexes must follow the same rule.
- Mutate state only through the owning object's methods. Don't write to `world_grid.blocks` or `data.eq_active` from a script.

### Communication (core)

`comm.py`, `block_agent.py`, and `inchworm_agent.py` follow these rules. Keep it that way when you extend them:

- Agents exchange messages only with physically adjacent neighbors, keyed by face.
- Messages are plain data (dataclasses or tuples of primitives), with no references to MuJoCo or to another agent's internals.
- Each agent's decision step should be a deterministic function of its own state and its inbox, so it can be unit tested and ported.

## 8. MuJoCo Rules

- Call `mujoco.mj_forward(model, data)` after writing `qpos` and before reading derived quantities (`xpos`, `site_xpos`, `site_xmat`).
- Resolve names to ids once in `__init__` and cache them (`self.face_site_ids`, `self.weld_ids`), not inside per-step loops.
- Write free-joint poses only through `MujocoBlock.set_pose()`. It writes position and quaternion and clears velocity together.
- Use MuJoCo's quaternion helpers (`mju_mat2Quat`, `mju_mulQuat`, `mju_negQuat`, `mju_quat2Mat`) instead of hand-rolled rotation math. Quaternions are `(w, x, y, z)`.
- Never switch a constraint from off to hard in one step. New grab welds start at the soft `solref` and are ramped by `SimBridge.step()`.
- Re-align held blocks after every `mj_step`. A soft weld alone lags a kinematically driven arm.
- Don't add a `relpose` to site welds. MuJoCo ignores it. Put face-specific rotation on the gripper site.

## 9. Error Handling and Logging

### Choosing the outcome

| Situation | Response | Example |
| --- | --- | --- |
| Caller passed a malformed value (bad coord, face, id, shape) | `raise ValueError` | `"grid coordinates must be integer triples"` |
| Index outside a fixed range | `raise IndexError` | `_array_index` out of bounds |
| The model or scene is inconsistent (missing weld, no blocks) | `raise RuntimeError` | `"No structural weld exists for ..."` |
| An expected, recoverable rejection (out of reach, cooldown, rule failure during interaction) | Return `None` and log the reason | `grab_nearest_block` returns `None` |
| Asking whether an action is allowed | Return `Optional[str]` reason, wrapped by a `bool` helper | `placement_validation_error` / `is_valid_placement` |

### Raising

- Validate at the boundary of every public method. Normalize inputs through the existing helpers (`WorldGrid._coord`, `WorldGrid._face`) instead of copying their checks.
- Write messages in lowercase, without a trailing period. Include the offending value and what was expected:

```python
raise ValueError(f"invalid face {face!r}; expected one of {tuple(FACES)}")
```

- When translating a lower-level exception, chain it:

```python
try:
    site_id = self.face_site_ids[face]
except KeyError as exc:
    raise ValueError(f"invalid block face {face!r}") from exc
```

- Catch the narrowest exception that can actually happen (`KeyError` from a MuJoCo name lookup). Never use bare `except:` or `except Exception: pass`.
- Don't silently clamp, skip, or substitute invalid input in library code. If a fallback is intended, as when `release_held_block` picks the nearest valid cell, log what was adjusted and why.

### Logging

Library code currently reports events with `print`, using an uppercase event tag followed by details (`"GRAB REJECTED: ..."`, `"PLACED block3 at grid cell ..."`, `"PLACEMENT ADJUSTED: ..."`). Until the project moves to the `logging` module:

- Keep the `TAG: details` format so the console output stays scannable.
- Include ids, coordinates, and measured values with units and fixed precision: `f"{distance:.4f} m"`, `f"{np.degrees(angle_error):.3f} deg"`.
- Never print inside per-step code paths (`step()`, alignment loops). That output floods the console at the simulation rate.
- `core/` should return reasons rather than print, and let the caller decide how to report them.

New modules that need more than a few messages should use `logger = logging.getLogger(__name__)` with `logger.info` / `logger.warning`, and leave handler configuration to scripts.

## 10. Testing Standards

The automated suite is small: `tests/test_comm.py` covers the simulated UART layer. See [testing.md](../testing.md) for how to run it. Validation beyond that means running Ruff, importing the package headlessly, and running the relevant demo. Write code so that tests are easy to add.

### Writing testable code

- Put decisions in `core/` as plain functions or methods with no I/O, no viewer, and no wall-clock time. If you have to start MuJoCo to test a rule, the rule is in the wrong layer.
- Pass dependencies in (`ValidityConfig`, the `physics_step` callback, `origin_offset`) instead of reading globals.
- Keep physics adapters thin, so most of the behavior worth testing lives in `core/`.

### When tests are added

- Put them under `tests/`, mirroring the package: `tests/core/test_world_grid.py`. Name tests after the behavior: `test_place_block_rejects_unsupported_cell`.
- `tests/core/` must pass in an environment **without MuJoCo installed**. That proves the layer boundary.
- Physics tests load a small generated scene headlessly (no viewer) and assert on logical results: grid cell, weld active flags, and position and angle error within tolerance.
- Every new validity rule needs a test that accepts a valid case and a test that rejects an invalid one with the expected reason string.
- Compare floats with tolerances (`np.allclose`, `pytest.approx`), never with `==`.
- Don't name demo scripts `test_*.py`. The existing `scripts/test_grab.py` and `scripts/test_build_goal_struct.py` are interactive demos, and a test runner would try to collect them.

### Manual validation

Run the smallest demo that exercises your change:

| Change touches | Run |
| --- | --- |
| Grab, release, welds, alignment | `python scripts/demo_grab_multi.py` |
| Placement rules, interactive build | `python scripts/test_build_goal_struct.py` |
| Arm motion or joint control | `python scripts/demo_grab_multi.py` (`run_gait.py` is an empty placeholder) |
| Scene generation | `python scripts/generate_multi_block_scene.py` |

## 11. Scripts and Demos

- Scripts are entry points. They wire up `SimBridge`, `WorldGrid`, and the viewer, and handle input. Any logic they need that is worth keeping belongs in `inchworm_sim`.
- Name new demos `demo_<behavior>.py`.
- Guard execution with `if __name__ == "__main__":` and put the work in a `main()` function, so the module can be imported without opening a viewer.
- Define script-level settings as `UPPER_SNAKE` constants at the top (`DEPOT_POSITION`).
- Build scenes from `scene_layout.py` through `scene_builder`. Don't hand-edit or commit generated scene XML, `MJMODEL.TXT`, or `__pycache__/`.
- Route every world change through `SimBridge` and `WorldGrid` APIs, even in quick experiments. A demo that bypasses them doesn't validate anything.
