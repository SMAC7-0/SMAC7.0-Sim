# Architecture Guidelines

Layer ownership, attachment, and weld rules for the simulator. Code style lives in [style_guide.md](style_guide.md); design decisions and open questions live in [design.md](../design.md).

Package paths:

- Logical layer: `inchworm_sim/core/`
- Physics layer: `inchworm_sim/physics/`

`WorldGrid` is the placement authority. `SimBridge` is the only attachment authority.

## Layer ownership

### Logical layer (`inchworm_sim/core/`)

Owns `WorldGrid`, block occupancy, integer grid coordinates, face-neighbor queries, and placement or removal validation.

Files in this layer must never import `mujoco` and must never accept `MjModel`, `MjData`, body ids, site ids, or equality ids. Coordinate checks, validity rules, and agent decisions stay testable without a viewer or a physics engine.

`WorldGrid.grid_to_world()` and `WorldGrid.world_to_grid()` are the single source of truth for grid-to-world conversion at runtime. Both use `origin_offset` and `block_edge` (0.0742 m). Cell centers sit at `origin_offset + (coord + 0.5) * block_edge`. Faces are exactly `px`, `nx`, `py`, `ny`, `pz`, and `nz`, defined once in `bridge/faces.py` (`FACES`, `OPPOSITE_FACE`, `HORIZONTAL_FACES`). The same tokens are the MuJoCo site suffixes, so there is no face-to-site translation.

### Physics layer (`inchworm_sim/physics/`)

Owns `SimBridge`, MuJoCo model and data updates, joint motion, site lookup, and weld activation. It translates a logical grab, release, or neighbor change into simulator state.

MuJoCo imports and writes to `qpos`, `qvel`, `eq_active`, and `eq_solref` stay in this layer. `inchworm_ctrl.py` may improve Jacobian motion and joint clipping only while it remains inside `physics/` and does not import `inchworm_sim.core`.

`bridge/coords.py` may share `BLOCK_EDGE` and the converters used while generating XML. Face names come from `bridge/faces.py`. It must not become a second placement authority. Scene generation may call a physics helper before a `WorldGrid` exists; after the model is loaded, pose snaps and occupancy go through `WorldGrid`.

## Attachment semantics

Grab and release go through `SimBridge.grab_nearest_block()` and `SimBridge.release_held_block()`. `SimBridge` is the only code that enables or disables a grab weld; scripts and controllers never write `eq_active` directly.

A single body-to-body weld between `ee2` and the block (`ee2_block{id}_weld`) was tried and rejected: it does not record which face is held and still lags the arm (see "Rigid face alignment"). Grabs use the face-specific site welds below.

### Six face-specific site welds

Each block keeps one inactive site weld per face, from the matching per-face gripper site to that block face site. `scene_builder.py` emits them as:

| Piece | Value |
| --- | --- |
| Equality name | `ee2_{block_id}_{site}_weld` |
| Example | `ee2_block5_pz_weld` for face `pz` |
| `site1` | `ee2_grab_{site}` |
| `site2` | `{block_id}_{site}` |
| Faces (`{site}`) | `px`, `nx`, `py`, `ny`, `pz`, `nz` |

`SimBridge` indexes these as `("ee2", block_id, face)`, where `face` is the same token used in the XML name.

Each block face has exactly one site, `{block_id}_{site}`, in the block's own frame. Structural welds, gripper welds, and nearest-face distance checks all use it.

A MuJoCo site weld forces both site frames to coincide in position and orientation. The XML forbids a `relpose` offset on site welds, and one written into the model at runtime is ignored. Block face sites must share the block frame so structural welds keep neighbors parallel. Any face-specific rotation therefore lives on the gripper side.

`models/inchworm.xml` defines six fixed sites on the `ee2` body, `ee2_grab_{px|nx|py|ny|pz|nz}`, all at the `ee2_grab` position. Each is rotated so that block face's outward normal maps onto `ee2_grab` +z, the axis that points away from a held block. When `ee2_grab_px` coincides with `block5_px`, the cube hangs flush with its `px` face against the gripper. `MujocoWorm.gripper_face_sites` stores their ids. `ee2_grab` stays the single control point used by `inchworm_ctrl.Arm` and nearest-face search. Adding grab support to `ee1` requires its own six `ee1_grab_{site}` sites.

On grab, the selected weld starts at the soft `solref` `(0.10, 1.0)`. `SimBridge.step()` ramps it to the hard `solref` `(0.01, 1.0)` over `0.10` seconds. Keep that ramp. An instantly hard weld produces large constraint impulses.

Generated grab welds are created inactive with `solref="0.1 1"`, matching the soft setting. The ramp, not the XML default, hardens the constraint after activation.

## Rigid face alignment

`SimBridge._align_grab_face()` runs after structural welds are disabled and before the face weld is activated. It writes a rigid pose onto the block free joint so the chosen face site coincides with the matching `ee2_grab_{site}` frame, the same frames the weld joins:

1. Read the per-face gripper site's world position and rotation (`site_xpos`, `site_xmat`) from `MujocoWorm.gripper_face_sites`.
2. Read the face site's local position and quaternion on the block body (`MujocoBlock.face_site_ids`).
3. Set the block quaternion so the face frame matches the gripper frame: gripper quaternion times the inverse of the local face quaternion.
4. Set the free-joint position so the rotated local face offset lands on the gripper position.
5. Call `MujocoBlock.set_pose()`, which writes `qpos` and clears free-joint velocity, then `mj_forward`.
6. Return the residual position error (meters) and orientation error (radians) for the grab log.

Alignment is not a translation-only shift that leaves the old quaternion in place.

The weld alone does not keep the block flush. It is a soft constraint, and the arm moves by overwriting joint positions, so a welded block lags behind the gripper. Measured lag was 20–24 mm and 8–18° at the hard `solref` 0.01, and about 3 mm and 1–3° at 0.004, which is what a 0.002 `solref` becomes once MuJoCo enforces its two-timestep minimum.

After every `mj_step`, `SimBridge.step()` therefore calls `align_held_blocks_to_grippers()`, which reruns the rigid alignment for each held block. Held blocks follow the gripper kinematically, the same way placed blocks follow their grid cells. The active site weld remains the record of which face is held.

On release, `SimBridge` deactivates that face weld, asks `WorldGrid` for a valid cell, snaps the block to the cell center with the upright quaternion `(1, 0, 0, 0)`, and clears velocity.

## Dynamic structural welds

A carried block is not welded to the structure it left, and a placed block welds only to the neighbors `WorldGrid` reports after placement.

`scene_builder.build_scene()` emits all six face-pair welds for every unordered block pair, including pairs that are not adjacent at generation time. Adjacent pairs start active. Every other pair starts inactive so a later placement can reconnect without rebuilding the model.

Structural equality names:

```text
{block_a}_{block_b}_{site_a}_{site_b}_weld
```

Example: `block1_block2_px_nx_weld` welds `block1_px` to `block2_nx`. Pair order follows scene generation order, so `SimBridge.attach_block_connections()` tries both orders and both site orders. It still accepts the older `{block_a}_{block_b}_weld` name. If none of those equalities exist, attachment raises.

Grab order in `grab_nearest_block()`:

1. Reject the grab when the gripper is full, cooling down, out of reach, or the block fails removal checks.
2. `detach_block_connections(block_id)` sets `eq_active` to 0 on every structural weld whose name contains that block.
3. `WorldGrid.remove_block()` updates occupancy.
4. `_align_grab_face()` poses the free joint.
5. Activate `ee2_{block_id}_{site}_weld` at the soft `solref`.
6. On every later `step()`, `align_held_blocks_to_grippers()` re-pins the block to `ee2_grab_{site}`.

Release order in `release_held_block()`:

1. Deactivate the end-effector face weld.
2. Resolve and validate the target cell through `WorldGrid`.
3. Snap the block to that cell.
4. `attach_block_connections(block_id)` enables the face-pair weld for each current logical neighbor.

`align_placed_blocks_to_grid()` keeps unheld, placed blocks on their logical cell centers during `step()`. Held blocks are excluded because they are no longer in `blocks_by_id`.

## Arm motion

`inchworm_sim.physics.inchworm_ctrl.Arm` moves the end-effector (approach, lift, swing, wrist rotation) and advances time through its `physics_step` callback, which demos set to `SimBridge.step`. `demo_grab_multi.py` uses `Arm` for motion and `SimBridge` for the grab and release; motion code never replaces the bridge.

## Bridge hooks

`SimBridge` exposes three plain callback lists so other systems can follow the simulation without wrapping it: `add_step_hook(fn)` runs `fn()` at the end of every `step()`, `add_grab_listener(fn)` runs `fn(gripper, block_id, face)` after a successful grab, and `add_release_listener(fn)` runs `fn(gripper, block_id, grid_coord)` after a release. Listeners run after the bridge has finished its own weld and `WorldGrid` updates. The bridge never imports what registers on them; `inchworm_sim/env.py` (`SMACEnv`) uses them to drive the comm bus, so any controller that calls `bridge.step()` gets comms without extra wiring.
