# SMAC 7.0: Future Algorithm Work

Prototype v1 gives blocks and inchworms a byte-exact simulated UART network (`inchworm_sim/core/comm.py`, `block_agent.py`, `inchworm_agent.py`). It still ships a full map snapshot (`0xFC`) to every new block and floods every change (`0xFE`) through the whole structure. The objectives below replace that global-map behavior with local, decentralized rules. Each one should stay in `core/` and use the existing `pack_frame` framing so it can be ported to the Picos.

## 1. Regional message decay (TTL)

Add a configurable hop-count limit to map changes so agents act only on nearby information.

- Extend the change payload with a TTL byte, or define a new end code so legacy `0xFE` parsing stays valid.
- Each `BlockAgent` decrements the TTL before re-flooding and drops the change at zero. The deduplication in `recent_changes_ids` must still key on the original change, not the decremented copy.
- Make the default TTL a `BlockAgent` constructor argument, and measure how message count and convergence time change with it in `demo_comm_mujoco.py`.

## 2. Stigmergic cell weight gradients

Replace global map snapshots with local weights that guide inchworms without a planner.

- Each block stores a missing-block weight (distance to the nearest unfilled target cell) and a pickable-block weight (distance to the nearest removable supply block) for its exposed faces.
- Blocks recompute their weights from their neighbors, Bellman-Ford style, using only face-local messages, and re-broadcast only when a value changes.
- An inchworm touching a block reads the weights for that block and its neighbors (a new request/reply code pair) and climbs or descends the gradient. It never receives the whole map.
- Blueprint knowledge must also be local: each block only knows the target occupancy of its own neighborhood.

## 3. Dynamic pile reconstruction

Start from an unknown, random pile of blocks instead of a preloaded seed map.

- Generate random supply piles in `scene_layout.py`, and have blocks discover their positions from neighbor messages relative to the seed.
- Use the pickable-block gradient to disassemble the pile and the missing-block gradient to build the target.
- Use this as the main stress test for weight convergence, message decay, and multiple inchworms.

## 4. 3D orientation localization

Support blocks placed in orientations other than upright.

- A block's physical `px` port may face a different world direction. Exchange each port's local face ID across UART on contact, and solve for the block's rotation matrix, one of the 24 cube rotations.
- Translate local face IDs to world faces (`FACES`, `OPPOSITE_FACE`) before applying neighbor or weight logic.
- Mirror the solved rotation in the simulator, where `SimBridge` currently snaps placed blocks to the upright quaternion `(1, 0, 0, 0)`. This resolves the open question in [design.md](../design.md) about block orientations.
