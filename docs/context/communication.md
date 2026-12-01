# Block and Inchworm Communication (Prototype v1)

This document explains the simulated UART network added on the `core-comm` branch: what each file does, the byte format on the wire, the block and inchworm handshakes, and how to run and check the demos. Future algorithm work that builds on this layer is listed in [future_todos.md](future_todos.md). Layer rules are in [architecture_guidelines.md](architecture_guidelines.md).

## Summary

Smart blocks and inchworms now exchange real byte frames through simulated UART ports, one port per block face and one per inchworm gripper. Ports are linked only when the faces physically touch in the `WorldGrid`. A block joining the structure runs the same handshake as `Block_Code_v2.py`. Map changes spread hop by hop from neighbor to neighbor, with no central coordinator.

The framing and checksum code uses only the standard library, so it can be copied back onto the Raspberry Pi Pico firmware.

## Files

| File | Layer | Purpose |
| --- | --- | --- |
| `inchworm_sim/core/comm.py` | core | Message codes, `crc16`, `pack_frame`, `ByteStreamParser`, `MapLayout`, `SimulatedUARTPort`, `CommBusManager`, `NetworkObserver` |
| `inchworm_sim/core/block_agent.py` | core | `BlockState` and `BlockAgent`, the smart-block state machine |
| `inchworm_sim/core/inchworm_agent.py` | core | `InchwormAgent`, the inchworm side of the protocol |
| `inchworm_sim/physics/comm_visualizer.py` | physics | `MuJoCoVisualObserver`, which colors blocks by state, with color and flash toggles |
| `inchworm_sim/env.py` | integration | `SMACEnv`, which attaches agents, bus, and visualizer to an existing `SimBridge` |
| `scripts/demo_comm_mujoco.py` | script | Live demo: the arm places block5 and the handshake runs |
| `scripts/udp_receiving_mode.py` | script | Mirrors physical Pico states received over UDP; `--self-test` fakes them |

Nothing in `core/` imports MuJoCo. The visualizer writes `model.geom_rgba`, so it lives in `physics/`. It's a shared module because scripts may not import each other.

## Frame format

Every message, in both directions, uses one frame layout:

```text
0xAA | len_lo len_hi | payload ... | crc_lo crc_hi | code
```

- `len` is a 2-byte little-endian count equal to `len(payload) + 2`. It covers the payload plus the checksum.
- The checksum is `crc16(payload)`, the CRC-16-CCITT variant from `Block_Code_v2.py` (polynomial `0x8408`, including its final byte swap), written little-endian.
- `code` is the last byte and names the message type.

```python
from inchworm_sim.core.comm import UARTCode, pack_frame

pack_frame(UARTCode.BEING_PLACED)            # empty payload is allowed
pack_frame(UARTCode.CHANGES, change_bytes)   # 6-byte change
```

`ByteStreamParser` rebuilds frames one byte at a time. After the start byte and the length, it reads exactly `len` bytes, then expects a valid code. Because it counts bytes instead of searching for a code, a payload or checksum byte equal to `0xFC` (or any other code) can't end a frame early. A frame with a bad checksum is still returned, with `crc_ok=False`, so the receiver can ask for a resend.

### Fixes over the SMAC 6.0 code

| Legacy problem | Now |
| --- | --- |
| Blocks sent `len(payload) + 2`, but the inchworm sent `len(payload)` | Both use `len(payload) + 2` through `pack_frame` |
| The inchworm sent `0xFB` as two bare bytes with no length or checksum | `0xFB` is a normal frame with an empty payload |
| Error frames (`0xFF`) had no checksum | `0xFF` is a normal frame with payload `[failed_code]` |
| The parser treated a trailing code byte as the end of a frame, which a checksum byte could fake | The parser is driven by the declared length |
| Map size and unpack order differed (8x8x4 on blocks, 3x5x6 on the inchworm) | Both sides share one `MapLayout` (8x8x4) and flatten x, then y, then z |

## Message codes

| Code | Name | Sent by | Payload |
| --- | --- | --- | --- |
| `0xFA` | `INITIALIZATION` | Inchworm to held supply block | 6-byte change: target cell, `INCOMING_BLOCK` |
| `0xFB` | `BEING_PLACED` | Inchworm to held block | empty |
| `0xFC` | `MAP_SNAPSHOT` | Structure block to new block or inchworm | Full map, 256 bytes |
| `0xFD` | `NEW_BLOCK` | Placing block to all faces except the inchworm's | 6-byte change: its own cell, `NOT_WALKABLE` |
| `0xFE` | `CHANGES` | Structure blocks (flood) or inchworm (path) | 6-byte change |
| `0xFF` | `FAILED` | Any receiver that got a bad frame | `[failed_code]` |
| `0xEF` | `NEW_INCHWORM` | Inchworm touching a structure block | empty |
| `0xEE` | `STATE_REPORT` | Physical Pico to PC over UDP (new) | `[block_number, old_state, new_state]` |

`0xAA` is the start byte, `UARTCode.START_BYTE`.

### Change payload (6 bytes)

```text
[source, x, y, z, info, counter]
```

- `source` is `MessageSource.BLOCK` (0) or `MessageSource.INCHWORM` (1).
- `x, y, z` is a map index, not a raw grid coordinate. `MapLayout.to_map_index()` subtracts the layout origin, and coordinates outside the window raise `ValueError`.
- `info` is a `MapCell` value.
- `counter` is a rolling 0 to 255 message counter, so repeated changes to the same cell stay distinct.

### Map snapshot

`MapLayout(size=(8, 8, 4), origin=(0, 0, 0))` defines the window the map covers. A snapshot is the map flattened x, then y, then z: 8 × 8 × 4 = 256 bytes. Cell values match the legacy `map_data.GridStatus` codes:

| Value | `MapCell` |
| --- | --- |
| 0 | `WALKABLE` |
| 1 | `NOT_WALKABLE` (occupied by a block) |
| 2 | `INCOMING_BLOCK` |
| 3 | `SUPPLY_DEPOT` |
| 10 + id | Path of inchworm `id` |

## Ports and the bus

- `SimulatedUARTPort` has byte `tx_fifo` and `rx_fifo` deques. `send(code, payload)` frames the message and queues its bytes. `poll()` parses the received bytes and returns the completed frames. Each port is addressed as `(agent_id, port_name)`, for example `("block5", "nx")` or `("iw1", "ee2")`.
- `CommBusManager(world_grid, bytes_per_tick)`:
  - `register_block()` and `register_inchworm()` add agents.
  - `rebuild_links()` links facing ports from `WorldGrid` face connections, for example `block5.nx` to `block4.px`. Call it after any grab or release.
  - `attach_inchworm(agent_id, block_id, face)` and `detach_inchworm(agent_id)` handle gripper contact.
  - `step()` moves up to `bytes_per_tick` bytes per linked port, then reports events to observers. A port with no link loses its transmitted bytes, like a pin with no wire attached.
- `NetworkObserver` has two hooks: `on_packet_sent(source, dest, payload)`, where `payload` is the full frame and `dest` is `None` when the port is unlinked, and `on_block_state_changed(block_id, old_state, new_state)`.

The demo uses `bytes_per_tick=2`. With a 2 ms physics step that's about 1000 bytes/s, close to the real 9600-baud links, so a 256-byte snapshot takes roughly a quarter second.

## Block state machine

```mermaid
stateDiagram-v2
    SUPPLY --> UNPLACED: "0xFA from inchworm"
    UNPLACED --> PLACING: "0xFB from inchworm"
    PLACING --> PLACING: "resend 0xFD every retry interval"
    PLACING --> STRUCTURE: "0xFC from a neighbor"
```

| State | Value | Behavior |
| --- | --- | --- |
| `SUPPLY` | 1 | Waits for `0xFA`. Ignores everything else. |
| `UNPLACED` | 2 | Remembers the inchworm's face and its target cell. Waits for `0xFB`. |
| `PLACING` | 3 | Marks its cell `NOT_WALKABLE` and sends `0xFD` on every face except the inchworm's, repeating every `new_block_retry_ticks` (500 ticks, about 1 s, in the demo). |
| `STRUCTURE` | 4 | Answers `0xFD` and `0xEF` with a `0xFC` snapshot. Applies `0xFE` changes and forwards one queued change per tick on all six faces. |

Notes:

- **Retries replace the legacy busy loop.** Neighbors are only linked after the block is physically released, so the first `0xFD` messages, sent while the block is still in the air, go nowhere.
- **Deduplication.** `recent_changes_ids` keeps the last 64 change payloads. An exact repeat is dropped instead of being forwarded again, which stops the flood from looping around the structure. The window has to be longer than any burst of changes: with the old size of 10, a 16-cell `send_path_update` evicted its early cells before their echoes came back around a 4-block ring, and the changes circulated forever.
- **Errors.** A frame with a bad checksum gets a `0xFF [code]` reply. A received `0xFF` makes the block resend the snapshot, its `0xFD`, or its last change.
- `BlockAgent` never prints. It records state transitions, and the bus passes them to observers.

## Placement handshake

This is the sequence `demo_comm_mujoco.py` runs. Block5 is the supply block, and block2 and block4 are its neighbors once it's placed.

```mermaid
sequenceDiagram
    participant IW as Inchworm
    participant B5 as Block5
    participant B4 as Block4
    participant B1 as Block1
    IW->>B5: 0xFA target cell (1,1,0)
    Note over B5: SUPPLY to UNPLACED
    IW->>B5: 0xFB being placed
    Note over B5: UNPLACED to PLACING
    Note over B5: arm carries and releases block, links rebuilt
    B5->>B4: 0xFD new block at (1,1,0)
    B4->>B5: 0xFC map snapshot
    Note over B5: PLACING to STRUCTURE
    B5->>IW: 0xFC map snapshot forwarded
    B4->>B1: 0xFE change flooded onward
```

## Inchworm agent

`InchwormAgent(iw_id, layout, gripper="ee2")` owns one port on its active gripper.

| Method | Sends |
| --- | --- |
| `send_new_inchworm()` | `0xEF`, asking a structure block for the map |
| `send_block_location(coord)` | `0xFA` with the target cell marked `INCOMING_BLOCK` |
| `send_being_placed()` | `0xFB` |
| `send_path_update(coords)` | One `0xFE` per cell, marked with its path value (10 + id) |
| `poll_map_snapshot()` | Nothing. Returns the newest valid `0xFC` map, or `None`. Asks for a resend if a snapshot is corrupt. |

## Visualization

`MuJoCoVisualObserver` subscribes to the bus and paints each block geom.

| Color | State | Hex |
| --- | --- | --- |
| Gray | SUPPLY | `#8C8C8C` |
| Yellow | UNPLACED | `#FFD91A` |
| Blue | PLACING | `#3366FF` |
| Green | STRUCTURE | `#33CC33` |
| White flash | Block just sent a frame (0.15 s) | 60% blend toward `#FFFFFF` |

The generated block geoms have no material, so a flash blends the rgba toward white instead of changing emission. Color writes go through `viewer.lock()`.

State colors and flashes toggle independently (`set_colors_enabled`, `set_flashes_enabled`, `toggle_colors`, `toggle_flashes`). With colors off, each block shows the rgba it had when the observer was created; that original is cached separately and never overwritten by a state color. Re-enabling repaints from the latest recorded state, which is tracked even while colors are off.

Viewer keys: `7` toggles colors and `8` toggles flashes (`TOGGLE_COLORS_KEY`, `TOGGLE_FLASHES_KEY`). Every letter is already a MuJoCo viewer shortcut (`C` is contact points, `F` contact forces), and `0`-`5` toggle geom groups. MuJoCo calls `key_callback` on the viewer thread, so `on_key()` only queues the toggle; `update()` applies it on the simulation thread.

## Drop-in integration (`SMACEnv`)

`SMACEnv(model, data, bridge, supply_blocks=(...))` builds a `BlockAgent` per bridge block (listed supply blocks start `SUPPLY`, the rest `STRUCTURE` with a seed map), one `InchwormAgent`, the `CommBusManager`, and the visualizer. It then registers on three generic `SimBridge` hooks, so scripts keep calling the bridge and `Arm` as before:

| Hook | What `SMACEnv` does |
| --- | --- |
| `add_step_hook` | After every `bridge.step()`: `bus.step()`, every `step_comm()`, poll the inchworm for snapshots (`latest_snapshot`, `snapshots_received`), advance flash timers |
| `add_grab_listener` | `rebuild_links()`, then attach the inchworm gripper to the grabbed face. If the block is `SUPPLY` and a target was announced, send `0xFA` |
| `add_release_listener` | `rebuild_links()`. For a supply block, send whatever of `0xFA` (using the placed cell) and `0xFB` was not sent yet, then detach the inchworm once the `0xFC` snapshot arrives |

`announce_target(coord)` and `send_being_placed()` let a script run the handshake while the block is still held, as the demo does. If the placed cell differs from the announced target, the env prints a warning. Moving a `STRUCTURE` block only relinks ports; its map entry is not updated (no protocol for removal yet).

`SimBridge` never imports comm code; the hooks are plain callbacks. `fit_map_layout()` centers the 8x8x4 map window on the scene's blocks when no `map_layout` is given, and `enable_comm=False` registers nothing.

## UDP receiving mode

`udp_receiving_mode.py` mirrors the physical swarm in MuJoCo.

- It listens on `--host` (default `0.0.0.0`) and `--port` (default `5005`). Each datagram carries one or more standard frames.
- A `STATE_REPORT` (`0xEE`) frame, `[block_number, old_state, new_state]`, recolors `block{block_number}`. It also tells the receiver which block that sender address belongs to.
- Any other valid frame from a known sender flashes that sender's block. Frames from unknown senders, or with bad checksums, are logged and ignored.
- `--self-test` starts a background thread that acts as a fake swarm, with one UDP socket per block. Block5 loops through gray, yellow, blue, and green, and the other blocks flash as the change spreads.

Pico firmware that sends `STATE_REPORT` doesn't exist yet. A Pico would send:

```python
pack_frame(0xEE, bytes([block_number, old_state, new_state]))
```

## How to test

```powershell
python -m unittest discover -s tests
python scripts/demo_comm_mujoco.py
python scripts/udp_receiving_mode.py --self-test
```

`tests/test_env.py` loads the demo scene headlessly and skips itself when MuJoCo is missing. It fires the bridge grab/release listeners directly (no arm motion) to check that `bridge.step()` ticks the bus, that both the announced and the release-time handshakes reach `STRUCTURE` with a snapshot, that the color and flash keys apply on the next step and restore original colors, and that `enable_comm=False` registers no hooks.

`tests/test_comm.py` runs headlessly without MuJoCo (it also runs under `pytest`). It covers:

- `pack_frame` and `ByteStreamParser` round-trips for empty (`0xFB`, `0xEF`) and non-empty (`0xFA`, `0xFE`, `0xFC`) payloads, including payload and checksum bytes equal to an end code.
- A flipped byte gives `crc_ok=False`. The receiving block replies `0xFF [code]` and the sender resends.
- The full `SUPPLY -> UNPLACED -> PLACING -> STRUCTURE` handshake. The inchworm gets the `0xFC` snapshot, and the `0xFE` change reaches a block that isn't adjacent to the placed one.
- A 16-cell path update in a 2x2 block ring drains to an idle bus instead of looping.

What you should see in the live demo:

```text
COMM: 0xFA block location (1, 1, 0) -> block5.pz
COMM: 0xFB being placed
COMM: block5 is PLACING
PLACED block5 at grid cell (1, 1, 0) | ...
COMM: inchworm received snapshot after 0.704 s; cell (1, 1, 0) = 1
COMM STATES: {... every block: 'STRUCTURE'}
```

The unit tests follow the same pattern you can use for experiments: wire a few `BlockAgent`s and an `InchwormAgent` through a `CommBusManager` over a `WorldGrid`, then call `bus.step()` and `agent.step_comm()` in a loop.

## Known limitations

- **Global map.** Blocks still exchange full map snapshots, and every change floods the whole structure. Replacing this with local rules is the plan in [future_todos.md](future_todos.md).
- **Seed map shortcut.** The demo's existing structure blocks start with a map built once from the `WorldGrid`. This stands in for preloading the seed block, and it's a diagnostic shortcut, not a planner.
- **Small map window.** The map covers an 8x8x4 window. Cells outside it raise `ValueError` because map indexes are unsigned bytes.
- **Upright blocks only.** Placed blocks are assumed upright, so face `px` always points along world +x.
- **Ruff.** With Ruff 0.17.4, `ruff check` reports annotation-modernization rules (`UP006`, `UP035`, `UP045`) that conflict with the style guide's `Optional[...]` convention. Those findings were already failing on `main` before this branch.
