"""Drop-in simulated UART comms for any ``SimBridge``-driven MuJoCo script.

Create an ``SMACEnv`` after the bridge. From then on every ``bridge.step()``,
including the ones ``Arm`` and other controllers make, also ticks the comm bus,
and every grab or release keeps the UART links and placement handshake in sync.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterable, Optional, Tuple

import mujoco

from inchworm_sim.core.block_agent import BlockAgent, BlockState
from inchworm_sim.core.comm import CommBusManager, MapCell, MapGrid, MapLayout, MessageSource, UARTCode, pack_change
from inchworm_sim.core.inchworm_agent import InchwormAgent
from inchworm_sim.physics.comm_visualizer import (
    TOGGLE_COLORS_KEY,
    TOGGLE_FLASHES_KEY,
    MuJoCoVisualObserver,
)

if TYPE_CHECKING:
    from inchworm_sim.bridge.sim_bridge import SimBridge
    from inchworm_sim.core.world_grid import WorldGrid

GridCoord = Tuple[int, int, int]

DEFAULT_MAP_SIZE = (8, 8, 4)
# 9600 baud moves about 960 bytes/s, roughly 2 bytes per 2 ms physics step.
DEFAULT_BYTES_PER_TICK = 2


def fit_map_layout(
    world_grid: WorldGrid, size: Tuple[int, int, int] = DEFAULT_MAP_SIZE
) -> MapLayout:
    """Return a map window of ``size`` centered on the blocks in ``world_grid``."""
    coords = [
        block.grid_pos
        for block in world_grid.blocks_by_id.values()
        if block.grid_pos is not None
    ]
    if not coords:
        return MapLayout(size=size)
    origin = []
    for axis in range(2):
        low = min(coord[axis] for coord in coords)
        span = max(coord[axis] for coord in coords) - low + 1
        if span > size[axis]:
            raise ValueError(
                f"blocks span {span} cells on axis {axis}; map size is {size}. "
                "Pass a larger map_layout."
            )
        origin.append(low - (size[axis] - span) // 2)
    return MapLayout(size=size, origin=(origin[0], origin[1], 0))


def build_seed_map(
    world_grid: WorldGrid, layout: MapLayout, supply_blocks: Iterable[str] = ()
) -> MapGrid:
    """Return the preloaded seed map; a diagnostic shortcut, not a global planner."""
    supply = set(supply_blocks)
    seed_map = layout.empty_map(MapCell.NOT_WALKABLE)
    for x in range(layout.size[0]):
        for y in range(layout.size[1]):
            seed_map[x][y][0] = MapCell.WALKABLE
    for block_id, grid_block in world_grid.blocks_by_id.items():
        if grid_block.grid_pos is None:
            continue
        x, y, z = layout.to_map_index(grid_block.grid_pos)
        if block_id in supply:
            seed_map[x][y][z] = MapCell.SUPPLY_DEPOT
            continue
        seed_map[x][y][z] = MapCell.NOT_WALKABLE
        above = (
            grid_block.grid_pos[0],
            grid_block.grid_pos[1],
            grid_block.grid_pos[2] + 1,
        )
        if z + 1 < layout.size[2] and world_grid.is_empty(above):
            seed_map[x][y][z + 1] = MapCell.WALKABLE
    return seed_map


class SMACEnv:
    """Attach smart-block comms and their visualization to an existing ``SimBridge``.

    Blocks named in ``supply_blocks`` start as ``SUPPLY``; every other block in
    the grid starts as a ``STRUCTURE`` block holding the seed map. The inchworm
    talks through ``inchworm_gripper``: grabbing a block links the gripper to
    the grabbed face. When a held supply block is released, the env finishes
    the ``0xFA``/``0xFB`` handshake if the script has not already sent it.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        bridge: SimBridge,
        *,
        supply_blocks: Iterable[str] = (),
        enable_comm: bool = True,
        show_colors: bool = True,
        show_flashes: bool = True,
        map_layout: Optional[MapLayout] = None,
        seed_map: Optional[MapGrid] = None,
        bytes_per_tick: int = DEFAULT_BYTES_PER_TICK,
        new_block_retry_ticks: int = 500,
        inchworm_id: int = 1,
        inchworm_gripper: str = "ee2",
    ) -> None:
        self.model = model
        self.data = data
        self.bridge = bridge
        self.enable_comm = enable_comm
        self.supply_blocks = tuple(supply_blocks)
        unknown = set(self.supply_blocks) - set(bridge.blocks)
        if unknown:
            raise ValueError(f"unknown supply blocks {sorted(unknown)}")
        self.block_agents: Dict[str, BlockAgent] = {}
        self.inchworm: Optional[InchwormAgent] = None
        self.bus: Optional[CommBusManager] = None
        self.observer: Optional[MuJoCoVisualObserver] = None
        self.layout: Optional[MapLayout] = None
        self.latest_snapshot: Optional[MapGrid] = None
        self.snapshots_received = 0
        self._held_block: Optional[str] = None
        self._handoff_block: Optional[str] = None
        self._target: Optional[GridCoord] = None
        self._sent_location = False
        self._sent_being_placed = False
        self._detach_on_snapshot = False
        self._active_gripper: Optional[str] = None
        if not enable_comm:
            return

        world_grid = bridge.world_grid
        self.layout = map_layout or fit_map_layout(world_grid)
        if seed_map is None:
            seed_map = build_seed_map(world_grid, self.layout, self.supply_blocks)
        for block_id in bridge.blocks:
            if block_id in self.supply_blocks:
                agent = BlockAgent(
                    block_id, self.layout, new_block_retry_ticks=new_block_retry_ticks
                )
            else:
                agent = BlockAgent(
                    block_id,
                    self.layout,
                    BlockState.STRUCTURE,
                    seed_map=seed_map,
                    coord=world_grid.blocks_by_id[block_id].grid_pos,
                    new_block_retry_ticks=new_block_retry_ticks,
                )
            self.block_agents[block_id] = agent
        self.inchworm = InchwormAgent(
            inchworm_id, self.layout, gripper=inchworm_gripper
        )

        self.bus = CommBusManager(world_grid, bytes_per_tick=bytes_per_tick)
        for agent in self.block_agents.values():
            self.bus.register_block(agent)
        self.bus.register_inchworm(self.inchworm)
        self.bus.rebuild_links()

        self.observer = MuJoCoVisualObserver(
            model,
            self.block_agents,
            initial_states=self.block_states(),
            colors_enabled=show_colors,
            flashes_enabled=show_flashes,
        )
        self.bus.add_observer(self.observer)

        bridge.add_step_hook(self._tick_comm)
        bridge.add_grab_listener(self._on_grab)
        bridge.add_release_listener(self._on_release)

    def block_states(self) -> Dict[str, BlockState]:
        """Return each block's current communication state."""
        return {block_id: agent.state for block_id, agent in self.block_agents.items()}

    def step(self) -> None:
        """Advance physics one timestep; comms tick through the bridge hook."""
        self.bridge.step()

    def attach_viewer(self, viewer: object) -> None:
        """Paint through the passive viewer's lock and print the toggle keys."""
        if self.observer is None:
            return
        self.observer.lock = viewer.lock
        print(
            f"COMM VIS: press {chr(TOGGLE_COLORS_KEY)} to toggle state colors, "
            f"{chr(TOGGLE_FLASHES_KEY)} to toggle transmit flashes"
        )

    def make_supply(self, block_id: str) -> None:
        """Convert an existing structure block into available supply material.

        Updates the block's map cell to SUPPLY_DEPOT and broadcasts the
        change through its neighboring structure blocks.
        """
        if not self.enable_comm or self.bus is None:
            raise RuntimeError("communication is not enabled")

        if block_id not in self.block_agents:
            raise ValueError(f"unknown block {block_id!r}")

        agent = self.block_agents[block_id]

        if agent.state != BlockState.STRUCTURE:
            raise ValueError(
                f"{block_id} must be a STRUCTURE block; "
                f"current state is {agent.state.name}"
            )

        if agent.coord is None or agent.my_block_information is None:
            raise RuntimeError(f"{block_id} has no known grid coordinate")

        # Generate a new map change identifying this cell as available supply.
        counter = (agent.my_block_information[-1] + 1) & 0xFF

        change = pack_change(
            MessageSource.BLOCK,
            self.layout.to_map_index(agent.coord),
            MapCell.SUPPLY_DEPOT,
            counter,
        )

        # Update this block's local map and remember the change.
        agent._apply_change(change, forward=False)

        # Broadcast directly before changing state, since SUPPLY blocks
        # do not forward queued CHANGES in their normal communication loop.
        for port in agent.ports.values():
            port.send(UARTCode.CHANGES, change)

        # Keep the block's own information consistent with its new map cell.
        agent.my_block_information = change

        # Change its lifecycle state so _on_grab treats it as supply.
        agent._set_state(BlockState.SUPPLY)

        print(
            f"SUPPLY UPDATE: {block_id} is now available at {agent.coord}"
        )

    def on_key(self, keycode: int) -> None:
        """Pass as ``launch_passive(..., key_callback=env.on_key)``."""
        if self.observer is not None:
            self.observer.on_key(keycode)

    def toggle_colors(self) -> bool:
        """Flip state colors; returns the new setting (False without comms)."""
        return self.observer.toggle_colors() if self.observer is not None else False

    def toggle_flashes(self) -> bool:
        """Flip transmit flashes; returns the new setting (False without comms)."""
        return self.observer.toggle_flashes() if self.observer is not None else False

    def announce_target(self, coord: GridCoord) -> None:
        """Tell the held (or next grabbed) supply block where it will go (``0xFA``)."""
        self._target = tuple(int(value) for value in coord)
        if self._handoff_block is not None and not self._sent_location:
            self._send_location(self._target)

    def send_being_placed(self) -> None:
        """Tell the held supply block it is being placed (``0xFB``)."""
        if self._handoff_block is None or self._sent_being_placed:
            return
        if not self._sent_location:
            raise RuntimeError("call announce_target() before send_being_placed()")
        self.inchworm.send_being_placed()
        self._sent_being_placed = True

    def _send_location(self, coord: GridCoord) -> None:
        self.inchworm.send_block_location(coord)
        self._sent_location = True

    def _tick_comm(self) -> None:
        self.bus.step()
        for agent in self.block_agents.values():
            agent.step_comm()
        snapshot = self.inchworm.poll_map_snapshot()
        if snapshot is not None:
            self.latest_snapshot = snapshot
            self.snapshots_received += 1
            if self._detach_on_snapshot:
                self._detach_on_snapshot = False
                self.bus.detach_inchworm(self.inchworm.agent_id)
        self.observer.update(self.model.opt.timestep)

    def _on_grab(self, gripper: str, block_id: str, face: str) -> None:
        if block_id not in self.block_agents:
            return

        # Observe whichever foot the movement code actually used.
        self._active_gripper = gripper
        self.inchworm.gripper = gripper

        self.bus.rebuild_links()
        self.bus.attach_inchworm(self.inchworm.agent_id, block_id, face)

        self._held_block = block_id
        self._sent_location = False
        self._sent_being_placed = False
        self._detach_on_snapshot = False

        is_supply = self.block_agents[block_id].state == BlockState.SUPPLY
        self._handoff_block = block_id if is_supply else None

        if is_supply and self._target is not None:
            self._send_location(self._target)

    def _on_release(self, gripper: str, block_id: str, coord: GridCoord) -> None:
        if gripper != self._active_gripper or block_id != self._held_block:
            return
        self._held_block = None
        self.bus.rebuild_links()
        if self._handoff_block == block_id:
            if not self._sent_location:
                self._send_location(coord)
            elif self._target != tuple(coord):
                print(
                    f"COMM WARNING: {block_id} placed at {coord}, "
                    f"but announced {self._target}"
                )
            if not self._sent_being_placed:
                self.inchworm.send_being_placed()
                self._sent_being_placed = True
            self._detach_on_snapshot = True
        else:
            print(
                f"COMM WARNING: moved {block_id}, which was not a supply block; "
                "block maps are not updated for moved structure blocks"
            )
            self.bus.detach_inchworm(self.inchworm.agent_id)
        self._handoff_block = None
        self._target = None
        self._active_gripper = None
