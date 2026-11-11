"""Smart-block communication state machine ported from ``Block_Code_v2.py``."""

from __future__ import annotations

from collections import deque
from enum import IntEnum
from typing import TYPE_CHECKING, Deque, Dict, List, Optional, Tuple

from inchworm_sim.bridge.faces import FACES
from inchworm_sim.core.comm import (
    CHANGE_LENGTH,
    Frame,
    MapCell,
    MapGrid,
    MapLayout,
    MessageSource,
    SimulatedUARTPort,
    UARTCode,
    pack_change,
)

if TYPE_CHECKING:
    from inchworm_sim.core.world_grid import GridCoord


class BlockState(IntEnum):
    """Lifecycle of a smart block, matching the firmware ``State`` values."""

    SUPPLY = 1
    UNPLACED = 2
    PLACING = 3
    STRUCTURE = 4


class BlockAgent:
    """One smart block: six face ports, a local map, and change flooding."""

    def __init__(
        self,
        block_id: str,
        layout: MapLayout,
        state: BlockState = BlockState.SUPPLY,
        seed_map: Optional[MapGrid] = None,
        coord: Optional[GridCoord] = None,
        new_block_retry_ticks: int = 500,
        recent_changes_size: int = 10,
        tx_queue_size: int = 100,
    ) -> None:
        if not block_id:
            raise ValueError("block_id must not be empty")
        state = BlockState(state)
        if new_block_retry_ticks <= 0:
            raise ValueError("new_block_retry_ticks must be positive")
        if state == BlockState.STRUCTURE and seed_map is None:
            raise ValueError("a STRUCTURE block needs a seed_map")
        self.agent_id = block_id
        self.layout = layout
        self.state = state
        self.new_block_retry_ticks = new_block_retry_ticks
        self.ports: Dict[str, SimulatedUARTPort] = {
            face: SimulatedUARTPort((block_id, face)) for face in FACES
        }
        self.recent_changes_ids: Deque[bytes] = deque((), recent_changes_size)
        self.tx_queue: Deque[bytes] = deque((), tx_queue_size)
        self.current_map: MapGrid = (
            layout.unpack_map(layout.pack_map(seed_map))
            if seed_map is not None
            else layout.empty_map()
        )
        self.my_block_information: Optional[bytes] = None
        if coord is not None:
            self.my_block_information = pack_change(
                MessageSource.BLOCK,
                layout.to_map_index(coord),
                MapCell.NOT_WALKABLE,
                0,
            )
        self.inchworm_port: Optional[str] = None
        self._last_sent_change: Optional[bytes] = None
        self._ticks_since_new_block = new_block_retry_ticks
        self._state_changes: List[Tuple[int, int]] = []

    @property
    def coord(self) -> Optional[GridCoord]:
        """Return the grid cell this block was told it occupies, if any."""
        if self.my_block_information is None:
            return None
        return self.layout.to_grid_coord(self.my_block_information[1:4])

    def pop_state_changes(self) -> List[Tuple[int, int]]:
        """Return and clear ``(old_state, new_state)`` transitions."""
        changes = self._state_changes
        self._state_changes = []
        return changes

    def step_comm(self) -> None:
        """Process received frames, then send this tick's outgoing messages."""
        for face, port in self.ports.items():
            for frame in port.poll():
                self._handle_frame(face, frame)

        if self.state == BlockState.PLACING:
            self._ticks_since_new_block += 1
            if self._ticks_since_new_block >= self.new_block_retry_ticks:
                self._broadcast_new_block()
        elif self.state == BlockState.STRUCTURE and self.tx_queue:
            change = self.tx_queue.popleft()
            self._last_sent_change = change
            for port in self.ports.values():
                port.send(UARTCode.CHANGES, change)

    def _set_state(self, new_state: BlockState) -> None:
        if new_state != self.state:
            self._state_changes.append((int(self.state), int(new_state)))
            self.state = new_state

    def _send_failed(self, face: str, failed_code: int) -> None:
        self.ports[face].send(UARTCode.FAILED, bytes((failed_code,)))

    def _send_snapshot(self, face: str) -> None:
        self.ports[face].send(
            UARTCode.MAP_SNAPSHOT, self.layout.pack_map(self.current_map)
        )

    def _broadcast_new_block(self) -> None:
        """Announce this block on every face except the one facing the inchworm."""
        self._ticks_since_new_block = 0
        for face, port in self.ports.items():
            if face != self.inchworm_port:
                port.send(UARTCode.NEW_BLOCK, self.my_block_information)

    def _apply_change(self, change: bytes, forward: bool) -> bool:
        """Write a change into the local map once; return whether it was new."""
        if len(change) != CHANGE_LENGTH or change in self.recent_changes_ids:
            return False
        x, y, z = change[1:4]
        if not (
            x < self.layout.size[0]
            and y < self.layout.size[1]
            and z < self.layout.size[2]
        ):
            return False
        self.current_map[x][y][z] = change[4]
        self.recent_changes_ids.append(change)
        if forward:
            self.tx_queue.append(change)
        return True

    def _handle_frame(self, face: str, frame: Frame) -> None:
        code = frame.code
        if code == UARTCode.FAILED:
            if frame.crc_ok and frame.payload:
                self._resend(face, frame.payload[-1])
            return

        if code == UARTCode.INITIALIZATION and self.state == BlockState.SUPPLY:
            if not frame.crc_ok or len(frame.payload) != CHANGE_LENGTH:
                self._send_failed(face, code)
                return
            self.my_block_information = frame.payload
            self.inchworm_port = face
            self._set_state(BlockState.UNPLACED)
        elif code == UARTCode.BEING_PLACED and self.state == BlockState.UNPLACED:
            if not frame.crc_ok:
                self._send_failed(face, code)
                return
            information = bytearray(self.my_block_information)
            information[4] = MapCell.NOT_WALKABLE
            self.my_block_information = bytes(information)
            self.recent_changes_ids.append(self.my_block_information)
            self._ticks_since_new_block = self.new_block_retry_ticks
            self._set_state(BlockState.PLACING)
        elif code == UARTCode.MAP_SNAPSHOT and self.state == BlockState.PLACING:
            if not frame.crc_ok or len(frame.payload) != self.layout.cell_count:
                self._send_failed(face, code)
                return
            self.current_map = self.layout.unpack_map(frame.payload)
            x, y, z = self.my_block_information[1:4]
            self.current_map[x][y][z] = self.my_block_information[4]
            self._set_state(BlockState.STRUCTURE)
            if self.inchworm_port is not None:
                self._send_snapshot(self.inchworm_port)
        elif code == UARTCode.NEW_BLOCK and self.state == BlockState.STRUCTURE:
            if not frame.crc_ok or len(frame.payload) != CHANGE_LENGTH:
                self._send_failed(face, code)
                return
            self._send_snapshot(face)
            self._apply_change(frame.payload, forward=True)
        elif code == UARTCode.CHANGES and self.state == BlockState.STRUCTURE:
            if not frame.crc_ok or len(frame.payload) != CHANGE_LENGTH:
                self._send_failed(face, code)
                return
            self._apply_change(frame.payload, forward=True)
        elif code == UARTCode.NEW_INCHWORM and self.state == BlockState.STRUCTURE:
            self._send_snapshot(face)

    def _resend(self, face: str, failed_code: int) -> None:
        """Answer a ``FAILED`` frame by resending the message it names."""
        if failed_code == UARTCode.MAP_SNAPSHOT and self.state == BlockState.STRUCTURE:
            self._send_snapshot(face)
        elif (
            failed_code == UARTCode.NEW_BLOCK
            and self.my_block_information is not None
        ):
            self.ports[face].send(UARTCode.NEW_BLOCK, self.my_block_information)
        elif failed_code == UARTCode.CHANGES and self._last_sent_change is not None:
            self.ports[face].send(UARTCode.CHANGES, self._last_sent_change)
