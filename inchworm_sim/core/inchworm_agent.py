
"""Inchworm side of the block UART protocol, ported from ``inchworm_data.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterable, List, Optional

from inchworm_sim.core.comm import (
    INCHWORM_PATH_OFFSET,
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


class InchwormAgent:
    """Talk to whichever block face the inchworm's active gripper touches."""

    def __init__(self, iw_id: int, layout: MapLayout, gripper: str = "ee2") -> None:
        if not 0 < iw_id <= 0xFF - INCHWORM_PATH_OFFSET:
            raise ValueError(
                f"invalid inchworm id {iw_id!r}; expected 1..{0xFF - INCHWORM_PATH_OFFSET}"
            )
        if gripper not in ("ee1", "ee2"):
            raise ValueError(f"invalid gripper {gripper!r}; expected 'ee1' or 'ee2'")

        self.iw_id = iw_id
        self.agent_id = f"iw{iw_id}"
        self.layout = layout
        self.gripper = gripper

        # Register both gripper ports so either foot can connect to a block.
        self.ports: Dict[str, SimulatedUARTPort] = {
            "ee1": SimulatedUARTPort((self.agent_id, "ee1")),
            "ee2": SimulatedUARTPort((self.agent_id, "ee2")),
        }

        self.message_counter = 0
        self.current_map: Optional[MapGrid] = None
        self.failed_codes: List[int] = []

    @property
    def port(self) -> SimulatedUARTPort:
        """Return the UART port belonging to the currently active gripper."""
        return self.ports[self.gripper]

    @property
    def path_value(self) -> int:
        """Return the map value that marks this inchworm's path."""
        return INCHWORM_PATH_OFFSET + self.iw_id

    def _next_change(self, coord: GridCoord, info: int) -> bytes:
        change = pack_change(
            MessageSource.INCHWORM,
            self.layout.to_map_index(coord),
            info,
            self.message_counter,
        )
        self.message_counter = (self.message_counter + 1) & 0xFF
        return change

    def send_new_inchworm(self) -> None:
        """Ask a touched structure block for a map snapshot (``0xEF``)."""
        self.port.send(UARTCode.NEW_INCHWORM)

    def send_block_location(self, coord: GridCoord) -> bytes:
        """Tell a held supply block where it will be placed (``0xFA``)."""
        change = self._next_change(coord, MapCell.INCOMING_BLOCK)
        self.port.send(UARTCode.INITIALIZATION, change)
        return change

    def send_being_placed(self) -> None:
        """Tell the held block it is being placed (``0xFB``)."""
        self.port.send(UARTCode.BEING_PLACED)

    def send_path_update(self, coords: Iterable[GridCoord]) -> List[bytes]:
        """Mark each path cell with this inchworm's path value (``0xFE``)."""
        changes = [self._next_change(coord, self.path_value) for coord in coords]
        for change in changes:
            self.port.send(UARTCode.CHANGES, change)
        return changes

    def poll_map_snapshot(self) -> Optional[MapGrid]:
        """Parse received frames and return the newest valid snapshot, if any."""
        latest: Optional[MapGrid] = None
        for frame in self.port.poll():
            if frame.code == UARTCode.FAILED:
                if frame.crc_ok and frame.payload:
                    self.failed_codes.append(frame.payload[-1])
                continue

            if frame.code != UARTCode.MAP_SNAPSHOT:
                continue

            if not frame.crc_ok or len(frame.payload) != self.layout.cell_count:
                self.port.send(UARTCode.FAILED, bytes((UARTCode.MAP_SNAPSHOT,)))
                continue

            latest = self.layout.unpack_map(frame.payload)
            self.current_map = latest

        return latest
