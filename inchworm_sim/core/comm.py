"""Byte-level simulated UART links between smart blocks and inchworms.

The framing helpers (``crc16``, ``pack_frame``, ``ByteStreamParser``) use only
integer and ``bytes`` operations so they can be copied back onto the Raspberry
Pi Pico firmware. Every frame on the wire is::

    0xAA | len_lo len_hi | payload | crc_lo crc_hi | code

where ``len = len(payload) + 2`` (the payload plus its checksum) and ``code``
is the ``UARTCode`` that identifies the message type.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import (
    TYPE_CHECKING,
    Deque,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

from inchworm_sim.bridge.faces import FACES, OPPOSITE_FACE

if TYPE_CHECKING:
    from inchworm_sim.core.world_grid import GridCoord, WorldGrid

PortAddress = Tuple[str, str]
MapIndex = Tuple[int, int, int]
MapGrid = List[List[List[int]]]

CHECKSUM_LENGTH = 2
CHANGE_LENGTH = 6
INCHWORM_PATH_OFFSET = 10
DEFAULT_MAX_MESSAGE_LENGTH = 4096


class UARTCode(IntEnum):
    """Start byte and end codes shared by blocks and inchworms."""

    START_BYTE = 0xAA
    INITIALIZATION = 0xFA
    BEING_PLACED = 0xFB
    MAP_SNAPSHOT = 0xFC
    NEW_BLOCK = 0xFD
    CHANGES = 0xFE
    FAILED = 0xFF
    NEW_INCHWORM = 0xEF
    STATE_REPORT = 0xEE


class MessageSource(IntEnum):
    """First byte of a change payload: who produced the change."""

    BLOCK = 0
    INCHWORM = 1


class MapCell(IntEnum):
    """Map cell codes, matching the legacy ``map_data.GridStatus`` values."""

    WALKABLE = 0
    NOT_WALKABLE = 1
    INCOMING_BLOCK = 2
    SUPPLY_DEPOT = 3


END_CODES = frozenset(code.value for code in UARTCode) - {UARTCode.START_BYTE.value}


def crc16(data: bytes, poly: int = 0x8408) -> int:
    """Return the CRC-16-CCITT checksum used by the SMAC block firmware."""
    data = bytearray(data)
    crc = 0xFFFF
    for b in data:
        cur_byte = 0xFF & b
        for _ in range(0, 8):
            if (crc & 0x0001) ^ (cur_byte & 0x0001):
                crc = (crc >> 1) ^ poly
            else:
                crc >>= 1
            cur_byte >>= 1
    crc = ~crc & 0xFFFF
    crc = (crc << 8) | ((crc >> 8) & 0xFF)
    return crc & 0xFFFF


def pack_frame(code: int, payload: bytes = b"") -> bytes:
    """Frame a payload with start byte, length, checksum, and end code."""
    if code not in END_CODES:
        raise ValueError(f"invalid end code {code!r}")
    payload = bytes(payload)
    msg_len = (len(payload) + CHECKSUM_LENGTH).to_bytes(2, "little")
    checksum = crc16(payload).to_bytes(2, "little")
    return (
        bytes((UARTCode.START_BYTE,)) + msg_len + payload + checksum + bytes((code,))
    )


@dataclass
class Frame:
    """One parsed frame; ``crc_ok`` is false when the checksum did not match."""

    code: int
    payload: bytes
    crc_ok: bool


class ByteStreamParser:
    """Reassemble frames from a byte stream using the length header.

    The body is read by count, never by searching for an end code, so payload
    or checksum bytes equal to an end code cannot terminate a frame early.
    """

    _IDLE = 0
    _LEN_LO = 1
    _LEN_HI = 2
    _BODY = 3
    _END = 4

    def __init__(self, max_message_length: int = DEFAULT_MAX_MESSAGE_LENGTH) -> None:
        if max_message_length < CHECKSUM_LENGTH:
            raise ValueError("max_message_length must be at least 2")
        self.max_message_length = max_message_length
        self.dropped_bytes = 0
        self.framing_errors = 0
        self.reset()

    def reset(self) -> None:
        """Discard any partially received frame."""
        self._state = self._IDLE
        self._msg_len = 0
        self._buffer = bytearray()

    def feed(self, byte: int) -> Optional[Frame]:
        """Consume one byte and return a frame when one completes."""
        byte &= 0xFF
        if self._state == self._IDLE:
            if byte == UARTCode.START_BYTE:
                self._state = self._LEN_LO
            else:
                self.dropped_bytes += 1
            return None
        if self._state == self._LEN_LO:
            self._msg_len = byte
            self._state = self._LEN_HI
            return None
        if self._state == self._LEN_HI:
            self._msg_len |= byte << 8
            if not CHECKSUM_LENGTH <= self._msg_len <= self.max_message_length:
                self.framing_errors += 1
                self.reset()
                return None
            self._buffer = bytearray()
            self._state = self._BODY
            return None
        if self._state == self._BODY:
            self._buffer.append(byte)
            if len(self._buffer) == self._msg_len:
                self._state = self._END
            return None

        buffer = self._buffer
        self.reset()
        if byte not in END_CODES:
            self.framing_errors += 1
            return None
        payload = bytes(buffer[:-CHECKSUM_LENGTH])
        checksum = int.from_bytes(bytes(buffer[-CHECKSUM_LENGTH:]), "little")
        return Frame(byte, payload, checksum == crc16(payload))

    def feed_bytes(self, data: bytes) -> List[Frame]:
        """Consume several bytes and return every completed frame."""
        frames = []
        for byte in data:
            frame = self.feed(byte)
            if frame is not None:
                frames.append(frame)
        return frames


def pack_change(source: int, map_index: MapIndex, info: int, counter: int) -> bytes:
    """Build the 6-byte change payload ``[source, x, y, z, info, counter]``."""
    return bytes((source, *map_index, info, counter & 0xFF))


@dataclass
class MapLayout:
    """Fixed map window carried in snapshots; indexes are unsigned bytes."""

    size: Tuple[int, int, int] = (8, 8, 4)
    origin: Tuple[int, int, int] = (0, 0, 0)

    def __post_init__(self) -> None:
        if len(self.size) != 3 or any(not 0 < value <= 256 for value in self.size):
            raise ValueError(f"invalid map size {self.size!r}; expected 1..256 per axis")
        if len(self.origin) != 3:
            raise ValueError("map origin must contain three values")

    @property
    def cell_count(self) -> int:
        """Return the number of cells, which is the snapshot payload length."""
        return self.size[0] * self.size[1] * self.size[2]

    def to_map_index(self, coord: GridCoord) -> MapIndex:
        """Convert a grid coordinate to an index inside the map window."""
        index = tuple(int(coord[axis]) - self.origin[axis] for axis in range(3))
        if any(not 0 <= index[axis] < self.size[axis] for axis in range(3)):
            raise ValueError(
                f"coordinate {tuple(coord)} is outside the map window "
                f"origin={self.origin} size={self.size}"
            )
        return index

    def to_grid_coord(self, map_index: Sequence[int]) -> GridCoord:
        """Convert a map index back to a grid coordinate."""
        if any(not 0 <= map_index[axis] < self.size[axis] for axis in range(3)):
            raise ValueError(f"map index {tuple(map_index)} is outside size {self.size}")
        return tuple(int(map_index[axis]) + self.origin[axis] for axis in range(3))

    def empty_map(self, fill: int = MapCell.WALKABLE) -> MapGrid:
        """Return a map indexed ``[x][y][z]`` with every cell set to ``fill``."""
        size_x, size_y, size_z = self.size
        return [
            [[int(fill) for _ in range(size_z)] for _ in range(size_y)]
            for _ in range(size_x)
        ]

    def pack_map(self, current_map: MapGrid) -> bytes:
        """Flatten a map in x, y, z order, matching the legacy send loops."""
        flattened = bytearray()
        for x in range(self.size[0]):
            for y in range(self.size[1]):
                for z in range(self.size[2]):
                    flattened.append(current_map[x][y][z])
        return bytes(flattened)

    def unpack_map(self, payload: bytes) -> MapGrid:
        """Rebuild a ``[x][y][z]`` map from a snapshot payload."""
        if len(payload) != self.cell_count:
            raise ValueError(
                f"snapshot has {len(payload)} bytes; expected {self.cell_count}"
            )
        current_map = self.empty_map()
        index = 0
        for x in range(self.size[0]):
            for y in range(self.size[1]):
                for z in range(self.size[2]):
                    current_map[x][y][z] = payload[index]
                    index += 1
        return current_map


class SimulatedUARTPort:
    """One full-duplex UART endpoint with byte FIFOs and a frame parser."""

    def __init__(self, address: PortAddress) -> None:
        self.address = address
        self.tx_fifo: Deque[int] = deque()
        self.rx_fifo: Deque[int] = deque()
        self.parser = ByteStreamParser()
        self.sent_frames: List[bytes] = []

    def send(self, code: int, payload: bytes = b"") -> bytes:
        """Frame a payload, queue its bytes for transmission, and return it."""
        frame = pack_frame(code, payload)
        self.tx_fifo.extend(frame)
        self.sent_frames.append(frame)
        return frame

    def poll(self) -> List[Frame]:
        """Parse all received bytes and return the completed frames."""
        frames = []
        while self.rx_fifo:
            frame = self.parser.feed(self.rx_fifo.popleft())
            if frame is not None:
                frames.append(frame)
        return frames

    def pop_sent_frames(self) -> List[bytes]:
        """Return and clear the frames queued since the last call."""
        frames = self.sent_frames
        self.sent_frames = []
        return frames

    def reset_rx(self) -> None:
        """Drop received bytes and any partial frame, as after a reconnect."""
        self.rx_fifo.clear()
        self.parser.reset()


class NetworkObserver:
    """Receive communication events; subclasses override what they need."""

    def on_packet_sent(
        self,
        source: PortAddress,
        dest: Optional[PortAddress],
        payload: bytes,
    ) -> None:
        """Handle a full frame queued on ``source``; ``dest`` is ``None`` if unlinked."""

    def on_block_state_changed(
        self, block_id: str, old_state: int, new_state: int
    ) -> None:
        """Handle a block agent state transition."""


class CommAgent(Protocol):
    """Anything with named UART ports that the bus can wire up."""

    agent_id: str
    ports: Dict[str, SimulatedUARTPort]


class BlockCommAgent(CommAgent, Protocol):
    """Block agent: one port per face and observable state transitions."""

    def pop_state_changes(self) -> List[Tuple[int, int]]: ...


class InchwormCommAgent(CommAgent, Protocol):
    """Inchworm agent: one port named after its gripper."""

    gripper: str


class CommBusManager:
    """Wire agent ports by physical adjacency and move bytes between them."""

    def __init__(self, world_grid: WorldGrid, bytes_per_tick: int = 8) -> None:
        if bytes_per_tick <= 0:
            raise ValueError("bytes_per_tick must be positive")
        self.world_grid = world_grid
        self.bytes_per_tick = bytes_per_tick
        self.block_agents: Dict[str, BlockCommAgent] = {}
        self.inchworm_agents: Dict[str, InchwormCommAgent] = {}
        self.ports: Dict[PortAddress, SimulatedUARTPort] = {}
        self.links: Dict[PortAddress, PortAddress] = {}
        self.inchworm_links: Dict[str, Tuple[PortAddress, PortAddress]] = {}
        self.observers: List[NetworkObserver] = []

    def _register_ports(self, agent_id: str, ports: Dict[str, SimulatedUARTPort]) -> None:
        for port_name, port in ports.items():
            address = (agent_id, port_name)
            if port.address != address:
                raise ValueError(
                    f"port address {port.address!r} does not match {address!r}"
                )
            self.ports[address] = port

    def register_block(self, agent: BlockCommAgent) -> None:
        """Register a block agent exposing ``agent_id`` and six face ``ports``."""
        agent_id = agent.agent_id
        if agent_id in self.block_agents or agent_id in self.inchworm_agents:
            raise ValueError(f"agent {agent_id!r} is already registered")
        if set(agent.ports) != set(FACES):
            raise ValueError(f"block agent {agent_id!r} must have one port per face")
        self._register_ports(agent_id, agent.ports)
        self.block_agents[agent_id] = agent

    def register_inchworm(self, agent: InchwormCommAgent) -> None:
        """Register an inchworm agent exposing ``agent_id`` and gripper ``ports``."""
        agent_id = agent.agent_id
        if agent_id in self.block_agents or agent_id in self.inchworm_agents:
            raise ValueError(f"agent {agent_id!r} is already registered")
        self._register_ports(agent_id, agent.ports)
        self.inchworm_agents[agent_id] = agent

    def add_observer(self, observer: NetworkObserver) -> None:
        """Forward future packet and state events to an observer."""
        self.observers.append(observer)

    def _link(self, first: PortAddress, second: PortAddress) -> None:
        for address, peer in ((first, second), (second, first)):
            if self.links.get(address) != peer:
                self.ports[address].reset_rx()
            self.links[address] = peer

    def _unlink(self, address: PortAddress) -> None:
        peer = self.links.pop(address, None)
        if peer is not None and self.links.get(peer) == address:
            del self.links[peer]
            self.ports[peer].reset_rx()
        self.ports[address].reset_rx()

    def rebuild_links(self) -> None:
        """Link facing block ports from the grid's current face connections."""
        inchworm_ports = set()
        for iw_port, block_port in self.inchworm_links.values():
            inchworm_ports.update((iw_port, block_port))
        wanted: Dict[PortAddress, PortAddress] = {}
        for block_id in self.block_agents:
            grid_block = self.world_grid.blocks_by_id.get(block_id)
            if grid_block is None or grid_block.grid_pos is None:
                continue
            for face, neighbor_id in grid_block.face_connections.items():
                if neighbor_id is None or neighbor_id not in self.block_agents:
                    continue
                address = (block_id, face)
                peer = (neighbor_id, OPPOSITE_FACE[face])
                if address in inchworm_ports or peer in inchworm_ports:
                    continue
                wanted[address] = peer
        for address in list(self.links):
            if address in inchworm_ports or address not in self.links:
                continue
            if wanted.get(address) != self.links[address]:
                self._unlink(address)
        for address, peer in wanted.items():
            self._link(address, peer)

    def attach_inchworm(self, agent_id: str, block_id: str, face: str) -> None:
        """Link an inchworm gripper port to one face of a block."""
        agent = self.inchworm_agents.get(agent_id)
        if agent is None:
            raise ValueError(f"unknown inchworm agent {agent_id!r}")
        if block_id not in self.block_agents:
            raise ValueError(f"unknown block agent {block_id!r}")
        if face not in FACES:
            raise ValueError(f"invalid face {face!r}; expected one of {tuple(FACES)}")
        self.detach_inchworm(agent_id)
        iw_port = (agent_id, agent.gripper)
        block_port = (block_id, face)
        if block_port in self.links:
            self._unlink(block_port)
        self._link(iw_port, block_port)
        self.inchworm_links[agent_id] = (iw_port, block_port)

    def detach_inchworm(self, agent_id: str) -> None:
        """Break an inchworm's gripper link, if it has one."""
        link = self.inchworm_links.pop(agent_id, None)
        if link is not None:
            self._unlink(link[0])

    def step(self) -> None:
        """Move up to ``bytes_per_tick`` bytes per port and notify observers."""
        for address, port in self.ports.items():
            peer = self.links.get(address)
            if peer is None:
                port.tx_fifo.clear()
                continue
            rx_fifo = self.ports[peer].rx_fifo
            for _ in range(min(self.bytes_per_tick, len(port.tx_fifo))):
                rx_fifo.append(port.tx_fifo.popleft())

        for address, port in self.ports.items():
            frames = port.pop_sent_frames()
            if not frames or not self.observers:
                continue
            dest = self.links.get(address)
            for frame in frames:
                for observer in self.observers:
                    observer.on_packet_sent(address, dest, frame)

        for block_id, agent in self.block_agents.items():
            for old_state, new_state in agent.pop_state_changes():
                for observer in self.observers:
                    observer.on_block_state_changed(block_id, old_state, new_state)
