"""Headless tests for the simulated UART layer; must not import MuJoCo."""

from __future__ import annotations

import unittest
from typing import Callable, List, Optional, Sequence, Tuple

from inchworm_sim.core.block_agent import BlockAgent, BlockState
from inchworm_sim.core.comm import (
    END_CODES,
    ByteStreamParser,
    CommBusManager,
    MapCell,
    MapGrid,
    MapLayout,
    MessageSource,
    NetworkObserver,
    PortAddress,
    UARTCode,
    crc16,
    pack_change,
    pack_frame,
)
from inchworm_sim.core.inchworm_agent import InchwormAgent
from inchworm_sim.core.world_grid import GridCoord, WorldGrid

LAYOUT = MapLayout(size=(8, 8, 4), origin=(-3, -3, 0))
MAX_TICKS = 5000
FRAME_PAYLOAD_START = 3


class RecordingObserver(NetworkObserver):
    """Keep every frame queued on the bus, keyed by the sending port."""

    def __init__(self) -> None:
        self.sent: List[Tuple[PortAddress, bytes]] = []

    def on_packet_sent(
        self,
        source: PortAddress,
        dest: Optional[PortAddress],
        payload: bytes,
    ) -> None:
        self.sent.append((source, payload))

    def frames_from(self, address: PortAddress, code: int) -> List[bytes]:
        return [
            frame
            for source, frame in self.sent
            if source == address and frame[-1] == code
        ]

    def codes(self) -> set:
        return {frame[-1] for _, frame in self.sent}


def _seed_map(coords: Sequence[GridCoord]) -> MapGrid:
    seed_map = LAYOUT.empty_map()
    for coord in coords:
        x, y, z = LAYOUT.to_map_index(coord)
        seed_map[x][y][z] = MapCell.NOT_WALKABLE
    return seed_map


def _build_structure(
    blocks: Sequence[Tuple[str, GridCoord]],
) -> Tuple[WorldGrid, CommBusManager, List[BlockAgent]]:
    """Place STRUCTURE blocks on a grid and register them on a linked bus."""
    world_grid = WorldGrid()
    seed_map = _seed_map([coord for _, coord in blocks])
    agents = []
    for block_id, coord in blocks:
        world_grid.place_block(block_id, coord)
        agents.append(
            BlockAgent(
                block_id,
                LAYOUT,
                BlockState.STRUCTURE,
                seed_map=seed_map,
                coord=coord,
                new_block_retry_ticks=20,
            )
        )
    bus = CommBusManager(world_grid, bytes_per_tick=32)
    for agent in agents:
        bus.register_block(agent)
    bus.rebuild_links()
    return world_grid, bus, agents


def _run_until(
    bus: CommBusManager,
    agents: Sequence[BlockAgent],
    condition: Callable[[], bool],
) -> int:
    """Tick the bus and every block until ``condition`` holds; return the tick count."""
    for tick in range(1, MAX_TICKS + 1):
        bus.step()
        for agent in agents:
            agent.step_comm()
        if condition():
            return tick
    raise AssertionError(f"condition not met within {MAX_TICKS} ticks")


def _bus_is_quiet(bus: CommBusManager, agents: Sequence[BlockAgent]) -> bool:
    return all(
        not port.tx_fifo and not port.rx_fifo for port in bus.ports.values()
    ) and all(not agent.tx_queue for agent in agents)


def _cell(current_map: MapGrid, coord: GridCoord) -> int:
    x, y, z = LAYOUT.to_map_index(coord)
    return current_map[x][y][z]


def _payload_with_checksum_byte(target: int) -> bytes:
    """Return a payload whose little-endian checksum contains ``target``."""
    for value in range(0x10000):
        payload = bytes((value & 0xFF, value >> 8, 0x01))
        if target in crc16(payload).to_bytes(2, "little"):
            return payload
    raise AssertionError(f"no 3-byte payload has checksum byte {target:#04x}")


class FrameRoundTripTests(unittest.TestCase):
    def _parse_one(self, frame: bytes) -> Tuple[int, bytes, bool]:
        parser = ByteStreamParser()
        frames = [parser.feed(byte) for byte in frame]
        completed = [parsed for parsed in frames if parsed is not None]
        self.assertEqual(len(completed), 1)
        self.assertIsNotNone(frames[-1], "frame completed before its last byte")
        return completed[0].code, completed[0].payload, completed[0].crc_ok

    def test_empty_payload_round_trip(self) -> None:
        for code in (UARTCode.BEING_PLACED, UARTCode.NEW_INCHWORM):
            with self.subTest(code=code.name):
                frame = pack_frame(code)
                self.assertEqual(frame[1:3], (2).to_bytes(2, "little"))
                self.assertEqual(self._parse_one(frame), (code, b"", True))

    def test_non_empty_payload_round_trip(self) -> None:
        change = pack_change(
            MessageSource.INCHWORM, (1, 2, 0), MapCell.INCOMING_BLOCK, 9
        )
        cases = (
            (UARTCode.INITIALIZATION, change),
            (UARTCode.CHANGES, change),
            (UARTCode.MAP_SNAPSHOT, LAYOUT.pack_map(_seed_map([(0, 0, 0)]))),
        )
        for code, payload in cases:
            with self.subTest(code=code.name):
                self.assertEqual(
                    self._parse_one(pack_frame(code, payload)), (code, payload, True)
                )

    def test_payload_bytes_equal_to_codes_do_not_end_frame(self) -> None:
        payload = bytes(range(256))
        self.assertEqual(
            self._parse_one(pack_frame(UARTCode.MAP_SNAPSHOT, payload)),
            (UARTCode.MAP_SNAPSHOT, payload, True),
        )

    def test_checksum_byte_equal_to_code_does_not_end_frame(self) -> None:
        payload = _payload_with_checksum_byte(UARTCode.MAP_SNAPSHOT)
        frame = pack_frame(UARTCode.CHANGES, payload)
        self.assertIn(UARTCode.MAP_SNAPSHOT, frame[-3:-1])
        self.assertEqual(self._parse_one(frame), (UARTCode.CHANGES, payload, True))

    def test_stream_with_noise_and_back_to_back_frames(self) -> None:
        frames = [
            (UARTCode.BEING_PLACED, b""),
            (UARTCode.CHANGES, bytes((0xFC, 0xFE, 0xAA, 0xFF, 0xFD, 0xEF))),
            (UARTCode.NEW_INCHWORM, b""),
        ]
        stream = bytes((0x00, 0xFC, 0x13)) + b"".join(
            pack_frame(code, payload) for code, payload in frames
        )
        parser = ByteStreamParser()
        parsed = parser.feed_bytes(stream)
        self.assertEqual([(frame.code, frame.payload) for frame in parsed], frames)
        self.assertTrue(all(frame.crc_ok for frame in parsed))
        self.assertEqual(parser.dropped_bytes, 3)

    def test_end_codes_exclude_start_byte(self) -> None:
        self.assertNotIn(UARTCode.START_BYTE, END_CODES)
        with self.assertRaises(ValueError):
            pack_frame(UARTCode.START_BYTE)


class ChecksumFailureTests(unittest.TestCase):
    def test_flipped_byte_fails_crc(self) -> None:
        frame = bytearray(pack_frame(UARTCode.CHANGES, bytes(6)))
        frame[FRAME_PAYLOAD_START + 2] ^= 0x01
        parsed = ByteStreamParser().feed_bytes(bytes(frame))
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].code, UARTCode.CHANGES)
        self.assertFalse(parsed[0].crc_ok)

    def test_block_replies_failed_and_sender_resends_change(self) -> None:
        _, bus, agents = _build_structure([("a", (0, 0, 0)), ("b", (1, 0, 0))])
        block_a, block_b = agents
        observer = RecordingObserver()
        bus.add_observer(observer)
        target = (3, 3, 1)
        change = pack_change(MessageSource.BLOCK, LAYOUT.to_map_index(target), 7, 42)

        block_a.tx_queue.append(change)
        block_a.step_comm()
        block_a.ports["px"].tx_fifo[FRAME_PAYLOAD_START + 4] ^= 0xFF

        _run_until(bus, agents, lambda: _cell(block_b.current_map, target) == 7)

        self.assertEqual(
            observer.frames_from(("b", "nx"), UARTCode.FAILED),
            [pack_frame(UARTCode.FAILED, bytes((UARTCode.CHANGES,)))],
        )
        self.assertEqual(
            observer.frames_from(("a", "px"), UARTCode.CHANGES)[0],
            pack_frame(UARTCode.CHANGES, change),
        )

    def test_corrupted_initialization_is_rejected_until_resent(self) -> None:
        world_grid = WorldGrid()
        supply = BlockAgent("s", LAYOUT)
        inchworm = InchwormAgent(1, LAYOUT)
        bus = CommBusManager(world_grid, bytes_per_tick=32)
        bus.register_block(supply)
        bus.register_inchworm(inchworm)
        bus.attach_inchworm(inchworm.agent_id, "s", "pz")

        inchworm.send_block_location((0, 0, 0))
        inchworm.port.tx_fifo[FRAME_PAYLOAD_START + 1] ^= 0xFF
        _run_until(bus, [supply], lambda: bool(inchworm.port.rx_fifo))
        inchworm.poll_map_snapshot()
        self.assertEqual(inchworm.failed_codes, [UARTCode.INITIALIZATION])
        self.assertEqual(supply.state, BlockState.SUPPLY)

        inchworm.send_block_location((0, 0, 0))
        _run_until(bus, [supply], lambda: supply.state == BlockState.UNPLACED)
        self.assertEqual(supply.coord, (0, 0, 0))


class PlacementHandshakeTests(unittest.TestCase):
    def test_supply_block_joins_structure_and_change_floods(self) -> None:
        world_grid, bus, agents = _build_structure(
            [("a", (0, 0, 0)), ("b", (1, 0, 0)), ("c", (2, 0, 0))]
        )
        far_block = agents[2]
        target = (-1, 0, 0)
        self.assertNotIn(
            "c", [block.block_id for block in world_grid.get_neighbors(target).values()]
        )
        self.assertEqual(_cell(far_block.current_map, target), MapCell.WALKABLE)

        supply = BlockAgent("s", LAYOUT, new_block_retry_ticks=20)
        inchworm = InchwormAgent(1, LAYOUT)
        bus.register_block(supply)
        bus.register_inchworm(inchworm)
        observer = RecordingObserver()
        bus.add_observer(observer)
        agents = [*agents, supply]
        bus.attach_inchworm(inchworm.agent_id, "s", "pz")

        inchworm.send_block_location(target)
        _run_until(bus, agents, lambda: supply.state == BlockState.UNPLACED)
        inchworm.send_being_placed()
        _run_until(bus, agents, lambda: supply.state == BlockState.PLACING)

        world_grid.place_block("s", target)
        bus.rebuild_links()

        snapshots: List[MapGrid] = []

        def snapshot_received() -> bool:
            snapshot = inchworm.poll_map_snapshot()
            if snapshot is not None:
                snapshots.append(snapshot)
            return bool(snapshots)

        _run_until(bus, agents, snapshot_received)
        self.assertEqual(supply.state, BlockState.STRUCTURE)
        self.assertEqual(_cell(snapshots[-1], target), MapCell.NOT_WALKABLE)

        def drained() -> bool:
            inchworm.port.poll()
            return _bus_is_quiet(bus, agents)

        _run_until(bus, agents, drained)
        self.assertEqual(_cell(far_block.current_map, target), MapCell.NOT_WALKABLE)
        self.assertTrue(all(agent.state == BlockState.STRUCTURE for agent in agents))
        for code in (
            UARTCode.INITIALIZATION,
            UARTCode.BEING_PLACED,
            UARTCode.NEW_BLOCK,
            UARTCode.MAP_SNAPSHOT,
            UARTCode.CHANGES,
        ):
            self.assertIn(code, observer.codes())


class FloodLoopTests(unittest.TestCase):
    def test_long_path_update_drains_in_block_ring(self) -> None:
        _, bus, agents = _build_structure(
            [("a", (0, 0, 0)), ("b", (1, 0, 0)), ("c", (1, 1, 0)), ("d", (0, 1, 0))]
        )
        self.assertEqual(len(bus.links) // 2, 4)
        inchworm = InchwormAgent(1, LAYOUT)
        bus.register_inchworm(inchworm)
        bus.attach_inchworm(inchworm.agent_id, "a", "pz")

        path = [(x, y, 1) for y in (-3, -2) for x in range(-3, 5)]
        self.assertGreater(len(path), 12)
        inchworm.send_path_update(path)

        def drained() -> bool:
            inchworm.port.poll()
            return _bus_is_quiet(bus, agents)

        ticks = _run_until(bus, agents, drained)
        self.assertLess(ticks, MAX_TICKS)
        for agent in agents:
            with self.subTest(block=agent.agent_id):
                self.assertEqual(
                    [_cell(agent.current_map, coord) for coord in path],
                    [inchworm.path_value] * len(path),
                )
                self.assertFalse(agent.tx_queue)
        for _ in range(50):
            bus.step()
            for agent in agents:
                agent.step_comm()
        self.assertTrue(_bus_is_quiet(bus, agents))


if __name__ == "__main__":
    unittest.main()
