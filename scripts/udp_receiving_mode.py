"""Mirror the physical swarm's block states in MuJoCo from UDP broadcasts.

Each datagram carries one or more standard UART frames (``pack_frame``).
``STATE_REPORT`` (0xEE) frames carry ``[block_number, old_state, new_state]``
and also tell the receiver which block a sender address belongs to; any other
valid frame from that sender flashes its block.
"""

from __future__ import annotations

import argparse
import socket
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import mujoco
import mujoco.viewer

from inchworm_sim.bridge import BLOCK_EDGE, SimBridge, create_temporary_scene
from inchworm_sim.core.block_agent import BlockState
from inchworm_sim.core.comm import (
    ByteStreamParser,
    Frame,
    MapCell,
    MessageSource,
    NetworkObserver,
    UARTCode,
    pack_change,
    pack_frame,
)
from inchworm_sim.core.world_grid import WorldGrid
from inchworm_sim.physics.comm_visualizer import (
    TOGGLE_COLORS_KEY,
    TOGGLE_FLASHES_KEY,
    MuJoCoVisualObserver,
)
from inchworm_sim.scene_layout import MULTI_BLOCK_DEMO_BLOCKS, ORIGIN_OFFSET

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5005
MAX_DATAGRAM_SIZE = 4096  # bytes
STATE_REPORT_LENGTH = 3
SELF_TEST_SUPPLY_BLOCK = "block5"
SELF_TEST_STEP_DELAY = 0.6  # seconds
SELF_TEST_FLOOD_DELAY = 0.15  # seconds

SenderAddress = Tuple[str, int]


def block_number(block_id: str) -> int:
    """Return ``N`` for a ``blockN`` id."""
    if not block_id.startswith("block") or not block_id[5:].isdigit():
        raise ValueError(f"invalid block id {block_id!r}; expected 'blockN'")
    return int(block_id[5:])


class UDPNetworkObserver:
    """Relay UART frames received over UDP to a ``NetworkObserver``."""

    def __init__(self, host: str, port: int, observer: NetworkObserver) -> None:
        self.observer = observer
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind((host, port))
        self.socket.setblocking(False)
        self.parsers: Dict[SenderAddress, ByteStreamParser] = {}
        self.sender_blocks: Dict[SenderAddress, str] = {}

    def close(self) -> None:
        """Close the listening socket."""
        self.socket.close()

    def poll(self) -> int:
        """Drain pending datagrams without blocking; return the frames handled."""
        handled = 0
        while True:
            try:
                datagram, sender = self.socket.recvfrom(MAX_DATAGRAM_SIZE)
            except BlockingIOError:
                return handled
            except ConnectionResetError:
                continue
            parser = self.parsers.setdefault(sender, ByteStreamParser())
            for frame in parser.feed_bytes(datagram):
                self._dispatch(sender, frame)
                handled += 1

    def _dispatch(self, sender: SenderAddress, frame: Frame) -> None:
        if not frame.crc_ok:
            print(f"UDP REJECTED: bad checksum on 0x{frame.code:02X} from {sender}")
            return
        if frame.code != UARTCode.STATE_REPORT:
            block_id = self.sender_blocks.get(sender)
            if block_id is None:
                print(f"UDP IGNORED: 0x{frame.code:02X} from unidentified {sender}")
                return
            self.observer.on_packet_sent(
                (block_id, "udp"), None, pack_frame(frame.code, frame.payload)
            )
            return
        if len(frame.payload) != STATE_REPORT_LENGTH:
            print(f"UDP REJECTED: state report of {len(frame.payload)} bytes from {sender}")
            return
        number, old_state, new_state = frame.payload
        block_id = f"block{number}"
        try:
            self.observer.on_block_state_changed(block_id, old_state, new_state)
        except ValueError as exc:
            print(f"UDP REJECTED: {exc}")
            return
        self.sender_blocks[sender] = block_id


def run_self_test(port: int, block_ids: Tuple[str, ...], stop: threading.Event) -> None:
    """Send a looping supply-to-structure sequence from one socket per block."""
    sockets = {
        block_id: socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for block_id in block_ids
    }
    destination = ("127.0.0.1", port)

    def send(block_id: str, code: int, payload: bytes) -> None:
        sockets[block_id].sendto(pack_frame(code, payload), destination)

    def report(block_id: str, old: BlockState, new: BlockState) -> None:
        send(block_id, UARTCode.STATE_REPORT, bytes((block_number(block_id), old, new)))

    structure_ids = [b for b in block_ids if b != SELF_TEST_SUPPLY_BLOCK]
    counter = 0
    try:
        for block_id in structure_ids:
            report(block_id, BlockState.STRUCTURE, BlockState.STRUCTURE)
        while not stop.is_set():
            supply = SELF_TEST_SUPPLY_BLOCK
            sequence = (
                (BlockState.STRUCTURE, BlockState.SUPPLY),
                (BlockState.SUPPLY, BlockState.UNPLACED),
                (BlockState.UNPLACED, BlockState.PLACING),
            )
            for old, new in sequence:
                report(supply, old, new)
                if stop.wait(SELF_TEST_STEP_DELAY):
                    return
            change = pack_change(
                MessageSource.BLOCK,
                MULTI_BLOCK_DEMO_BLOCKS[supply],
                MapCell.NOT_WALKABLE,
                counter,
            )
            counter = (counter + 1) & 0xFF
            send(supply, UARTCode.NEW_BLOCK, change)
            report(supply, BlockState.PLACING, BlockState.STRUCTURE)
            for block_id in structure_ids:
                if stop.wait(SELF_TEST_FLOOD_DELAY):
                    return
                send(block_id, UARTCode.CHANGES, change)
            if stop.wait(SELF_TEST_STEP_DELAY * 2):
                return
    finally:
        for sender in sockets.values():
            sender.close()


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=DEFAULT_HOST, help="address to bind")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="UDP port")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="send simulated Pico traffic to this listener",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    scene_path = create_temporary_scene(
        MULTI_BLOCK_DEMO_BLOCKS,
        ROOT / "models" / "scene.xml",
        origin_offset=ORIGIN_OFFSET,
    )
    stop = threading.Event()
    sender_thread: Optional[threading.Thread] = None
    listener: Optional[UDPNetworkObserver] = None
    try:
        model = mujoco.MjModel.from_xml_path(str(scene_path))
        data = mujoco.MjData(model)
        world_grid = WorldGrid(block_edge=BLOCK_EDGE, origin_offset=ORIGIN_OFFSET)
        bridge = SimBridge(model, data, world_grid, tuple(MULTI_BLOCK_DEMO_BLOCKS))

        observer = MuJoCoVisualObserver(model, MULTI_BLOCK_DEMO_BLOCKS)
        with mujoco.viewer.launch_passive(
            model, data, key_callback=observer.on_key
        ) as viewer:
            observer.lock = viewer.lock
            print(
                f"COMM VIS: press {chr(TOGGLE_COLORS_KEY)} to toggle state colors, "
                f"{chr(TOGGLE_FLASHES_KEY)} to toggle transmit flashes"
            )
            listener = UDPNetworkObserver(args.host, args.port, observer)
            print(f"UDP LISTENING: {args.host}:{args.port}")
            if args.self_test:
                sender_thread = threading.Thread(
                    target=run_self_test,
                    args=(args.port, tuple(MULTI_BLOCK_DEMO_BLOCKS), stop),
                    daemon=True,
                )
                sender_thread.start()
                print("UDP SELF-TEST: sending simulated block traffic")

            while viewer.is_running():
                listener.poll()
                observer.update(model.opt.timestep)
                bridge.step()
                viewer.sync()
                time.sleep(model.opt.timestep)
    finally:
        stop.set()
        if sender_thread is not None:
            sender_thread.join(timeout=1.0)
        if listener is not None:
            listener.close()
        scene_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
