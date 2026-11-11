"""Color MuJoCo block geoms by their communication state."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Callable, ContextManager, Dict, Iterable, Mapping, Optional, Tuple

import mujoco
import numpy as np

from inchworm_sim.core.block_agent import BlockState
from inchworm_sim.core.comm import NetworkObserver, PortAddress

Rgba = Tuple[float, float, float, float]

STATE_COLORS: Dict[BlockState, Rgba] = {
    BlockState.SUPPLY: (0.55, 0.55, 0.55, 1.0),
    BlockState.UNPLACED: (1.0, 0.85, 0.1, 1.0),
    BlockState.PLACING: (0.2, 0.4, 1.0, 1.0),
    BlockState.STRUCTURE: (0.2, 0.8, 0.2, 1.0),
}
FLASH_COLOR: Rgba = (1.0, 1.0, 1.0, 1.0)


class MuJoCoVisualObserver(NetworkObserver):
    """Paint block state colors and flash blocks that transmit a frame."""

    def __init__(
        self,
        model: mujoco.MjModel,
        block_ids: Iterable[str],
        lock: Optional[Callable[[], ContextManager]] = None,
        initial_states: Optional[Mapping[str, int]] = None,
        flash_duration: float = 0.15,
        flash_strength: float = 0.6,
    ) -> None:
        if flash_duration <= 0:
            raise ValueError("flash_duration must be positive")
        if not 0.0 <= flash_strength <= 1.0:
            raise ValueError("flash_strength must be within [0, 1]")
        self.model = model
        self.lock = lock or nullcontext
        self.flash_duration = flash_duration  # seconds
        self.flash_strength = flash_strength
        self.geom_ids: Dict[str, int] = {}
        for block_id in block_ids:
            try:
                self.geom_ids[block_id] = model.geom(f"{block_id}_geom").id
            except KeyError as exc:
                raise ValueError(f"no geom named {block_id}_geom") from exc
        self.base_colors: Dict[str, np.ndarray] = {
            block_id: model.geom_rgba[geom_id].copy()
            for block_id, geom_id in self.geom_ids.items()
        }
        self.states: Dict[str, BlockState] = {}
        self.flash_timers: Dict[str, float] = {}
        for block_id, state in (initial_states or {}).items():
            self.set_state(block_id, state)

    def _require_block(self, block_id: str) -> int:
        try:
            return self.geom_ids[block_id]
        except KeyError as exc:
            raise ValueError(f"unknown block {block_id!r}") from exc

    def _apply_color(self, block_id: str) -> None:
        color = self.base_colors[block_id]
        if self.flash_timers.get(block_id, 0.0) > 0.0:
            color = (1.0 - self.flash_strength) * color + self.flash_strength * (
                np.asarray(FLASH_COLOR)
            )
        with self.lock():
            self.model.geom_rgba[self.geom_ids[block_id]] = color

    def set_state(self, block_id: str, state: int) -> None:
        """Set a block's base color from its communication state."""
        self._require_block(block_id)
        state = BlockState(state)
        self.states[block_id] = state
        self.base_colors[block_id] = np.asarray(STATE_COLORS[state], dtype=float)
        self._apply_color(block_id)

    def on_block_state_changed(
        self, block_id: str, old_state: int, new_state: int
    ) -> None:
        """Recolor a block when its state changes."""
        self.set_state(block_id, new_state)

    def on_packet_sent(
        self,
        source: PortAddress,
        dest: Optional[PortAddress],
        payload: bytes,
    ) -> None:
        """Flash the sending block; inchworm ports have no geom to flash."""
        block_id = source[0]
        if block_id not in self.geom_ids:
            return
        self.flash_timers[block_id] = self.flash_duration
        self._apply_color(block_id)

    def update(self, dt: float) -> None:
        """Advance flash timers by ``dt`` seconds and restore expired colors."""
        for block_id in list(self.flash_timers):
            remaining = self.flash_timers[block_id] - dt
            if remaining > 0.0:
                self.flash_timers[block_id] = remaining
                continue
            del self.flash_timers[block_id]
            self._apply_color(block_id)
