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
# Letters are all MuJoCo viewer shortcuts and 0-5 toggle geom groups.
TOGGLE_COLORS_KEY = ord("7")
TOGGLE_FLASHES_KEY = ord("8")


class MuJoCoVisualObserver(NetworkObserver):
    """Paint block state colors and flash blocks that transmit a frame.

    State colors and transmit flashes can be switched off independently. Key
    presses from the viewer thread are queued and applied in ``update()``.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        block_ids: Iterable[str],
        lock: Optional[Callable[[], ContextManager]] = None,
        initial_states: Optional[Mapping[str, int]] = None,
        flash_duration: float = 0.15,
        flash_strength: float = 0.6,
        colors_enabled: bool = True,
        flashes_enabled: bool = True,
    ) -> None:
        if flash_duration <= 0:
            raise ValueError("flash_duration must be positive")
        if not 0.0 <= flash_strength <= 1.0:
            raise ValueError("flash_strength must be within [0, 1]")
        self.model = model
        self.lock = lock or nullcontext
        self.flash_duration = flash_duration  # seconds
        self.flash_strength = flash_strength
        self.colors_enabled = colors_enabled
        self.flashes_enabled = flashes_enabled
        self.geom_ids: Dict[str, int] = {}
        for block_id in block_ids:
            try:
                self.geom_ids[block_id] = model.geom(f"{block_id}_geom").id
            except KeyError as exc:
                raise ValueError(f"no geom named {block_id}_geom") from exc
        self.original_colors: Dict[str, np.ndarray] = {
            block_id: model.geom_rgba[geom_id].copy()
            for block_id, geom_id in self.geom_ids.items()
        }
        self.states: Dict[str, BlockState] = {}
        self.flash_timers: Dict[str, float] = {}
        self._pending_toggle_colors = False
        self._pending_toggle_flashes = False
        for block_id, state in (initial_states or {}).items():
            self.set_state(block_id, state)

    def _require_block(self, block_id: str) -> int:
        try:
            return self.geom_ids[block_id]
        except KeyError as exc:
            raise ValueError(f"unknown block {block_id!r}") from exc

    def _apply_color(self, block_id: str) -> None:
        color = self.original_colors[block_id]
        state = self.states.get(block_id)
        if self.colors_enabled and state is not None:
            color = np.asarray(STATE_COLORS[state], dtype=float)
        if self.flashes_enabled and self.flash_timers.get(block_id, 0.0) > 0.0:
            color = (1.0 - self.flash_strength) * color + self.flash_strength * (
                np.asarray(FLASH_COLOR)
            )
        with self.lock():
            self.model.geom_rgba[self.geom_ids[block_id]] = color

    def _repaint_all(self) -> None:
        for block_id in self.geom_ids:
            self._apply_color(block_id)

    def set_state(self, block_id: str, state: int) -> None:
        """Record a block's communication state and repaint it."""
        self._require_block(block_id)
        self.states[block_id] = BlockState(state)
        self._apply_color(block_id)

    def set_colors_enabled(self, enabled: bool) -> None:
        """Show state colors, or restore every block's original color."""
        self.colors_enabled = bool(enabled)
        self._repaint_all()

    def set_flashes_enabled(self, enabled: bool) -> None:
        """Show or hide the white flash on transmitting blocks."""
        self.flashes_enabled = bool(enabled)
        if not self.flashes_enabled:
            self.flash_timers.clear()
        self._repaint_all()

    def toggle_colors(self) -> bool:
        """Flip state colors and return the new setting."""
        self.set_colors_enabled(not self.colors_enabled)
        return self.colors_enabled

    def toggle_flashes(self) -> bool:
        """Flip transmit flashes and return the new setting."""
        self.set_flashes_enabled(not self.flashes_enabled)
        return self.flashes_enabled

    def on_key(self, keycode: int) -> None:
        """Viewer ``key_callback``: queue a toggle for the next ``update()``."""
        if keycode == TOGGLE_COLORS_KEY:
            self._pending_toggle_colors = not self._pending_toggle_colors
        elif keycode == TOGGLE_FLASHES_KEY:
            self._pending_toggle_flashes = not self._pending_toggle_flashes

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
        if not self.flashes_enabled or block_id not in self.geom_ids:
            return
        self.flash_timers[block_id] = self.flash_duration
        self._apply_color(block_id)

    def update(self, dt: float) -> None:
        """Apply queued key toggles, then advance flash timers by ``dt`` seconds."""
        if self._pending_toggle_colors:
            self._pending_toggle_colors = False
            print(f"COMM VIS: state colors {'on' if self.toggle_colors() else 'off'}")
        if self._pending_toggle_flashes:
            self._pending_toggle_flashes = False
            print(
                f"COMM VIS: transmit flashes {'on' if self.toggle_flashes() else 'off'}"
            )
        for block_id in list(self.flash_timers):
            remaining = self.flash_timers[block_id] - dt
            if remaining > 0.0:
                self.flash_timers[block_id] = remaining
                continue
            del self.flash_timers[block_id]
            self._apply_color(block_id)
