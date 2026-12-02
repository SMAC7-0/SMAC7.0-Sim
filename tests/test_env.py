"""Headless tests for ``SMACEnv``; skipped when MuJoCo is not installed."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
ROOT = Path(__file__).resolve().parent.parent
SUPPLY_BLOCK = "block5"
MAX_STEPS = 5000


@unittest.skipUnless(HAS_MUJOCO, "MuJoCo is not installed")
class SMACEnvTests(unittest.TestCase):
    def setUp(self) -> None:
        import mujoco
        import numpy as np

        from inchworm_sim.bridge import BLOCK_EDGE, SimBridge, create_temporary_scene
        from inchworm_sim.core.world_grid import WorldGrid
        from inchworm_sim.env import SMACEnv
        from inchworm_sim.scene_layout import MULTI_BLOCK_DEMO_BLOCKS, ORIGIN_OFFSET

        self.np = np
        self.scene_path = create_temporary_scene(
            MULTI_BLOCK_DEMO_BLOCKS,
            ROOT / "models" / "scene.xml",
            origin_offset=ORIGIN_OFFSET,
        )
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        data = mujoco.MjData(self.model)
        self.world_grid = WorldGrid(block_edge=BLOCK_EDGE, origin_offset=ORIGIN_OFFSET)
        self.bridge = SimBridge(
            self.model, data, self.world_grid, tuple(MULTI_BLOCK_DEMO_BLOCKS)
        )
        self.original_rgba = self.model.geom_rgba.copy()
        self.env = SMACEnv(self.model, data, self.bridge, supply_blocks=(SUPPLY_BLOCK,))
        self.target = self.world_grid.blocks_by_id[SUPPLY_BLOCK].grid_pos

    def tearDown(self) -> None:
        self.scene_path.unlink(missing_ok=True)

    def _step_until(self, condition) -> None:
        for _ in range(MAX_STEPS):
            self.bridge.step()
            if condition():
                return
        self.fail(f"condition not met within {MAX_STEPS} steps")

    def _grab_supply(self) -> None:
        self.world_grid.remove_block(self.target, enforce_rules=False)
        for listener in self.bridge.grab_listeners:
            listener("ee2", SUPPLY_BLOCK, "pz")

    def _release_supply(self) -> None:
        self.world_grid.place_block(SUPPLY_BLOCK, self.target, enforce_rules=False)
        for listener in self.bridge.release_listeners:
            listener("ee2", SUPPLY_BLOCK, self.target)

    def _assert_placed(self) -> None:
        from inchworm_sim.core.block_agent import BlockState
        from inchworm_sim.core.comm import MapCell

        before = self.env.snapshots_received
        self._step_until(lambda: self.env.snapshots_received > before)
        states = self.env.block_states()
        self.assertTrue(
            all(state == BlockState.STRUCTURE for state in states.values()), states
        )
        x, y, z = self.env.layout.to_map_index(self.target)
        self.assertEqual(self.env.latest_snapshot[x][y][z], MapCell.NOT_WALKABLE)
        self.assertNotIn(self.env.inchworm.agent_id, self.env.bus.inchworm_links)

    def test_bridge_step_ticks_comm(self) -> None:
        self.assertGreater(len(self.env.bus.links), 0)
        self._grab_supply()
        self.env.announce_target(self.target)
        self.assertTrue(self.env.inchworm.port.tx_fifo)
        self._step_until(lambda: not self.env.inchworm.port.tx_fifo)

    def test_announced_handoff_reaches_structure(self) -> None:
        from inchworm_sim.core.block_agent import BlockState

        self._grab_supply()
        self.env.announce_target(self.target)
        self.env.send_being_placed()
        self._step_until(
            lambda: self.env.block_states()[SUPPLY_BLOCK] == BlockState.PLACING
        )
        self._release_supply()
        self._assert_placed()

    def test_release_without_announce_runs_handshake(self) -> None:
        self._grab_supply()
        self._release_supply()
        self._assert_placed()

    def test_color_and_flash_toggles(self) -> None:
        from inchworm_sim.physics.comm_visualizer import (
            STATE_COLORS,
            TOGGLE_COLORS_KEY,
            TOGGLE_FLASHES_KEY,
        )

        observer = self.env.observer
        geom = observer.geom_ids["block1"]
        structure_color = STATE_COLORS[self.env.block_states()["block1"]]
        self.np.testing.assert_allclose(self.model.geom_rgba[geom], structure_color)

        self.env.on_key(TOGGLE_COLORS_KEY)
        self.assertTrue(observer.colors_enabled, "key presses apply on the next step")
        self.bridge.step()
        self.assertFalse(observer.colors_enabled)
        self.np.testing.assert_allclose(
            self.model.geom_rgba[geom], self.original_rgba[geom]
        )

        self.env.on_key(TOGGLE_COLORS_KEY)
        self.bridge.step()
        self.np.testing.assert_allclose(self.model.geom_rgba[geom], structure_color)

        self.env.on_key(TOGGLE_FLASHES_KEY)
        self.bridge.step()
        self.assertFalse(observer.flashes_enabled)
        observer.on_packet_sent(("block1", "px"), None, b"")
        self.assertFalse(observer.flash_timers)
        self.np.testing.assert_allclose(self.model.geom_rgba[geom], structure_color)

    def test_disabled_comm_adds_no_hooks(self) -> None:
        import mujoco

        from inchworm_sim.env import SMACEnv

        hooks = len(self.bridge.step_hooks)
        env = SMACEnv(
            self.model, mujoco.MjData(self.model), self.bridge, enable_comm=False
        )
        self.assertIsNone(env.bus)
        self.assertEqual(len(self.bridge.step_hooks), hooks)
        self.assertFalse(env.toggle_colors())


if __name__ == "__main__":
    unittest.main()
