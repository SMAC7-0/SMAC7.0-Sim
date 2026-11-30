"""Pivot-foot-relative block-unit frame (the physical worm's convention).

Targets are [x, y, z] in BLOCK UNITS relative to the pivot foot; x forward,
y left, z up. Each backend converts to meters (sim) or servo angles (hardware).
"""

from typing import Tuple

Vec3 = Tuple[float, float, float]

ABOVE_OFFSET = 0.5                      # lift used for clearance waypoints
HOME = (1.0, 0.0, 0.0)                  # free foot one block ahead, no block held
HOME_HOLDING = (1.0, 0.0, 1.0)          # free foot holding a block


def above(p: Vec3, dz: float = ABOVE_OFFSET) -> Vec3:
    """Return p lifted by dz blocks."""
    raise NotImplementedError


def blocks_to_meters(p: Vec3, block_edge: float) -> Vec3:
    """Scale a block-unit offset to meters."""
    raise NotImplementedError