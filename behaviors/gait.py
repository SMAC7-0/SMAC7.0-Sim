"""Port of move_iw_general() from smac6.0-worm general_func_IW.py.

Plans waypoint lists (home/above/goal for leading and following foot) and
executes them through WormInterface. No backend imports allowed here.
"""

from dataclasses import dataclass
from typing import List

from inchworm_api import Direction, StepType, WormInterface
from inchworm_api.frames import Vec3


@dataclass
class Waypoint:
    foot_role: str          # "leading" | "following"
    position: Vec3          # block units, pivot frame
    swap_pivot_after: bool = False


def direction_to_delta(direction: Direction) -> tuple:
    """Return (deltaX, deltaY) for a Direction."""
    raise NotImplementedError


def plan_step(step_type: StepType, dx: float, dy: float, dz: float) -> List[Waypoint]:
    """Pure function: build the waypoint list (port of get_foot_goals + move_iw_general)."""
    raise NotImplementedError


def execute(worm: WormInterface, waypoints: List[Waypoint]) -> bool:
    """Run waypoints: move_foot_to, close/open grippers, set_pivot on swaps."""
    raise NotImplementedError


def step(worm: WormInterface, direction: Direction, with_block: bool = False) -> bool: ...
def grab(worm: WormInterface, direction: Direction) -> bool: ...
def place(worm: WormInterface, direction: Direction, up: int = 0) -> bool: ...