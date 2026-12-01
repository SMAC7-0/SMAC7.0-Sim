"""PDR demo loop: grab a block, swing about the pivot, place it beside the pivot block."""

import math
from dataclasses import dataclass
from typing import List, Optional

from inchworm_api import WormInterface
from inchworm_api.frames import Vec3
from behaviors.primitives import pick, place, rotate_in_place


@dataclass(frozen=True)
class Transfer:
    pickup: Vec3 = (2.0, 0.0, 0.0)      # block top face, block units, pivot frame
    dropoff: Vec3 = (0.0, 1.0, 0.0)     # destination cell top face (beside the pivot block)
    block_id: Optional[str] = None      # sim only, used for yaw alignment


def pick_rotate_place_once(worm: WormInterface, t: Transfer = Transfer()) -> bool:
    """pick -> swing about the pivot with wrist1 -> place at the exact dropoff."""
    try:
        pick(worm, t.pickup, t.block_id)
        swing = math.atan2(t.dropoff[1], t.dropoff[0]) - math.atan2(t.pickup[1], t.pickup[0])
        rotate_in_place(worm, swing)          # about 90 deg, well inside wrist1's range
        place(worm, t.dropoff)                # IK pulls the foot in to the dropoff radius
    except RuntimeError as err:
        print(f"pick_rotate_place_once failed: {err}")
        return False
    return True


def run(worm: WormInterface, transfers: List[Transfer]) -> bool:
    return all(pick_rotate_place_once(worm, t) for t in transfers)