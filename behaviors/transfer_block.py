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
    retreat: bool = False               # whether to lift the block after placing it


def transfer_block(worm: WormInterface, t: Transfer) -> bool:
    try:
        pick(worm, t.pickup, t.block_id)
        place(worm, t.dropoff, retreat=t.retreat)
    except RuntimeError as err:
        print(f"transfer_block failed: {err}")
        return False
    return True


def run(worm: WormInterface, transfers: List[Transfer]) -> bool:
    return all(transfer_block(worm, t) for t in transfers)