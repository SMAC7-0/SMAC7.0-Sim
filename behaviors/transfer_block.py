"""PDR demo loop: grab a block, swing about the pivot, place it beside the pivot block."""

import math
from dataclasses import dataclass
from typing import List, Optional

from inchworm_api import WormInterface
from inchworm_api.frames import Vec3
from behaviors.primitives import pick, place, rotate_in_place
from inchworm_sim.core.world_grid import GridCoord


@dataclass(frozen=True)
class Transfer:
    pickup: Vec3 = (2.0, 0.0, 0.0)              # block top face, block units, pivot frame
    dropoff: Vec3 = (0.0, 1.0, 0.0)             # destination cell top face (beside the pivot block)
    block_id: Optional[str] = None              # sim only, used for yaw alignment
    retreat: bool = False                       # whether to lift the block after placing it
    target_coord: Optional[GridCoord] = None    # sim only, used for env.announce_target() to highlight the target cell


def transfer_block(worm: WormInterface, t: Transfer, env=None) -> bool:
    try:
        pick(worm, t.pickup, t.block_id)
        # anounce the target to the env if provided, then hold for a moment to let the env update
        if env is not None:
            env.announce_target(t.dropoff)
            worm.arm.hold(0.5)

            snapshots_before = env.snapshots_received

            place(worm, t.dropoff, retreat=t.retreat)

            # receive structure snapshot
            elapsed = 0.0
            timeout = 10.0
            while env.snapshots_received == snapshots_before and elapsed < timeout:
                if not worm.arm.tick():
                    break
                elapsed += worm.arm.model.opt.timestep
            if env.snapshots_received == snapshots_before:
                print("COMM TIMEOUT: no structure snapshot received")
            else:
                print("COMM: structure snapshot received")
    except RuntimeError as err:
        print(f"transfer_block failed: {err}")
        return False
    return True


def run(worm: WormInterface, transfers: List[Transfer], env=None) -> bool:
    return all(transfer_block(worm, t, env=env) for t in transfers)