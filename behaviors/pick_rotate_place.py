"""PDR demo loop: grab a block, rotate, place it ahead, walk, repeat."""

from inchworm_api import WormInterface


def pick_rotate_place_once(worm: WormInterface) -> bool:
    """grab -> rotate_in_place -> place in front of the worm."""
    raise NotImplementedError


def run(worm: WormInterface, cycles: int = 3) -> None:
    """Repeat pick_rotate_place_once then gait.step(...) `cycles` times."""
    raise NotImplementedError