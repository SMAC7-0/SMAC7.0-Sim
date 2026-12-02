"""Logical starting layouts for generated simulator scenes."""

from typing import Dict, Tuple

from .bridge.coords import BLOCK_EDGE

GridCoord = Tuple[int, int, int]
ORIGIN_OFFSET = (0.0, 0.0, 0.0)
BLOCK_SIZE = BLOCK_EDGE

STARTING_BLOCKS: Dict[str, GridCoord] = {
    "block1": (1, 1, 0),
    "block2": (2, 1, 0),
    "block3": (0, 1, 0),
    "block4": (1, 2, 0),
    "block5": (1, 0, 0),
}

MULTI_BLOCK_DEMO_BLOCKS: Dict[str, GridCoord] = {
    "block1": (0, 0, 0),
    "block2": (1, 0, 0),
    "block3": (0, 0, 1),
    "block4": (0, 1, 0),
    "block5": (1, 1, 0),
    "block6": (2, 0, 0),
}

WORM_DEMO_BLOCKS: Dict[str, GridCoord] = {
    "block1": (0, 0, 0),
    "block2": (1, 0, 0),
    "block3": (-1, 0, 0),
    "block4": (2, 0, 0),
}

WALK_DEMO_BLOCKS: Dict[str, GridCoord] = {
    "block1": (0, 0, 0),
    "block2": (1, 0, 0),
    "block3": (2, 0, 0),
    "block4": (3, 0, 0),
    "block5": (4, 0, 0),
    "block6": (5, 0, 0),
    "block7": (6, 0, 0),
    "block8": (7, 0, 0),
    "block9": (8, 0, 0),
    "block10": (9, 0, 0),
    "block11": (10, 0, 0),
}