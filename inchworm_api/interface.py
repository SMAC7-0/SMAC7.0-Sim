""" units: angles in radians (inchworm_hardware converts to servo degrees)"""

from typing import List, Optional

from abc import ABC, abstractmethod
from typing import List, Optional

from .types import Foot, WormState
from .frames import Vec3


class WormInterface(ABC):
    @property
    def free_foot(self) -> Foot:
        """The foot that is not the pivot."""
        return Foot.EE2 if self._pivot == Foot.EE1 else Foot.EE1
    
    @abstractmethod
    def send_joint_positions(self, thetas: List[float], duration: float = 1.0) -> None:
        """Command the 5 joints; motion should take ~duration seconds."""

    @abstractmethod
    def read_joint_positions(self) -> List[float]:
        """Return the 5 joint angles in model order."""

    @abstractmethod
    def get_foot_position(self) -> Vec3:
        """Return the free foot's position in block units, pivot frame."""

    @abstractmethod
    def close_gripper(self, foot: Foot) -> Optional[str]:
        """Grip: sim grabs nearest block/floor; hardware engages the servo. Returns block id if any."""

    @abstractmethod
    def open_gripper(self, foot: Foot) -> None:
        """Release: sim releases/places block; hardware releases the servo."""

    # ---- motion helpers every backend must provide ------------------
    @abstractmethod
    def set_pivot(self, foot: Foot) -> None:
        """Declare which foot is the anchored base for IK and frames."""

    @abstractmethod
    def move_foot_to(self, target: Vec3, duration: float = 1.5) -> bool:
        """Move the FREE foot to target (block units, pivot frame) via backend IK."""

    # TODO: redefine as align_gripper(yaw_error)
    def align_gripper(self, yaw: float = 0.0, tol: float = 0.03) -> bool:
        """Rotate wrist2 to the angle that best matches the block's face frame."""
        return True

    @abstractmethod
    def rotate_joint(self, joint: str, delta: float, duration: float = 1.0) -> bool:
        """Rotate one named joint (e.g. 'wrist1') by delta radians."""

    @abstractmethod
    def get_state(self) -> WormState: ...

    # ---- messaging (optional until comm layer exists) ---------------
    def send_message(self, message: object, foot: Foot) -> None:
        raise NotImplementedError

    def recv_message(self, is_blocking: bool = False) -> Optional[object]:
        raise NotImplementedError

    def add_connection(self, connection: object, foot: Foot) -> None:
        raise NotImplementedError
