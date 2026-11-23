"""Exceptions raised by the simulation layer.

They all derive from SimulationError so the controller can catch one type and
show a clean message in the GUI, without needing to know PyBullet details.
"""


class SimulationError(Exception):
    """Base class for every error raised by the PyBullet simulation layer."""


class PhysicsConnectionError(SimulationError):
    """PyBullet could not connect, or an operation needed a live connection."""


class AssetNotFoundError(SimulationError):
    """A URDF or mesh file that a gripper or object needs is missing."""


class UnknownComponentError(SimulationError):
    """A gripper, object or sampler name is not in the registry."""


class InvalidParameterError(SimulationError):
    """A user-supplied parameter (e.g. number of grasps) is out of range."""


class SimulationCancelled(SimulationError):
    """The caller asked a long-running data collection to stop early."""


class SeedReuseWarning(UserWarning):
    """The predictor is being evaluated with a seed that also generated its
    training data, so the "unseen" test grasps are not actually unseen."""
