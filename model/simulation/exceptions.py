"""Errors raised by the simulation layer.

Everything derives from SimulationError, so the controller/GUI can catch one
type and show the message without knowing anything about PyBullet.
"""


class SimulationError(Exception):
    """Base class for every simulation error."""


class UnknownComponentError(SimulationError):
    """A gripper or object name that is not registered."""


class InvalidParameterError(SimulationError):
    """A user parameter (e.g. number of grasps) is out of range."""


class SimulationCancelled(SimulationError):
    """The user stopped a running data collection."""


class SeedReuseWarning(UserWarning):
    """The test phase uses a seed that also made the training data, so the
    'new' grasps would just repeat training grasps."""
