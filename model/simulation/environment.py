"""The PyBullet world: connection, gravity, floor and time stepping."""

import time

import pybullet as p
import pybullet_data

import config


class Environment:
    """Owns the PyBullet connection. Use it as a context manager.

    >>> with Environment(gui=False) as env:
    ...     env.step(1.0)  # simulate one second
    """

    def __init__(self, gui: bool = False) -> None:
        self.gui = gui

    def connect(self) -> None:
        """Start PyBullet (GUI window or headless DIRECT) and build the world."""
        p.connect(p.GUI if self.gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, config.GRAVITY)
        p.setTimeStep(config.TIMESTEP)
        p.loadURDF("plane.urdf")
        if self.gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)  # hide side panels
            p.resetDebugVisualizerCamera(
                cameraDistance=0.6,
                cameraYaw=50,
                cameraPitch=-30,
                cameraTargetPosition=[0, 0, 0.1],
            )

    def disconnect(self) -> None:
        """Shut PyBullet down."""
        p.disconnect()

    def step(self, seconds: float) -> None:
        """Advance the simulation by `seconds` of simulated time.

        In GUI mode we also sleep so the motion plays in real time.
        """
        for _ in range(round(seconds / config.TIMESTEP)):
            p.stepSimulation()
            if self.gui:
                time.sleep(config.TIMESTEP)

    def __enter__(self) -> "Environment":
        self.connect()
        return self

    def __exit__(self, *exc_info) -> None:
        self.disconnect()
