"""The PyBullet world: one physics client with gravity and a ground plane.

Every PyBullet call passes `physicsClientId`, so two worlds (e.g. a GUI and a
headless one) can exist at once without sharing hidden global state.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from typing import Callable

import pybullet as p
import pybullet_data

from .config import SimulationConfig
from .exceptions import SimulationCancelled, SimulationError


@contextlib.contextmanager
def quiet_native_output():
    """Hide PyBullet's C-level printouts (URDF loader warnings) inside the block."""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        saved = [os.dup(1), os.dup(2)]
    except (OSError, ValueError):  # no real file descriptors (some IDE consoles)
        yield
        return
    with open(os.devnull, "w") as devnull:
        os.dup2(devnull.fileno(), 1)
        os.dup2(devnull.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])


class SimulationEnvironment:
    """Owns one physics client. Use as a context manager so it always disconnects:

        with SimulationEnvironment(gui=False) as env:
            env.step_seconds(0.5)
    """

    def __init__(self, gui: bool = False, config: SimulationConfig | None = None):
        self.gui = gui
        self.config = config or SimulationConfig()
        self._client_id: int | None = None
        # functions run before every physics step (grippers use this to
        # control their fingers while they close)
        self._step_hooks: list[Callable[[], None]] = []

    def connect(self) -> "SimulationEnvironment":
        """Start PyBullet (GUI window or headless DIRECT) and build the world."""
        self._client_id = p.connect(p.GUI if self.gui else p.DIRECT)
        if self._client_id < 0:
            raise SimulationError("could not start PyBullet")
        self.reset()
        if self.gui:  # hide the side panels and point the camera at the object
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self._client_id)
            p.resetDebugVisualizerCamera(0.6, 45.0, -30.0, [0.0, 0.0, 0.05],
                                         physicsClientId=self._client_id)
        return self

    def reset(self) -> None:
        """Empty the world, then add gravity and the ground plane again."""
        cid = self.client_id
        p.resetSimulation(physicsClientId=cid)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, self.config.gravity, physicsClientId=cid)
        p.setTimeStep(self.config.timestep, physicsClientId=cid)
        p.loadURDF("plane.urdf", physicsClientId=cid)
        self._step_hooks.clear()

    def disconnect(self) -> None:
        if self.is_connected:
            try:
                p.disconnect(physicsClientId=self._client_id)
            except p.error:
                pass
        self._client_id = None
        self._step_hooks.clear()

    def __enter__(self) -> "SimulationEnvironment":
        return self.connect()

    def __exit__(self, *exc_info) -> None:
        self.disconnect()

    @property
    def client_id(self) -> int:
        if self._client_id is None:
            raise SimulationError("environment is not connected; call connect() first")
        return self._client_id

    @property
    def is_connected(self) -> bool:
        return self._client_id is not None and p.isConnected(physicsClientId=self._client_id)

    def add_step_hook(self, hook: Callable[[], None]) -> None:
        if hook not in self._step_hooks:
            self._step_hooks.append(hook)

    def remove_step_hook(self, hook: Callable[[], None]) -> None:
        if hook in self._step_hooks:
            self._step_hooks.remove(hook)

    def step(self, n: int = 1) -> None:
        """Advance the physics n steps (in the GUI, at real-time speed)."""
        for _ in range(n):
            if self.gui and not self.is_connected:
                raise SimulationCancelled("PyBullet 3D viewer window was closed")
            for hook in self._step_hooks:
                hook()
            try:
                p.stepSimulation(physicsClientId=self.client_id)
            except p.error as exc:
                if self.gui and not self.is_connected:
                    raise SimulationCancelled("PyBullet 3D viewer window was closed") from exc
                raise SimulationError(f"PyBullet step failed: {exc}") from exc
            if self.gui:
                time.sleep(self.config.timestep)

    def step_seconds(self, seconds: float) -> None:
        self.step(self.config.steps(seconds))

    # ---- GUI drawing (does nothing headless) ----
    def draw_line(self, start, end, colour=(1, 0, 0), width: float = 2.0) -> None:
        if self.gui:
            p.addUserDebugLine(list(start), list(end), list(colour), width,
                               physicsClientId=self.client_id)

    def draw_text(self, text: str, colour=(0, 0, 0)) -> None:
        """Replace the label floating above the object."""
        if self.gui:
            p.removeAllUserDebugItems(physicsClientId=self.client_id)
            p.addUserDebugText(text, [0.0, 0.0, 0.35], list(colour), 1.5,
                               physicsClientId=self.client_id)
