"""The PyBullet world: one physics client, gravity, a ground plane and stepping.

Every PyBullet call in the simulation package goes through an explicit
`client_id`, so several environments (e.g. a GUI preview and a DIRECT batch
run in a worker thread) can exist without sharing hidden global state.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from typing import Callable, Iterator

import pybullet as p
import pybullet_data

from .config import SimulationConfig
from .exceptions import PhysicsConnectionError

StepHook = Callable[[], None]


@contextlib.contextmanager
def quiet_native_output() -> Iterator[None]:
    """Silence PyBullet's C-level stdout/stderr chatter (URDF importer warnings)
    for the duration of the block. Python-level output is unaffected afterwards."""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        saved = [os.dup(1), os.dup(2)]
    except (OSError, ValueError):  # no real file descriptors (e.g. some IDE consoles)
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
    """Owns a PyBullet physics client. Use it as a context manager:

    >>> with SimulationEnvironment(gui=False) as env:
    ...     env.step_seconds(0.5)
    """

    def __init__(self, gui: bool = False, config: SimulationConfig | None = None,
                 real_time_gui: bool = True, playback_speed: float = 1.0):
        """`playback_speed` only affects how fast the GUI plays (1.0 = real
        time, 0.5 = half speed); the physics and results are unchanged."""
        if playback_speed <= 0:
            raise ValueError("playback_speed must be positive")
        self._gui = gui
        self._real_time_gui = real_time_gui
        self._playback_speed = playback_speed
        self._config = config or SimulationConfig()
        self._client_id: int | None = None
        self._plane_id: int | None = None
        self._step_hooks: list[StepHook] = []

    # ------------------------------------------------------------- lifecycle
    def connect(self) -> "SimulationEnvironment":
        if self.is_connected:
            return self
        try:
            self._client_id = p.connect(p.GUI if self._gui else p.DIRECT)
        except p.error as exc:  # pragma: no cover - depends on display availability
            raise PhysicsConnectionError(f"could not start PyBullet: {exc}") from exc
        if self._client_id < 0:
            raise PhysicsConnectionError("PyBullet refused the connection")
        self.reset()
        if self._gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self._client_id)
            self.set_camera(target=(0.0, 0.0, 0.05))
        return self

    def reset(self) -> None:
        """Empty the world and rebuild gravity and the ground plane."""
        cid = self.client_id
        p.resetSimulation(physicsClientId=cid)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, self._config.gravity, physicsClientId=cid)
        p.setTimeStep(self._config.timestep, physicsClientId=cid)
        self._plane_id = p.loadURDF("plane.urdf", physicsClientId=cid)
        self._step_hooks.clear()

    def disconnect(self) -> None:
        if self.is_connected:
            p.disconnect(physicsClientId=self._client_id)
        self._client_id = None
        self._step_hooks.clear()

    def __enter__(self) -> "SimulationEnvironment":
        return self.connect()

    def __exit__(self, *exc_info) -> None:
        self.disconnect()

    # ------------------------------------------------------------ properties
    @property
    def client_id(self) -> int:
        if self._client_id is None:
            raise PhysicsConnectionError("environment is not connected; call connect() first")
        return self._client_id

    @property
    def is_connected(self) -> bool:
        return self._client_id is not None and p.isConnected(physicsClientId=self._client_id)

    @property
    def config(self) -> SimulationConfig:
        return self._config

    @property
    def gui(self) -> bool:
        return self._gui

    @property
    def plane_id(self) -> int | None:
        return self._plane_id

    # -------------------------------------------------------------- stepping
    def add_step_hook(self, hook: StepHook) -> None:
        """Register a callback run before every physics step (e.g. a gripper
        that keeps its coupled finger joints in sync)."""
        if hook not in self._step_hooks:
            self._step_hooks.append(hook)

    def remove_step_hook(self, hook: StepHook) -> None:
        if hook in self._step_hooks:
            self._step_hooks.remove(hook)

    def step(self, n: int = 1) -> None:
        cid = self.client_id
        for _ in range(n):
            for hook in self._step_hooks:
                hook()
            p.stepSimulation(physicsClientId=cid)
            if self._gui and self._real_time_gui:
                time.sleep(self._config.timestep / self._playback_speed)

    def step_seconds(self, seconds: float) -> None:
        self.step(self._config.steps(seconds))

    # ------------------------------------------------------------------- GUI
    def set_camera(self, target=(0.0, 0.0, 0.05), distance: float = 0.6,
                   yaw: float = 45.0, pitch: float = -30.0) -> None:
        if self._gui:
            p.resetDebugVisualizerCamera(distance, yaw, pitch, list(target),
                                         physicsClientId=self.client_id)

    def draw_text(self, text: str, position=(0.0, 0.0, 0.35), colour=(0, 0, 0),
                  size: float = 1.5, replace_id: int | None = None) -> int | None:
        """Label in the GUI (returns its id so it can be replaced later)."""
        if not self._gui:
            return None
        kwargs = {} if replace_id is None else {"replaceItemUniqueId": replace_id}
        return p.addUserDebugText(text, list(position), list(colour), size,
                                  physicsClientId=self.client_id, **kwargs)

    def draw_line(self, start, end, colour=(1, 0, 0), width: float = 2.0,
                  lifetime: float = 0.0) -> None:
        if self._gui:
            p.addUserDebugLine(list(start), list(end), list(colour), width, lifetime,
                               physicsClientId=self.client_id)
