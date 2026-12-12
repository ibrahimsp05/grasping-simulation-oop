"""Background QThread worker utilities so long simulation/ML tasks never freeze the GUI."""

from __future__ import annotations

from typing import Any, Callable

from PyQt6.QtCore import QObject, QThread, pyqtSignal


class FunctionWorker(QObject):
    """Runs an arbitrary callable in a worker QThread and emits result or error."""

    finished = pyqtSignal(object)
    error = pyqtSignal(Exception)
    progress = pyqtSignal(int, int, str)

    def __init__(self, fn: Callable[..., Any], *args: Any, pass_progress: bool = False, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._pass_progress = pass_progress

    def run(self) -> None:
        try:
            if self._pass_progress:
                result = self._fn(*self._args, progress_cb=self.emit_progress, **self._kwargs)
            else:
                result = self._fn(*self._args, **self._kwargs)
        except Exception as exc:  # noqa: BLE001 — forwarded to UI slot
            self.error.emit(exc)
        else:
            self.finished.emit(result)

    def emit_progress(self, current: int, total: int, message: str = "") -> None:
        self.progress.emit(current, total, message)


class WorkerManager(QObject):
    """Tracks active QThread jobs and ensures clean cleanup on completion or app exit."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._active: list[tuple[QThread, FunctionWorker]] = []

    def start(
        self,
        fn: Callable[..., Any],
        *args: Any,
        on_finished: Callable[[Any], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
        pass_progress: bool = False,
        **kwargs: Any,
    ) -> QThread:
        thread = QThread()
        worker = FunctionWorker(fn, *args, pass_progress=pass_progress, **kwargs)
        worker.moveToThread(thread)

        pair = (thread, worker)
        self._active.append(pair)

        def _cleanup() -> None:
            if pair in self._active:
                self._active.remove(pair)
            worker.deleteLater()
            thread.deleteLater()

        thread.started.connect(worker.run)
        if on_finished is not None:
            worker.finished.connect(on_finished)
        if on_error is not None:
            worker.error.connect(on_error)
        if on_progress is not None:
            worker.progress.connect(on_progress)

        worker.finished.connect(thread.quit)
        worker.error.connect(thread.quit)
        thread.finished.connect(_cleanup)

        thread.start()
        return thread

    def has_running(self) -> bool:
        return any(thread.isRunning() for thread, _ in self._active)

    def shutdown(self, timeout_ms: int = 3000) -> None:
        for thread, _ in list(self._active):
            if thread.isRunning():
                thread.quit()
                thread.wait(timeout_ms)
