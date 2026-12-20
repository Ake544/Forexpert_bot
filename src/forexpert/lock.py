"""A cross-process lock so two `forexpert run` instances cannot both drive the
state machines (which would race the shared SQLite state and could double-send).

The lock is an OS-level advisory lock on a small file: the kernel releases it if
the process dies, so a crash can never leave a stale lock behind (unlike a plain
pid file). Windows uses ``msvcrt.locking``; POSIX uses ``fcntl.flock``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import IO

try:  # Windows
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]

try:  # POSIX
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]


class LockBusy(RuntimeError):
    """Raised when another process already holds the lock."""


class SingleInstance:
    """Context manager that acquires an exclusive lock on ``path``.

    Usage::

        lock = SingleInstance("data/forexpert.lock")
        if not lock.acquire():
            ...  # another instance is running
        try:
            ...
        finally:
            lock.release()
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._handle: IO[bytes] | None = None

    def acquire(self) -> bool:
        """Try to take the lock. Returns False (never raises LockBusy) when held."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+b")
        try:
            self._lock(handle)
        except OSError:
            handle.close()
            return False
        self._handle = handle
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()).encode("ascii"))
        handle.flush()
        return True

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            self._unlock(self._handle)
        finally:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "SingleInstance":
        if not self.acquire():
            raise LockBusy(f"another instance holds {self.path}")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()

    # ---------------------------------------------------------- platform bits
    @staticmethod
    def _lock(handle: IO[bytes]) -> None:
        if msvcrt is not None:
            handle.seek(0)
            if handle.read(1) == b"":
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        raise OSError("no file-locking primitive available on this platform")

    @staticmethod
    def _unlock(handle: IO[bytes]) -> None:
        if msvcrt is not None:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            return
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
