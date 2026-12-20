"""Single-instance lock: the second acquirer must fail, and release must free it."""
from __future__ import annotations

from pathlib import Path

import pytest

from forexpert.lock import LockBusy, SingleInstance


def test_second_acquire_fails_while_held(tmp_path: Path) -> None:
    path = tmp_path / "run.lock"
    first = SingleInstance(path)
    assert first.acquire() is True

    second = SingleInstance(path)
    assert second.acquire() is False
    try:
        with pytest.raises(LockBusy):
            with SingleInstance(path):
                pass
    finally:
        first.release()


def test_release_allows_reacquire(tmp_path: Path) -> None:
    path = tmp_path / "run.lock"
    first = SingleInstance(path)
    assert first.acquire() is True
    first.release()

    again = SingleInstance(path)
    assert again.acquire() is True
    again.release()


def test_lock_file_records_the_pid(tmp_path: Path) -> None:
    import os

    path = tmp_path / "run.lock"
    lock = SingleInstance(path)
    assert lock.acquire() is True
    lock.release()
    # The locked byte cannot be read while held on Windows, so read after release.
    assert path.read_text(encoding="ascii") == str(os.getpid())


def test_release_is_idempotent(tmp_path: Path) -> None:
    lock = SingleInstance(tmp_path / "run.lock")
    lock.release()  # never acquired
    assert lock.acquire() is True
    lock.release()
    lock.release()
