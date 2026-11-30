"""One writing run at a time per Fourier home.

The commands that write the home and the folders it feeds (build, tools scan, tools analyze,
render, sync, publish) hold <home>/fourier.lock while they run. A second one started meanwhile
stops at once, naming the run that holds it (its command, pid and start time). Read-only
commands and dry runs never take it.

The lock is flock, so the system drops it when its process ends, killed or crashed
included: a lock file left by a process that's gone is simply taken over. A home on a file
system without locks stops the run with one line (NoLocks).
"""
from __future__ import annotations

import errno
import fcntl
import json
import os
from datetime import datetime
from pathlib import Path

from .paths import fourier_home

LOCK_NAME = "fourier.lock"

# lock path -> open file descriptor, for the locks this process holds
_HELD: dict[str, int] = {}


def _forget_in_child() -> None:
    """A forked child (a pool worker) closes its copies of the held locks: the lock belongs to
    the run, and a worker left behind by a run that was killed mustn't keep it."""
    for fd in _HELD.values():
        try:
            os.close(fd)
        except OSError:
            pass
    _HELD.clear()


os.register_at_fork(after_in_child=_forget_in_child)


class HomeBusy(Exception):
    """Another run holds the home's lock. holder: what it wrote in the lock file."""

    def __init__(self, home: Path, holder: dict):
        self.home, self.holder = home, holder
        super().__init__(describe(home, holder))


class NoLocks(Exception):
    """The home's file system can't lock files."""

    def __init__(self, home: Path, err: OSError):
        super().__init__(f"can't lock {lock_path(home)} ({err.strerror or err}): keep the "
                         f"Fourier home on a local disk")


def lock_path(home: Path | None = None) -> Path:
    return Path(home or fourier_home()) / LOCK_NAME


def describe(home: Path, holder: dict) -> str:
    """The line a run that finds the home busy stops with."""
    cmd = holder.get("command") or "another fourier command"
    bits = []
    if holder.get("pid"):
        bits.append(f"pid {holder['pid']}")
    started = _when(holder.get("started"))
    if started:
        bits.append(f"started {started}")
    who = f"`{cmd}`" + (f" ({', '.join(bits)})" if bits else "")
    line = (f"{who} is already writing to {home}. Two runs at once on one home trip over each "
            f"other's files: run this again once it finishes, or stop that one first.")
    if holder.get("pid") and not pid_alive(holder["pid"]):
        line += (" That process has ended, but one it started still holds the lock: find it "
                 "with `pgrep -fl fourier` and stop it.")
    return line


def _when(iso) -> str:
    try:
        return datetime.fromisoformat(str(iso)).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return ""


def _os_lock(fd: int) -> bool:
    """Take the OS lock on fd without waiting: True when taken, False when another process
    holds it. OSError when the file system can't lock."""
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError as e:
        if e.errno in (errno.EAGAIN, errno.EACCES):
            return False
        raise
    return True


def _os_unlock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


def _read(fd: int) -> dict:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        data = os.read(fd, 64 * 1024)
        got = json.loads(data.decode("utf-8")) if data.strip() else {}
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def pid_alive(pid) -> bool:
    """Whether a process with this pid runs on this machine."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:                   # someone else's process: it runs
        return True
    except OSError:
        return False
    return True


def hold(command: str, home: Path | None = None) -> None:
    """Hold the home's lock for the rest of this process, or until release(). Raises HomeBusy
    when another run holds it, NoLocks when the file system can't lock. Holding it already
    is fine (a command run inside another)."""
    home = Path(home or fourier_home())
    path = lock_path(home)
    if str(path) in _HELD:
        return
    home.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            taken = _os_lock(fd)
        except OSError as e:
            raise NoLocks(home, e) from None
        if not taken:
            raise HomeBusy(home, _read(fd))
        me = {"pid": os.getpid(), "command": command,
              "started": datetime.now().isoformat(timespec="seconds")}
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        os.write(fd, (json.dumps(me) + "\n").encode("utf-8"))
    except BaseException:
        os.close(fd)
        raise
    _HELD[str(path)] = fd


def release(home: Path | None = None) -> None:
    """Let go of the home's lock (every one this process holds when home is None). The file
    stays, emptied: the next run takes it over."""
    paths = [str(lock_path(home))] if home else list(_HELD)
    for p in paths:
        fd = _HELD.pop(p, None)
        if fd is None:
            continue
        try:
            os.ftruncate(fd, 0)
        except OSError:
            pass
        _os_unlock(fd)
        os.close(fd)


def holder(home: Path | None = None) -> dict | None:
    """Who holds the home's lock now, or None when nobody does (read only: takes nothing)."""
    path = lock_path(home)
    if str(path) in _HELD:
        return _read(_HELD[str(path)])
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return None
    try:
        try:
            free = _os_lock(fd)
        except OSError:                       # can't lock here: can't tell
            return None
        if free:
            _os_unlock(fd)
            return None
        return _read(fd)
    finally:
        os.close(fd)
