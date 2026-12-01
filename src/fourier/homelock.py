"""One writing run at a time per Fourier home, and per output folder.

The commands that write the home (build, tools scan, tools analyze, render, sync, publish)
hold <home>/fourier.lock while they run. Build, render, sync and publish also lock each place
they write, and each they read that another run may write (cli/_app.hold_home lists them per
command): the master (<master>.next and .prev sit beside it), a render folder, a device's lock
file, the publish root, a card's folder. A place written is locked exclusively and a place
read is shared, so readers run together and a writer excludes them all. Two runs with
different homes that share a place are kept apart this way too. A run that finds one taken
stops at once, naming the run that holds it (its command, pid, start time and home, and
whether it reads or writes there). Read-only commands and dry runs take none.

The folder locks sit in /tmp/fourier-runs-<uid> (runs_dir), one file per folder named after a
hash of its real path. Never inside the folder: the publish root may be in iCloud Drive, where
flock isn't to be trusted. /tmp itself because it's local, always writable, and the same for
every process of a user whatever its environment: $HOME, $XDG_CACHE_HOME and $TMPDIR can
differ between a terminal, a cron or launchd job and an agent (a job started without $TMPDIR
gets /tmp from tempfile.gettempdir(), a terminal on macOS its own /var/folders one), and two
runs that look in different places don't exclude each other. The folder is made private
(0700), a lock file is never opened through a link, and a run stops with one line when the
folder belongs to someone else or others can write in it. On macOS /tmp is /private/tmp, one
folder for every process on the machine. A periodic cleanup there (and systemd-tmpfiles on
Linux) removes files untouched for days, which could take the file of a lock a long run
holds, a computer asleep over a weekend included. So a run touches the lock files it holds
every minute (_keep_fresh), and puts one back if it went missing. What's left is the minute
after the removal, in which another run could take that place. $FOURIER_RUNS_DIR moves the
folder, for the test suite only (conftest.py): runs with different values don't exclude each
other.

The locks are flock, so the system drops them when their process ends, killed or crashed
included: a lock file left by a process that's gone is simply taken over. A file system
without locks stops the run with one line (NoLocks).
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import stat
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from .paths import fourier_home

LOCK_NAME = "fourier.lock"
RUNS_ROOT = "/tmp"

# lock path -> open file descriptor, for the locks this process holds
_HELD: dict[str, int] = {}
# lock path -> (shared?, the record this process wrote), to put a removed file back (_keep_fresh)
_ABOUT: dict[str, tuple[bool, dict]] = {}
FRESH_EVERY = 60          # seconds between touches of the held lock files
_FRESH: list[threading.Thread] = []
_MUTEX = threading.Lock()  # _HELD and _ABOUT change under it (refresh runs in a thread)


def _forget_in_child() -> None:
    """A forked child (a pool worker) closes its copies of the held locks: the lock belongs to
    the run, and a worker left behind by a run that was killed mustn't keep it."""
    for fd in _HELD.values():
        try:
            os.close(fd)
        except OSError:
            pass
    global _MUTEX
    _HELD.clear()
    _ABOUT.clear()
    _FRESH.clear()                # threads don't survive a fork, nor a lock one of them held
    _MUTEX = threading.Lock()


os.register_at_fork(after_in_child=_forget_in_child)


class HomeBusy(Exception):
    """Another run holds the lock of the home or an output folder (place). holder: what it
    wrote in the lock file."""

    def __init__(self, home: Path, holder: dict):
        self.home, self.holder = home, holder
        super().__init__(describe(home, holder))


class NoLocks(Exception):
    """A lock can't be taken: the file system can't lock files, or the locks' folder isn't
    this user's."""


def _cant_lock(path: Path, err: OSError) -> NoLocks:
    return NoLocks(f"can't lock {path} ({err.strerror or err}): keep "
                   f"{'the Fourier home' if path.name == LOCK_NAME else path.parent} on a "
                   f"local disk")


def lock_path(home: Path | None = None) -> Path:
    return Path(home or fourier_home()) / LOCK_NAME


def output_key(folder) -> str:
    """The same folder however it's spelled (~, .., a symlink; any case on macOS, whose disks
    ignore case unless formatted otherwise: two folders differing only in case on such a disk
    then exclude each other, which costs nothing). The lines a run prints use the folder as
    given."""
    p = os.path.realpath(os.path.expanduser(str(folder)))
    return p.lower() if sys.platform == "darwin" else p


def runs_dir() -> Path:
    """/tmp/fourier-runs-<uid> ($FOURIER_RUNS_DIR in the tests), made with mode 0700. NoLocks
    when it's there and isn't a private folder of this user's: anyone else who can write in
    it could plant a link where a lock file goes (the module docstring says why /tmp)."""
    env = os.environ.get("FOURIER_RUNS_DIR")
    d = Path(env) if env else Path(RUNS_ROOT) / f"fourier-runs-{os.getuid()}"
    try:
        os.mkdir(d, 0o700)
    except FileExistsError:
        pass
    st = os.lstat(d)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise NoLocks(f"{d} isn't a private folder of yours (mode 0700), so Fourier can't keep "
                      f"its run locks there: remove it and run this again")
    return d


def output_lock_path(folder) -> Path:
    """The lock file for an output folder: <runs_dir>/<name>-<hash of its real path>.lock."""
    key = output_key(folder)
    name = "".join(c if c.isalnum() or c in "-_." else "_" for c in os.path.basename(key))[:40]
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return runs_dir() / f"{name or 'root'}-{digest}.lock"


def describe(home: Path, holder: dict) -> str:
    """The line a run that finds the home (or an output folder) busy stops with."""
    if "readers" in holder:                 # shared: name the readers still running, if any
        live = holder["readers"]
        if not live:
            return (f"Another run is reading {home}. Two runs at once on the same folders trip "
                    f"over each other's files: run this again once it finishes, or stop it "
                    f"first (`pgrep -fl fourier` finds it).")
        line = describe(home, {**live[0], "reads": True})
        if len(live) > 1:
            line = line.replace(" is already reading", f" and {len(live) - 1} more "
                                f"run{'s' if len(live) > 2 else ''} are already reading", 1)
        return line
    cmd = holder.get("command") or "another fourier command"
    bits = []
    if holder.get("pid"):
        bits.append(f"pid {holder['pid']}")
    started = _when(holder.get("started"))
    if started:
        bits.append(f"started {started}")
    if holder.get("home") and holder.get("folder"):
        bits.append(f"home {holder['home']}")
    who = f"`{cmd}`" + (f" ({', '.join(bits)})" if bits else "")
    what = "one home" if not holder.get("folder") else "the same folders"
    does = "reading" if holder.get("reads") else "writing to"
    line = (f"{who} is already {does} {home}. Two runs at once on {what} trip over each "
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


def _os_lock(fd: int, shared: bool = False) -> bool:
    """Take the OS lock on fd without waiting (shared, or exclusive): True when taken, False
    when another process holds it. OSError when the file system can't lock."""
    try:
        fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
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


def _records(fd: int) -> list[dict]:
    """The records in a lock file: one line for a writer, one per reader (each appends its
    own; the file isn't emptied when one of several leaves, so some may be of runs gone)."""
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        data = os.read(fd, 256 * 1024).decode("utf-8", "replace")
    except OSError:
        return []
    out = []
    for line in data.splitlines():
        try:
            got = json.loads(line)
        except ValueError:
            continue
        if isinstance(got, dict):
            out.append(got)
    return out


def _read(fd: int) -> dict:
    """Who holds the lock, as describe() takes it: the writer's record, or for readers
    {"reads": True, "readers": [the records of those still running]}."""
    recs = _records(fd)
    if not recs:
        return {}
    if not any(r.get("reads") for r in recs):
        return recs[-1]
    return {"reads": True, "folder": recs[-1].get("folder"),
            "readers": [r for r in recs if r.get("reads") and pid_alive(r.get("pid"))]}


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


def hold(command: str, home: Path | None = None, outputs=(), reads=()) -> None:
    """Hold the home's lock, an exclusive one for each place in outputs and a shared one for
    each in reads (a place in both is written), for the rest of this process or until
    release(). Raises HomeBusy when another run holds one (and lets go of those this call
    took), NoLocks when a file system can't lock. Holding one already is fine (a command run
    inside another)."""
    home = Path(home or fourier_home())
    taken: list[Path] = []
    try:
        if _take(lock_path(home), home, {"command": command}):
            taken.append(lock_path(home))
        # key -> (the place as given: the key is lowercase on macOS, read only?)
        given: dict[str, tuple[str, bool]] = {}
        for f in outputs:
            if f:
                given.setdefault(output_key(f), (os.path.expanduser(str(f)), False))
        for f in reads:
            if f:
                given.setdefault(output_key(f), (os.path.expanduser(str(f)), True))
        for folder, shared in given.values():
            path = output_lock_path(folder)
            about = {"command": command, "home": str(home), "folder": folder,
                     **({"reads": True} if shared else {})}
            if _take(path, Path(folder), about, shared):
                taken.append(path)
    except BaseException:
        for path in taken:
            _let_go(str(path))
        raise


def _take(path: Path, place: Path, about: dict, shared: bool = False) -> bool:
    """Take the lock at path (for place, the home or an output folder; shared for a reader)
    and write who holds it; False when this process holds it already."""
    if str(path) in _HELD:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    except OSError as e:
        if e.errno != errno.ELOOP:
            raise
        raise NoLocks(f"{path} is a link where a run lock should be: remove it and run this "
                      f"again") from None
    try:
        try:
            got = _os_lock(fd, shared)
        except OSError as e:
            raise _cant_lock(path, e) from None
        if not got:
            raise HomeBusy(place, _read(fd))
        me = {"pid": os.getpid(), **about,
              "started": datetime.now().isoformat(timespec="seconds")}
        if shared and any(pid_alive(r.get("pid")) for r in _records(fd) if r.get("reads")):
            # other readers hold it too: add a line of our own (appended in one write)
            os.lseek(fd, 0, os.SEEK_END)
        else:
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
        os.write(fd, (json.dumps(me) + "\n").encode("utf-8"))
    except BaseException:
        os.close(fd)
        raise
    with _MUTEX:
        _HELD[str(path)] = fd
        _ABOUT[str(path)] = (shared, me)
    if not _FRESH:
        t = threading.Thread(target=_keep_fresh, name="fourier-locks", daemon=True)
        _FRESH.append(t)
        t.start()
    return True


def _keep_fresh() -> None:
    """Touch the held lock files every FRESH_EVERY seconds (a thread for the run's life)."""
    while True:
        time.sleep(FRESH_EVERY)
        refresh()


def refresh() -> None:
    """Touch every lock file this process holds, so no cleanup of old files takes one, and
    put back one that went missing anyway (taking its lock again when it's free)."""
    with _MUTEX:
        _refresh()


def _refresh() -> None:
    for p, fd in list(_HELD.items()):
        try:
            if os.stat(p).st_ino == os.fstat(fd).st_ino:
                os.utime(fd)
                continue
        except FileNotFoundError:
            pass
        except OSError:
            continue
        shared, me = _ABOUT.get(p, (False, {"pid": os.getpid()}))
        try:
            new = os.open(p, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
        except OSError:
            continue
        try:
            got = _os_lock(new, shared)
        except OSError:
            got = False
        if not got:                     # another run took the place meanwhile: nothing to do
            os.close(new)
            continue
        try:
            os.ftruncate(new, 0)            # what another run wrote in it goes
            os.write(new, (json.dumps(me) + "\n").encode("utf-8"))
        except OSError:
            pass
        _HELD[p] = new
        os.close(fd)


def release(home: Path | None = None) -> None:
    """Let go of the home's lock (every one this process holds, output folders' included, when
    home is None). The file stays, without this run's record: the next run takes it over."""
    for p in [str(lock_path(home))] if home else list(_HELD):
        _let_go(p)


def _let_go(path: str) -> None:
    with _MUTEX:
        shared, _about = _ABOUT.pop(path, (False, {}))
        fd = _HELD.pop(path, None)
        if fd is None:
            return
        try:
            # a reader takes out only its own line: other readers may still hold it (a reader
            # doing the same at that moment can cost a line, which only the busy line reads)
            keep = [r for r in _records(fd) if r.get("pid") != os.getpid()] if shared else []
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            if keep:
                os.write(fd, "".join(json.dumps(r) + "\n" for r in keep).encode("utf-8"))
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
