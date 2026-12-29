"""What differs between macOS and Linux, in one place.

- cloud_synced(path): whether a folder is kept in sync by a cloud drive (iCloud Drive, a
  macOS File Provider folder such as Dropbox, OneDrive or Google Drive, or those apps' own
  folders). A release is staged outside it and moved in with one rename (publish).
- cloud_only(path) / materialize(paths, log): whether a file is a cloud drive's placeholder
  whose content isn't on this machine (iCloud's "Optimize Mac Storage", a File Provider's
  online-only files), and fetching such files by reading them through. A read
  that starts the download can fail or see an unreadable file, so a build fetches its
  picks first instead of letting a read do it.
- mount_points(): where removable cards show up (/Volumes, /media/<user>, /run/media/<user>).
- copy_tree(...): rsync when it's installed, else the same copy in Python (a Linux without
  rsync).
- copy_file_whole(src, dst): one file copied through a temporary file and renamed into
  place, without extended attributes (card sync, which decides file by file what to copy).
- open_path(path, text): a folder in the file browser (Finder), or a text file in the
  system's text editor (`fourier open`, `fourier config edit`).
- process_pool(workers, ...): worker processes started the platform's way (fork on Linux
  before Python 3.14, spawn on macOS, forkserver on Linux from 3.14). A worker
  forked from a process that already ran torch runs it on one thread: torch's OpenMP
  threads don't survive a fork, and a second thread would wait for them forever.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

# path fragments of folders a cloud drive syncs: (fragment, provider)
CLOUD_MARKERS = (
    ("/Mobile Documents/", "iCloud Drive"),
    ("/Library/CloudStorage/", "a cloud drive (File Provider)"),
    ("/Dropbox/", "Dropbox"),
    ("/OneDrive", "OneDrive"),
    ("/Google Drive/", "Google Drive"),
    ("/My Drive/", "Google Drive"),
)


def cloud_synced(path) -> str | None:
    """The cloud drive that syncs this folder, or None."""
    p = str(path)
    p = p if p.endswith("/") else p + "/"
    for frag, name in CLOUD_MARKERS:
        if frag in p:
            return name
    return None


# macOS: the file's content lives only in the cloud (sys/stat.h SF_DATALESS)
SF_DATALESS = 0x40000000


def stat_cloud_only(st, system: str | None = None) -> bool:
    """Whether a stat result (os.lstat, DirEntry.stat(follow_symlinks=False)) is a cloud-only
    placeholder: SF_DATALESS on macOS; never on Linux."""
    system = system or sys.platform
    if system == "darwin":
        return bool(getattr(st, "st_flags", 0) & SF_DATALESS)
    return False


def cloud_only(path) -> bool:
    """Whether the file at path is a cloud drive's placeholder (its content not on this
    machine). One lstat; False when the file can't be looked up."""
    try:
        return stat_cloud_only(os.stat(path, follow_symlinks=False))
    except (OSError, ValueError):
        return False


def _read_through(path, chunk: int = 1 << 20) -> None:
    """Read a whole file and drop the bytes: a cloud drive downloads a placeholder's
    content when it's read."""
    with open(path, "rb") as f:
        while f.read(chunk):
            pass


def materialize(paths, log=None) -> list:
    """Download the cloud-only files among paths by reading each through, then look again.
    Returns the paths that are still cloud-only or couldn't be read (in the order given)."""
    log = log or (lambda m: None)
    todo = [p for p in paths if cloud_only(p)]
    left = []
    for n, p in enumerate(todo, 1):
        try:
            _read_through(p)
        except OSError as e:
            log(f"can't read {p}: {e}")
            left.append(p)
            continue
        if cloud_only(p):
            left.append(p)
        if n % 500 == 0 and n < len(todo):
            log(f"  {n:,} of {len(todo):,} downloaded")
    return left


def mount_points() -> list[Path]:
    """Folders where removable volumes (SD cards, USB drives) appear on this system."""
    if sys.platform == "darwin":
        roots = [Path("/Volumes")]
    else:
        user = os.environ.get("USER") or ""
        roots = [Path("/media") / user, Path("/run/media") / user, Path("/media"), Path("/mnt")]
    out = []
    for r in roots:
        try:
            out += sorted(p for p in r.iterdir() if p.is_dir())
        except OSError:
            continue
    return list(dict.fromkeys(out))


def _volume_roots() -> list[Path]:
    """The folders removable and network volumes are mounted under, most specific first."""
    if sys.platform == "darwin":
        return [Path("/Volumes")]
    user = os.environ.get("USER") or ""
    return ([Path("/run/media") / user, Path("/media") / user] if user else []) + \
        [Path("/media"), Path("/mnt")]


def unmounted_volume(path) -> Path | None:
    """The volume a path sits on (/Volumes/<name>, /media/<you>/<name>, /mnt/<name>) when that
    volume isn't there: its folder is missing, or an empty folder that isn't a mount point (a
    mount point left behind). None when it's there, or for a path on no such volume."""
    try:
        p = Path(os.path.abspath(os.path.expanduser(str(path))))
    except (OSError, ValueError):
        return None
    for root in _volume_roots():
        try:
            rel = p.relative_to(root)
        except ValueError:
            continue
        if not rel.parts:
            return None
        vol = root / rel.parts[0]
        if not os.path.lexists(vol):
            return vol
        if os.path.islink(vol) or os.path.ismount(vol):
            return None
        try:
            with os.scandir(vol) as it:
                empty = next(it, None) is None
        except OSError:
            return None
        return vol if empty else None
    return None


def is_volume_root(path) -> bool:
    """Whether a folder is where a card or drive is mounted: one of mount_points(), or a mount
    point of its own; never the system's root or a folder that holds the home folder."""
    try:
        p = Path(os.path.realpath(os.path.expanduser(str(path))))
        home = Path(os.path.realpath(Path.home()))
    except (OSError, RuntimeError):
        return False
    if p == Path(p.anchor) or p == home or p in home.parents:
        return False
    if p in {Path(os.path.realpath(m)) for m in mount_points()}:
        return True
    try:
        return os.path.ismount(p)
    except OSError:
        return False


def copy_file_whole(src, dst, tmp_suffix: str = ".fourier-tmp", inside=None) -> None:
    """Copy one file's bytes (no extended attributes; macOS still leaves a "._" twin on a
    FAT or exFAT card, which the sync sweeps) and its times into dst through a hidden temporary file beside it, renamed into place: a
    copy that stops leaves dst as it was. inside: a folder dst's folder must be in, links
    followed (the card folder); UnsafePath before anything is written when it isn't."""
    src, dst = Path(src), Path(dst)

    def check(folder):
        from .card import inside_card
        from .guards import UnsafePath
        while not os.path.lexists(folder) and folder.parent != folder:
            folder = folder.parent
        if not inside_card(folder, inside):
            raise UnsafePath(f"{folder} opens outside the card folder {inside} (a link), so "
                             f"{dst.name} wasn't copied: replace the link with a real folder, or "
                             f"remove it, and sync again")
    if inside is not None:
        check(dst.parent)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if inside is not None:
        check(dst.parent)
    tmp = dst.with_name(f".{dst.name}{tmp_suffix}")
    st = src.stat()
    try:
        shutil.copyfile(src, tmp)
        os.utime(tmp, (st.st_atime, st.st_mtime))
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def copy_tree(src, dst, exclude_top=(), dry_run=False, use_rsync: bool | None = None) -> tuple[int, list[str]]:
    """Copy src to dst whole, like `rsync -a --exclude=/<name>`: permissions and times kept,
    the top-level names in exclude_top left out. Returns (return code, messages)."""
    src, dst = str(src).rstrip("/"), str(dst).rstrip("/")
    rsync = shutil.which("rsync") if use_rsync is not False else None
    if rsync:
        args = [rsync, "-a"] + (["--dry-run"] if dry_run else []) \
            + [f"--exclude=/{n}" for n in exclude_top] + [src + "/", dst + "/"]
        rr = subprocess.run(args, capture_output=True, text=True)
        return rr.returncode, (rr.stdout if rr.returncode == 0 else rr.stderr).splitlines()
    if dry_run:
        return 0, []
    top = os.path.normpath(src)
    ignore = lambda d, names: [n for n in names if os.path.normpath(d) == top and n in exclude_top]
    try:
        shutil.copytree(src, dst, symlinks=True, ignore=ignore, dirs_exist_ok=True)
    except (OSError, shutil.Error) as e:
        return 1, [str(e)]
    return 0, []


def file_browser() -> str:
    """What this system calls its file browser, for messages."""
    if sys.platform == "darwin":
        return "Finder"
    return "your file manager"


def open_path(path, text: bool = False) -> list[str] | None:
    """Show a folder in the file browser, or open a text file in the system's text editor
    (macOS: Finder, or TextEdit with `open -t`; Linux: xdg-open). Returns the command run, or None when this system has no way to open it."""
    p = str(path)
    if sys.platform == "darwin":
        cmd = ["open", "-t", p] if text else ["open", p]
        subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return cmd
    if not shutil.which("xdg-open"):
        return None
    cmd = ["xdg-open", p]
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    return cmd


def _end_with_parent() -> None:
    """End this pool worker when the process that started it is gone, however it went: a kill
    runs no Python there, and the worker would wait for its next task for ever, holding its
    memory. The watching thread sleeps until then. In a process no pool started it does nothing."""
    import multiprocessing
    import threading
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch():
        parent.join()           # its end of a pipe closes with it, under every start method
        os._exit(1)
    threading.Thread(target=watch, name="fourier-parent", daemon=True).start()


def _worker_start(initializer, initargs):
    """A pool worker's first step (process_pool): it ends with its parent from here on; one
    torch thread when this worker inherited a loaded torch (fork), then the pool's own
    initializer."""
    _end_with_parent()
    if "torch" in sys.modules:
        try:
            sys.modules["torch"].set_num_threads(1)
        except Exception:  # noqa: BLE001 (a torch stub or a broken install: nothing to set)
            pass
    if initializer is not None:
        initializer(*initargs)


def process_pool(workers: int, initializer=None, initargs=()):
    """A ProcessPoolExecutor of `workers` processes, started the platform's default way, each
    run through _worker_start. Every start method works: a worker must not count on state
    this process set up after its imports (a forked worker has it, a spawned one hasn't),
    and gets what it needs through initargs or its task's arguments. Left by an exception
    (Ctrl-C, an error), the pool cancels the work not started and ends its workers instead
    of waiting for them. Killed, it can't, so each worker ends itself (_end_with_parent)."""
    from concurrent.futures import ProcessPoolExecutor

    class Pool(ProcessPoolExecutor):
        _seen: list = []

        def shutdown(self, wait=True, *, cancel_futures=False):
            # shutdown() forgets the worker processes; keep them so __exit__ can end them
            # after an early shutdown too
            self._seen = list((getattr(self, "_processes", None) or {}).values()) \
                or self._seen
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

        def __exit__(self, exc_type, exc, tb):
            if exc_type is None:
                return super().__exit__(exc_type, exc, tb)
            self.shutdown(wait=False, cancel_futures=True)
            for proc in self._seen:
                proc.terminate()
            for proc in self._seen:     # ended before the caller cleans up after them
                proc.join(timeout=2)
            return False

    return Pool(max_workers=workers, initializer=_worker_start,
                initargs=(initializer, tuple(initargs)), mp_context=pool_context())


def pool_context():
    """The multiprocessing context a worker pool starts its processes with: the default one,
    except that a Mac never forks. A forked process on macOS can deadlock on locks the parent's
    threads held (system frameworks, an open database), so the pool spawns there
    whatever the default says (Python's own default on macOS since 3.8)."""
    import multiprocessing
    if sys.platform == "darwin" and multiprocessing.get_start_method(allow_none=True) == "fork":
        return multiprocessing.get_context("spawn")
    return multiprocessing.get_context()
