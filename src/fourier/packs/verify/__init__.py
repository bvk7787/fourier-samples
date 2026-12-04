"""`fourier verify`: check a finished master, and device renders of it, by their outcomes.

verify reads what a build leaves behind (the master's audio, manifest.json and the folders'
_manifest.json, the why logs, ratings, device profiles, locks, releases and the database's
sample rows) and measures the audio with its own readers. Its own code imports none of the
build's logic, and it reads ratings through the shared ratings reader (packs/ratings.py,
which maps retired category names): tests/test_verify_boundary.py holds it to that, so a bug
in a build helper can't pass both. The numbers both sides hold the master to are in
packs/limits.py. A rule only the build's own logic can judge (routing, naming, selection) is
pinned by unit tests.

  master   master.py: manifest against disk, out_md5, one category a source, no two files
           alike, folder and name limits, sets, ratings, the why logs' keepers, tempo and
           tuning records; audio.py: peak, DC, phase, edges, lengths, WAVES frames,
           whole-beat loops and SLICE copies, re-detected pitch
  render   device.py: (--render DEVICE) a scratch render, with the device's lock, checked
           for count, format, length, path and folder limits, clipping, and every locked
           path present with its audio; a Squid render's bank names (info.txt) too, and
           any file that is neither audio nor a bank name is a FAIL

Results are (level, check, detail), level PASS / WARN / FAIL; any FAIL fails the run.
"""
from __future__ import annotations

from dataclasses import dataclass

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
SHOWN = 10          # offenders a detail names (`--detail`: all)


@dataclass
class Result:
    level: str
    check: str
    detail: str = ""
    items: tuple = ()           # every offender (detail names the first SHOWN)


def _item(x) -> str:
    """One offender as a person reads it: ('PADS/warm/x.wav', 'C#') -> PADS/warm/x.wav (C#)."""
    if isinstance(x, tuple) and x:
        head, *rest = x
        return f"{head} ({', '.join(str(r) for r in rest)})" if rest else str(head)
    return str(x)


def fmt(items, n: int | None = SHOWN) -> str:
    """'3: a; b; c', the first n of them and how many more."""
    items = list(items)
    if not items:
        return ""
    shown = items if n is None else items[:n]
    more = f"; and {len(items) - len(shown)} more" if len(items) > len(shown) else ""
    return f"{len(items)}: " + "; ".join(_item(x) for x in shown) + more


def judged(check: str, bad, level: str = FAIL, note: str = "") -> Result:
    """`level` naming the offenders when there are any, else PASS (with note)."""
    bad = tuple(bad)
    return Result(level if bad else PASS, check, fmt(bad) if bad else note, bad)


def _report(out: list, log, detail: bool):
    if detail:
        for r in out:
            if r.items:
                r.detail = fmt(r.items, None)
    for r in out:
        log(f"{r.level}  {r.check}" + (f"  -- {r.detail}" if r.detail else ""))
    return not any(r.level == FAIL for r in out), out


def verify_master(master_dir, session=None, audio=True, store_path=None, log=print, detail=False,
                  quick=False):
    """Check a master. quick: its records only (no audio, no database). Returns (ok, [Result])."""
    from . import audio as A
    from . import master as M
    m = M.Master(master_dir, store_path=store_path, session=None if quick else session)
    checks = M.CHECKS + (A.CHECKS if audio and not quick else ())
    return _report([r for check in checks for r in check(m)], log, detail)


def verify_render(master_dir, render_out, device, lock=None, log=print, detail=False):
    """Check a render of master_dir for device under render_out (lock: the device's path
    lock the render kept). Returns (ok, [Result])."""
    from .device import check_render
    return _report(list(check_render(master_dir, render_out, device, lock)), log, detail)


def render_and_verify(master_dir, device_ids, keep_dir=None, log=print, detail=False):
    """Render master_dir for each device into a scratch folder, with the device's path lock
    read and never written, and check it. Returns (ok, [Result])."""
    from .device import render_scratch
    return _report(list(render_scratch(master_dir, device_ids, keep_dir)), log, detail)
