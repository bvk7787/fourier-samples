"""Render the curated master to a device-ready image (Stage B).

The master (CATEGORY/family/file WAV tree from `fourier build`) is the
device-agnostic source of truth. This renders a disposable, regenerable copy
tailored to one device's constraints: sample rate, bit depth, mono downmix,
FAT32-safe names, folder-depth limits, and an optional size budget.

Conversion reuses the existing `devices/exporter._convert_and_copy` (load ->
resample -> mono -> dither -> write). No time-stretch (the master is one-shots
and whole loops; slicing is done on the device).

Profile fields a render follows only when the profile sets them (so a profile that leaves
them unset renders exactly as before, byte for byte and path for path):

  audio.formats       without wav: AIFF files (.aif) (devices/convert.py)
  audio.bit_depth 8   8-bit PCM, TPDF-dithered (devices/convert.py)
  audio.max_duration_s  longer files are cut there with a 5 ms fade (never a WAVES cycle);
                      a loop keeps the most whole bars that fit (loop_plan)
  audio.cue_sets      breaks (DRUMLOOPS, SLICE) get `cue ` markers on their beat grid
  audio.max_slices    below the master's slice grid (sets.SLICE_MAX): the SLICE set leaves
                      out the loops whose grid needs more slices than the device takes
  paths.max_name_length  longer file and folder names are cut in the middle; a name a
                      cut makes equal to another's gets "_2"
  paths.ascii_names   set (true or false): names NFC-normalized; true: also plain ASCII
                      (NFKD, accents dropped, a few letters spelled out, the rest "_")
  paths.lowercase_names  true: family folders and file names in lower case
  paths.pool_categories  the categories kept in the device's folder; a profile with bank sets
                      still renders the ones its banks draw on, then leaves them out
  paths.pool_prepare  sounds fitted to the device: tuned, clipped, looped or built into
                      wavetables (packs/pool_prepare.py)
  paths.files_per_folder  a folder over the limit continues in numbered siblings
                      ("punchy", "punchy-2", ...), filled in the master's order; a path lock's
                      paths never move, and new files fill the room its folders have left
  paths.roots         the categories go in the first root ("Pool/Fourier")
  paths.shown_name_length  the render warns of names in one folder that look alike that far
  paths.bank_sets     the Squid Salmple's bank sets beside them (packs/squid.py)
  paths.takes         a kit hit's recorded takes (manifest entries with `take_of`, in their
                      categories and in 00_KITS); without it they're left out of the render
                      and of its path lock
  sample_refs copies  a release render locks no paths (the Squid's scenes lock its picks,
                      packs/squid_scenes.py)
"""
from __future__ import annotations

import errno
import hashlib
import inspect
import json
import math
import os
import shutil
import time
import unicodedata
from functools import lru_cache
from pathlib import Path

from ..digest import md5_file
from ..devices.exporter import _convert_and_copy, _sanitize_filename, _strip_boilerplate  # noqa: F401
from ..devices.loader import DeviceLoader
from . import manifests

# Render cache (~/.fourier/cache/render): a converted file is kept under a key of its source
# audio (md5), the conversion settings and the exporter's code, and hardlinked into the next
# render. Conversion is deterministic (dither is seeded from the content), so a hit is the
# same bytes a fresh conversion would write; a render that changes few files takes seconds.
# Misses convert in RENDER_JOBS processes. FOURIER_NO_RENDER_CACHE=1 turns the cache off.
RENDER_JOBS = min(8, os.cpu_count() or 1)
RENDER_POOL_MIN = 64           # fewer misses than this convert in-process (pool start-up costs more)
RENDER_PRUNE_DAYS = 14


def _render_cache_dir() -> Path | None:
    if os.environ.get("FOURIER_NO_RENDER_CACHE", "") in ("1", "true", "yes"):
        return None
    from ..paths import home_path
    return Path(os.environ.get("FOURIER_RENDER_CACHE") or home_path("cache", "render"))


@lru_cache(maxsize=1)
def _exporter_fingerprint() -> str:
    import numpy
    import scipy
    import soundfile
    from ..devices import exporter
    parts = [inspect.getsource(exporter), numpy.__version__, scipy.__version__, soundfile.__version__]
    for mod in ("soxr", "librosa"):
        try:
            parts.append(__import__(mod).__version__)
        except Exception:
            parts.append(f"{mod}=none")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _manifest_md5s(master: Path) -> dict:
    """{absolute master path: out_md5} from the master's manifest (categories and sets)."""
    try:
        man = manifests.read(master / "manifest.json")
    except (OSError, ValueError):
        return {}
    out = {}
    for group in ("categories", "sets"):
        for name, cd in (man.get(group) or {}).items():
            for e in cd.get("entries", []):
                if e.get("out_md5"):
                    out[str(master / name / e["out"])] = e["out_md5"]
    return out


def _render_key(digest: str, opts: dict) -> str:
    return hashlib.sha256(repr((digest, sorted(opts.items()), _exporter_fingerprint())).encode()).hexdigest()


# A cached render and the render files linked to it share their audio, so both are read-only:
# an editor saving into a render file in place would change the cache and every later render
# of it. A sync copies the bytes only, so the card's files stay writable.
CACHE_MODE = 0o444


def _cache_put(dest: Path, cpath: Path) -> None:
    try:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_name(f".{cpath.name}.{os.getpid()}.tmp")
        try:
            os.link(dest, tmp)
        except OSError:
            shutil.copy2(dest, tmp)
        os.chmod(tmp, CACHE_MODE)
        os.replace(tmp, cpath)
    except OSError:
        pass


def _convert_job(args):
    """Convert one file (a pool worker); returns (index, error or None)."""
    i, src, dest, opts, cpath = args
    try:
        if "convert" in opts:          # 8-bit, AIFF or a length limit (devices/convert.py)
            from ..devices.convert import convert
            convert(src, dest, **{k: v for k, v in opts.items() if k != "convert"})
        else:
            _convert_and_copy(src, dest, **opts)
    except Exception as e:  # reported by the caller
        return i, str(e) or type(e).__name__
    if cpath:
        _cache_put(Path(dest), Path(cpath))
    return i, None


def prune_render_cache(days=RENDER_PRUNE_DAYS, log=print) -> int:
    """Drop cached renders no render links to any more that weren't used for `days` days."""
    d = _render_cache_dir()
    if not d or not d.exists():
        return 0
    cut, n = time.time() - days * 86400, 0
    for p in d.glob("*/*.wav"):
        try:
            st = p.stat()
            if st.st_nlink == 1 and st.st_atime < cut and st.st_mtime < cut:
                p.unlink()
                n += 1
        except OSError:
            pass
    if n:
        log(f"render cache: pruned {n} unused entries")
    return n


def _device_root(device) -> str:
    """The folder the render sits in under card_dir (e.g. 'SAMPLES'; paths.root), or ""."""
    return (device.root or "").strip("/")


def _allowed_sub(device) -> int:
    """Subfolder levels left for CATEGORY/family under the device root (root counts as one)."""
    return max(1, (device.folder_depth or 2) - (1 if _device_root(device) else 0))


_ASCII_SPELLED = {"ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ø": "o", "Ø": "O",
                  "đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "þ": "th", "Þ": "Th", "ð": "d", "Ð": "D",
                  "ı": "i", "‐": "-", "–": "-", "—": "-", "‘": "'", "’": "'", "“": "'", "”": "'",
                  "×": "x", "µ": "u", "°": "deg"}


def _ascii(name: str) -> str:
    """name in plain ASCII: NFKD splits accented letters (the accents are dropped), a few
    letters without a decomposition are spelled out (_ASCII_SPELLED), anything else is "_"."""
    out = []
    for ch in unicodedata.normalize("NFKD", name):
        if ord(ch) < 128:
            out.append(ch)
        elif unicodedata.combining(ch):
            continue
        else:
            out.append(_ASCII_SPELLED.get(ch, "_"))
    s = "".join(out)
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_") or "_"


def _names_apply(device) -> bool:
    """Whether the profile sets a name rule (paths.ascii_names, paths.max_name_length,
    paths.lowercase_names)."""
    return device is not None and (device.ascii_names is not None or bool(device.max_name_length)
                                   or bool(getattr(device, "lowercase_names", False)))


def _device_name(name: str, device, ext: str = "", lower: bool = False) -> str:
    """A file or folder name under the profile's name rules: NFC (and ASCII with
    ascii_names: true; lower case with lowercase_names: true, for a family folder or file name,
    lower), then cut in the middle to max_name_length, extension included."""
    from ..devices.exporter import _truncate_middle
    if lower and getattr(device, "lowercase_names", False):
        name = name.lower()
    if device.ascii_names is not None:
        name = unicodedata.normalize("NFC", name)
        if device.ascii_names:
            name = _ascii(name)
    if device.max_name_length and len(name) + len(ext) > device.max_name_length:
        name = _truncate_middle(name, device.max_name_length - len(ext))
    return name + ext


def _out_format(device) -> str:
    from ..devices.convert import out_format
    return out_format(device.formats)


def _ext(device) -> str:
    from ..devices.convert import extension
    return extension(_out_format(device)) if device is not None else ".wav"


def _rel_dest(category: str, family: str, stem: str, allowed_sub: int, device=None) -> Path:
    """Where a master file lands in the render, relative to the device root. The category
    folder is numbered in play order (curate_config.category_dir: '01_KICKS')."""
    from .curate_config import category_dir
    ext = _ext(device)
    if ext != ".wav" or _names_apply(device):
        cdir = _device_name(_sanitize_filename(category_dir(category)), device)
        if allowed_sub >= 2:
            return (Path(cdir) / _device_name(_sanitize_filename(family, None), device, lower=True)
                    / _device_name(_sanitize_filename(stem, None), device, ext, lower=True))
        return Path(cdir) / _device_name(_sanitize_filename(f"{family}__{stem}", None), device, ext,
                                         lower=True)
    cdir = _sanitize_filename(category_dir(category))
    # the file's name is the master's (curate: exporter.canonical_stem), the same on every
    # device: a render never shortens it ("learn the library once")
    if allowed_sub >= 2:
        return Path(cdir) / _sanitize_filename(family, None) / f"{_sanitize_filename(stem, None)}.wav"
    # fold family into the filename to respect the depth limit
    return Path(cdir) / f"{_sanitize_filename(f'{family}__{stem}', None)}.wav"


def _card_prefix(device) -> str:
    """card_dir + device root, e.g. '/Samples/Fourier' or 'SAMPLES'."""
    return "/".join(x for x in (device.card_dir.rstrip("/"), _device_root(device)) if x)


RENDER_MARKER = ".fourier-render"
# The marker of a finished render: JSON with every file's size and md5, written last, after
# every file is in place. A render is written into a hidden folder beside its own place and
# renamed into it only when it finished, so the previous render stays until then; a marker
# in any other form (an older Fourier's, or a render that never finished) isn't one sync takes.
RENDER_FORMAT = 1


def _visible_files(root: Path):
    """(relative posix path, path) of every file under root outside dot folders and files."""
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if not d.startswith("."))
        for f in sorted(fns):
            if not f.startswith("."):
                p = Path(dp) / f
                yield p.relative_to(root).as_posix(), p


def write_render_marker(root, device_id: str, **extra) -> dict:
    """Record root as a finished render: each file's [size, md5]. Call it last."""
    root = Path(root)
    files = {rel: [p.stat().st_size, md5_file(p)] for rel, p in _visible_files(root)}
    doc = dict(fourier_render=RENDER_FORMAT, device=device_id, files=files, **extra)
    tmp = root / f"{RENDER_MARKER}.tmp"
    tmp.write_text(json.dumps(doc, indent=0, sort_keys=True))
    os.replace(tmp, root / RENDER_MARKER)
    return doc


def read_render_marker(root) -> dict | None:
    """The finished-render record in root, or None (no marker, or not a finished one)."""
    try:
        doc = json.loads((Path(root) / RENDER_MARKER).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("fourier_render") != RENDER_FORMAT \
            or not isinstance(doc.get("files"), dict):
        return None
    return doc


def render_problem(root, contents=False) -> str | None:
    """Why root isn't a finished render whose files are all as it recorded them, or None: by
    size, and with contents by md5 too (an edit can keep a file's size)."""
    root = Path(root)
    if not (root / RENDER_MARKER).exists():
        return f"{root} isn't a Fourier render (no {RENDER_MARKER})"
    doc = read_render_marker(root)
    if doc is None:
        return (f"{root} isn't a finished render: it stopped before the end, or an older "
                f"version of Fourier made it")
    have = {rel: p.stat().st_size for rel, p in _visible_files(root)}
    want = {rel: v[0] for rel, v in doc["files"].items()}
    gone = sorted(set(want) - set(have))
    added = sorted(set(have) - set(want))
    resized = sorted(r for r in set(want) & set(have) if want[r] != have[r]
                     or contents and md5_file(root / r) != doc["files"][r][1])
    if gone or added or resized:
        what = "; ".join(f"{n} {label} (e.g. {xs[0]})" for n, label, xs in (
            (len(gone), "missing", gone), (len(added), "added", added), (len(resized), "changed", resized)) if xs)
        return f"{root} changed after it was rendered: {what}"
    return None


def _beside(base: Path, kind: str) -> Path:
    """A hidden folder beside base for a render being written ("partial") or the one it
    replaces ("old"); dot folders are never synced or counted as part of a render."""
    return base.parent / f".{base.name}.fourier-{kind}"


def _clear_own(d: Path) -> None:
    """Remove a leftover render folder of ours (it holds the render marker, or is empty);
    anything else at that name is someone's and stops the render."""
    if not d.exists() and not d.is_symlink():
        return
    if d.is_dir() and not d.is_symlink() and ((d / RENDER_MARKER).exists() or not any(d.iterdir())):
        shutil.rmtree(d)
        return
    raise RuntimeError(f"{d} is in the way and isn't a render Fourier left: move it, then render again")


RENDER_FULL_FREE = 64 * 2**20     # a render that failed with less room left than this ran out of it


def _out_of_room(err: str) -> bool:
    return "Errno 28" in err or os.strerror(errno.ENOSPC) in err


def _disk_full(folder: Path) -> bool:
    try:
        return shutil.disk_usage(folder).free < RENDER_FULL_FREE
    except OSError:
        return False


def room_note(base: Path) -> str:
    """What to do when a render ran out of room: the previous render stays until the new one
    is finished, so a render needs room for both."""
    if not (base / RENDER_MARKER).exists():
        return "The disk ran out of room: make room on it, then render again."
    mb = sum(p.stat().st_size for _rel, p in _visible_files(base)) / 2**20
    return (f"The disk ran out of room. A render is written beside the previous one and replaces "
            f"it once it finishes, so it needs room for both: the previous render at {base} holds "
            f"{mb:,.0f} MB. Delete that folder (the next render writes it again) or make room "
            f"elsewhere, then render again.")


def recover_render(base, act: bool = True) -> str | None:
    """Undo what a stop between put_render_in_place's two renames left: base missing, the
    previous render moved aside ("old") and the new one beside it ("partial"). The new one
    is moved in when its marker says it finished and its files match it, else the previous
    one is put back. Returns one line saying what was done (with act=False, what would be),
    or None when there's nothing to recover."""
    base = Path(base)
    stage, old = _beside(base, "partial"), _beside(base, "old")
    ours = lambda d: d.is_dir() and not d.is_symlink() and (d / RENDER_MARKER).exists()
    back = _recovered(base)
    if back is None:
        return None
    if back == stage:
        if act:
            os.rename(stage, base)
            if ours(old):
                shutil.rmtree(old)
        return (f"The last render stopped while it was moved into place; its finished render "
                f"{'is now' if act else 'goes'} at {base}.")
    if act:
        os.rename(old, base)
    return (f"The last render stopped while it was moved into place; the previous render "
            f"{'is back' if act else 'goes back'} at {base}.")


def _recovered(base: Path) -> Path | None:
    """The folder recover_render would move into base (the finished new render, else the
    previous one), or None when it has nothing to do."""
    if base.exists() or base.is_symlink():
        return None
    stage, old = _beside(base, "partial"), _beside(base, "old")
    ours = lambda d: d.is_dir() and not d.is_symlink() and (d / RENDER_MARKER).exists()
    if ours(stage) and render_problem(stage) is None:
        return stage
    return old if ours(old) else None


# A release render's device lock, kept in the render until it's saved. The render and the lock
# can't be replaced in one step, so a render is put in place first and its lock saved right
# after (commit_lock). A stop between the two leaves this file in the render, and the
# marker's lock_before names the lock file the render was made against (its sha256, "" for
# none). settle_lock, run before the next render or sync of that folder, finishes the save.
RENDER_LOCK = ".fourier-lock.json"


class LockNotSaved(RuntimeError):
    """A render whose device lock was never saved, made against a lock that has changed since."""


def commit_lock(base, device_id: str, lock_dir=None) -> Path:
    """Save the device lock the render in base carries (RENDER_LOCK), then drop its copy."""
    from .device_lock import write_lock_text
    pend = Path(base) / RENDER_LOCK
    p = write_lock_text(device_id, pend.read_text(), lock_dir)
    pend.unlink()
    return p


def settle_lock(base, device_id: str | None, lock_dir=None, act: bool = True) -> str | None:
    """Finish a release render that was put in place but stopped before its device lock was
    saved. Saves the render's lock when the device's lock is still the one it was rendered
    against; does nothing when the lock already holds its paths. device_id None: whichever
    device the render is for (a folder two devices take turns in). Returns one line saying
    what was done (with act=False, what would be), or None. Raises LockNotSaved when the lock
    changed since in some other way: that render's new paths aren't reserved, so it must not
    reach the device."""
    from .device_lock import covers, load_lock, lock_digest
    base = Path(base)
    pend = base / RENDER_LOCK
    marker = read_render_marker(base)
    if not pend.is_file() or marker is None or not marker.get("device"):
        return None
    if device_id is None:
        device_id = marker["device"]
    elif marker["device"] != device_id:
        return None
    want = json.loads(pend.read_text())
    if covers(load_lock(device_id, lock_dir), want):
        if act:
            pend.unlink()
        return None
    rel = marker.get("release") or "a release"
    if lock_digest(device_id, lock_dir) == marker.get("lock_before"):
        if act:
            p = commit_lock(base, device_id, lock_dir)
        return (f"The last render of {rel} for {device_id} stopped before it saved the device "
                f"lock; " + (f"saved it now ({p})." if act else
                             "a render or sync saves it first, and this preview counts it saved."))
    raise LockNotSaved(
        f"{base} holds a render of {rel} whose device lock was never saved, and {device_id}'s "
        f"lock has changed since, so its new paths aren't reserved: render {device_id} again "
        f"(`fourier render {device_id} --release {marker.get('release') or 'vN'}`)")


def lock_to_render_with(device, out_dir, lock_dir=None, log=print):
    """The device lock a render into out_dir would start from, read only: the saved one, or
    the one settle_lock would save first (said with log)."""
    from .device_lock import load_lock, lock_from_text
    base = device.render_folder(out_dir)
    moved = recover_render(base, act=False)        # a render does that first
    if moved:
        log(moved)
        base = _recovered(base) or base
    try:
        note = settle_lock(base, device.device_id, lock_dir, act=False)
    except LockNotSaved as e:
        log(f"WARNING: {e}. A render replaces it.")
        note = None
    if not note:
        return load_lock(device.device_id, lock_dir)
    log(note)
    return lock_from_text((base / RENDER_LOCK).read_text())


def start_render_folder(base: Path, label: str, log=None) -> Path:
    """A clean hidden folder beside base to render into, marked unfinished (after
    recover_render, so a render stopped while it was moved into place is never lost)."""
    note = recover_render(base)
    if note and log:
        log(note)
    stage = _beside(base, "partial")
    _clear_own(stage)
    _clear_own(_beside(base, "old"))
    stage.mkdir(parents=True)
    (stage / RENDER_MARKER).write_text(f"{label} (unfinished)\n")
    return stage


def put_render_in_place(stage: Path, base: Path, moved=None) -> None:
    """Replace base with the finished render in stage (its marker already written). moved():
    called right after the render is in place, before the previous one is removed."""
    old = _beside(base, "old")
    if base.exists():
        os.rename(base, old)
    try:
        os.rename(stage, base)
    except BaseException:                     # a Ctrl-C or error here: the previous one goes back
        if old.exists() and not base.exists():
            os.rename(old, base)
        raise
    if moved:
        moved()
    if old.exists():
        shutil.rmtree(old)


# single-cycle waveforms: rendered sample-exact (relabelled, never resampled) so they
# loop seamlessly in the M8's OSC/FWDLOOP play modes (manual p. 61) and the Digitakt II's
# FORWARD LOOP (manual p. 70)
CYCLE_CATEGORIES = {"WAVES"}


def _check_out_dir(base: Path, master: Path):
    """Refuse to wipe anything that isn't a previous render: the master itself, a folder that
    contains or sits inside it, or a non-empty folder without the render marker."""
    b, m = base.resolve(), master.resolve()
    if b == m or m.is_relative_to(b) or b.is_relative_to(m):
        raise RuntimeError(f"render output {base} overlaps the source {master}; pick a separate --out")
    if b.exists() and any(b.iterdir()) and not (b / RENDER_MARKER).exists():
        raise RuntimeError(f"{base} is not empty and isn't a Fourier render (no {RENDER_MARKER}); "
                           f"refusing to delete it. Remove it yourself or pick another --out")
    # a kits render (packs/samples_ii.py) is where its maker's app packs the folders and changes
    # settings.txt, often at the same size (OFF to CH3)
    if (read_render_marker(b) or {}).get("kits") and (why := render_problem(b, contents=True)):
        raise RuntimeError(f"{why}. Rendering again would delete that, such as folders Samples II "
                           f"Manager packed or settings you changed: move {base} somewhere else, then render again")


def _render_fmt(device) -> dict:
    """The audio format a path lock records; the format and length limit only when the
    profile sets them (a lock made without them stays valid)."""
    c = device
    fmt = dict(sample_rate=c.sample_rate, bit_depth=c.bit_depth,
               mono=device.mono)
    if _out_format(device) != "wav":
        fmt["format"] = _out_format(device)
    if device.max_duration_s:
        fmt["max_duration_s"] = device.max_duration_s
    return fmt


def _convert_opts(device, cat: str, plan: dict | None = None) -> dict:
    """The conversion settings for one file. A profile that asks for 8-bit, AIFF, a length
    limit or cue markers adds keys (and the convert module's fingerprint, so the render cache
    follows its code); any other profile gets exactly the settings it always had. plan: a
    loop's cut and markers (loop_plan)."""
    opts = dict(target_sr=device.sample_rate, target_bit_depth=device.bit_depth,
                convert_to_mono=device.mono, dither=device.dither,
                collapse_dual_mono=not device.mono, preserve_length=cat in CYCLE_CATEGORIES)
    extra: dict[str, object] = {}
    if _out_format(device) != "wav":
        extra["out_format"] = _out_format(device)
    if device.max_duration_s and cat not in CYCLE_CATEGORIES:
        extra["max_duration_s"] = float(device.max_duration_s)
    extra.update(plan or {})
    if extra or device.bit_depth not in (16, 24, 32):
        opts.update(extra, convert=_convert_fingerprint())
    return opts


BREAK_SETS = ("DRUMLOOPS", "SLICE")     # breaks: whole beats at their tempo (cue markers)
CUT_GAP_S = 0.01                        # a break's own slices are each this long at least
SLICE_PER_BEAT = 2                      # a break's cue markers: one an 8th note (two a beat)


def _loop_categories() -> set[str]:
    from .curate_config import CATEGORIES
    return {c for c, cfg in CATEGORIES.items() if cfg.get("kind") == "loop"} | {"SLICE"}


def _loop_entries(master: Path) -> dict[str, dict]:
    """{absolute master path: manifest entry} of every loop (a SLICE copy gets its loop's)."""
    try:
        man = manifests.read(master / "manifest.json")
    except (OSError, ValueError):
        return {}
    loops = _loop_categories()
    cats = man.get("categories") or {}
    by_rel = {f"{c}/{e['out']}": e for c, cd in cats.items() if c in loops
              for e in cd.get("entries", [])}
    out = {str(master / rel): e for rel, e in by_rel.items()}
    for e in ((man.get("sets") or {}).get("SLICE") or {}).get("entries", []):
        if e.get("came_from") in by_rel:
            out[str(master / "SLICE" / e["out"])] = by_rel[e["came_from"]]
    return out


def _bar_beats(entry: dict, grid: float) -> int:
    """The beats a cut keeps whole: a bar of 4 at the grid tempo, or 8 (16 ...) when the
    loop's detected or folder tempo is half (a quarter ...) of it, so the cut is whole bars at
    each of its tempos."""
    unit = 4
    for t in (entry.get("bpm"), entry.get("bpm_fold")):
        if t and float(t) > 0:
            r = grid / float(t)
            for k in (2, 4):
                if abs(r - k) <= 0.02 * k:
                    unit = max(unit, 4 * k)
    return unit


def _pow2(n: int) -> int:
    """The largest power of two not past n (0 for 0): 7 bars keep 4, so a cut loop is 1, 2, 4
    or 8 bars and still lines up with 16-step patterns when it loops."""
    return 1 << (n.bit_length() - 1) if n > 0 else 0


def _fewest(cuts: list[int], most: int) -> list[int]:
    """At most `most` of the cuts, the first always: every one, or every 2nd (3rd ...), as the grid has it."""
    return cuts[::math.ceil(len(cuts) / max(1, most))]


def loop_plan(device, cat: str, entry: dict | None, src) -> dict:
    """How a loop is cut and marked for this device: {cut_frames, markers}, or {}.

    The grid is the tempo the loop's bars were counted at (bpm_bars, else its folder tempo),
    a beat its true length at that tempo, anchored at the loop's start. Longer than
    audio.max_duration_s: cut_frames keeps the most whole bars that fit, rounded down to a
    power of two (_pow2: 7 bars keep 4; _bar_beats: whole bars at its other tempo too; whole
    beats when not a bar fits; nothing when not a beat does, and the plain cut applies).
    A break that brings its own slice points (the entry's `cuts`: its source's cue markers) keeps them,
    every 2nd (3rd ...) where the device holds fewer (_fewest), and none within CUT_GAP_S of the end.
    Any other break (DRUMLOOPS, SLICE) on a profile with audio.cue_sets gets markers, in the device's
    samples: one at sample 0 and one at each 8th note after it (SLICE_PER_BEAT), or every 2nd
    (and so on) so the slices and a bank's whole-loop set (packs/squid.py) fit within
    cue_sets. The Squid makes a cue set of a marker at 0 (manual p.14), so a Pool break's cue
    set 0 is its first 8th; a bank's break has the whole loop before it.
    A Pool file carries no busy chunk: SquidManager's reader takes a busy chunk's channel
    source, choke and record channel whatever channel the file is loaded into
    (SquidMetaDataReader.cpp), and a Pool file goes into any channel."""
    if cat not in _loop_categories() or not entry:
        return {}
    marks = bool(device.cue_sets) and cat in BREAK_SETS
    if not (marks or device.max_duration_s):
        return {}
    grid = entry.get("bpm_bars") or entry.get("bpm_fold") or entry.get("bpm")
    if not grid:
        return {}
    import soundfile as sf
    from ..devices.convert import limit_frames
    info = sf.info(str(src))
    frames, sr = info.frames, info.samplerate
    beat = sr * 60.0 / float(grid)             # source frames
    beats = int(round(frames / beat))
    if beats < 1:
        return {}
    out: dict = {}
    keep, end = beats, frames
    if device.max_duration_s:
        room = limit_frames(float(device.max_duration_s), device.sample_rate, sr)
        if frames > room:
            fit = int(room // beat)
            unit = _bar_beats(entry, float(grid))
            keep = _pow2(fit // unit) * unit or _pow2(fit // 4) * 4 or fit
            if keep < 1:
                return {}
            end = out["cut_frames"] = min(room, int(math.floor(keep * beat)))
    if marks:                                  # an 8th each: SLICE_PER_BEAT a beat
        n = keep * SLICE_PER_BEAT
        step = math.ceil(n / max(1, device.cue_sets - 1))
        part = beat / SLICE_PER_BEAT
        to_dev = lambda n: (n * device.sample_rate + sr // 2) // sr   # noqa: E731
        own = [int(round(t * sr)) for t in entry.get("cuts") or () if t == 0 or end - round(t * sr) >= CUT_GAP_S * sr]
        if len(own) > 1:
            out["markers"] = [to_dev(n) for n in _fewest(own, device.cue_sets - 1)]
            return out
        out["markers"] = [to_dev(int(round(k * part))) for k in range(0, n, step)
                          if round(k * part) < end]
    return out


@lru_cache(maxsize=1)
def _convert_fingerprint() -> str:
    from ..devices import convert
    return hashlib.sha256(inspect.getsource(convert).encode()).hexdigest()[:16]


def _slice_overflow(master: Path, device) -> set[str]:
    """SLICE set files (master paths) whose loop needs a finer slice grid than the device
    takes: the set judged each loop on min(SLICE_MAX, its 16ths) equal slices
    (sets.slice_metrics), so only a profile with max_slices under SLICE_MAX can lose any."""
    from . import sets
    if not device.max_slices or device.max_slices >= sets.SLICE_MAX:
        return set()
    try:
        man = manifests.read(master / "manifest.json")
    except (OSError, ValueError):
        return set()
    bars = {f"{cat}/{e['out']}": e.get("bars") for cat, cd in (man.get("categories") or {}).items()
            for e in cd.get("entries", [])}
    out = set()
    for e in ((man.get("sets") or {}).get("SLICE") or {}).get("entries", []):
        b = bars.get(e.get("came_from") or "")
        if not b:
            continue
        n = int(min(sets.SLICE_MAX, max(1, int(round(float(b) * 4)) * sets.SLICE_STEP // 4)))
        if n > device.max_slices:
            out.add(f"SLICE/{e['out']}")
    return out


def take_files(master: Path) -> set[str]:
    """Master paths of the recorded takes of kit hits (manifest entries with `take_of`, in
    the categories and in KITS); a render whose profile doesn't set paths.takes leaves them
    out."""
    try:
        man = manifests.read(master / "manifest.json")
    except (OSError, ValueError):
        return set()
    return {f"{name}/{e['out']}" for group in ("categories", "sets")
            for name, cd in (man.get(group) or {}).items() for e in cd.get("entries", [])
            if e.get("take_of")}


def _lock_mismatch(lock, device) -> str | None:
    """Why this lock's files would not come out the same (path or audio format) under the
    profile as it is now, if they wouldn't."""
    from .device_lock import norm_card_dir

    if lock.fmt and lock.fmt != _render_fmt(device):
        return f"audio format: locked {lock.fmt}, profile {_render_fmt(device)}"
    if lock.card_dir != norm_card_dir(device.card_dir):
        return f"card_dir: locked {lock.card_dir!r}, profile {norm_card_dir(device.card_dir)!r}"
    if (lock.root or "") != _device_root(device):
        return f"device root: locked {lock.root!r}, profile {_device_root(device)!r}"
    return None


FIT_MIN = 8          # the fewest characters a folder or file name is cut to for a path limit


def _cuts(names: list[str], over: int) -> list[int] | None:
    """How many characters to cut from each name (to FIT_MIN at least) to take `over` off
    their total, the longer name first and the rest in proportion to what each can spare;
    None when they can't spare that many."""
    spare = [max(0, len(n) - FIT_MIN) for n in names]
    if sum(spare) < over:
        return None
    cuts, left = [0] * len(names), over
    for i in sorted(range(len(names)), key=lambda i: -spare[i]):      # the longer name first
        share = min(spare[i], -(-over * spare[i] // max(sum(spare), 1)), left)
        cuts[i], left = share, left - share
    for i in range(len(names)):
        extra = min(left, spare[i] - cuts[i])
        cuts[i], left = cuts[i] + extra, left - extra
    return cuts


def _fit_all(rels: list[Path], prefix: str, limit: int | None) -> list[Path]:
    """A render keeps the master's names on every device the master was sized for
    (`devices` in fourier.toml: STEM_MAX and FAMILY_NAME_MAX fit the tightest path limit),
    so a folder whose paths are all within the limit is never changed. A device the master
    wasn't sized for (one rendered without being in `devices`) still gets paths within its
    limit, cut per folder: a family folder over the limit gets one shorter name, sized from
    its longest path (the folder and that file name cut in the middle in proportion, to
    FIT_MIN characters at least), and each of its files is then cut as much as it still
    needs, the extension kept. A folder holding a path that can't fit is left as it is, and
    the render stops on it (render_master_to_device)."""
    if not limit:
        return list(rels)
    from ..devices.exporter import _truncate_middle
    pre = len(prefix) + 1 if prefix else 0
    out = list(rels)
    groups: dict[tuple, list[int]] = {}
    for i, rel in enumerate(rels):
        groups.setdefault(rel.parts[:-1], []).append(i)
    for parent, idx in groups.items():
        over = {i: pre + len(rels[i].as_posix()) - limit for i in idx}
        if max(over.values()) <= 0:
            continue
        split = [os.path.splitext(rels[i].parts[-1]) for i in idx]
        stems = {i: st for i, (st, _e) in zip(idx, split)}
        exts = {i: e for i, (_s, e) in zip(idx, split)}
        if len(parent) < 2:                  # no family folder: the file name alone
            for i in idx:
                if over[i] > 0:
                    c = _cuts([stems[i]], over[i])
                    if c:
                        out[i] = Path(*parent, _truncate_middle(stems[i], len(stems[i]) - c[0]) + exts[i])
            continue
        folder = parent[-1]
        spare_f = max(0, len(folder) - FIT_MIN)
        if any(over[i] > spare_f + max(0, len(stems[i]) - FIT_MIN) for i in idx):
            continue                 # a path here can't fit: the folder stays whole, the render stops
        top = max(idx, key=lambda i: (over[i], -i))          # the longest path sizes the folder
        c = _cuts([folder, stems[top]], over[top])
        cut_f = c[0] if c else spare_f
        # enough off the folder that every file can fit with its own name cut to FIT_MIN
        cut_f = min(spare_f, max([cut_f] + [over[i] - max(0, len(stems[i]) - FIT_MIN) for i in idx]))
        name_f = _truncate_middle(folder, len(folder) - cut_f)
        for i in idx:
            need = over[i] - cut_f
            st = stems[i]
            if need > 0:
                st = _truncate_middle(st, len(st) - min(need, max(0, len(st) - FIT_MIN)))
            out[i] = Path(*parent[:-1], name_f, st + exts[i])
    return out


def pool_category(device, category: str) -> bool:
    """Whether a master category (or set) goes in the device's browsable folder: every one,
    unless the profile lists them (paths.pool_categories)."""
    pc = getattr(device, "pool_categories", None)
    return not pc or category in pc


def family_max(device, category: str) -> int | None:
    """The most files a family folder of category holds in the device's browsable folder
    (paths.pool_family_max): the category's own cap, else the default; None: no cap."""
    fm = getattr(device, "pool_family_max", None) or {}
    return fm[category] if category in fm else fm.get("default")


def pool_capped(master_dir, files, device, rated=frozenset(), locked=frozenset()) -> set[str]:
    """The keys of files past their family's cap (family_max) in the browsable folder, which
    feed the bank sets only. A family keeps its locked files, then the ones rated Keep (rated:
    sources), then its packs' files in turn (the first of each pack, then the second...), in
    the master's order, so a capped folder reaches every pack it holds."""
    if not getattr(device, "pool_family_max", None):
        return set()
    from .curate import _pack_key2
    order = {}
    try:
        man = manifests.read(Path(master_dir) / "manifest.json")
        for group in ("categories", "sets"):
            for cat, cd in (man.get(group) or {}).items():
                for i, e in enumerate(cd.get("entries", [])):
                    order[f"{cat}/{e['out']}"] = i
    except (OSError, ValueError):
        pass
    fams: dict[tuple[str, str], list] = {}
    seen: set[str] = set()
    for f in files:                 # a source twice in one category: its first family's, as
        if f.key in seen:           # the render writes it (_render_into's queued)
            continue
        seen.add(f.key)
        if family_max(device, f.category) is not None:
            fams.setdefault((f.category, f.family), []).append(f)
    out = set()
    for (cat, _fam), fs in fams.items():
        n = family_max(device, cat)
        fs.sort(key=lambda f: order.get(f.master, len(order)))
        src = {f.key: f.key.split("|", 1)[1] if "|" in f.key else None for f in fs}
        packs: dict[str, list] = {}
        for f in fs:
            packs.setdefault(_pack_key2(src[f.key]) if src[f.key] else f.master, []).append(f)
        turn = [p[i] for i in range(max(map(len, packs.values()))) for p in packs.values()
                if i < len(p)]
        ranked = sorted(turn, key=lambda f: (f.key not in locked, src[f.key] not in rated))
        out |= {f.key for f in ranked[n:] if f.key not in locked}
    return out


def _keep_sources() -> set[str]:
    """The sources rated Keep (a Favorite included), which a capped Pool folder keeps first."""
    try:
        from .ratings import liked_most
        return liked_most()
    except (OSError, ValueError):
        return set()


def _rendered_category(device, category: str) -> bool:
    """Whether a render converts a category: the Pool's, and on a profile with bank sets the
    ones its banks draw on (squid.BANK_CATEGORIES), which leave the image once the banks are
    written."""
    if pool_category(device, category):
        return True
    from .squid import BANK_CATEGORIES
    return bool(device.bank_sets) and category in BANK_CATEGORIES


def _assignment(master_dir, device, lock=None):
    """(files, Assignment) for rendering master_dir to device, honoring its path lock. The
    Assignment's `shortened` is (family folders, file names) cut to fit the path limit."""
    from .device_lock import assign, master_files

    sub, prefix, limit = _allowed_sub(device), _card_prefix(device), device.max_path_length
    files = master_files(master_dir)
    over = _slice_overflow(Path(master_dir), device)
    if not device.takes:
        over |= take_files(Path(master_dir))
    over |= {f.master for f in files if not _rendered_category(device, f.category)}
    from . import pool_prepare
    fit = pool_prepare.plan(master_dir, device)
    over |= fit.skip.keys()
    if over:
        files = [f for f in files if f.master not in over]
    if fit.names:                   # a sound tuned here says the note it plays
        from dataclasses import replace
        files = [replace(f, stem=fit.names.get(f.master, f.stem)) for f in files]
    # the profile's own name rules and extension (None/".wav" for a profile that sets neither)
    rules = device if (_names_apply(device) or _ext(device) != ".wav") else None
    tree = Path(device.roots[0].strip("/")) if device.roots else Path()
    whole = {}
    for f in files:
        whole.setdefault(f.key, tree / _rel_dest(f.category, f.family, f.stem, sub, rules))
    keys = list(whole)
    fitted = dict(zip(keys, _fit_all([whole[k] for k in keys], prefix, limit)))
    fresh = lambda f: fitted[f.key].as_posix()
    a = assign(files, lock, fresh, limit_len=limit,
               prefix_len=len(prefix) + 1 if prefix else 0,
               name_len=device.max_name_length, folder_limit=device.files_per_folder)
    cut = [k for k in a.new if fitted[k] != whole[k]]
    a.shortened = (len({whole[k].parent for k in cut if fitted[k].parent != whole[k].parent}),
                   sum(1 for k in cut if fitted[k].name != whole[k].name))
    return files, a


def shortened_note(device, shortened) -> str | None:
    """The line render and `render --check` print when names were cut to fit the device's
    path limit, else None."""
    folders, names = shortened or (0, 0)
    if not folders and not names:
        return None
    what = " and ".join(x for x in (
        f"{folders:,} family folder{'' if folders == 1 else 's'}" if folders else "",
        f"{names:,} file name{'' if names == 1 else 's'}" if names else "") if x)
    return (f"{what} cut to fit {device.device_id}'s {device.max_path_length}-character path limit "
            f"(each folder one name): the master's names weren't sized for it. Add "
            f"{device.device_id} to devices in fourier.toml and build again for names that fit "
            f"without cuts.")


def _full(prefix: str, rel: str) -> str:
    return f"{prefix}/{rel}" if prefix else rel


def card_paths(master_dir, device, lock=None, assignment=None) -> list[str]:
    """Full on-card path of every file the render would write: card_dir + device root +
    CATEGORY/family/name, exactly as the render names them (cut per folder to the path
    limit on a device the master wasn't sized for, _fit_all; a path still over it is
    reported), plus retired locked files, which stay on the card."""
    files, a = assignment or _assignment(master_dir, device, lock)
    prefix = _card_prefix(device)
    rels = [a.paths[f.key] for f in files if f.key in a.paths]
    rels += [lock.files[k]["path"] for k in a.retired] if lock else []
    return sorted({_full(prefix, r) for r in rels})


def _release_copy(entry: dict, root=None) -> Path | None:
    """The original audio for a locked file: its master path inside the release it was locked
    from, under root (default: places.releases_root(), read from the config: a loop over
    locked files reads it once and passes it)."""
    if not entry.get("release"):
        return None
    if root is None:
        from ..places import releases_root
        root = releases_root()
    p = Path(root) / entry["release"] / entry["master"]
    return p if p.exists() else None


def render_master_to_device(master_dir, device, out_dir, max_mb=None, log=print, lock=None,
                            release=None, lock_dir=None):
    """Render every WAV under master_dir into a device image under out_dir. Returns a summary dict.

    With a path lock (see packs/device_lock.py), locked files keep their on-card path, keep
    their original audio (taken from the release they were locked from if the master's copy
    changed), and retired locked files are rendered from their release too, so the image is
    a superset of what the device already has. Rendering a release records its new paths in
    the lock, always: a release is what goes onto a device. The lock is saved only when the
    render is put in place (commit_lock); one that fails or stops before that leaves it as it was.
    A Squid render reads its scenes lock (packs/squid_scenes.py), and a release render saves the
    scenes it wrote the same way, once the render is in place.

    The render is written into a hidden folder beside its place and moved in when every file
    converted, its marker (write_render_marker) written last; a render with a failed file is
    discarded and the previous one stays (summary "replaced": False)."""
    master = Path(master_dir)
    if not master.is_dir():
        raise RuntimeError(f"no master at {master} yet: run `fourier build` first"
                           if release is None else f"release not found at {master}: `fourier releases` lists them")
    why = _lock_mismatch(lock, device) if lock else None
    if why:
        raise RuntimeError(f"{device.device_id}: files already on the device would change ({why}). "
                           f"Restore the profile or start a new lock.")
    base = device.render_folder(out_dir)
    _check_out_dir(base, master)
    from . import squid_scenes
    from .device_lock import lock_digest, lock_text
    from .squid import check_lists
    if device.bank_sets:
        check_lists(device)
    before = lock_digest(device.device_id, lock_dir) if release and device.locks else None
    # the Squid's scene picks: read by every render, saved by a release's (squid_scenes)
    scenes = squid_scenes.load(device.device_id, lock_dir) if device.bank_sets else None
    scenes_before = squid_scenes.digest(device.device_id, lock_dir) if release else None
    # written beside base and moved into it only when every file converted, so a render
    # that fails or is stopped leaves the previous one as it was
    stage = start_render_folder(base, device.device_id, log)
    try:
        summary = _render_into(master, device, base, stage, max_mb, log, lock, release, scenes)
    except BaseException as e:
        full = isinstance(e, OSError) and _out_of_room(str(e))
        shutil.rmtree(stage, ignore_errors=True)
        if full:
            raise RuntimeError(f"{e}. {room_note(base)}") from e
        raise
    missing = summary.pop("_missing")
    new_lock, locked_new, done = summary.pop("_lock"), summary.pop("_locked_new"), summary.pop("_done")
    new_scenes = summary.pop("_scenes")
    new_scenes = new_scenes if release else None
    no_room = summary.pop("_no_room") or (summary["failed"] and _disk_full(stage))
    if summary["failed"]:
        shutil.rmtree(stage, ignore_errors=True)
        summary["replaced"] = False
        log(f"  {summary['failed']} file(s) failed to convert, so this render was discarded: "
            + (f"{base} still holds the previous render" if (base / RENDER_MARKER).exists()
               else "nothing was written"))
        if no_room:
            summary["no_room"] = room_note(base)
        return summary
    # locked files the image can't hold are recorded, so a sync never removes them from a card
    # a release's lock goes in with the render, and the marker names the lock it was rendered
    # against, so settle_lock can save it if a stop comes between the move and the save
    # and so do its scene picks (squid_scenes.PENDING, scenes_before)
    if new_lock is not None:
        (stage / RENDER_LOCK).write_text(lock_text(new_lock))
    if new_scenes is not None:
        (stage / squid_scenes.PENDING).write_text(squid_scenes.lock_text(new_scenes))
    write_render_marker(stage, device.device_id, release=release, missing=missing,
                        **({"lock_before": before} if new_lock is not None else {}),
                        **({"scenes_before": scenes_before} if new_scenes is not None else {}))
    saved: list = []
    scened: list = []

    def moved():
        if new_lock is not None:
            saved.append(commit_lock(base, device.device_id, lock_dir))
        if new_scenes is not None:
            scened.append(squid_scenes.commit(base, device.device_id, lock_dir))
    put_render_in_place(stage, base, moved=moved)
    summary["replaced"] = True
    if saved and locked_new:
        log(f"  locked {locked_new} new paths -> {saved[0]}")
    if scened:
        n = sum(len(v) for v in new_scenes["sets"].values())
        log(f"  scenes lock: {n} scene bank{'' if n == 1 else 's'} -> {scened[0]}")
    log(done)
    return summary


def _render_into(master, device, base, stage, max_mb, log, lock, release, scenes=None):
    """render_master_to_device's work: every file converted into stage (base is where the
    render will be); returns the summary. scenes: the Squid's scenes lock to start from."""
    from .device_lock import record

    c = device
    root = _device_root(device)
    budget =int(max_mb * 1024 * 1024) if max_mb else None  # SD holds more than RAM; no cap unless asked

    if device.bank_sets and device.pool_prepare:
        from .squid import check_prepared
        check_prepared(None, device)
    files, a = _assignment(master, device, lock)
    prefix = _card_prefix(device)
    too_long = sorted((p for p in (_full(prefix, r) for r in a.paths.values())
                       if c.max_path_length and len(p) > c.max_path_length), key=lambda p: -len(p))
    if too_long:          # never written: a device can't load a path over its limit
        raise RuntimeError(
            f"{device.device_id}: {len(too_long)} path(s) would exceed its {c.max_path_length}-character "
            f"limit on {device.card_dir or 'the card root'} even with their names cut (longest "
            f"{len(too_long[0])}): " + "; ".join(too_long[:5]) + (" ..." if len(too_long) > 5 else "")
            + ". Raise the profile's paths.max_path_length if the device allows it, or put a "
            "shorter card folder in it; nothing was rendered.")

    note = shortened_note(device, a.shortened)
    if note:
        log(f"  {note}")

    # jobs: (key, source audio, device-relative path, category, locked?)
    jobs, kept_orig, missing, queued = [], 0, [], set()
    from ..places import releases_root
    rel_root = releases_root()                     # read once: it reads the config
    for f in files:
        if f.key in queued:  # same source twice in one category: assign() gave it one path
            continue
        queued.add(f.key)
        src = master / f.master
        if f.key in a.changed:
            e = lock.files[a.locked_key(f.key)]
            orig = _release_copy(e, rel_root)
            if not orig:
                # as a retired file with no release copy: left out of the image, so the
                # marker's missing list keeps the card's copy and the render stops
                missing.append(e["path"])
                continue
            src, kept_orig = orig, kept_orig + 1
        jobs.append((f.key, src, a.paths[f.key], f.category, f.key not in a.new))
    for k in a.retired:
        e = lock.files[k]
        orig = _release_copy(e, rel_root)
        if orig:
            # the master category ("WAVES"), not the numbered device folder ("16_WAVES"):
            # a retired cycle must stay sample-exact too
            jobs.append((k, orig, e["path"], (e.get("master") or e["path"]).split("/")[0], True))
        else:
            missing.append(e["path"])
    jobs.sort(key=lambda j: (not j[4], j[2]))  # locked first: a size budget never drops them

    total = 0; nfiles = 0; skipped = 0; failed = 0
    per_cat: dict[str, int] = {}
    written: set[str] = set()
    feed: dict[str, str] = {}       # key -> path of a file only the bank sets use (pool_categories)
    capped = pool_capped(master, files, device, _keep_sources() if device.pool_family_max else (),
                         {j[0] for j in jobs if j[4]})     # past paths.pool_family_max: feed too
    n_capped = 0
    cut: set[str] = set()           # the keys the size budget left out
    # convert (cache hits are hardlinked, misses converted in parallel), then apply the
    # size budget in job order, as a one-by-one render would
    cdir = _render_cache_dir()
    md5s = _manifest_md5s(master) if cdir else {}
    loops = _loop_entries(master) if (device.max_duration_s or device.cue_sets) else {}
    from collections import Counter

    from . import pool_prepare
    fit = pool_prepare.plan(master, device)
    fitted = {f.key: fit.how[f.master] for f in files if f.master in fit.how}
    for (cat, why), n in sorted(Counter((m.split("/")[0], why) for m, why in fit.skip.items()).items()):
        log(f"  {cat}: {n} not in the Pool on their own ({why})")
    errors, todo, hits = {}, [], 0
    for i, (key, src, rel, cat, locked) in enumerate(jobs):
        dest = stage / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            plan = loop_plan(device, cat, loops.get(str(src)), src) if loops else {}
        except Exception as e:       # an unreadable file: its conversion says why
            plan = {}
            log(f"  WARNING: {rel}: can't read its length ({e})")
        opts = _convert_opts(device, cat, plan)
        if key in fitted:
            opts = dict(opts, preserve_length=False, prepare=fitted[key], convert=_convert_fingerprint())
            opts.pop("max_duration_s", None)
        cpath = None
        if cdir:
            try:
                digest = md5s.get(str(src)) or md5_file(src)
                k = _render_key(digest, opts)
                cpath = cdir / k[:2] / f"{k}.wav"
                if cpath.exists():
                    os.chmod(cpath, CACHE_MODE)      # an entry an older version cached
                    try:
                        os.link(cpath, dest)
                    except OSError:                  # a copy: writable, as an unlinked file is
                        shutil.copy2(cpath, dest)
                        os.chmod(dest, 0o644)
                    hits += 1
                    continue
            except OSError:
                cpath = None
        todo.append((i, str(src), str(dest), opts, str(cpath) if cpath else None))
    if len(todo) >= RENDER_POOL_MIN and RENDER_JOBS > 1:
        from ..platforms import process_pool
        with process_pool(RENDER_JOBS) as ex:
            results = list(ex.map(_convert_job, todo, chunksize=16))
    else:
        results = [_convert_job(t) for t in todo]
    errors = {i: e for i, e in results if e}
    if cdir:
        log(f"  render cache: {hits} reused, {len(todo)} converted")
    for i, (key, src, rel, cat, locked) in enumerate(jobs):
        dest = stage / rel
        if i in errors:
            failed += 1
            log(f"  {'ERROR (locked path, projects on the device use it)' if locked else 'FAILED'}: "
                f"{rel} from {src}: {errors[i]}")
            continue
        if not pool_category(device, cat) or key in capped:   # converted for the banks, then removed
            feed[key] = rel
            n_capped += pool_category(device, cat)
            continue
        sz = dest.stat().st_size
        if budget is not None and not locked and total + sz > budget:
            dest.unlink(missing_ok=True); skipped += 1; cut.add(key)
            continue
        total += sz; nfiles += 1; per_cat[cat] = per_cat.get(cat, 0) + 1
        written.add(key)
    for cat in sorted(per_cat):
        log(f"  {cat}: {per_cat[cat]} files")
    if device.shown_name_length:
        from .squid import alike_note
        note = alike_note([jobs[i][2] for i in range(len(jobs)) if jobs[i][0] in written],
                          device.shown_name_length, "folder")
        if note:
            log(f"  {note}")
    banks = None
    if device.bank_sets and not failed:
        from .squid import write_banks
        banks = write_banks(master, stage, {f.master: a.paths[f.key] for f in files
                                            if f.key in written or f.key in feed}, device, log,
                            budget=None if budget is None else max(0, budget - total),
                            scenes=scenes, held={f.master for f in files if f.key in cut})
    if feed:                        # the bank sets' own copies hold what they used
        for rel in feed.values():
            (stage / rel).unlink(missing_ok=True)
        for d in sorted({(stage / r).parent for r in feed.values()}, key=lambda p: -len(p.parts)):
            for p in (d, d.parent):
                try:
                    p.rmdir()                   # only when it's left empty
                except OSError:
                    pass
        cats = sorted({jobs[i][3] for i in range(len(jobs)) if jobs[i][0] in feed
                       and not pool_category(device, jobs[i][3])})
        if len(feed) > n_capped:
            log(f"  {len(feed) - n_capped:,} files of {', '.join(cats)} feed the bank sets only: "
                f"the profile's paths.pool_categories leaves them out of the Pool")
        if n_capped:
            log(f"  {n_capped:,} more feed the bank sets only: past paths.pool_family_max, the "
                f"most files a Pool family folder holds")
    if lock:
        log(f"  lock: {len(a.kept)} locked paths kept, {len(a.new)} new, {len(a.retired)} retired "
            f"(kept on the card), {len(a.changed)} with changed audio ({kept_orig} rendered from "
            f"their original release)")
    if missing:
        log(f"  WARNING: {len(missing)} locked files changed or are gone from the master and their "
            f"release copy is missing, so they are NOT in this image (e.g. {missing[0]})")
    # the lock this render makes: saved only once the render is in place (commit_lock)
    new_lock = record(lock, device.device_id, device.card_dir, files, a, release,
                      written=written, root=root, fmt=_render_fmt(device)) \
        if release and device.locks else None

    if cdir:
        prune_render_cache(log=log)
    mb = total / 1024 / 1024
    room = c.storage_mb
    note = ""
    if room and mb > room:
        note = (f" (image is {mb:.0f}MB; {device.name} holds {room:.0f}MB, "
                f"so load a subset)")
    n_sets = sum(n for cat, n in per_cat.items() if cat in ("KITS", "SLICE"))
    split = (f" ({nfiles - n_sets:,} from the categories, {n_sets:,} in the kit and slice sets)"
             if n_sets else "")
    if banks:
        mb += banks["mb"]
        split += (f", plus {banks['banks']:,} banks in {banks['sets']} bank sets "
                  f"({banks['files']:,} files)")
    done = f"DONE {device.device_id}: {nfiles:,} audio files{split}, {mb:.1f} MB -> {base}{note}"
    return dict(device=device.device_id, files=nfiles, mb=round(mb, 1), skipped=skipped, failed=failed,
                fmt=f"{c.sample_rate}Hz/{c.bit_depth}bit/{c.channels}", out=str(base), ram_note=note.strip(),
                new=len(a.new), kept=len(a.kept), retired=len(a.retired), changed=len(a.changed),
                missing=len(missing), _missing=sorted(missing), banks=banks,
                _no_room=any(_out_of_room(e) for e in errors.values()),
                _lock=new_lock, _locked_new=sum(1 for k in a.new if k in written), _done=done,
                _scenes=(banks or {}).get("scenes"))


def device_plan(master_dir, device, lock, log=print) -> dict:
    """What rendering master_dir would do to the paths already on the device (per its lock)."""
    prefix = _card_prefix(device)
    files, a = _assignment(master_dir, device, lock)
    if not device.locks:
        log(f"{device.device_id}: {device.name} copies its samples in (sample_refs: copies), so "
            f"no render locks its paths; a sync replaces what it put there before")
        return dict(device=device.device_id, locked=0, new=len(a.new), safe=True)
    if lock is None:
        where = f"under {prefix} on the card" if prefix else "on the device"
        log(f"{device.device_id}: nothing locked on this device yet; rendering a release locks "
            f"the {len(a.new):,} file paths it puts {where}, so later releases keep them")
        return dict(device=device.device_id, locked=0, new=len(a.new), safe=True)
    mismatch = _lock_mismatch(lock, device)
    card_ok = mismatch is None
    from ..places import releases_root
    rel_root = releases_root()
    changed_lost = [k for k in a.changed if not _release_copy(lock.files[a.locked_key(k)], rel_root)]
    retired_lost = [k for k in a.retired if not _release_copy(lock.files[k], rel_root)]
    # a new file with a retired locked file's audio in its category: a source the lock didn't
    # follow, which would go on the card a second time under a new name
    gone = {(lock.files[k].get("master", "").split("/")[0], lock.files[k].get("md5")) for k in a.retired}
    by_key = {f.key: f for f in files}
    dups = [k for k in a.new if by_key[k].md5 and (by_key[k].category, by_key[k].md5) in gone]
    safe_paths = card_ok and not changed_lost and not retired_lost
    safe = safe_paths and not dups
    log(f"{device.device_id}: {len(lock.files)} locked paths under {lock.card_dir or '/'}")
    log(f"  kept      : {len(a.kept)}   (same path; unchanged audio unless listed below)")
    log(f"  NEW       : {len(a.new)}   (fresh names that avoid every locked path)")
    log(f"  CHANGED   : {len(a.changed)}   (master audio differs; {len(a.changed) - len(changed_lost)} "
        f"will keep their original audio from the release they were locked from)")
    log(f"  RETIRED   : {len(a.retired)}   (gone from the master; {len(a.retired) - len(retired_lost)} "
        f"stay on the card from their release)")
    if dups:
        log(f"  DUPLICATE : {len(dups)}   (NEW with the audio of a RETIRED file the lock didn't follow "
            f"to its source: a second copy under a new name, e.g. {a.paths[dups[0]]})")
    if not card_ok:
        log(f"  PROFILE   : {mismatch} -> every file on the device would change")
    for k in a.retired[:6]:
        log(f"       retired: {_full(prefix, lock.files[k]['path'])}")
    for k in (changed_lost + retired_lost)[:6]:
        log(f"       at risk: {_full(prefix, lock.files[a.locked_key(k)]['path'])} (original release "
            f"copy missing)")
    log("  => " + ("SAFE: every path on the device keeps its audio" if safe
                   else "NOT SAFE: some device paths would lose or change their audio" if not safe_paths
                   else "NOT SAFE: files already on the device would be copied again under new names"))
    return dict(device=device.device_id, locked=len(lock.files), kept=len(a.kept), new=len(a.new),
                changed=len(a.changed), retired=len(a.retired),
                at_risk=len(changed_lost) + len(retired_lost), duplicates=len(dups),
                card_dir_ok=card_ok, safe=safe)


def render_device(device_id, master_dir, out_dir, max_mb=None, log=print, release=None,
                  lock_dir=None):
    """Convenience wrapper: load the device profile and its path lock, then render."""
    from .device_lock import load_lock

    device = DeviceLoader().load(device_id)
    # an earlier render stopped after it was put in place: save its lock (for whichever device
    # it's for: two devices may share a folder) before reading this device's
    base = device.render_folder(out_dir)
    notes = [recover_render(base)]
    try:
        notes.append(settle_lock(base, None, lock_dir))
    except LockNotSaved as e:     # this render replaces it
        notes.append(f"WARNING: {e}. This render replaces it.")
    from .squid_scenes import settle
    notes.append(settle(base, None, lock_dir))
    for note in filter(None, notes):
        log(note)
    if device.kit_folders:        # its kits come from the library by a recipe, never the master
        from .samples_ii import render
        if release or max_mb:
            raise RuntimeError(f"{device_id} holds kits built from your recipe, never the master or "
                               f"a release: render it without --release or --max-mb")
        return render(device, out_dir, log=log, lock_dir=lock_dir)
    lock = load_lock(device_id, lock_dir) if device.locks else None
    log(f"Rendering {'release ' + release if release else 'master'} -> {device.name} "
        f"({device.sample_rate}Hz/{device.bit_depth}bit/"
        f"{device.channels}){'; path lock: ' + str(len(lock.files)) + ' files' if lock else ''}")
    for msg in device.warnings:
        log(f"  WARNING: {device.device_id}: {msg}")
    return render_master_to_device(master_dir, device, out_dir, max_mb=max_mb, log=log, lock=lock,
                                   release=release, lock_dir=lock_dir)
