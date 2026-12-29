"""fourier render, sync, publish and releases: releases and devices."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import click

from ..devices.loader import DeviceLoader
from ._app import console, main
from ..places import master_dir as _master_dir, publish_root as _publish_root, renders_dir as _renders_dir
from .build import _run_verify

# ---------------------------------------------------------------------------
# fourier render: the master or a release, converted for one device
# ---------------------------------------------------------------------------
@main.command("render", short_help="Render the master or a release for a device.")
@click.argument("device_id")
@click.option("--from", "master_dir", default=None,
              help="Master dir to render from (default: the master)")
@click.option("--release", default=None,
              help="Render an immutable release (e.g. v1) instead of the master, and lock its paths")
@click.option("--out", "out_dir", default=None,
              help="Output dir (default: [output] renders, else FourierRenders beside the master)")
@click.option("--max-mb", default=None, type=float,
              help="Cap the rendered image size in MB, bank sets included (default: full)")
@click.option("--check", is_flag=True, default=False,
              help="Only check the on-card paths against the device's path-length limit")
@click.option("--card-dir", default=None,
              help="With --check: the folder the render is copied to (default: the device "
                   "profile's paths.card_dir)")
@click.option("--dry-run", is_flag=True, default=False,
              help="Only preview what the render would change on the device (its path lock); "
                   "exits non-zero when a path on the device would lose its audio")
@click.option("--new-only", is_flag=True, default=False,
              help="With --release: also put the files this release adds to the device in a "
                   "folder of their own (<render>-new-in-vN), to copy across on their own")
def render(device_id, master_dir, release, out_dir, max_mb, check, card_dir, dry_run,
           new_only=False):
    """Render the master (or a release) for a device: its sample rate, bit depth, channels,
    folder depth and path limits. Paths already on the device (its path lock, written when
    you render a release) never change: locked files keep their names and original audio,
    and retired ones stay in the image.

    \b
      fourier render m8_tracker                   # preview from the master
      fourier render m8_tracker --release v1      # render v1 for transfer; locks paths
      fourier render m8_tracker --dry-run         # what it would change on the device
      fourier render m8_tracker --check           # on-card paths vs the path-length limit
      fourier render digitakt_2 --release v2 --new-only   # and v2's new files on their own
      fourier render samples_ii                   # its kits, from your recipe
    """
    from ..places import releases_root

    if new_only and not release:
        raise click.UsageError("--new-only goes with --release (and the path lock it records)")
    if new_only:
        try:
            copies = not DeviceLoader().load(device_id).locks
        except Exception:                      # noqa: BLE001 (the render says what's wrong)
            copies = False
        if copies:
            raise click.UsageError(f"--new-only lists the paths a release adds to a device's "
                                   f"path lock, and {device_id} copies its samples in and keeps none")
    _kits_only(device_id, {"--from": master_dir, "--release": release, "--max-mb": max_mb,
                           "--check": check, "--card-dir": card_dir, "--dry-run": dry_run})
    again = _render_cmd(device_id, release, None if release else master_dir, out_dir, max_mb,
                        new_only)
    if check or dry_run:            # reads only
        from ._app import read_only_config
        read_only_config()
    if release:
        master_dir = os.path.join(releases_root(), release)
    if check:
        _check_paths(device_id, master_dir, card_dir, out_dir)
        return
    from ._app import answers_in
    answers_in()                    # (a render keeps the sounds you rated 4 first)
    if dry_run:
        _device_preview(device_id, master_dir, out_dir)
        return
    from ..packs.render import render_device
    from ..guards import UnsafePath, check_output_place
    master_dir = master_dir or _master_dir()
    if not release:
        _stop_on_pending_swap(master_dir)
    out_given = bool(out_dir)
    out_dir = out_dir or _renders_dir(device_id)
    try:
        check_output_place(out_dir, "the render folder", "renders", masters=(master_dir,))
        if new_only:
            check_output_place(out_dir.rstrip("/") + f"-new-in-{release}", "the --new-only folder",
                               "renders", masters=(master_dir,))
    except UnsafePath as e:
        console.print(str(e), style="red", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1) from None

    from ..packs.device_lock import lock_path
    from ..packs.render import RENDER_LOCK, read_render_marker
    from ._app import hold_home, stop_note
    new_dir = out_dir.rstrip("/") + f"-new-in-{release}" if new_only else None
    try:        # the render folders, as sync holds them (paths.root included)
        dev = DeviceLoader().load(device_id)
        base = dev.render_folder(out_dir)
        new_base = dev.render_folder(new_dir) if new_dir else None
    except Exception:                          # noqa: BLE001 (render_device says what's wrong)
        base, new_base = Path(out_dir), new_dir
    from ..packs.samples_ii import lock_path as kits_path
    from ..packs.squid_scenes import lock_path as scenes_path
    hold_home(reads=(master_dir,), outputs=(base, lock_path(device_id), scenes_path(device_id),
                                            kits_path(device_id), new_base))
    say = lambda m: console.print(m, markup=False, highlight=False, soft_wrap=True)  # noqa: E731
    stop_note(_render_stopped(device_id, out_dir, again, given_out=out_given, say=say))
    # a render of another device waiting there with its lock unsaved: render_device saves that
    # lock first, so hold it too
    other = (read_render_marker(base) or {}).get("device")
    from ..packs.squid_scenes import PENDING
    if other and other != device_id and ((base / RENDER_LOCK).is_file() or (base / PENDING).is_file()):
        hold_home(outputs=(lock_path(other), scenes_path(other)))
    try:
        # a render's lines name paths: never hard-wrapped (soft_wrap; the terminal folds them)
        r = render_device(device_id, master_dir, out_dir, max_mb=max_mb,
                          log=lambda m: console.print(m, markup=False, highlight=False, soft_wrap=True),
                          release=release)
    except Exception as e:
        from ._app import say_unwritable
        if not say_unwritable("fourier render", e):
            console.print(str(e), style="red", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1) from None
    if r.get("failed"):
        console.print(f"[red]{r['failed']} files failed to convert (the FAILED lines above say why), "
                      f"so the render wasn't replaced[/red]"
                      + (":" if r.get("no_room") else ": fix what they name, then render again."))
        if r.get("no_room"):
            console.print(r["no_room"], style="red", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1)
    if r.get("missing"):
        console.print(f"[red]{r['missing']} locked files missing: this image is incomplete[/red] "
                      f"(a sync leaves them on the card)")
        raise SystemExit(1)
    if new_only:
        _new_only(device_id, release, out_dir, r["out"], again)


def _kits_only(device_id, given: dict) -> None:
    """Refuse the options about a master or a release for a device that holds only the kits your
    recipe builds (paths.kit_folders, packs/samples_ii.py)."""
    try:
        kits = DeviceLoader().load(device_id).kit_folders
    except Exception:                          # noqa: BLE001 (the render says what's wrong)
        return
    if kits and (odd := [k for k, v in given.items() if v]):
        raise click.UsageError(f"{device_id} holds only the kits your recipe builds from the "
                               f"library, so {', '.join(odd)} doesn't apply")


def _render_cmd(device_id, release, master_dir, out_dir, max_mb, new_only) -> str:
    """The `fourier render` command as it was given (its options that say what and where)."""
    bits = ["fourier", "render", device_id]
    for opt, v in (("--release", release), ("--from", master_dir), ("--out", out_dir),
                   ("--max-mb", f"{max_mb:g}" if max_mb else None)):
        if v:
            bits += [opt, str(v)]
    return shlex.join(bits + (["--new-only"] if new_only else []))


def _render_stopped(device_id, out_dir, again, given_out=False, say=None):
    """The line a Ctrl-C during a render ends with, read when it comes: the render folder as
    it was, or the new render in place with its device lock saved or still to save. A render
    an earlier run left between its two renames is put in place first (recover_render), so
    the line compares against what's there when this run starts."""
    from ..packs.render import RENDER_LOCK, RENDER_MARKER, recover_render
    from ..packs.squid_scenes import PENDING
    try:
        dev = DeviceLoader().load(device_id)
        base, card = dev.render_folder(out_dir), dev.load == "card-sync"
    except Exception:                          # noqa: BLE001 (the render says what's wrong)
        base, card = Path(out_dir), True
    said = recover_render(base)
    if said and say:
        say(said)

    def marker_id():
        try:
            st = os.stat(base / RENDER_MARKER)
            return st.st_ino, st.st_mtime_ns
        except OSError:
            return None
    before = marker_id()

    def note() -> str:
        kept = marker_id() == before
        what = (f"The previous render in {base} is as it was" if kept
                else f"The new render is in place at {base}")
        locks = " and ".join(w for f, w in ((RENDER_LOCK, "device lock"), (PENDING, "scenes lock"))
                             if (base / f).is_file())
        if not locks:
            return f"{what}: `{again}` renders again." if kept else f"{what}."
        isnt, it = ("aren't", "them") if " and " in locks else ("isn't", "it")
        if card:
            sync = f"fourier sync {device_id} <card>" + (f" --from {out_dir}" if given_out else "")
            return (f"{what}, but its {locks} {isnt} saved yet: the next `{again}` or "
                    f"`{sync}` saves {it} first.")
        return (f"{what}, but its {locks} {isnt} saved yet: run `{again}` (it saves the lock "
                f"first) before you load its folders onto the device.")
    return note


def _stop_on_pending_swap(master_dir) -> None:
    """Stop when the last build didn't finish putting the master in place (it holds files of
    the old build and the new one): the next build finishes that."""
    from .build import pending_swap
    if pending_swap(master_dir):
        console.print(f"The last build stopped while it put the new master in place at "
                      f"{master_dir}: run `fourier build` (it finishes that first), then try again.",
                      style="red", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1)


def _new_only(device_id, release, out_dir, base, again="") -> None:
    """The files `release` added to the device's lock, copied out of its render (base, in
    out_dir) into <out_dir>-new-in-<release> (same folders, paths.root too), for a loader that
    can't sync (Transfer). Laid out like a render, so `fourier sync --from` takes it, and
    written beside it and moved in when finished, so a copy that stops leaves the previous
    one as it was."""
    from ..packs.device_lock import load_lock
    from ..packs.render import RENDER_MARKER, put_render_in_place, start_render_folder, write_render_marker
    lock = load_lock(device_id)
    from ._app import stop_note
    again = again or f"fourier render {device_id} --release {release} --new-only"
    stop_note(f"The render is in place at {base}, its device lock saved; "
              f"{out_dir.rstrip('/')}-new-in-{release} is as it was: `{again}` writes it again.")
    new = sorted(v["path"] for v in (lock.files.values() if lock else ()) if v.get("release") == release)
    folder = Path(out_dir.rstrip("/") + f"-new-in-{release}")
    out = DeviceLoader().load(device_id).render_folder(folder)
    if out.exists() and not (out / RENDER_MARKER).is_file():
        console.print(f"{out} exists and isn't one Fourier made: left as it is.", style="red",
                      markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1)
    try:
        stage = start_render_folder(out, f"{device_id} {release} new files",
                                    lambda m: console.print(m, markup=False, highlight=False, soft_wrap=True))
    except RuntimeError as e:
        console.print(str(e), style="red", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1) from None
    try:
        n = 0
        for rel in new:
            src = Path(base) / rel
            if src.is_file():
                (stage / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, stage / rel)
                os.chmod(stage / rel, 0o644)    # a copy: only files linked to the cache are read-only
                n += 1
        mb = sum(os.path.getsize(p) for p in stage.rglob("*") if p.is_file() and p.name != RENDER_MARKER) / 2**20
        write_render_marker(stage, device_id, release=release, new_only=True)
        put_render_in_place(stage, out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    console.print(f"{n:,} files {release} adds to the device ({mb:.1f} MB), in folders of their "
                  f"own: {folder}. Copy them into the same folders on the device (`fourier open "
                  f"renders {device_id}-new-in-{release}` shows them).", markup=False,
                  highlight=False, soft_wrap=True)

@main.command("sync", short_help="Copy a device render onto a mounted SD card.")
@click.argument("device_id")
@click.argument("volume")
@click.option("--from", "render_dir", default=None,
              help="The folder `fourier render --out` wrote (default: [output] renders, else "
                   "FourierRenders beside the master, /<device_id>); the render is in its "
                   "paths.root folder when the profile sets one")
@click.option("--delete", is_flag=True, default=False,
              help="Also remove files in the card folder (<card_dir>, only its paths.roots when "
                   "the profile names some) that the render doesn't have (refused if it holds a "
                   "file neither this render nor an earlier sync made)")
@click.option("--overwrite-changed", is_flag=True, default=False,
              help="Replace card files that changed since the last sync (edits or slice points the "
                   "device saved in them) with the render's")
@click.option("--dry-run", is_flag=True, default=False, help="Show what would be copied")
@click.option("--force", is_flag=True, default=False,
              help="Sync into VOLUME even when it isn't a mounted card or drive (a folder you chose)")
@click.option("--preview", is_flag=True, default=False,
              help="Sync a render of the master (no --release) to a device that locks its paths "
                   "without the warning, and with --delete")
@click.option("--no-sets", is_flag=True, default=False,
              help="Leave out your frozen sets (`fourier sets export`), which go on the card with the render")
def sync(device_id, volume, render_dir, delete, dry_run, force, overwrite_changed=False,
         preview=False, no_sets=False):
    """Copy a device render onto a mounted card, such as the M8's SD card.

    VOLUME must be where the card is mounted (/Volumes/M8, /media/<you>/M8), or a card an
    earlier sync wrote to; --force takes any other folder. Copies into <VOLUME><card_dir>
    (M8: /Samples/Fourier) file by file, each through a temporary file, without extended
    attributes. macOS still gives every file and folder it writes on a FAT or exFAT card a "._"
    AppleDouble twin (they show up in the device's browser as .wav files that fail to load):
    the sync removes the twins of Fourier's files and folders, and never one of yours, nor a
    "._" file that isn't an AppleDouble twin. Dotfiles
    (the render marker, .DS_Store) are skipped, and the audio file count on the card is
    checked against the render.

    A profile with paths.roots (the Squid Salmple's Pool/Fourier under /ALM022) owns only those
    folders in the card folder: the sync lists, copies, deletes and sweeps inside them, keeps
    the card's id in the first, and leaves the rest of the card alone. With paths.bank_sets it
    also writes into the bank set and bank folders an earlier sync made (the card record lists
    them); a bank holding a file no sync wrote unchanged is kept whole and listed.

    Only a finished render is copied. A card file is taken as the render's only when its
    contents are: hashed now, or recorded by the sync that wrote it, with its size and time
    unchanged since. A card file that changed since the sync that wrote it (the device saves
    slice points and edits in the file) is kept, and listed, unless --overwrite-changed;
    --delete removes only files a sync wrote that are unchanged, and the folders that leaves
    empty.

    A render of the master (no --release) for a device that locks its paths gets a warning:
    songs on the device load samples by path, and the next build can move a preview's paths.
    --delete refuses one unless --preview is given.

    Your frozen sets go on the card with it: an export in <render folder>-sets (`fourier sets
    export ~/Music/FourierRenders/m8_tracker-sets my-scenes/v1 --for m8_tracker`) is copied to
    Fourier-Sets, beside the card folder, in the same way. --delete never removes a file of
    theirs, and --overwrite-changed goes for both folders. Nothing is copied while the export is
    another version than your list or recipe is frozen to.

    \b
      fourier sync m8_tracker /Volumes/M8
      fourier sync squid_salmple /Volumes/SQUID
    """
    s = _Sync(device_id, volume, render_dir, delete, dry_run, force, overwrite_changed, preview)
    _open_render(s)
    _check_render(s)
    _guard_card(s)
    if no_sets:
        s.again += " --no-sets"
    parts = [s, *([] if no_sets else _sets(s))]
    for p in parts:                         # every stop comes before anything is copied
        _plan(p)
    bad = False
    for p in parts:
        console.print(f"Copying {p.render_dir} -> {p.dest}{' (dry run)' if dry_run else ''} ...",
                      markup=False, highlight=False, soft_wrap=True)
        if dry_run:
            _show_dry_run(p)
            continue
        _record_before_copying(p)
        _copy_and_delete(p)
        _sweep(p)
        msg, short = _count_audio(p)
        from ..syncplan import record_sync
        record_sync(p.plan, done=True)      # what the card folder now holds of Fourier's
        bad = _report(p, msg, short) or bad
    if len(parts) > 1 and any(p.plan.conflicts or p.plan.unknown or p.plan.differ for p in parts):
        console.print(f"--overwrite-changed goes for both {s.dest} and {parts[1].dest}: it would "
                      f"replace the edits you made on the device in either.", markup=False, highlight=False, soft_wrap=True)
    if bad:
        raise SystemExit(1)
    if not dry_run:
        console.print("Eject the card before removing it.")


@dataclass
class _Sync:
    """What sync's steps share: its arguments, then the device, the command that repeats it
    (again) and the render's marker; the card folder (dest) and the profile's roots there;
    the plan; and how many twins and .DS_Store files the sweep removed."""
    device_id: Any
    volume: Any
    render_dir: Any                 # the --from folder; then the render, in paths.root
    delete: Any
    dry_run: Any
    force: Any
    overwrite_changed: Any
    preview: Any
    dev: Any = None                 # set by _open_render
    out: Any = None                 # the folder render writes to, paths.root aside
    again: Any = None
    what: str = "on the card, {} in the render"     # what the counts are of
    marker: Any = None              # set by _check_render
    dest: Any = None                # set by _guard_card
    roots: Any = None
    plan: Any = None                # set by _plan
    junk: Any = 0                   # set by _sweep


def _stop(msg) -> NoReturn:
    console.print(msg, style="red", markup=False, highlight=False, soft_wrap=True)
    raise SystemExit(1)


def _open_render(s: _Sync) -> None:
    """Loads the device and finds its render (in paths.root inside the renders folder, as on
    the card), holding the home and the render; sets dev, again and render_dir."""
    from ..devices.loader import DeviceLoader
    device_id, volume, render_dir, delete = s.device_id, s.volume, s.render_dir, s.delete
    dry_run, preview = s.dry_run, s.preview
    if not dry_run:
        from ._app import hold_home
        hold_home()
    try:
        dev = DeviceLoader().load(device_id)
    except Exception as e:
        _stop(str(e))
    if dev.kit_folders:
        _stop(f"{device_id} isn't synced: its folders are packed in the maker's Samples II Manager, "
              f"then copied to the stick by hand (docs/usage.md, \"Samples II kits\").")
    again = " ".join(shlex.quote(x) for x in ["fourier", "sync", device_id, volume]
                     + (["--from", render_dir] if render_dir else []) + (["--delete"] if delete else [])
                     + (["--preview"] if preview else []))
    # where render put it: paths.root inside the renders folder, as on the card
    s.out = render_dir or _renders_dir(device_id)
    render_dir = str(dev.render_folder(s.out))
    if not dry_run:                 # the render it reads and the lock it may settle; the card below
        from ..packs.device_lock import lock_path
        from ..packs.squid_scenes import lock_path as scenes_path
        hold_home(reads=(render_dir,), outputs=(lock_path(device_id), scenes_path(device_id)))
    s.dev, s.again, s.render_dir = dev, again, render_dir


def _check_render(s: _Sync) -> None:
    """Stops unless the render is a finished one for this device, after putting a render
    that stopped between its renames in place and saving the locks a release render left
    unsaved; sets marker."""
    from ..packs.render import read_render_marker, recover_render, render_problem
    device_id, render_dir, delete, dry_run, dev = s.device_id, s.render_dir, s.delete, s.dry_run, s.dev
    # a render stopped between its two renames: put the finished or the previous one in place
    note = recover_render(render_dir, act=not dry_run)
    if note and dry_run:
        _stop(f"{note.replace(' goes', ' would go')} Run the sync without --dry-run (it does "
              f"that first), or `{_render_hint(dev, device_id)}`.")
    if note:
        console.print(note, markup=False, highlight=False, soft_wrap=True)
    if not os.path.exists(render_dir):
        _stop(f"no render yet: run `{_render_hint(dev, device_id)}` (it writes {render_dir})")
    problem = render_problem(render_dir)
    if problem:
        _stop(f"{problem}. Nothing was copied: run `{_render_hint(dev, device_id)}` and sync once "
              f"it finishes.")
    marker = read_render_marker(render_dir) or {}
    if marker.get("device") and marker["device"] != device_id:
        _stop(f"{render_dir} is a render for {marker['device']}. Nothing was copied: sync it with "
              f"`fourier sync {marker['device']}`, or render {device_id} with "
              f"`{_render_hint(dev, device_id)}`.")
    # a release render stopped before it saved its device lock: save it, or stop
    from ..packs.render import LockNotSaved, settle_lock
    try:
        note = settle_lock(render_dir, device_id, act=not dry_run)
    except LockNotSaved as e:
        _stop(f"{e}, and sync once it finishes. Nothing was copied.")
    from ..packs.squid_scenes import settle as settle_scenes
    for note in (note, settle_scenes(render_dir, device_id, act=not dry_run)):
        if note:
            console.print(note, markup=False, highlight=False, soft_wrap=True)
    if delete and marker.get("new_only"):
        _stop(f"{render_dir} holds only the files {marker.get('release') or 'a release'} adds (a "
              f"--new-only folder), so --delete would remove every other file Fourier put on the "
              f"card. Nothing was copied: sync it without --delete, or sync the full render with "
              f"--delete (leave out --from for the default one).")
    s.marker = marker


def _guard_card(s: _Sync) -> None:
    """Stops unless the device loads from a card and the volume is one (or --force), the card
    folder passes check_card_dest, and a preview of a device that locks its paths comes with
    --preview for --delete (warned about otherwise); then holds the card folder. Sets dest and
    roots."""
    from ..packs.render import _card_prefix
    device_id, volume, render_dir, delete = s.device_id, s.volume, s.render_dir, s.delete
    dry_run, force, preview, dev, marker = s.dry_run, s.force, s.preview, s.dev, s.marker
    if dev.load != "card-sync":
        _stop(f"{dev.name} doesn't load from a card, so there's nothing to sync: {_load_how(dev)}. "
              f"The render is in {render_dir}.")
    if not os.path.isdir(volume):
        _stop(f"{volume} isn't mounted")
    dest = os.path.join(volume, _card_prefix(dev).lstrip("/"))
    # the folders Fourier owns in the card folder (paths.roots); none: all of it
    roots = tuple(dev.roots or ())
    from ..platforms import is_volume_root, mount_points
    from ..card import check_card_dest
    from ..cardrecord import CARD_MARK, mark_dir
    from ..guards import UnsafePath
    if not (force or is_volume_root(volume) or (mark_dir(dest, roots) / CARD_MARK).exists()):
        mounted = ", ".join(str(m) for m in mount_points()) or "none found"
        _stop(f"{volume} doesn't look like a card: it isn't a mounted volume (mounted now: {mounted}) "
              f"and no earlier `fourier sync` wrote to it. Give the card's mount point, or pass "
              f"--force to sync into {dest} anyway.")
    try:
        dest = str(check_card_dest(dest, volume, render_dir, delete, device_id, roots))
    except UnsafePath as e:
        _stop(str(e))
    if dev.locks and not marker.get("release") and not preview:
        why = (f"{render_dir} is a preview of the master, with no release. Songs on the "
               f"{dev.name} load samples by path, and the next build can move a preview's paths; "
               f"a release keeps them (`{_render_hint(dev, device_id)}`).")
        if delete:
            _stop(f"{why} --delete would remove the files a song loads once a preview moved them. "
                  f"Nothing was copied: sync a release's render, or pass --preview to sync this "
                  f"one with --delete.")
        console.print(f"WARNING: {why}", style="yellow", markup=False, highlight=False,
                      soft_wrap=True)
    if not dry_run:
        from ._app import hold_home
        hold_home(outputs=(dest,))     # a second sync to this card stops
    s.dest, s.roots = dest, roots


def _sets(s: _Sync) -> list[_Sync]:
    """Your frozen sets as a sync of their own, [] when there are none to load: the export beside
    the render (set_export.beside), into Fourier-Sets beside the card folder, recorded as
    <device>-sets. Stops when the export isn't whole or current, or the card can't take it."""
    from ..card import check_card_dest, name_key
    from ..guards import UnsafePath
    from ..packs import frozen
    from ..packs import set_export as E

    def say(text):
        console.print(text, markup=False, highlight=False, soft_wrap=True)
    if s.dev.bank_sets or s.roots:              # (the Squid's sets are its banks)
        return []
    base, alone = E.beside(s.out), "Nothing was copied (--no-sets syncs the render alone)."

    def make():
        return " ".join(["`fourier sets export", shlex.quote(str(base.parent)), *(E.pins() or ["NAME/vN"]),
                         f"--for {s.device_id}`"])
    if s.marker.get("new_only"):
        if base.is_dir():
            say("A --new-only folder goes on its own: sync the full render to load your frozen sets.")
        return []
    if not s.dry_run and base.is_dir():
        from ._app import hold_home
        hold_home(reads=(str(base),))           # sets export writes it
    try:
        files, labels, notes = E.to_load(base)
    except frozen.FrozenError as e:
        _stop(f"{e}, with {make()}. {alone}")
    except OSError as e:
        _stop(f"your frozen sets can't be read: {e}. {alone}")
    if not files:
        if frozen.names():
            say(f"Your frozen sets ({', '.join(frozen.names())}) aren't in this sync: {make()} writes them to "
                f"{base}, where it looks (--no-sets hides this).")
        return []
    dest = Path(s.dest).parent / E.FOLDER
    try:
        dest = check_card_dest(dest, s.volume, str(base), False, f"{s.device_id}-sets")
    except UnsafePath as e:
        _stop(f"{e}. {alone}")
    if name_key(os.path.realpath(dest)) == name_key(os.path.realpath(s.dest)):
        _stop(f"{s.dest} is where your frozen sets go too: give {s.device_id} another card folder. {alone}")
    limit, on_card = s.dev.max_path_length, len("/" + os.path.relpath(dest, os.path.realpath(s.volume)) + "/")
    if limit and (long := [f for f in files if on_card + len(f) > limit]):
        _stop(f"{len(long)} files of {', '.join(labels)} would have a path over the {s.dev.name}'s {limit} "
              f"characters, e.g. {long[0]}. {alone}")
    for note in notes:
        console.print(note, style="yellow", markup=False, highlight=False, soft_wrap=True)
    if not s.dry_run:
        hold_home(outputs=(str(dest),))
    return [_Sync(f"{s.device_id}-sets", s.volume, str(base), False, s.dry_run, s.force, s.overwrite_changed,
                  s.preview, dev=s.dev, again=s.again, marker={"files": files}, dest=str(dest), roots=(),
                  what=f"in {E.FOLDER} on the card, {{}} in the export of {', '.join(labels)}")]


def _plan(s: _Sync) -> None:
    """What the sync copies, keeps and deletes (plan_sync), or a stop before anything is
    copied; sets plan."""
    from ..guards import UnsafePath
    from ..syncplan import plan_sync
    try:
        s.plan = plan_sync(s.device_id, s.render_dir, s.marker["files"], s.dest, s.volume,
                           delete=s.delete, overwrite_changed=s.overwrite_changed,
                           protected=s.marker.get("missing") or (),
                           log=lambda m: console.print(m, markup=False, highlight=False, soft_wrap=True),
                           roots=s.roots, bank_sets=s.dev.bank_sets)
    except UnsafePath as e:
        _stop(f"{e}. Nothing was copied.")
    # a file of yours where the copy needs a folder
    dirs = {s.dest, *(os.path.join(s.dest, d) for r in s.plan.copy
                      for d in map(str, Path(s.plan.card_names.get(r, r)).parents) if d != ".")}
    if f := next((d for d in sorted(dirs) if os.path.lexists(d) and not os.path.isdir(d)), None):
        _stop(f"{f} is a file, and the sync needs a folder there: move it. Nothing was copied.")
    if f := next((f for r in s.plan.copy if os.path.isdir(f := os.path.join(s.dest, s.plan.card_names.get(r, r)))), None):
        _stop(f"{f} is a folder, and the sync has a file of that name: move it. Nothing was copied.")


def _show_dry_run(s: _Sync) -> None:
    """--dry-run: the files the sync would copy and delete, the folders that leaves empty,
    and the files it would leave on the card."""
    from ..syncplan import empty_folders_left
    plan, dest, roots = s.plan, s.dest, s.roots
    lines = [f">f {r}" for r in plan.copy] + [f"*deleting {r}" for r in plan.delete]
    if s.delete or plan.delete:       # the folders the real run removes once they're empty
        lines += [f"*deleting {d}/" for d in empty_folders_left(
            dest, plan.delete + plan.gone, roots, removable=plan.removable, dry=True,
            swept=plan.junk())]
    console.print("\n".join(lines)[-2000:] or "nothing to copy", markup=False, highlight=False)
    _sync_report(plan, s.again, dry_run=True)


def _record_before_copying(s: _Sync) -> None:
    """Records the sync on the card before anything is copied (record_sync)."""
    from ..syncplan import record_sync
    os.makedirs(s.dest, exist_ok=True)
    # recorded before copying: a copy that stops half way leaves every file Fourier wrote
    # known, and each one as it was or as rendered
    record_sync(s.plan)
    from ._app import stop_note
    stop_note(f"Some files are on the card and some aren't yet: run the same `fourier sync "
              f"{s.dev.device_id}` again to finish before you eject it.")


def _copy_and_delete(s: _Sync) -> None:
    """Copies the render's files onto the card, each through a temporary file and never
    outside the card folder, then deletes the plan's; a copy that fails stops the sync."""
    from ..card import CARD_TMP, remove_card_file
    from ..guards import UnsafePath
    from ..platforms import copy_file_whole
    plan, dest, render_dir = s.plan, s.dest, s.render_dir
    try:
        for rel in plan.copy:
            copy_file_whole(os.path.join(render_dir, rel),     # over the card's spelling of it
                            os.path.join(dest, plan.card_names.get(rel, rel)), CARD_TMP,
                            dest)                           # never outside the card folder
        for rel in plan.delete:         # (one already gone is done)
            remove_card_file(os.path.join(dest, rel))
    except UnsafePath as e:
        _stop(str(e))
    except OSError as e:
        from ._app import say_unwritable
        if say_unwritable(f"fourier sync {s.dev.device_id}", e):
            raise SystemExit(1) from None
        _stop(f"copy failed: {e}. Some files are on the card and some aren't: once that's fixed, run "
              f"`{s.again}` again to finish.")


def _sweep(s: _Sync) -> None:
    """Removes the twins, .DS_Store files and stopped copies of Fourier's (plan.junk), and the
    folders this delete, or one that stopped, left empty; sets junk."""
    from ..card import remove_card_file
    from ..syncplan import empty_folders_left
    plan, dest = s.plan, s.dest
    junk = 0
    for rel in plan.junk():             # Fourier's folders, banks and sets, and their twins
        junk += remove_card_file(os.path.join(dest, rel))
    if s.delete or plan.delete:   # the folders this delete, or one that stopped, left empty
        empty_folders_left(dest, plan.delete + plan.gone, s.roots, removable=plan.removable)
    s.junk = junk


def _is_audio(f) -> bool:
    return f.lower().endswith((".wav", ".aif", ".aiff")) and not f.startswith(".")


def _count_audio(s: _Sync) -> tuple[str, bool]:
    """The line that counts the audio files on the card and in the render, and whether the
    card is short of them: fewer than the render has, or, with --delete, more than it has
    besides the ones the sync kept."""
    plan = s.plan
    n_src = sum(1 for r in plan.rendered if _is_audio(os.path.basename(r)))
    n_dst = sum(1 for r in plan.scope_files() if _is_audio(os.path.basename(r)))
    left = sum(1 for r in plan.kept_extra + plan.locked + plan.differ
               if r not in plan.rendered and _is_audio(os.path.basename(r)))
    msg = f"{n_dst} audio files {s.what.format(n_src)}" + _card_extras(plan, _is_audio) \
        + (f"; removed {s.junk} '._' / .DS_Store files" if s.junk else "")
    return msg, n_dst < n_src or (s.delete and n_dst != n_src + left)


def _report(s: _Sync, msg: str, short: bool) -> bool:
    """Says what the sync did and what it left on the card. True when the card is short of
    the render's files or doesn't hold what the render has (_sync_report)."""
    plan = s.plan
    console.print(plan.summary(), markup=False, highlight=False)
    if short:
        console.print(f"[red]{msg}[/red]")
        return True
    if not (plan.kept or plan.conflicts or plan.unknown or plan.differ or plan.kept_extra or plan.locked
            or plan.foreign_sets or plan.user_banks or plan.saved_banks):
        console.print(f"[green]{msg}[/green].")
        return False
    console.print(f"[green]{msg}[/green].")
    return _sync_report(plan, s.again)

def _card_extras(plan, is_audio) -> str:
    """Why the card holds more audio files than the render: those the render doesn't have,
    by whose they are ("" when there are none)."""
    from ..card import name_key
    have = {name_key(k) for k in plan.rendered}
    extra = [r for r in plan.scope_files() if is_audio(r.rsplit("/", 1)[-1]) and name_key(r) not in have]
    if not extra:
        return ""
    known = {plan.key(k) for k in plan.known}       # the records' spellings, as the card compares
    ours = sum(1 for r in extra if plan.key(r) in known)
    why = [f"{n} {what}" for n, what in ((ours, "an earlier sync wrote"),
                                        (len(extra) - ours, "that " + ("isn't" if len(extra) - ours == 1
                                                                       else "aren't") + " Fourier's")) if n]
    return f" ({len(extra)} the render doesn't have: {', '.join(why)})"


def _sync_report(plan, again: str, dry_run: bool = False) -> bool:
    """The files a sync left as they were on the card, and why (again: the sync command, to
    repeat with --overwrite-changed); True when the card doesn't hold what the render has (a
    file changed in both, one no sync recorded writing, or one that differs from a format 2
    record)."""
    def say(paths, text, style):
        if paths:
            eg = ", ".join(paths[:5]) + (" ..." if len(paths) > 5 else "")
            console.print(f"{len(paths)} file(s) {text}: {eg}", style=style, markup=False,
                          highlight=False, soft_wrap=True)
    keep = "would keep" if dry_run else "kept"
    say(plan.kept, f"changed on the card since the last sync (the device saves edits and slice "
                   f"points in the file), {keep} as they are", "yellow")
    say(plan.conflicts, f"changed on the card since the last sync, and in the render too: {keep} "
                        f"the card's. `--overwrite-changed` replaces them with the render's", "red")
    say(plan.unknown, f"on the card differ from the render, and no sync recorded writing them (an "
                      f"older version of Fourier, or your own): {keep}. If they're Fourier's, "
                      f"`--overwrite-changed` replaces them with the render's", "red")
    say(plan.kept_extra, f"the render no longer has {'would stay' if dry_run else 'stayed'} on "
                         f"the card: they changed there since a sync wrote them, differ from what an "
                         f"older Fourier recorded, or no sync recorded their contents. "
                         f"Delete them from the card yourself if you don't need them", "yellow")
    say(plan.locked, f"locked on the device but missing from this render: {keep} on the card",
        "yellow")
    if plan.foreign_sets:
        from ..packs.squid import where_to_edit
    for d in plan.foreign_sets:
        console.print(f"{d}: on the stick, and this card's sync record doesn't list it, so "
                      f"Fourier can't tell who made it: left as it is, without this render's banks "
                      f"for it. If it's yours, give the template another set in "
                      f"{where_to_edit()} and render again; if it's an earlier "
                      f"Fourier's, move it off the stick and sync again", style="yellow",
                      markup=False, highlight=False, soft_wrap=True)
    for b in plan.saved_banks:
        console.print(f"{b}: saved on the module; {keep} as it is", style="yellow", markup=False,
                      highlight=False, soft_wrap=True)
    for b in plan.user_banks:
        console.print(f"{b}: made on the module; {keep} as it is", style="yellow", markup=False,
                      highlight=False, soft_wrap=True)
    if plan.saved_banks or plan.user_banks:
        console.print("A sync never writes into such a bank. To get Fourier's back, move the bank "
                      "folder out of its set (or rename the set) and sync again.", markup=False,
                      highlight=False, soft_wrap=True)
    if plan.differ:
        eg = ", ".join(plan.differ[:5]) + (" ..." if len(plan.differ) > 5 else "")
        console.print(f"{len(plan.differ)} files differ from what an older Fourier recorded ({eg}): "
                      f"an older sync may have left old audio there, or you edited them on the "
                      f"device. `{again} --overwrite-changed` replaces them with the render's "
                      f"audio; without it they stay as they are.", style="red", markup=False,
                      highlight=False, soft_wrap=True)
    return bool(plan.conflicts or plan.unknown or plan.differ)


def _render_hint(dev, device_id) -> str:
    """The render a sync message points to: for a device that locks its paths, a release (the
    latest one, else v1), since its songs load samples by path and only a release keeps them."""
    if not dev.locks:
        return f"fourier render {device_id}"
    from ..places import releases_root
    try:
        latest = Path(releases_root(), "LATEST.txt").read_text().strip()
    except OSError:
        latest = ""
    return f"fourier render {device_id} --release {latest or 'v1'}"


def _load_how(dev) -> str:
    """How a device that isn't synced from a card gets its samples (its profile's load)."""
    if dev.load == "transfer":
        app = "Elektron Transfer" if dev.name.startswith("Elektron") else "its maker's transfer app"
        return (f"it loads with {app}, which never overwrites a file of the same name: drag the "
                f"render's category folders into it")
    return "copy the render's category folders into a project or onto the device yourself"


def need_master(master_dir) -> str:
    """master_dir (default: the master), or a plain stop when nothing is built there yet."""
    master_dir = master_dir or _master_dir()
    if not os.path.isfile(os.path.join(master_dir, "manifest.json")):
        console.print(f"Nothing built yet at {master_dir}: `fourier build` makes the master.",
                      style="red", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1)
    return master_dir


def _device_preview(device_id, master_dir, out_dir=None) -> None:
    """render --dry-run: what rendering master_dir would do to the paths already on the
    device (its path lock, as the render would find it once it settled the render folder's
    pending lock); exits 1 when one would lose or change its audio."""
    from ..packs.render import device_plan, lock_to_render_with
    master_dir = need_master(master_dir)
    try:
        device = DeviceLoader().load(device_id)
    except Exception as e:
        console.print(str(e), style="red", markup=False, highlight=False)
        raise SystemExit(1) from None
    say = lambda m: console.print(m, markup=False, highlight=False, soft_wrap=True)  # noqa: E731
    lock = lock_to_render_with(device, out_dir or _renders_dir(device_id), log=say)
    r = device_plan(master_dir, device, lock, log=say)
    if device.bank_sets:                # the Squid's scenes lock and what it would keep
        from ..packs.squid_scenes import preview
        preview(master_dir, device, device.render_folder(out_dir or _renders_dir(device_id)),
                log=say)
    if not r["safe"]:
        raise SystemExit(1)


def _check_paths(device_id, master_dir, card_dir, out_dir=None, show=10):
    """render --check: the rendered paths against the device's path-length limit (e.g. the
    M8: under 128 characters)."""
    from ..packs.render import _assignment, card_paths, lock_to_render_with, shortened_note

    device = DeviceLoader().load(device_id)
    if card_dir is not None:
        device.card_dir = card_dir
    limit = device.max_path_length
    if not limit:
        console.print(f"{device.name} has no path-length limit in its profile.")
        return
    master_dir = need_master(master_dir)
    lock = lock_to_render_with(device, out_dir or _renders_dir(device_id), log=lambda m: None)
    got = _assignment(master_dir, device, lock)       # what the render names them
    paths = card_paths(master_dir, device, lock, assignment=got)
    bad = sorted(((p, len(p)) for p in paths if len(p) > limit), key=lambda x: -x[1])
    longest = max((len(p) for p in paths), default=0)
    console.print(f"{device.name}: {len(paths)} files under {device.card_dir or '/'}; "
                  f"limit {limit} chars; longest {longest}; over the limit: {len(bad)}", highlight=False)
    note = shortened_note(device, got[1].shortened)
    if note:
        console.print(note, markup=False, highlight=False, soft_wrap=True)
    for path, n in bad[:show]:
        console.print(f"  {n:4d}  {path}", markup=False, highlight=False)
    if bad:
        raise SystemExit(1)


def _release_staging(reldir, create: bool = True):
    """Where a release is copied and checked before it appears. Outside a cloud-synced
    folder (iCloud Drive, Dropbox, OneDrive, ...; platforms.cloud_synced) when the releases
    live in one, on the same volume so it moves in with one rename: a folder filled and
    renamed inside a synced folder can be renamed back by the sync client, which can also leave
    empty "vN 2" copies behind. create=False only looks (a staging folder not made yet is
    reldir's)."""
    from ..platforms import cloud_synced
    if not cloud_synced(reldir):
        return reldir
    from fourier.paths import home_path
    st = os.environ.get("FOURIER_STAGING_DIR") or str(home_path("staging"))
    if create:
        os.makedirs(st, exist_ok=True)
    try:
        return st if os.stat(st).st_dev == os.stat(reldir).st_dev else reldir
    except OSError:
        return reldir


PUBLISH_MARK = ".fourier-publish"     # in v<N>.partial while publish fills it


def _own_partial(path) -> bool:
    """A v<N>.partial folder this version's publish made (it marks one before copying)."""
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, PUBLISH_MARK))


def _partial_manifest(path) -> dict | None:
    """The manifest in a v<N>.partial folder, or None."""
    from ..packs import manifests
    try:
        doc = manifests.read(os.path.join(path, "manifest.json"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _remove_own_partials(*dirs) -> None:
    """Remove the v<N>.partial copies a publish that stopped left in dirs (only marked ones)."""
    for d in dict.fromkeys(dirs):
        for name in sorted(os.listdir(d)) if os.path.isdir(d) else ():
            p = os.path.join(d, name)
            if re.fullmatch(r"v\d+\.partial", name) and _own_partial(p):
                shutil.rmtree(p)
                console.print(f"removed {p}, left by a publish that stopped", markup=False,
                              highlight=False, soft_wrap=True)


def _release_problems(reldir, behind=True):
    """What's wrong with a releases folder: leftover .partial copies, a sync
    client's duplicate folders ("vN 2"), LATEST naming a missing release or (behind) one older
    than the newest, and device locks whose files come from a missing release (they serve
    locked audio from it)."""
    out = []
    if not os.path.isdir(reldir):
        return out
    names = os.listdir(reldir)
    have = {d for d in names if re.fullmatch(r"v\d+", d) and os.path.isdir(os.path.join(reldir, d))}
    places = [(reldir, names)]
    staging = _release_staging(reldir, create=False)      # outside a cloud-synced publish root
    if staging != reldir and os.path.isdir(staging):
        places.append((staging, os.listdir(staging)))
    for where, ds in places:
        for d in sorted(ds):
            p, v = os.path.join(where, d), d.split(".")[0]
            # where vN goes: named as is in the releases folder, by its path from staging
            to_v = v if where == reldir else os.path.join(reldir, v)
            if re.fullmatch(r"v\d+\.partial", d):
                if _own_partial(p):
                    out.append(f"leftover copy: {p if where != reldir else d} (a publish that "
                               f"stopped; the next publish removes it)")
                elif v in have:
                    out.append(f"leftover copy: {d} ({v} is in place, so delete {p})")
                elif "release" in (_partial_manifest(p) or {}):
                    out.append(f"leftover copy: {p if where != reldir else d} (the whole release "
                               f"{v}, which a publish stopped before putting in place or a sync "
                               f"client renamed back: rename it to {to_v})")
                else:
                    out.append(f"leftover copy: {d} (a publish that stopped before it finished; "
                               f"nothing uses it: delete {p}, then publish again)")
    out += [f"sync duplicate: {d!r}" for d in names if re.fullmatch(r"v\d+ \d+", d)]
    lp = os.path.join(reldir, "LATEST.txt")
    if os.path.exists(lp):
        latest = open(lp).read().strip()
        if latest and latest not in have:
            out.append(f"LATEST.txt says {latest}, which isn't there")
        newest = max(have, key=lambda v: int(v[1:]), default=None)
        if behind and not latest and newest:
            out.append(f"LATEST.txt is empty, and {newest} is the newest release: put {newest} in {lp}")
        if behind and latest in have and newest and int(newest[1:]) > int(latest[1:]):
            out.append(f"LATEST.txt says {latest}, but {newest} is the newest release (a publish "
                       f"stopped before writing it): put {newest} in {lp}")
    from ..places import lock_dir
    locks = lock_dir()
    for lk in sorted(locks.glob("*.lock.json")) if locks.exists() else []:
        try:
            rels = {e.get("release") for e in json.loads(lk.read_text()).get("files", {}).values()}
        except Exception:
            continue
        for r in sorted(x for x in rels if x and x not in have):
            out.append(f"{lk.name.split('.')[0]} lock serves files from {r}, which isn't there")
    return out


@main.command("publish", short_help="Cut an immutable release from the master.")
@click.option("--from", "src", default=None,
              help="Master dir (default: $FOURIER_CURATED_DIR, else [output] master, else "
                   "~/Music/FourierCurated)")
@click.option("--to", "root", default=None, help="Publish root (default: [output] publish, else ~/Music/Fourier)")
@click.option("--notes", default="", help="Release notes, kept in the release's manifest.json")
@click.option("--dry-run", is_flag=True, default=False,
              help="Preview what the release would change against the last one (or --base); copy "
                   "nothing. Exits non-zero only when it can't make the plan")
@click.option("--base", default=None,
              help="With --dry-run: the release to compare with (default: the latest)")
def publish(src, root, notes, dry_run, base):
    """Cut an immutable release from the master (releases/v<N> under the publish root).

    Your working draft is the master ([output] master, ~/Music/FourierCurated by default):
    rebuild and iterate there freely; nothing touches the releases until you publish.
    Publishing verifies the master, then copies it to <publish root>/releases/v<N>, the next
    number, immutable, for transfer to hardware. It never
    overwrites a release, and never publishes a master that fails verify.

    \b
      fourier publish --dry-run          # what the release would change, against the last one
      fourier publish --notes "first set"
    """
    src = (src or _master_dir()).rstrip("/")
    root = (root or _publish_root()).rstrip("/")
    if not os.path.isdir(src):
        console.print(f"No master yet at {src}: `fourier build` makes it, then publish saves it "
                      "as a release.", style="red", markup=False, highlight=False)
        raise SystemExit(1)
    from ..guards import UnsafePath, check_output_place, published_releases
    try:
        check_output_place(root, "the publish root", "publish", masters=(src,))
        published_releases()        # the record this release joins, read before anything is copied
    except UnsafePath as err:
        console.print(str(err), style="red", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1) from None
    if not dry_run:
        from ._app import hold_home
        hold_home(reads=(src,), outputs=(root,))
    _stop_on_pending_swap(src)
    reldir = os.path.join(root, "releases")
    if not dry_run:                 # a dry run writes nothing, folders included
        os.makedirs(reldir, exist_ok=True)
        _remove_own_partials(reldir, _release_staging(reldir))
    probs = _release_problems(reldir)
    if probs:
        console.print("the releases folder needs fixing first: " + "; ".join(probs)
                      + " (fourier releases)", style="red", markup=False, highlight=False,
                      soft_wrap=True)
        raise SystemExit(1)
    existing = sorted((d for d in (os.listdir(reldir) if os.path.isdir(reldir) else ())
                       if re.fullmatch(r"v\d+", d) and os.path.isdir(os.path.join(reldir, d))),
                      key=lambda d: int(d[1:]))
    latest = existing[-1] if existing else None
    n = int(latest[1:]) + 1 if latest else 1
    target = os.path.join(reldir, f"v{n}")
    if os.path.lexists(target):            # releases are never overwritten
        console.print(f"{target} is in the way of release v{n}: move it aside, then publish again",
                      style="red", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1)
    from ._app import answers_in
    answers_in()
    console.print("Verifying the master before cutting a release ...")
    if not _run_verify(src, quiet=True):
        console.print("[red]not publishing:[/red] fix the FAILs above (`fourier why \"<name>\"` "
                      "for a file one names), then publish again")
        raise SystemExit(1)
    from ..platforms import copy_tree
    # copy into v<N>.partial, check every file against the manifest, then rename: an
    # interrupted publish never leaves a half-copied "immutable" release. The review queue
    # (_REVIEW) is working state, never part of a release.
    if dry_run:
        console.print(f"Would publish {src} as {target} (dry run: nothing written)")
        code = (copy_tree(src, target, exclude_top=("_REVIEW",), dry_run=True)[0]
                if os.path.isdir(reldir) else 0)        # rsync can't dry-run into a missing folder
        planned = _release_preview(base or latest, src, reldir)
        raise SystemExit(0 if code == 0 and planned else 1)
    staging = _release_staging(reldir)
    partial = os.path.join(staging, f"v{n}.partial")
    if os.path.exists(partial):
        shutil.rmtree(partial)
    console.print(f"Cutting RELEASE {src} -> {target} ...")
    from ._app import stop_note
    stop_note("Nothing was published: `fourier publish` starts again.")
    os.makedirs(partial)
    open(os.path.join(partial, PUBLISH_MARK), "w").write(f"v{n}\n")    # this copy is publish's
    try:
        code, lines = copy_tree(src, partial, exclude_top=("_REVIEW",))
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    if code != 0:
        shutil.rmtree(partial, ignore_errors=True)
        need = sum(os.path.getsize(os.path.join(d_, f)) for d_, _d, fs in os.walk(src)
                   if os.path.relpath(d_, src).split(os.sep)[0] != "_REVIEW" for f in fs)
        why = (lines[0] if lines else "")
        console.print(f"copy failed: {why[:300]}{' ...' if len(why) > 300 else ''}", style="red",
                      markup=False, highlight=False, soft_wrap=True)
        console.print(f"A release needs about {need / 2**20:,.0f} MB free in {staging}. Nothing was "
                      f"published.", style="red", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1)
    from ..packs import manifests
    man = manifests.read(os.path.join(partial, "manifest.json"))
    bad = []
    for sect in ("categories", "sets"):
        for c, cd in (man.get(sect) or {}).items():
            for e in cd.get("entries", []):
                p = os.path.join(partial, c, e["out"])
                if not os.path.isfile(p) or (e.get("out_md5") and
                                              hashlib.md5(open(p, "rb").read()).hexdigest() != e["out_md5"]):
                    bad.append(f"{c}/{e['out']}")
    if bad:
        console.print(f"[red]the copy doesn't match the manifest ({len(bad)} files, e.g. {bad[0]}); "
                      f"left at {partial}[/red]")
        raise SystemExit(1)
    # the release's manifest says it's one, wherever it's moved or published (--to): no build
    # or sync ever writes into it (fourier/guards.py)
    _mp = os.path.join(partial, "manifest.json")
    manifests.write(_mp, dict(man, release=f"v{n}", **({"notes": notes} if notes else {})))
    # recorded before it's put in place, so a release in place is always a guarded one
    from ..guards import record_release_path
    try:
        record_release_path(target, f"v{n}")
    except UnsafePath as err:
        console.print(f"v{n} wasn't put in place: {err}. Its copy stays in {partial}, which the "
                      f"next publish replaces.", style="red", markup=False, highlight=False,
                      soft_wrap=True)
        raise SystemExit(1) from None
    os.remove(os.path.join(partial, PUBLISH_MARK))
    os.rename(partial, target)
    stop_note(None)
    # the release must be there, whole, under its name (a sync can rename it back)
    want = sum(len(f) for d_, _d, f in os.walk(src)
               if os.path.relpath(d_, src).split(os.sep)[0] != "_REVIEW")
    got = sum(len(f) for _, _, f in os.walk(target)) if os.path.isdir(target) else 0
    if got != want or _release_problems(reldir, behind=False):     # LATEST is written next
        console.print(f"[red]v{n} isn't in place after publishing[/red] ({got} of {want} files; "
                      f"{'; '.join(_release_problems(reldir, behind=False)) or 'folder missing'})")
        raise SystemExit(1)
    _write_latest(reldir, f"v{n}")
    from ..packs.releases import describe_counts, manifest_counts
    cnt = sum(len(f) for _, _, f in os.walk(target))
    console.print(f"[green]Released[/green] v{n}: {describe_counts(manifest_counts(man))}; {cnt:,} files "
                  f"in all with the manifest and notes. In {target}", highlight=False)
    console.print(f"LATEST -> v{n}. Immutable; transfer to hardware. "
                  f"Working draft stays local at {src}.")


def _write_latest(reldir, v: str, tries: int = 4, wait_s: float = 15.0) -> None:
    """LATEST.txt naming v, once the release is in place: a cloud-synced folder can time out
    (Errno 60), so it tries again a few times, then says how to finish by hand."""
    import time
    lp = os.path.join(reldir, "LATEST.txt")
    why = "it read back wrong"
    tmp = lp + ".writing"
    for i in range(tries):
        try:                        # a whole file or none: a failed write leaves the old LATEST
            with open(tmp, "w") as f:
                f.write(f"{v}\n")
            os.replace(tmp, lp)
            with open(lp) as f:
                if f.read().strip() == v:
                    return
        except OSError as e:
            why = str(e)
        if i < tries - 1:
            time.sleep(wait_s)
    console.print(f"{v} is in place, but LATEST.txt couldn't be written ({why}): put {v} in {lp}, "
                  f"then run fourier releases", style="red", markup=False, highlight=False,
                  soft_wrap=True)
    raise SystemExit(1)


def _release_preview(base, master_dir, reldir) -> bool:
    """publish --dry-run: the master against the base release in reldir (added, moved,
    changed, removed). True when it showed the plan, moves and removals included: what a
    device keeps is render DEVICE --release vN --dry-run's check."""
    if not base:
        console.print("No release yet: this would be the first.", highlight=False)
        return True
    from ..packs.releases import plan
    r = plan(base, master_dir, log=lambda m: console.print(m, markup=False, highlight=False), root=reldir)
    return r is not None              # None: no such base release


@main.command("releases", short_help="List the releases on disk and which is LATEST.")
@click.option("--to", "root", default=None,
              help="Publish root (default: [output] publish, else ~/Music/Fourier)")
def releases(root):
    """The releases on disk and which is LATEST, and any problem with the releases folder."""
    _list_releases(root)


def _list_releases(root):
    """The releases under the publish root and which is LATEST."""
    root = (root or _publish_root()).rstrip("/")
    reldir = os.path.join(root, "releases")
    if not os.path.isdir(reldir):
        console.print("[yellow]no releases yet[/yellow] (fourier publish)"); return
    for p_ in _release_problems(reldir):
        console.print(f"  problem: {p_}", style="red", markup=False, highlight=False, soft_wrap=True)
    latest = None
    lp = os.path.join(reldir, "LATEST.txt")
    if os.path.exists(lp):
        latest = open(lp).read().strip()
    vs = sorted((d for d in os.listdir(reldir)
                 if re.fullmatch(r"v\d+", d) and os.path.isdir(os.path.join(reldir, d))),
                key=lambda d: int(d[1:]))
    if not vs:
        console.print("[yellow]no releases yet[/yellow] (fourier publish)"); return
    from ..packs.releases import describe_counts, manifest_counts
    older = _notes_in_db()
    for v in vs:
        mp = os.path.join(reldir, v, "manifest.json"); meta = ""
        try:
            if os.path.exists(mp):
                from ..packs import manifests
                d = manifests.read(mp)
                stamp = ", ".join(str(x) for x in (str(d.get("generated") or "")[:10],
                                                   (d.get("git_sha") and f"code {d['git_sha']}")
                                                   or (d.get("fourier_version")
                                                       and f"version {d['fourier_version']}")) if x)
                notes = d.get("notes") or older.get(v)
                meta = (f"  {describe_counts(manifest_counts(d))}" + (f"; {stamp}" if stamp else "")
                        + (f"; {notes}" if notes else ""))
        except Exception:
            pass
        console.print(f"  {v}{' *LATEST' if v == latest else ''}{meta}", highlight=False)


def _notes_in_db() -> dict:
    """Notes of releases published before notes moved into manifest.json (#185). Those stayed
    in the database's old release table; releases never change, so they're read from there.
    One read-only query, {} when there's no such table. Publish and import filled in
    "released", "from manifest" or "legacy scan (no source map)" when they had no notes, which
    says nothing."""
    from ..db.session import peek
    try:
        got = peek("SELECT json_group_object(version, notes) FROM release WHERE notes <> ''")
        return {v: n for v, n in json.loads(got or "{}").items()
                if n not in ("released", "from manifest", "legacy scan (no source map)")}
    except Exception:
        return {}
