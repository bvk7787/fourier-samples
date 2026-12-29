"""fourier build, why, diff and verify, and fourier tools audit: the master."""
from __future__ import annotations

import filecmp
import glob
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click

from ..db.session import session_scope
from rich import box
from rich.console import JustifyMethod
from rich.table import Table

from ._app import answers_in, console, main, say_plain, tools
from ..places import master_dir as _master_dir
from ..guards import CloudOnlySources, rmtree_own, unwritable

# ---------------------------------------------------------------------------
# fourier build: scan, analyze, curate CATEGORY/family/file trees, verify
# ---------------------------------------------------------------------------
# the stages a build prints a header for (ctx.meta)
STAGES_KEY = "fourier.build_stages"
DEFAULT_JOBS = 1                       # `fourier build`'s -j
QUIET_KEY = "fourier.build_quiet"     # a quiet build's capture (cli/quiet.py), started at Build


@main.command("build", short_help="Scan and analyze what's new, build the master and verify it.")
@click.argument("category", required=False)
@click.option("--out", "out_dir", default=None,
              help="Output root (default: the master, $FOURIER_CURATED_DIR or [output] master)")
@click.option("--all", "do_all", is_flag=True, default=False,
              help="Build every category (what `fourier build` does when no CATEGORY is given)")
@click.option("--rebuild-index", is_flag=True, default=False,
              help="Rebuild the CLAP index from the DB first if it is stale")
@click.option("--jobs", "-j", default=DEFAULT_JOBS, show_default=True, type=int,
              help="Parallel category workers for --all (process pool; per-category output is identical "
                   "to serial); the analysis runs one worker per CPU, more with a larger -j (up to each "
                   "step's cap)")
@click.option("--resume", is_flag=True, default=False,
              help="--all: keep the categories an unfinished build already made, if nothing changed")
@click.option("--dry-run", is_flag=True, default=False,
              help="Print files and disk space per category (every category unless one is given), "
                   "and what size = auto does; write nothing")
@click.option("--no-scan", is_flag=True, default=False,
              help="Skip the scan and the analysis: build from the database as it is")
@click.option("--verbose/--quiet", "verbose", default=None,
              help="Everything the Build and Verify stages say (default: on when the output isn't "
                   "a terminal); --quiet: a summary, with the rest in a log file")
@click.pass_context
def build(ctx, category, out_dir, do_all, rebuild_index,
          jobs, resume=False, dry_run=False, no_scan=False, verbose=None):
    """Build the master, one step after another: scan the library for new and changed files
    (Sononym's analysis, which is required, and Live's tags when they're there), analyze
    what's new, curate the CATEGORY/family/file folders and verify them. A whole build (no
    CATEGORY, or --all) replaces the master only when every category built and verify passed.

    Curating clusters each category's CLAP embeddings into families, names each family from
    what its sounds share, picks the samples that represent it best, and exports WAV. On a
    terminal the Build and Verify stages show a summary and keep the rest in a log
    (<home>/logs); --verbose prints it all.

    \b
      fourier build                     # everything (as --all); the first run analyzes the library
      fourier build -j 6                # the same, six categories at a time
      fourier build --dry-run           # files, disk space and time per category; writes nothing
      fourier build KICKS --out /tmp/k  # one category, into a scratch folder
      fourier build --all --no-scan     # from the database as it is (no scan, no analysis)
    """
    kw = {k: v for k, v in locals().items() if k not in ("ctx", "verbose")}
    from .quiet import Quiet, wants_quiet
    if verbose is None and ctx.find_root().params.get("verbose"):
        verbose = True                  # `fourier -v build`: the debug log is wanted on screen
    if dry_run or not wants_quiet(verbose):
        return _build(ctx, **kw)
    q = Quiet()
    ctx.meta[QUIET_KEY] = q
    ok = False
    try:
        _build(ctx, **kw)
        ok = True
    except SystemExit as e:
        ok = e.code in (0, None)
        raise
    finally:
        started = q.started
        q.stop()
        if started:
            for line in (q.summary() if ok else q.failure()):
                console.print(line, markup=False, highlight=False, soft_wrap=True)


def _build(ctx, category, out_dir, do_all, rebuild_index,
           jobs, resume=False, dry_run=False, no_scan=False):
    """`fourier build` itself (build() decides whether its Build and Verify stages print
    everything or a summary, QUIET_KEY). It resolves the master and the categories, then
    runs the steps below in order, each on the _Build the ones before it left."""
    if dry_run:                     # reads only: no resolved config left in the home either
        from ._app import read_only_config
        read_only_config(ctx)
    else:
        from ..demo import active as _demo_active
        if not no_scan and _demo_active() is None:
            from .ingest import require_sononym
            require_sononym(ctx)    # the scan reads Sononym's database: stop before anything
    from ..packs.curate import build_taxonomy
    from ..packs.curate_config import CATEGORIES

    from ..packs.ratings import live_master_dir
    out_dir = out_dir or live_master_dir() or _master_dir()
    if not dry_run:
        from ._app import hold_home
        hold_home(ctx, outputs=(out_dir,))      # before _check_build_target finishes a swap
        out_dir = _check_build_target(out_dir)
    # no category builds them all (as --all does); a dry run too
    if not category and not dry_run:
        do_all = True
    if do_all or (dry_run and not category):
        from ..packs.curate_config import CATEGORIES_OFF
        cats = [c for c in CATEGORIES if c not in CATEGORIES_OFF]      # the categories knob
    elif category and category.upper() in CATEGORIES:
        cats = [category.upper()]
    else:
        console.print(f"[red]Give a known category or --all. Known: {', '.join(CATEGORIES)}[/red]")
        raise SystemExit(1)
    if dry_run:
        from ..db.session import read_only
        read_only()                  # the database too (unless it's new, or its schema is behind)
        _dry_run(cats)
        return
    b = _Build(ctx, out_dir, cats, rebuild_index, jobs, resume)
    from ._app import stop_note
    stop_note(f"Nothing in {out_dir} changed.")      # until curation says more
    _check_library(b, do_all)
    _scan_library(b, no_scan)
    _start_build(b)
    _harvest_ratings(b)
    if do_all:
        # a whole build goes into <out>.next and replaces the master only when every
        # category built and verify passes; the old master is kept as <out>.prev
        _curate_next(b)
        _verify_next(b)
        _swap_next(b)
        return
    _build_single(b, build_taxonomy)


@dataclass
class _Build:
    """What _build's steps share: the master the build replaces (out_dir), the categories and
    the options; then, for a whole build, <out>.next, its progress and what it built."""
    ctx: Any
    out_dir: Any
    cats: Any
    rebuild_index: Any
    jobs: Any
    resume: Any
    # set by _curate_next
    build_dir: Any = None       # <out>.next
    progress: Any = None        # the build's packs.progress.Progress
    res: Any = None             # a (category, summary, entries) for each category built
    failed: Any = None          # the categories that failed


def _check_library(b: _Build, do_all) -> None:
    """Stops before the scan without a library, on a device that leaves no room for the
    master's names, and on the library and master checks (_check_library_roots,
    _check_master_library)."""
    out_dir = b.out_dir
    # curation reads each sample's path under the library (vendor/pack/...), and verify reads
    # the master's sources the same way: without a library they disagree about every pack rule
    from ..places import PlacesError, library as _library
    try:
        _roots, _names = _library()
    except PlacesError as e:
        say_plain(f"library: {e}", style="red")
        raise SystemExit(2) from None
    if not _roots and not _names:
        console.print("No sample folder set up yet: name yours in fourier.toml, as "
                      "library = [...] (the README shows one).", style="red", markup=False,
                      highlight=False)
        raise SystemExit(2)
    # a device whose limits leave no room for the master's names (doctor FAILs it too)
    from ..knobs import device_problems
    for _d, _why in device_problems():
        console.print(f"device {_d}: {_why}.", style="red", markup=False, highlight=False, soft_wrap=True)
    if device_problems():
        raise SystemExit(2)
    if do_all and os.path.exists(out_dir.rstrip("/") + ".next"):
        _check_own(out_dir.rstrip("/") + ".next")     # before a scan that can take a while
    _check_library_roots(out_dir)
    _check_master_library(out_dir)


def _scan_library(b: _Build, no_scan) -> None:
    """Scans the library and analyzes what's new (the demo and --no-scan skip both), after
    naming the stages the build prints a header for."""
    from ._app import stop_note
    ctx, out_dir, jobs = b.ctx, b.out_dir, b.jobs
    from ..demo import active as _demo
    if not no_scan and _demo():
        no_scan = True
        console.print("The demo rebuilds from its stand-in analysis (no scan, no model): "
                      "ratings and settings you change take effect.", markup=False,
                      highlight=False, soft_wrap=True)
    ctx.meta[STAGES_KEY] = (["Build", "Verify"] if no_scan else
                            ["Scan the library", "Analyze what's new", "Build", "Verify"])
    if no_scan:                         # the scan does it first otherwise
        _stop_without_model(False)      # no analysis: only the prompts can need the model
        from .ingest import files_back
        files_back()
    else:
        stop_note(f"Nothing in {out_dir} changed. The analysis finished so far is kept: "
                  f"`fourier build` carries on from there.")
        _scan_and_analyze(ctx, out_dir, jobs)
        stop_note(f"Nothing in {out_dir} changed.")


def _start_build(b: _Build) -> None:
    """Starts the Build stage: a quiet build's log from here on, the missing-sources check,
    the providers line, and a stop on Sononym labels the taxonomy can't map."""
    ctx, out_dir, cats = b.ctx, b.out_dir, b.cats
    _stage("Build")
    _q = ctx.meta.get(QUIET_KEY)
    if _q is not None:                  # the detail from here on goes to the log
        _q.start(out_dir, len(cats))
    _check_missing_sources(out_dir)
    from ..metadata.providers import ProviderError, describe
    from ..metadata.rows import outside_note, unmapped
    try:
        with session_scope() as _s:
            say_plain(describe(_s), style="dim")
            _other = outside_note(_s)
            if _other:                  # another config's library shares this home's database
                console.print(_other + ".", style="yellow", markup=False, highlight=False, soft_wrap=True)
            _un = unmapped(_s)
    except ProviderError as e:
        say_plain(str(e), style="red")
        raise SystemExit(2) from None
    if _un:   # a label the taxonomy can't see would drop its samples from every category
        names = ", ".join(f"{k}:{lab} ({n:,})" for (k, lab), n in sorted(_un.items()))
        say_plain(f"sononym labels with no canonical mapping: {names}. Add them to "
                  "config/providers/sononym.yaml.", style="red")
        raise SystemExit(2)
    # the library rules (pack and folder names) ship empty: say so when no overlay set any
    from ..settings import LIBRARY_RULES
    from ..settings import overrides as _overrides
    if not any(k in _overrides() for k in (*LIBRARY_RULES, "curate_config.ADDED_CATEGORIES")):
        console.print("No library overlay: no rules for your own packs (optional; docs/usage.md "
                      "on GitHub shows one).", style="dim", markup=False, highlight=False, soft_wrap=True)


def _harvest_ratings(b: _Build) -> None:
    """Works the ratings out from the answer log. Without one, harvests Live's ratings from the
    masters a rebuild replaces (a failed harvest stops the build) and rekeys ratings to files the
    library moved. Then it warns of keeps that are gone."""
    from ..packs import answers
    from ..packs.ratings import harvest, live_master_dir, rekey_by_hash
    if answers.on():
        answers_in(always=True)
        _warn_gone_keeps()
        return
    out_dir = b.out_dir
    # harvest Ableton "Fourier|..." ratings BEFORE a rebuild replaces the folders holding
    # them (Live keeps the tags in XMP sidecars inside the master): the master being
    # rebuilt, and the live master if that's a different folder. A failed harvest stops
    # the build, since continuing would throw the unharvested ratings away.
    targets = []
    for d in (out_dir, live_master_dir()):
        if d and os.path.exists(os.path.join(d, "manifest.json")) \
                and os.path.realpath(d) not in {os.path.realpath(t) for t in targets}:
            targets.append(d)
    for d in targets:
        try:
            harvest(d, log=lambda m: console.print(m, markup=False, highlight=False))
        except Exception as e:
            say_plain(f"ratings harvest failed for {d}: {e}", style="red")
            console.print("Not rebuilding: the rebuild would discard ratings that weren't harvested.")
            raise SystemExit(1)
    # ratings follow files the library moved (matched by file hash). An error stops the build: it
    # would go on without the Keeps of moved files
    with session_scope() as session:
        rekey_by_hash(session, log=lambda m: console.print(m, markup=False, highlight=False))
    _warn_gone_keeps()


def _curate_next(b: _Build) -> None:
    """A whole build's curation into <out>.next: every category (a worker pool with -j),
    keeping what an unfinished build made when --resume is given. Stops when it fails before
    or between categories, or when no category had enough samples."""
    from ._app import stop_note
    from ..packs.progress import Progress, fingerprint, resumable
    from ..packs.state import as_unreadable
    out_dir, cats, rebuild_index, jobs, resume = b.out_dir, b.cats, b.rebuild_index, b.jobs, b.resume
    build_dir = out_dir.rstrip("/") + ".next"
    opts: dict = {}
    if os.path.exists(build_dir):
        _check_own(build_dir)
    _preflight()
    _scaled = _library_scale()
    if _scaled:
        opts["scale"] = _scaled
    if not resume and resumable(build_dir):
        say_plain(f"{build_dir} holds an unfinished build; `--resume` would pick it "
                  "up. Starting over.", style="yellow")
    with session_scope() as _s:
        progress = Progress(build_dir, fingerprint(_s, cats, opts))
    done = progress.start(resume, log=say_plain)
    stop_note(lambda: f"Nothing in {out_dir} changed. " + (
        f"The categories built so far are kept in {build_dir}: `fourier build --resume` "
        f"continues from there." if _built_any(build_dir) else "`fourier build` starts again."))
    failed, empty = [], []
    try:
        if jobs > 1 and len(cats) > 1:
            from ..db.session import get_engine
            from ..packs.curate import build_all_parallel
            dbp = get_engine().url.database
            console.print(f"[cyan]Curating {len(cats) - len(done)} categories with {jobs} workers...[/cyan]")
            res = build_all_parallel(dbp, cats, build_dir, jobs, opts, log=say_plain,
                                     progress=progress, done=done, empty=empty)
            failed = sorted(set(cats) - {r[0] for r in res} - set(empty))
        else:
            res = _build_serial(cats, done, build_dir, progress, failed, empty, rebuild_index,
                                dict(opts))
    except CloudOnlySources as e:
        _stop_partial(build_dir, out_dir, str(e))
    except SystemExit:
        raise
    except Exception as e:      # before or between categories: nothing a resume needs, or a resume
        _stop_partial(build_dir, out_dir, f"build stopped: {as_unreadable(e)}")
    if empty:
        console.print(f"[yellow]{len(empty)} categor{'y' if len(empty) == 1 else 'ies'} left empty: "
                      f"the library has too few samples for them ({', '.join(sorted(empty))}).[/yellow]")
    if not res and not failed:
        _remove_partial(build_dir)
        console.print("[red]Nothing to build: no category has enough samples for a folder. Add "
                      "samples to the library, then `fourier build` again.[/red]")
        raise SystemExit(1)
    b.build_dir, b.progress, b.res, b.failed = build_dir, progress, res, failed


def _verify_next(b: _Build) -> None:
    """Checks <out>.next: stops, leaving the master as it was, when an export fell short, a
    category failed or verify failed. Writes the build's CHANGELOG.md either way."""
    from ..packs.builddiff import write_changelog
    from ..packs.progress import PROGRESS_DIR
    out_dir, build_dir, progress, res, failed = b.out_dir, b.build_dir, b.progress, b.res, b.failed
    short = _export_failures(res)
    if short and not failed:
        for cat in short:           # a resume builds them again (the rest it keeps)
            (Path(build_dir) / PROGRESS_DIR / f"{cat}.json").unlink(missing_ok=True)
        _stop_partial(build_dir, out_dir, _export_failure_message(short, out_dir))
    if not failed:
        _q = b.ctx.meta.get(QUIET_KEY)
        if _q is not None:              # the spinner's count goes with the progress files
            _q.finishing()
        progress.finish()
    if failed:
        say_plain(f"{len(failed)} categor{'y' if len(failed) == 1 else 'ies'} failed "
                  f"({', '.join(failed)}): the master at {out_dir} is unchanged.", style="red")
        _stop_partial(build_dir, out_dir)
    console.print(f"[green]Built {len(res)} categor{'y' if len(res) == 1 else 'ies'}.[/green]")
    ok = _post_build_ratings(build_dir, out_dir)
    write_changelog(build_dir, log=say_plain)
    if not ok:
        say_plain(f"verify failed: the master at {out_dir} is unchanged; the new build "
                  f"is in {build_dir} (see its CHANGELOG.md).", style="red")
        raise SystemExit(1)


def _swap_next(b: _Build) -> None:
    """Carries ratings and tags made in Live during the build into <out>.next, swaps it in for
    the master (the old one kept as <out>.prev), archives the build and prunes the audio cache."""
    from ._app import stop_note
    from ..packs.builddiff import archive_build
    from ..packs import answers
    from ..packs.ratings import harvest
    out_dir, build_dir = b.out_dir, b.build_dir
    # ratings and tags made in Live while this build ran are in the old master's sidecars:
    # harvest them and write them into the new one before it replaces the old
    if os.path.exists(os.path.join(out_dir, "manifest.json")):
        try:
            from ..packs.ratings import apply_tags, live_tags, restore_live_tags, writes_sidecars
            if not answers.on():
                harvest(out_dir, log=lambda m: console.print(m, markup=False, highlight=False))
            # the swap replaces the master's sidecars: the user's own tags go into the new ones
            restore_live_tags(live_tags(out_dir, log=say_plain), build_dir, log=say_plain)
            if writes_sidecars(build_dir, out_dir):
                apply_tags(build_dir, log=lambda m: None)
        except Exception as e:
            say_plain(f"ratings harvest before the swap failed: {e}", style="red")
            say_plain(f"The new build stays in {build_dir}; the master is unchanged.")
            raise SystemExit(1)
    stop_note(None)                 # the swap says what a stop there leaves
    prev = _swap_in(build_dir, out_dir)
    stop_note(f"The new master is in place at {out_dir}.")
    from ..packs.ratings import let_go_live_tags
    let_go_live_tags(out_dir)       # the tags a stopped build held are in the master now
    archive_build(out_dir)
    try:
        from ..packs.audiocache import prune
        prune(log=say_plain)
    except Exception:
        pass
    console.print(f"New master in place at {out_dir}{_kept_note(prev, out_dir)}.", style="green",
                  markup=False, highlight=False, soft_wrap=True)


def _build_single(b: _Build, build_taxonomy) -> None:
    """`fourier build CATEGORY`: curates the category straight into out_dir (no <out>.next
    and no swap), then rebuilds the sets and verifies. Stops (exit 1) when nothing was built
    or an export fell short. build_taxonomy is curate's, as _build imported it."""
    out_dir, cats, rebuild_index = b.out_dir, b.cats, b.rebuild_index
    from ..packs.curate import TooFewSamples
    from ..packs.ratings import hold_live_tags, live_tags
    # the categories' folders are replaced: Live's tags in them go back after, and are held in
    # the home until then, so a build that stops leaves them for the next
    kept = live_tags(out_dir, tops=cats, log=say_plain)
    hold_live_tags(kept)
    built = []
    _single_failures = {}
    _scaled = _library_scale()
    with session_scope() as session:
        for cat in cats:
            console.print(f"[cyan]Curating {cat}...[/cyan]")
            try:
                summary = build_taxonomy(session, cat, out_dir, rebuild_index=rebuild_index,
                                         **({"scale": _scaled} if _scaled else {}),
                                         log=say_plain)
                built.append(cat)
                if isinstance(summary, dict):
                    _single_failures[cat] = int(summary.get("failed") or 0)
            except CloudOnlySources as e:
                _stop_cloud_only(e, out_dir)
            except TooFewSamples as e:
                console.print(f"{e}: left empty (`fourier why <file>` says why a sample was left out)",
                              style="yellow", markup=False, highlight=False)
            except Exception as e:
                console.print(str(e) if str(e).startswith(cat) else f"{cat}: {e}", style="red",
                              markup=False, highlight=False)
    if not built:
        _let_go_if_intact(out_dir, cats)
        console.print(f"Nothing built: {out_dir} is as it was.", style="red", markup=False,
                      highlight=False)
        raise SystemExit(1)
    _post_build_ratings(out_dir, kept=kept)
    short = {c: n for c, n in _single_failures.items() if n}
    if short:
        console.print(_export_failure_message(short, None), style="red", markup=False,
                      highlight=False, soft_wrap=True)
        raise SystemExit(1)


def _let_go_if_intact(out_dir, cats) -> None:
    """A one-category build that built nothing: when every file the master lists in its
    categories is still there, their tags are too, and the snapshot it held goes."""
    from ..packs import manifests
    from ..packs.ratings import let_go_live_tags
    mp = os.path.join(out_dir, "manifest.json")
    cd = manifests.read(mp).get("categories", {}) if os.path.exists(mp) else {}
    if all(os.path.exists(os.path.join(out_dir, c, e["out"]))
           for c in cats for e in (cd.get(c) or {}).get("entries", [])):
        let_go_live_tags(out_dir)


def _build_serial(cats, done, build_dir, progress, failed, empty, rebuild_index, kw):
    """A whole build's categories one after another (-j 1), then one surplus round (size =
    "auto"), the cross-category dedupe and the manifest: as build_all_parallel does. A
    category too few samples could fill is named in empty; one that fails, in failed."""
    from ..packs.curate import (POOL_SURPLUS, TooFewSamples, _dedupe_across, build_taxonomy,
                                merge_manifest, surplus_budgets)
    from ..packs.state import Unreadable, as_unreadable
    res = []
    with session_scope() as session:
        for cat in cats:
            if cat in done:
                res.append((cat, *done[cat]))
                continue
            console.print(f"[cyan]Curating {cat}...[/cyan]")
            try:
                summary, entries = build_taxonomy(
                    session, cat, build_dir, rebuild_index=rebuild_index,
                    return_entries=True, log=say_plain, **kw)
                res.append((cat, summary, entries))
                progress.done(cat, summary, entries)
            except CloudOnlySources:
                raise
            except TooFewSamples as e:
                console.print(f"{e}: left empty", style="yellow", markup=False, highlight=False)
                empty.append(cat)
            except Exception as e:
                if isinstance(as_unreadable(e), Unreadable):    # (every category would say it)
                    raise
                console.print(str(e) if str(e).startswith(cat) else f"{cat}: {e}", style="red",
                              markup=False, highlight=False)
                failed.append(cat)
        # (none in a library-scaled build: its budgets already follow the pools)
        raised = surplus_budgets(res) if POOL_SURPLUS and not failed and not kw.get("scale") else {}
        for cat, budget in sorted(raised.items()):      # one surplus round (size = "auto")
            console.print(f"[cyan]Curating {cat} again with the surplus: {budget} files...[/cyan]")
            try:
                summary, entries = build_taxonomy(
                    session, cat, build_dir, return_entries=True,
                    budget_override=budget, log=say_plain, **kw)
                summary["budget"] = budget
                res = [(cat, summary, entries) if r[0] == cat else r for r in res]
            except CloudOnlySources:
                raise
            except Exception as e:
                console.print(f"{cat}: {e}", style="red", markup=False, highlight=False)
                failed.append(cat)
    # as the parallel path does: each source in one category, one manifest write
    _dedupe_across(build_dir, res, log=lambda m: console.print(m, markup=False, highlight=False))
    merge_manifest(build_dir, res)
    return res


# a build stops before it starts when more than this share of the previous master's sources
# are gone from disk while the database would still pick them (a renamed folder, deleted
# files Sononym's sync keeps); fewer are left to the export, which stops on any it can't read.
# These, the library folder checks and the export are how a build learns files went missing.
MISSING_SOURCES_SHARE = 0.02
MISSING_SOURCES_MIN = 3
MISSING_LISTED = 10


def _check_library_roots(out_dir) -> None:
    """Stop (exit 1) when a library folder fourier.toml names is missing, empty or can't be
    read (an unmounted drive or a renamed folder), or when a linked folder in one that holds
    samples leads nowhere (a pack on a drive that isn't plugged in: places.unplugged_links).
    A build would otherwise read none of those samples, export nothing from them and replace
    the master with what's left. Folders named by name only can't be checked."""
    from ..places import library_roots, root_state, unplugged_links
    bad = [(r, why) for r in library_roots() for why in [root_state(r)] if why]
    say = lambda m: console.print(m, style="red", markup=False, highlight=False, soft_wrap=True)
    for r, why in bad:
        say(f"The library folder {r} is {why}.")
    if bad:
        say(f"An unmounted drive or a renamed folder? Reconnect it, or point library in "
            f"fourier.toml at where it is now, then build again. Build stopped: nothing in "
            f"{out_dir} changed.")
        raise SystemExit(1)
    from ..db.session import db_exists
    if not db_exists():
        return                                  # nothing scanned yet: no samples to miss
    with session_scope() as s:
        links = unplugged_links(s)
    for link, target in links:
        say(f"A linked folder is unavailable: {link} -> {target}.")
    if links:
        say(f"A drive that isn't plugged in? A build without it would leave out every sample "
            f"there. Plug it in and build again, or delete the link and then "
            f"`fourier tools db-stats --missing --prune`. Build stopped: nothing in {out_dir} changed.")
        raise SystemExit(1)


def _check_master_library(out_dir) -> None:
    """Stop (exit 1) before anything is scanned or written when the master at out_dir holds
    another library's build (its manifest's `library` shares no folder with this config's):
    a second config left at the default master would replace the first one's. A master
    from before manifests recorded their library is said once (this build records it)."""
    from ..places import master_library_problem
    got = master_library_problem(out_dir)
    if not got:
        return
    kind, why = got
    if kind == "old":
        console.print(f"Note: {why}.", style="yellow", markup=False, highlight=False, soft_wrap=True)
        return
    console.print(f"{why[0].upper()}{why[1:]}. Build stopped: nothing in {out_dir} changed.",
                  style="red", markup=False, highlight=False, soft_wrap=True)
    raise SystemExit(1)


def _check_missing_sources(out_dir) -> None:
    """Stop (exit 1) when more than MISSING_SOURCES_SHARE of the master's sources (its
    manifest) are gone from disk and still in the database unmarked: the build would pick
    them again and fail to export them. Sources marked missing (missing_files), or that the
    database no longer has, don't count: the build leaves them out on its own."""
    from sqlalchemy import text
    from ..metadata.rows import missing_marked
    try:
        from ..packs import manifests
        doc = manifests.read(os.path.join(out_dir, "manifest.json"))
        srcs = sorted({e["src"] for c in (doc.get("categories") or {}).values()
                       for e in (c.get("entries") or []) if e.get("src")})
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return
    gone = [p for p in srcs if not os.path.lexists(p)]
    if not gone or len(gone) < MISSING_SOURCES_MIN or len(gone) <= MISSING_SOURCES_SHARE * len(srcs):
        return
    with session_scope() as s:
        have = set()
        for i in range(0, len(gone), 500):
            chunk = gone[i:i + 500]
            have |= {p for (p,) in s.execute(text(
                "SELECT path FROM samples WHERE path IN ("
                + ", ".join(f":p{j}" for j in range(len(chunk))) + ")"),
                {f"p{j}": p for j, p in enumerate(chunk)})}
        if have and missing_marked(s):
            marked = {p for (p,) in s.execute(text(
                "SELECT m.path FROM missing_files m JOIN samples s ON s.id = m.sample_id "
                "AND s.path = m.path"))}
            have -= marked
    pickable = [p for p in gone if p in have]
    if len(pickable) < MISSING_SOURCES_MIN or len(pickable) <= MISSING_SOURCES_SHARE * len(srcs):
        return
    say = lambda m: console.print(m, style="red", markup=False, highlight=False, soft_wrap=True)
    say(f"{len(pickable):,} of the {len(srcs):,} files the master at {out_dir} was built from are "
        f"gone from disk, and the database still has them:")
    for p in pickable[:MISSING_LISTED]:
        say(f"  {p}")
    if len(pickable) > MISSING_LISTED:
        say(f"  ... and {len(pickable) - MISSING_LISTED:,} more")
    say("A drive that isn't mounted, or folders that were moved or renamed? Reconnect them and "
        "build again. If they were moved or deleted on purpose: after Sononym has rescanned, "
        "`fourier tools scan --prune`, or `fourier tools "
        f"db-stats --missing --prune`. Build stopped: nothing in {out_dir} changed.")
    raise SystemExit(1)


def _export_failures(res) -> dict:
    """{category: files it picked and couldn't export} from a build's results."""
    out = {}
    for r in res or ():
        summary = r[1] if len(r) > 1 else None
        n = int((summary or {}).get("failed") or 0) if isinstance(summary, dict) else 0
        if n:
            out[r[0]] = n
    return out


def _export_failure_message(short: dict, out_dir) -> str:
    n = sum(short.values())
    where = ", ".join(f"{c} {k}" for c, k in sorted(short.items()))
    msg = (f"{n:,} picked file{'' if n == 1 else 's'} couldn't be exported ({where}): a source "
           f"that's gone or can't be read (an unmounted drive, a moved or corrupt file), so the "
           f"build would be short. A drive that isn't mounted? Reconnect it and build again. "
           f"`fourier tools db-stats --missing` lists samples whose files are gone; once they're "
           f"deleted or moved on purpose, `fourier tools db-stats --missing --prune` removes them.")
    if out_dir:
        msg += f" The master at {out_dir} is unchanged."
    return msg


def _library_scale() -> dict | None:
    """{"factor": f, "samples": n} when the master scales down for this library (size
    isn't "fixed" and fewer than LIBRARY_PER_MASTER usable samples a budgeted file; packs/scale.py),
    else None; either way the build log says how big the master will be."""
    from ..metadata.rows import usable_count
    from ..packs import scale as _sc
    with session_scope() as s:
        n = usable_count(s)
    f = _sc.factor(n)
    if f < 1:
        est = _sc.estimate(_sc.live_budgets(), n)
        console.print(_sc.describe(n, sum(est.values()), f=f) + ".", markup=False, highlight=False,
                      soft_wrap=True)
        return {"factor": f, "samples": n}
    console.print(_sc.describe(n, sum(_sc.live_budgets().values())) + ".", style="dim", markup=False,
                  highlight=False, soft_wrap=True)
    return None


def _built_any(build_dir) -> bool:
    """Whether an unfinished whole build has finished categories a --resume would keep."""
    from ..packs.progress import PROGRESS_DIR
    return bool(glob.glob(os.path.join(build_dir, PROGRESS_DIR, "*.json")))


def _remove_partial(build_dir) -> None:
    shutil.rmtree(build_dir, ignore_errors=True)


def _stop_partial(build_dir, out_dir, why=None):
    """Stop an unfinished whole build (exit 1). The master is untouched. <out>.next stays only
    when it holds finished categories a --resume would keep; else it's removed."""
    if why:
        console.print(why, style="red", markup=False, highlight=False)
    if _built_any(build_dir):
        console.print(f"Nothing in {out_dir} changed. The partial build is kept at {build_dir}; "
                      f"`fourier build --resume` continues it, or delete it.",
                      style="red", markup=False, highlight=False)
    else:
        _remove_partial(build_dir)
        console.print(f"Nothing in {out_dir} changed.", style="red", markup=False, highlight=False)
    raise SystemExit(1)


def _preflight() -> None:
    """Stop with one line when the database can't make a build: nothing scanned, or no CLAP
    embeddings (they place every sample)."""
    from sqlalchemy import text
    from ..analysis.clap_features import EXTRA_GET
    from .enrich import clap_extra_missing
    from ..metadata.rows import library_unscanned
    with session_scope() as s:
        n = s.execute(text("SELECT COUNT(*) FROM samples")).scalar() or 0
        if n and library_unscanned(s):      # only another config's library: not this one's
            n = 0
        emb = n and s.execute(text("SELECT 1 FROM sample_features WHERE clap_embedding IS NOT NULL "
                                   "LIMIT 1")).first()
    if not n:
        msg = ("nothing scanned yet: the library folders hold no audio files Fourier can read"
               if not _scanned_off() else
               "nothing scanned yet: run `fourier build` without --no-scan to scan the library")
    elif not emb and clap_extra_missing():
        msg = f"no CLAP embeddings: they need the CLAP model: {EXTRA_GET}"
    elif not emb:
        msg = ("no CLAP embeddings yet: none of the library's files could be analyzed"
               if not _scanned_off() else
               "no CLAP embeddings yet: run `fourier build` without --no-scan to analyze the library")
    else:
        return
    console.print(msg, style="red", markup=False, highlight=False, soft_wrap=True)
    raise SystemExit(1)


def _scanned_off() -> bool:
    """Whether this build skipped the scan and the analysis (--no-scan)."""
    ctx = click.get_current_context(silent=True)
    return ctx is None or "Scan the library" not in (ctx.meta.get(STAGES_KEY) or ())


def _stage(name: str) -> None:
    """A build stage's header ("3/4  Build"), when this build runs that stage."""
    ctx = click.get_current_context(silent=True)
    stages = list(ctx.meta.get(STAGES_KEY) or ()) if ctx is not None else []
    if name in stages:
        console.print(f"\n[bold]{stages.index(name) + 1}/{len(stages)}  {name}[/bold]",
                      highlight=False)


def _warn_gone_keeps() -> None:
    """Say which Keep ratings point at files that are gone (moved or deleted): the build
    can't place them and passes over them, as verify does."""
    try:
        from ..packs.ratings import missing_keeps
        with session_scope() as s:
            gone = missing_keeps(s)
    except Exception:
        return
    if not gone:
        return
    names = ", ".join(_os_basename(p) for p, _c in gone[:5]) + (", ..." if len(gone) > 5 else "")
    console.print(f"{len(gone)} Keep rating{'' if len(gone) == 1 else 's'} point{'s' if len(gone) == 1 else ''} "
                  f"at files that are gone (moved or deleted): {names}. The build passes over them; "
                  f"`fourier review rate <name> clear` removes a rating.", style="yellow",
                  markup=False, highlight=False, soft_wrap=True)


def _os_basename(p):
    return os.path.basename(p)


def _stop_without_model(scanning: bool = True) -> None:
    """Stop the build with one line when it can't run at all without the CLAP model and the
    model isn't downloaded (enrich.model_stop)."""
    from .enrich import model_stop
    msg = model_stop(scanning)
    if msg:
        console.print(msg, style="red", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1)


def _scan_and_analyze(ctx, out_dir=None, jobs=None) -> None:
    """A build's first two stages: the library scan (as `fourier tools scan`), then every
    analysis step on what's new (as `fourier tools analyze`), saying first how many samples
    are new. Without the CLAP extra it stops before scanning: a build needs it. Without the
    CLAP model it stops before scanning only when the build can't run at all without it
    (enrich.model_stop); otherwise the CLAP step says which new samples go without. Each step
    runs on one worker per CPU, raised by a larger -j (jobs), at most its own cap
    (enrich._workers, WORKER_CAPS); the CLAP step on its own default."""
    from ..analysis.clap_features import EXTRA_GET
    from .enrich import clap_extra_missing, run_analysis
    from .ingest import run_scan
    from .doctor import pending_analysis
    if clap_extra_missing():
        from ..db.session import peek
        # --no-scan builds from what's analyzed already: only a database with CLAP embeddings
        analyzed = peek("SELECT 1 FROM sample_features WHERE clap_embedding IS NOT NULL LIMIT 1")
        console.print("The CLAP model a build needs isn't installed: " + EXTRA_GET
                      + (" (or build from the database as it is with --no-scan)." if analyzed
                         else "."), style="red", markup=False, highlight=False,
                      soft_wrap=True)
        raise SystemExit(1)
    _stop_without_model()
    _stage("Scan the library")
    run_scan()
    _stage("Analyze what's new")
    pending = pending_analysis()
    new = max((pending.get(k, 0) for k in ("derived", "librosa", "clap")), default=0)
    if new:
        console.print(f"{new:,} new sample{'s' if new != 1 else ''} to analyze.", highlight=False)
    run_analysis(ctx, jobs=jobs)


def _stop_cloud_only(e, out_dir):
    """Stop a build whose picks include cloud-only files that wouldn't download."""
    console.print(str(e), style="red", markup=False, highlight=False)
    console.print(f"Build stopped: nothing in {out_dir} changed.", style="red", markup=False,
                  highlight=False)
    raise SystemExit(1)


@main.command("why", short_help="Show where a sample landed and which rule put it there.")
@click.argument("query", required=False)
@click.option("--master", "master_dir", default=None, help="Master to look in (default: your master).")
@click.option("--rules", is_flag=True, help="Print the routing precedence table and exit.")
@click.option("--limit", type=click.IntRange(1), default=None,
              help="Most samples to explain (default 5).")
@click.option("--detail", is_flag=True,
              help="Every rule that matched, the classifiers' votes, and the scores")
def why(query, master_dir, rules, limit, detail):
    """Where a sample landed and which routing rule put it there, or, for one the master left
    out, why the last build left it out (the per-vendor share, a near-duplicate of which
    file, a category's gate, the budget, or a category the library can't fill). QUERY is a
    full source path or a piece of a file name / library path.

    \b
      fourier why "Kick Round 03"
      fourier why --rules
    """
    from ._app import read_only_config
    read_only_config()
    answers_in()
    from ..packs.ratings import live_master_dir
    from ..packs.why import explain, format_why, precedence_table
    if rules or not query:
        for line in precedence_table():
            console.print(line, markup=False, highlight=False)
        return
    master_dir = master_dir or os.environ.get("FOURIER_CURATED_DIR") or live_master_dir()
    want = limit or 5
    with session_scope() as session:
        ws = explain(session, query, master_dir=master_dir, limit=want + 1)
        if not ws and master_dir and os.path.isfile(os.path.join(master_dir, "manifest.json")):
            # a master path (KICKS/family/file.wav, as Finder shows it)
            from ..packs.ratings import find_rateable
            for t in find_rateable(master_dir, query)[:want + 1]:
                ws += explain(session, t["src"], master_dir=master_dir, limit=1)
    more = len(ws) > want
    ws = ws[:want]
    if not ws:
        from ..db.session import peek
        try:
            n = peek("SELECT COUNT(*) FROM samples") or 0
        except Exception:
            n = 0
        hint = ("" if n else ": nothing is scanned yet (`fourier build` scans the library first)")
        console.print(f"No sample matches {query!r}{hint}", style="red", markup=False,
                      highlight=False)
        raise SystemExit(1)
    from ..packs.why import format_short
    for w in ws:
        for line in (format_why(w) if detail else format_short(w)):
            console.print(line, markup=False, highlight=False, soft_wrap=True)
    if more:
        console.print(f"More samples match {query!r}: give more of the name, or --limit "
                      f"{want * 4} to see more.", markup=False, highlight=False)
    if not detail:
        console.print("`fourier why --detail` shows every rule, vote and score behind it.",
                      style="dim", markup=False, highlight=False)


@main.command("diff", short_help="Show what changed between two builds.")
@click.argument("old", required=False)
@click.argument("new", required=False)
@click.option("--record", is_flag=True, help="Give each sound that changed one reason, and fail when too many had none.")
@click.option("--summary", is_flag=True, help="Count what changed by category, for builds far apart.")
@click.option("--decisions", type=click.Path(exists=True, dir_okay=False),
              help="What you decided, for --record: a date, what (in, out, rename, larger, smaller), a category, "
                   "a path or folder, and why, tab-separated, one a line.")
@click.option("--out", "out_path", type=click.Path(dir_okay=False), help="Write --record's rows here too, tab-separated.")
@click.option("--most-back", type=click.IntRange(0), default=None, help="The most a category may have to put back (default 5).")
def diff(old, new, record, summary, decisions, out_path, most_back):
    """What changed between two builds: folders renamed / new / gone, files added,
    removed or moved. OLD and NEW are master folders, manifest files or archived build
    stamps ($FOURIER_HOME/builds); defaults: the previous archived build vs your current master.

    \b
      fourier diff
      fourier diff ~/Music/FourierCurated.prev ~/Music/FourierCurated
      fourier diff OLD NEW --record --decisions decisions.tsv

    --record says why each sound came or left: you rated, held or decided it, it was misfiled, broken or a
    copy, or it fills a gap. The rest left as a side effect, and it lists them to put back.
    """
    from ..packs.builddiff import archived, diff_manifests, format_diff, load_manifest
    from ..packs.ratings import live_master_dir
    new = new or os.environ.get("FOURIER_CURATED_DIR") or live_master_dir()
    if not old:
        arch = archived()
        if len(arch) < 2:
            console.print("[red]need OLD: fewer than two archived builds[/red]")
            raise SystemExit(1)
        old = str(arch[-2])
    if record and summary:
        raise click.UsageError("--record or --summary, not both")
    if (decisions or out_path or most_back is not None) and not record:
        raise click.UsageError("--decisions, --out and --most-back go with --record")
    answers_in()
    if record or summary:
        raise SystemExit(_change_record(load_manifest(old), load_manifest(new), new, summary, decisions, out_path, most_back))
    console.print(format_diff(diff_manifests(load_manifest(old), load_manifest(new))),
                  markup=False, highlight=False)


def _change_record(old, new, new_dir, summary, decisions, out_path, most) -> int:
    """`fourier diff --record` or `--summary`: prints it, and returns 1 when a category has too many to put back."""
    from sqlalchemy import select

    from ..db.models import Sample
    from ..db.session import read_only
    from ..packs import changes, why_log
    from ..packs.ratings import load_store
    try:
        said = changes.Said(load_store(), changes.read_decisions(decisions) if decisions else None, new.get("generated"))
    except (OSError, ValueError) as e:
        console.print(str(e), style="red", markup=False, highlight=False)
        return 1
    if summary:
        console.print(changes.summary(old, new, said), markup=False, highlight=False, soft_wrap=True)
        return 0
    most, docs, ids, paths = changes.MAX_BACK if most is None else most, {}, {}, {}
    # (the reasons are the last build's that finished here: another's would explain nothing)
    logged = why_log.read_routes(new_dir) is not None
    if not logged:
        console.print("No reasons on record from this build, so nothing left for one the build gave.", markup=False, highlight=False)
    if read_only():                     # (without a library that opens as it is, a gone file can't be told from any other)
        with session_scope() as session:
            srcs = sorted({e["src"] for m in (old, new) for c in m["categories"].values() for e in c.get("entries", ())})
            for i in range(0, len(srcs), 900):
                ids.update({p: s for s, p in session.execute(select(Sample.id, Sample.path).where(Sample.path.in_(srcs[i:i + 900])))})
            paths.update({s: p for p, s in ids.items()})

    def src_of(detail):
        """The source a reason's detail names: a sample id, a path, or a list that ends in one."""
        d = detail[-1] if isinstance(detail, (list, tuple)) and detail else detail
        return paths.get(d) if isinstance(d, int) else d if isinstance(d, str) and os.path.isabs(d) else None

    def left_why(cat, src):
        if logged and cat not in docs:
            docs[cat] = why_log.read(new_dir, cat) or {}
        got = why_log.prev_reason(docs[cat], src) if logged else None       # (it knows where a renamed folder's files went)
        if got is None and logged and src in ids:
            got = why_log.reason_for(docs[cat], ids[src])
        if got is None and ids and src not in ids and not os.path.exists(src) and not elsewhere(src):
            got = "missing", None
        return got

    def elsewhere(src):
        """Whether the library has a file of that name, which a renamed folder's would."""
        with session_scope() as session:
            return session.execute(select(Sample.id).where(Sample.filename == os.path.basename(src)).limit(1)).first() is not None
    rec = changes.record(old, new, said, left_why, _clap_of(ids) if ids else None, src_of)
    console.print(changes.format_record(rec, old, new, most), markup=False, highlight=False, soft_wrap=True)
    if out_path:
        changes.write_rows(rec, out_path)
    return 1 if changes.failures(rec, most) else 0


def _clap_of(ids):
    """{path: its unit CLAP vector} for a set of paths with one, or None without an index."""
    import numpy as np

    from ..paths import home_path
    try:                                # (the copies a build made; loading the index any other way writes them)
        got, emb = (np.load(home_path(f"clap_index.{k}.npy"), mmap_mode="r") for k in ("ids", "emb"))
    except (OSError, ValueError):
        return None
    if len(got) != len(emb):
        return None
    row = {int(s): i for i, s in enumerate(got)}

    def vectors(srcs):
        have = sorted((s for s in srcs if ids.get(s) in row), key=lambda s: row[ids[s]])
        X = np.asarray(emb[[row[ids[s]] for s in have]], dtype=np.float32) if have else np.zeros((0, 1))
        return dict(zip(have, X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)))
    return vectors




# ---------------------------------------------------------------------------
# fourier tools audit: coverage blind spots, the master vs the whole library
# ---------------------------------------------------------------------------
@tools.command("audit", short_help="Find what the master leaves out of the library.")
@click.option("--from", "master_dir", default=None,
              help="Master to audit (default: $FOURIER_CURATED_DIR, else [output] master, "
                   "else ~/Music/FourierCurated)")
@click.option("--out", "out_path", default=None,
              help="Write the markdown report to this path")
@click.option("--far", default=0.55, type=float, show_default=True,
              help="Nearest-curated-cosine threshold below which a sample counts as poorly covered")
def audit(master_dir, out_path, far):
    """Audit the master against the whole library for blind spots: kinds of sound the
    library has plenty of and the master barely covers.

    Three lenses: the classifier's categories the master leaves uncovered, CLAP
    nearest-neighbor coverage (regions far from every pick, clustered and named by their
    top filename words), and packs big in the library but thin in the master.

    \b
      fourier tools audit
      fourier tools audit --out ~/audit.md
    """
    from ..packs.audit import run_audit

    from .releases import need_master
    master_dir = need_master(master_dir)
    with session_scope() as session:
        run_audit(session, master_dir, far=far, out_path=out_path, log=say_plain)


def _need_master(master_dir) -> None:
    """Stop with one line when there's no built master to check."""
    if not master_dir or not os.path.exists(os.path.join(master_dir, "manifest.json")):
        console.print(f"no master at {master_dir} yet: run `fourier build` first",
                      style="red", markup=False, highlight=False)
        raise SystemExit(1)


def _run_verify(master_dir, renders=(), audio=True, use_db=True, keep=None, quiet=False, detail=False,
                quick=False):
    """Run verify; print every line (or, quiet, only WARN/FAIL and a summary); detail: every
    offender of a check (the first 10 otherwise). Returns True when nothing FAILed."""
    from ..packs.verify import render_and_verify, verify_master
    lines = []
    say = (lambda m: lines.append(m)) if quiet else (lambda m: console.print(m, markup=False, highlight=False))
    if use_db and not quick:
        with session_scope() as session:
            ok, res = verify_master(master_dir, session=session, audio=audio, log=say, detail=detail)
    else:
        ok, res = verify_master(master_dir, session=None, audio=audio, log=say, detail=detail, quick=quick)
    if renders:
        ok2, res2 = render_and_verify(master_dir, list(renders), keep_dir=keep, log=say, detail=detail)
        ok, res = ok and ok2, res + res2
    if quiet:
        for m in lines:
            if not m.startswith("PASS"):
                console.print(m, markup=False, highlight=False)
    n = Counter(r.level for r in res)
    console.print(f"{'[green]verify: PASS' if ok else '[red]verify: FAIL'}[/] -- "
                  f"{n['PASS']} pass, {n['WARN']} warn, {n['FAIL']} fail")
    return ok


@main.command("verify", short_help="Check the master's outcomes: files, limits, ratings, audio.")
@click.option("--from", "master_dir", default=None,
              help="Master to verify (default: your master)")
@click.option("--render", "renders", multiple=True,
              help="Also render for this device (with its path lock) into a scratch dir and check it (repeatable)")
@click.option("--keep-renders", "keep", default=None, help="Keep the scratch renders in this dir")
@click.option("--no-audio", is_flag=True, default=False,
              help="Skip the checks that read every file's audio")
@click.option("--no-db", is_flag=True, default=False,
              help="Skip the database (byte copies by source hash, WAVES lengths, copies' keepers)")
@click.option("--quick", is_flag=True, default=False,
              help="Only the master's records: manifest, limits, sets, ratings (no audio, no database)")
@click.option("--detail", is_flag=True, default=False,
              help="Every offender of a check (the first 10 otherwise)")
def verify(master_dir, renders, keep, no_audio, no_db, quick, detail):
    """Check the master by its outcomes (it runs after each build and before publish), and
    with --render a scratch device render: the manifest against the disk, folder limits,
    ratings honoured, the why logs' keepers present, peaks, clicks, whole-beat loops and the
    pitch of tuned one-shots, and on a render the device's format and limits and every
    locked path with its audio. Exits non-zero on any FAIL.

    \b
      fourier verify
      fourier verify --render m8_tracker --render digitakt_2
      fourier verify --quick
    """
    from ..packs.ratings import live_master_dir
    master_dir = master_dir or live_master_dir() or _master_dir()
    _need_master(master_dir)
    answers_in()
    if not _run_verify(master_dir, renders, audio=not no_audio, use_db=not no_db, keep=keep, detail=detail,
                       quick=quick):
        raise SystemExit(1)


def _post_build_ratings(master_dir, live_dir=None, kept=None):
    """After a build: rebuild the sets (KITS/), put back the Live tags kept before the
    build replaced their folders (kept, ratings.live_tags), re-apply stored ratings as Live tags
    when Live is in use (ratings.writes_sidecars: a provider, or sidecars already in the
    master or in live_dir, the master this build replaces), print the scorecard, verify.
    Returns verify's verdict (True when nothing FAILed, or when verify couldn't run)."""
    try:
        from ..packs.sets import build_sets
        build_sets(master_dir, log=say_plain)
    except Exception as e:
        say_plain(f"sets skipped: {e}", style="yellow")
    try:
        from ..packs import answers
        from ..packs.ratings import apply_tags, let_go_live_tags, mark_clear, restore_live_tags, writes_sidecars
        from ..packs.review import stamps
        if kept is not None:
            restore_live_tags(kept, master_dir, log=say_plain)
            let_go_live_tags(master_dir)        # in place: the snapshot held meanwhile goes
        if writes_sidecars(master_dir, live_dir):
            apply_tags(master_dir, log=say_plain)
        elif not answers.on():
            mark_clear(stamps(master_dir))      # no sidecar in it, so no tag from before an unpin
    except Exception as e:
        say_plain(f"ratings write-back skipped: {e}", style="yellow")
    _print_scorecard(master_dir)
    _stage("Verify")
    try:
        return _run_verify(master_dir, quiet=True)
    except Exception as e:
        # a verify that couldn't run hasn't passed: a whole build then stays in .next
        say_plain(f"verify couldn't run: {e}", style="red")
        return False


def _check_build_target(out_dir):
    """The master a build may write: clear of the library, releases and Fourier's own places,
    new, empty or a Fourier master holding only files Fourier made (a build replaces its
    contents; `fourier build CATEGORY` rewrites <out>/CATEGORY outright). <out>.next and
    <out>.prev sit beside the path as given (a symlinked master keeps them where they were)
    and must be clear too. Returns the path to build into; exits 1 on anything unsafe."""
    from ..guards import UnsafePath, check_clear, check_master_contents, check_master_dir
    given = os.path.abspath(os.path.expanduser(str(out_dir))).rstrip("/\\") or str(out_dir)
    try:
        real = check_master_dir(given)
        for suffix in (".next", ".prev"):
            check_clear(given + suffix, f"the master's {suffix} folder")
        _finish_swap(given)                 # a swap the last build didn't finish
        if real.is_dir() and os.path.exists(os.path.join(real, "manifest.json")):
            check_master_contents(real)
    except UnsafePath as e:
        console.print(str(e), style="red", markup=False, highlight=False)
        raise SystemExit(1) from None
    return given


def _check_own(d):
    """Refuse to remove a .next / .prev folder that isn't a Fourier build (a user's folder that
    happens to carry the name): a build has a Fourier manifest or its .progress folder."""
    if not os.path.isdir(d):
        say_plain(f"{d} exists and isn't a folder: move it aside first", style="red")
        raise SystemExit(1)
    ok = not os.listdir(d) or os.path.isdir(os.path.join(d, ".progress"))
    if not ok:
        try:
            with open(os.path.join(d, "manifest.json")) as f:
                ok = "fourier_manifest" in json.load(f)
        except (OSError, ValueError, TypeError):
            ok = False
    if not ok:
        say_plain(f"{d} exists and isn't a Fourier build: move it aside first", style="red")
        raise SystemExit(1)


def _kept_note(prev, out_dir) -> str:
    """The note after "New master in place at <out>": where the previous master is kept and
    that CHANGELOG.md says what changed, each only when it's there (a first build has neither)."""
    parts = []
    if prev and os.path.isdir(prev):
        parts.append(f"previous kept at {prev}")
    if os.path.exists(os.path.join(out_dir, "CHANGELOG.md")):
        parts.append("CHANGELOG.md says what changed")
    return f" ({'; '.join(parts)})" if parts else ""


SWAP_MARK = ".fourier-swap.json"    # in <master>.next while it's being put in place


def _write_swap_mark(build_dir, stage, files=None) -> None:
    """Record the swap's stage in the build folder, and the build's files (_build_files) when
    given."""
    p = os.path.join(build_dir, SWAP_MARK)
    with open(p + ".tmp", "w") as f:
        json.dump({"stage": stage} if files is None else {"stage": stage, "files": files}, f)
    os.replace(p + ".tmp", p)


def _read_swap_mark(build_dir) -> dict | None:
    try:
        with open(os.path.join(build_dir, SWAP_MARK)) as f:
            mark = json.load(f)
        return mark if isinstance(mark, dict) else {}
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {}


def _build_files(build_dir) -> list[str]:
    """The files of a build that a swap puts in place (master_known_files that it holds, or
    every file in it when it has no manifest to read): what its swap mark records when the
    swap begins."""
    from ..guards import UnsafePath, master_known_files
    try:
        known = master_known_files(build_dir)
    except UnsafePath:                      # no manifest to read: every file it holds
        known = {os.path.relpath(os.path.join(dp, f), build_dir).replace(os.sep, "/")
                 for dp, _dns, fns in os.walk(build_dir) for f in fns
                 if f not in (SWAP_MARK, SWAP_MARK + ".tmp")}
    return sorted(k for k in known
                  if k != "manifest.json" and not k.startswith("_REVIEW/")
                  and os.path.isfile(os.path.join(build_dir, k)))


def _missing_from_build(build_dir, out_dir=None) -> list[str]:
    """The files a build held when its swap began (its mark's list) that aren't in its folder
    any more: putting it in place would remove those from the master. A build of an earlier
    version, with no list: the files its manifest lists that aren't in its folder, and the
    files a build writes beside them (a category's _manifest.json, CHANGELOG.md, loops.csv,
    phrases.csv) that the master out_dir holds and the build doesn't."""
    from ..guards import master_known_files
    listed = (_read_swap_mark(build_dir) or {}).get("files")
    if isinstance(listed, list):
        return sorted(k for k in listed if isinstance(k, str)
                      and not os.path.isfile(os.path.join(build_dir, k)))
    beside = lambda k: "/" not in k or k.endswith("/_manifest.json")      # noqa: E731
    known = [k for k in master_known_files(build_dir)
             if k != "manifest.json" and not k.startswith("_REVIEW/")]
    return sorted(k for k in known if not os.path.isfile(os.path.join(build_dir, k))
                  and (not beside(k) or (out_dir and os.path.isfile(os.path.join(out_dir, k)))))


def pending_swap(out_dir) -> str | None:
    """The stage a swap of <out>.next into out stopped at ("snapshot": copying the old master
    to .prev; "sync": updating the master; "done": removing .next), or None when none stopped.
    A swap by an earlier version left no record, but it replaced manifest.json first: a
    master whose manifest is that of a whole .next is one it left half way."""
    nxt = out_dir.rstrip("/") + ".next"
    mark = _read_swap_mark(nxt) if os.path.isfile(os.path.join(nxt, SWAP_MARK)) else None
    if mark is not None:
        stage = mark.get("stage")
        return stage if stage in ("snapshot", "sync", "done") else "sync"
    a, b = os.path.join(out_dir, "manifest.json"), os.path.join(nxt, "manifest.json")
    try:
        if os.path.isfile(a) and os.path.isfile(b) and (
                os.path.samefile(a, b) or filecmp.cmp(a, b, shallow=False)) \
                and not _missing_from_build(nxt, out_dir):
            return "sync"
    except (OSError, ValueError):
        pass
    return None


def _finish_swap(out_dir) -> None:
    """Finish putting <out>.next in place when a build stopped while doing it: the new build
    passed verify before the swap began, and .prev already holds the old master."""
    stage = pending_swap(out_dir)
    if not stage:
        return
    nxt, prev = out_dir.rstrip("/") + ".next", out_dir.rstrip("/") + ".prev"
    if stage == "snapshot":
        gone = _missing_from_build(nxt, out_dir)
        if gone:
            _drop_swap(out_dir, nxt, prev, gone)
            return
    if stage != "done":
        gone = _missing_from_build(nxt, out_dir)
        if gone:
            console.print(
                f"The last build stopped while it put the new master in place at {out_dir}, and "
                f"the new build in {nxt} is missing {len(gone)} file(s) (e.g. {gone[0]}), so it "
                f"can't be finished. To go back to the previous master, move {out_dir} aside and "
                f"rename {prev} to {os.path.basename(out_dir)}; then build again.",
                style="red", markup=False, highlight=False, soft_wrap=True)
            raise SystemExit(1)
        console.print(f"The last build stopped while it put the new master in place at {out_dir}: "
                      f"finishing that first.", style="yellow", markup=False, highlight=False,
                      soft_wrap=True)
        _swap_in(nxt, out_dir, resume=stage)
    else:
        _remove_build(nxt)
    from ..packs.ratings import let_go_live_tags
    let_go_live_tags(out_dir)       # the swap's build holds the tags a stopped build held
    from ..packs.builddiff import archive_build
    archive_build(out_dir)


def _drop_swap(out_dir, nxt, prev, gone) -> None:
    """A swap that stopped while it copied the master to .prev changed nothing in the master;
    when its build has since lost files it can't be put in place, so it's dropped: its mark is
    removed, and so is the copy at .prev when it's unfinished (one that's whole is kept). The
    build that found it goes ahead."""
    whole = False
    if os.path.isfile(os.path.join(prev, "manifest.json")):
        try:
            whole = not _missing_from_build(prev)
        except Exception:
            whole = False
    removed = os.path.isdir(prev) and not whole
    if removed:
        rmtree_own(prev)
    os.remove(os.path.join(nxt, SWAP_MARK))
    console.print(
        f"The last build stopped while it copied the master to {prev}, before it changed the "
        f"master: {out_dir} is unchanged. The new build in {nxt} has since lost {len(gone)} "
        f"file(s) (e.g. {gone[0]}), so it won't be put in place"
        + (f", and the unfinished copy at {prev} was removed" if removed else "")
        + ". Building again makes a new one.",
        style="yellow", markup=False, highlight=False, soft_wrap=True)


def _swap_failed(e, stage, build_dir, out_dir, prev) -> None:
    """What to do when putting the build in place failed with an error (a permission, a full
    disk, a file another app holds): fix that, then build. Building alone would fail the same
    way."""
    plain = unwritable(e)
    what, fix = (plain[0], "Make that " + ("drive" if "read-only" in plain[0] else "folder")
                 + " writable for you") if plain else (
        f"{e}", "Fix that first (the error names the file)")
    if stage is None:
        console.print(f"Putting the new master in place failed before it began: {what}. The "
                      f"master at {out_dir} is unchanged and the new build stays in {build_dir}. "
                      f"{fix}, then run `fourier build`.", style="red",
                      markup=False, highlight=False, soft_wrap=True)
        return
    if stage == "snapshot":
        where = (f"Copying the master to {prev} failed: {what}. The master at {out_dir} is "
                 f"unchanged and the new build stays in {build_dir}.")
    else:
        where = (f"Putting the new master in place at {out_dir} failed: {what}. It's partly in "
                 f"place (the new build is in {build_dir}, the previous master in {prev}).")
    console.print(f"{where} {fix}, then run `fourier build`: it finishes putting the new master "
                  f"in place.", style="red", markup=False, highlight=False, soft_wrap=True)


def _remove_build(build_dir) -> None:
    """Remove a build folder that's in place, its swap mark last: until then a stop here
    leaves it marked done (nothing to finish but this)."""
    _write_swap_mark(build_dir, "done")
    for name in sorted(os.listdir(build_dir), key=lambda n: n != "manifest.json"):
        p = os.path.join(build_dir, name)
        if name == SWAP_MARK:
            continue
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p)
        else:
            os.remove(p)
    os.remove(os.path.join(build_dir, SWAP_MARK))
    os.rmdir(build_dir)


def _swap_in(build_dir, out_dir, resume=None):
    """Bring a finished build into place, touching only what changed. The old master is
    snapshotted as out_dir.prev (hardlinks, replacing an older .prev); then a file identical
    in the new build stays as it is (same inode, same mtime), changed and new files are
    linked in (each replaced atomically), files the build dropped are removed, and
    manifest.json is replaced last. Live's indexer and Spotlight then see only the changes;
    swapping in a whole new folder made Live re-index every file (re-adding the folder
    doesn't help).

    A mark in the build folder (SWAP_MARK) records the stage, so a swap that stops is
    finished by the next build (resume: the stage it stopped at, pending_swap)."""
    prev = out_dir.rstrip("/") + ".prev"
    if not os.path.exists(out_dir):
        os.rename(build_dir, out_dir)
        return prev
    if os.path.exists(os.path.join(out_dir, "manifest.json")):
        # files the user added since the build started would be deleted below; a swap that
        # stopped half way leaves files of the old master (.prev) and the new build (.next)
        from ..guards import UnsafePath, check_master_contents
        try:
            check_master_contents(out_dir, also=(prev, build_dir) if resume == "sync" else ())
        except UnsafePath as e:
            console.print(f"{e}\nThe new build stays in {build_dir}"
                          + ("." if resume == "sync" else "; the master is unchanged."),
                          style="red", markup=False, highlight=False)
            raise SystemExit(1) from None
    if resume != "sync" and os.path.exists(prev) and resume is None:
        _check_own(prev)                    # a snapshot that stopped is ours to replace
    # the build's files when the swap began: a file missing from them later is lost
    files = (_read_swap_mark(build_dir) or {}).get("files") if resume else None
    if not isinstance(files, list):
        files = _build_files(build_dir)
    stage = resume if resume in ("snapshot", "sync") else None    # the mark on disk
    try:
        if resume != "sync":
            _write_swap_mark(build_dir, "snapshot", files)
            stage = "snapshot"
            if os.path.exists(prev):
                rmtree_own(prev)
            shutil.copytree(out_dir, prev, copy_function=_link_or_copy)
        _write_swap_mark(build_dir, "sync", files)
        stage = "sync"
        n = _sync_into(build_dir, out_dir)
    except Exception as e:
        _swap_failed(e, stage, build_dir, out_dir, prev)
        raise SystemExit(1) from None
    except BaseException:
        if stage is None:
            console.print(f"This stopped before it changed the master: {out_dir} is unchanged, "
                          f"and the new build in {build_dir} isn't in place.",
                          style="red", markup=False, highlight=False, soft_wrap=True)
            raise
        console.print(f"This stopped while it copied the master to {prev}, before it changed the "
                      f"master: {out_dir} is unchanged." if stage == "snapshot" else
                      f"The new master was only partly in place at {out_dir} when this stopped.",
                      style="red", markup=False, highlight=False, soft_wrap=True)
        console.print(f"The next `fourier build` finishes putting it in place (the new build is "
                      f"in {build_dir}" + (")." if stage == "snapshot" else
                                           f", the previous master in {prev})."),
                      style="red", markup=False, highlight=False, soft_wrap=True)
        raise
    from ._app import stop_note
    stop_note(f"The new master is in place at {out_dir}.")
    _remove_build(build_dir)
    console.print(f"synced into {out_dir}: {n['same']:,} unchanged, {n['changed']:,} changed, "
                  f"{n['added']:,} added, {n['removed']:,} removed", markup=False, highlight=False)
    return prev


def _sync_into(build_dir, out_dir) -> dict:
    """_swap_in's update of the master from the build, manifest.json last (it says which
    files are Fourier's). A dot folder the build doesn't have is left as it is, and so is a
    dot file (.gitignore, a worktree's .git file) but for the ones macOS and Fourier make
    (_ours_hidden). Running it again after it stopped finishes the same update."""
    new_files, n = set(), dict(same=0, changed=0, added=0, removed=0)

    def put(src, dst, f):
        tmp = os.path.join(os.path.dirname(dst), f".{f}.fourier-swap")
        if os.path.lexists(tmp):
            os.remove(tmp)
        _link_or_copy(src, tmp)
        os.replace(tmp, dst)

    for root, dirs, files in os.walk(build_dir):
        rel_root = os.path.relpath(root, build_dir)
        odir = os.path.join(out_dir, rel_root)
        os.makedirs(odir, exist_ok=True)
        # a disk that folds names (APFS: case, an accent's Unicode form, "ß" and "ss") finds
        # "kick.wav" as the old "Kick.wav", and the clean-up below would delete it as a name the
        # build doesn't have: the old entry takes the build's spelling first
        names = set(os.listdir(odir))
        for d in dirs:
            old = _listed_as(odir, d, names)
            p = os.path.join(odir, old or d)
            if old not in (None, d) and os.path.isdir(p) and not os.path.islink(p):
                os.rename(p, os.path.join(odir, d))
        for f in files:
            rel = os.path.normpath(os.path.join(rel_root, f))
            if rel in (SWAP_MARK, SWAP_MARK + ".tmp"):
                continue
            new_files.add(rel)
            if rel == "manifest.json":
                continue                         # last, below
            src, dst = os.path.join(build_dir, rel), os.path.join(out_dir, rel)
            old = _listed_as(odir, f, names)
            if old not in (None, f):
                os.rename(os.path.join(odir, old), dst)
            had = os.path.exists(dst)
            if had and (os.path.samefile(src, dst) or (
                    os.path.getsize(src) == os.path.getsize(dst) and filecmp.cmp(src, dst, shallow=False))):
                n["same" if old == f else "changed"] += 1
                continue
            n["changed" if had else "added"] += 1
            put(src, dst, f)
    walked = []
    for root, dirs, files in os.walk(out_dir):
        # a dot folder the build doesn't have is the user's (.git, .stfolder): never entered
        rel_root = os.path.relpath(root, out_dir)
        dirs[:] = [d for d in dirs if not d.startswith(".")
                   or os.path.isdir(os.path.join(build_dir, rel_root, d))]
        walked.append(root)
        for f in files:
            rel = os.path.normpath(os.path.join(rel_root, f))
            if rel not in new_files and (not f.startswith(".") or _ours_hidden(f)):
                os.remove(os.path.join(root, f))
                n["removed"] += 1
    for root in reversed(walked):           # a folder after the ones in it
        if root != out_dir and not os.listdir(root):
            os.rmdir(root)
    src, dst = os.path.join(build_dir, "manifest.json"), os.path.join(out_dir, "manifest.json")
    if os.path.exists(src) and not (os.path.exists(dst) and os.path.samefile(src, dst)):
        put(src, dst, "manifest.json")
    return n


def _listed_as(folder, name, names) -> str | None:
    """The spelling the folder lists (names) for the entry the disk finds as `name`: another one
    where the disk takes the two as one name, None when it finds nothing. The disk decides; the
    names only say which entry to ask about first (two can be links to one file)."""
    from ..card import name_key
    path = os.path.join(folder, name)
    if name in names:
        return name
    if not os.path.exists(path):
        return None
    for x in sorted(names, key=lambda x: (name_key(x) != name_key(name), x)):
        p = os.path.join(folder, x)
        if os.path.exists(p) and os.path.samefile(p, path):
            return x
    return None


def _ours_hidden(name: str) -> bool:
    """A dot file a master update may remove: Finder's .DS_Store, an AppleDouble ._ twin, or a
    copy _sync_into left (.<name>.fourier-swap). Any other is the user's."""
    return name == ".DS_Store" or name.startswith("._") or name.endswith(".fourier-swap")


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return dst


def _print_scorecard(master_dir, always=False):
    """Score a built master against the Ableton ratings store; never blocks a build."""
    try:
        from ..packs.ratings import format_scorecard, save_scorecard, scorecard
        if not master_dir or not os.path.exists(os.path.join(master_dir, "manifest.json")):
            if always:
                say_plain(f"no manifest.json at {master_dir}", style="red")
            return
        sc = scorecard(master_dir)
        prev = save_scorecard(sc)
        t = sc["totals"]
        if always or t["rated"] or t["keeps_lost"] or t["misfiled_moved"]:
            for line in format_scorecard(sc, prev):
                console.print(line, markup=False, highlight=False)
    except Exception as e:
        from ..packs.state import Unreadable
        if always and isinstance(e, Unreadable):    # (`review score` is about nothing else)
            raise
        say_plain(f"scorecard skipped: {e}", style="yellow")


def _library_files() -> int:
    """The audio files under the library folders (doctor's count, capped), or 0."""
    try:
        from ..places import library_roots
        from ..ingest.survey import survey
        from .doctor import COUNT_CAP
        return survey(library_roots(), COUNT_CAP)[0]
    except Exception:
        return 0


def _dry_run(cats):
    from ..db.session import db_exists
    from ..packs.curate_config import CATEGORY_ORDER, LIBRARY_PER_MASTER
    from ..metadata.rows import usable_count
    from ..packs.dryrun import home_counts, plan
    cats = sorted(cats, key=lambda c: CATEGORY_ORDER.index(c) if c in CATEGORY_ORDER else 99)
    homes, n = None, 0
    if db_exists():                   # a dry run creates nothing, a database included
        from ..metadata.rows import outside_note
        with session_scope() as session:
            n = usable_count(session)
            other = outside_note(session)
            if other:
                console.print(other + ".", markup=False, highlight=False, soft_wrap=True)
            if n:
                homes = home_counts(session, log=lambda m: console.print(m, markup=False, highlight=False))
    from ..packs.scale import describe
    # before any analysis: size the master from the library's audio files (as doctor does),
    # or say it can't be sized yet
    files = 0 if n else _library_files()
    p = plan(cats, homes, samples=n if n else (files or None))
    if not n and files:
        p.pop("picks", None)                          # what it fills: once it's analyzed
    scaled = p.get("scale", 1) < 1
    if not n and not files:
        console.print("Can't size the master before the first scan: no audio files found in the "
                      "library folders yet (the budgets below are the style's).", highlight=False)
    t = Table(title="fourier build --dry-run", box=box.SIMPLE)
    cols: tuple[tuple[str, JustifyMethod], ...] = (
        ("Category", "left"), ("Budget", "right"), ("MB", "right"), ("Home samples", "right"),
        ("", "left"))
    for col, j in cols:
        t.add_column(col, justify=j)
    for r in p["rows"]:
        h = r["homes"]
        if scaled:
            short = f"of the style's {r['style_budget']:,}" + ("" if r["budget"] else "; left empty")
        else:
            short = "may run short" if h is not None and h < r["budget"] else ""
        t.add_row(r["category"], f"{r['budget']:,}", f"{r['mb']:,.0f}", "-" if h is None else f"{h:,}", short)
    console.print(t)
    if scaled:
        line = describe(n or files, p["files"], p["categories"], p["scale"])
        if not n:
            line = line.replace("usable samples", "audio files", 1) + " (from the files in the library " \
                "folders; the first build's analysis says how many are usable)"
        console.print(line + ".", highlight=False)
        size = (f"{p['total_mb']:,.0f} MB" if p["total_mb"] < 1000 else f"{p['total_mb'] / 1000:,.1f} GB")
        console.print(f"Budgets, scaled to this library: {p['files']:,} files, about {size} with the kits "
                      f"(+{p['sets_share']:.0%}); "
                      f"the style's own add up to {sum(r['style_budget'] for r in p['rows']):,}.",
                      highlight=False)
    else:
        console.print(f"Budgets: {p['files']:,} files, about {p['total_mb'] / 1000:,.1f} GB with the kits "
                      f"(+{p['sets_share']:.0%}).", highlight=False)
    if n and not scaled:
        console.print(describe(n, p["files"]) + ".", highlight=False)
        console.print(f"This library: up to about {round(p['picks']):,} files, {p['picks_mb'] / 1000:,.1f} GB, "
                      f"can be filled from its {n:,} analyzed samples (each category's budget or its "
                      f"home samples, whichever is fewer; none where they're under the category's "
                      f"minimum; a category's filters take more out).", highlight=False)
    if p["limit"]:
        mb, dev = p["limit"]
        fits = "fits" if p["total_mb"] <= mb else "doesn't fit: size = \"auto\" scales it down"
        console.print(f"Storage: {mb / 1000:,.1f} GB is the share of {dev}'s storage a master may use; "
                      f"the budgets' total {fits}.", markup=False, highlight=False)
    if scaled:
        console.print("Each category's budget follows its pool: all of a small one, about one in "
                      f"{LIBRARY_PER_MASTER} of a large one (or its scaled share of the style's budget, "
                      "if more).", highlight=False)
    else:
        console.print("A category short of its budget hands the rest to the others (size = \"auto\")."
                      if p["surplus"] else "A category short of its budget stays short (size = \"fixed\").",
                      highlight=False)
    if not n:
        console.print("What this library fills: known once it's analyzed (a build without "
                      "--dry-run does it first).", highlight=False)
    console.print("Home samples: the samples that call a category home, before its filters (an "
                  "instrument category: the candidates its own rules keep; wave categories have "
                  "none). Nothing was written.", highlight=False)
