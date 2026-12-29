"""fourier demo, and fourier doctor (check what a build needs)."""
from __future__ import annotations

import os
import platform
import shlex
import shutil
import sys
from pathlib import Path

import click

from ..ingest.survey import survey
from ._app import console, main

# doctor's levels: NEXT is what the first `fourier build` does itself (scan, analyze, index);
# only FAIL stops a build
OK, WARN, NEXT, FAIL, INFO = "OK", "WARN", "NEXT", "FAIL", "INFO"
LEVEL_STYLE = {OK: "green", WARN: "yellow", NEXT: "cyan", FAIL: "red", INFO: "blue"}


# --- demo --------------------------------------------------------------------------------
@main.command("demo", short_help="Try Fourier Samples on a generated library, in a sandbox folder.")
@click.option("--dir", "root", default=None, type=click.Path(file_okay=False),
              help="The sandbox folder: new, empty, or an earlier demo's (default: ./fourier-demo)")
def demo(root):
    """A first run that can't touch anything of yours: generate a small synthetic library,
    analyze it with stand-in data, build the master and render it for the Digitakt 2 and the
    M8, all inside one folder with its own Fourier home and config. Needs no samples, no
    model and no download; takes a minute or two.

    \b
      fourier demo
      fourier demo --dir /tmp/fourier-demo
    """
    from .. import demo as D
    try:
        r = D.run(root or D.DEFAULT_DIR, say=click.echo)
    except D.DemoError as e:
        click.secho(str(e), fg="red", err=True)
        raise SystemExit(1) from None
    for line in D.summary(r):
        click.echo(line)


# --- the library -------------------------------------------------------------------------
COUNT_CAP = 100_000      # audio files counted before it says "more than"


CLOUD_HINT = ('Finder: "Keep Downloaded" on the library folder; OneDrive: "Always keep on this '
              'device"')
# a library this small (files, or packs) fills only some categories: each needs at least a
# folder's minimum of usable samples (curate.families.MIN_PER_FAMILY, or SCALED_MIN_FILES when the
# master scales to the library), and one or two packs rarely cover more than a few kinds of
# sound
THIN_FILES, THIN_PACKS = 300, 3


def _folders_phrase(layout, rels, packs) -> str:
    """How the library's folders read in its detected layout (packs/vendors.py): " in 13
    pack folders", " in 6 sound-type folders", ", most of them loose in the library folder"."""
    from ..packs import vendors as V
    plural = lambda n, w: f"{n} {w}{'' if n == 1 else 's'}"
    if layout == V.FLAT:
        return ", most of them loose in the library folder"
    if layout == V.TYPES:
        tops = {r.split("/")[0] for r in rels if "/" in r}
        return f" in {plural(len(tops), 'sound-type folder')}"
    if layout == V.UMBRELLA:
        inner = {tuple(r.split("/")[:3]) for r in rels if r.count("/") >= 3}
        return f" in {plural(len(inner) or len(packs), 'pack folder')}"
    return f" in {plural(len(packs), 'pack folder')}"


def check_thin(roots) -> list[tuple]:
    """A WARN, with what to expect, when the library is small: fewer than THIN_FILES audio
    files or THIN_PACKS packs (vendor/pack folders)."""
    packs: set = set()
    rels: list = []
    files, _cloud = survey(roots, THIN_FILES * 20, packs, rels)
    from ..packs import vendors as V
    layout = V.detect(rels)["layout"]
    by_type = layout in (V.TYPES, V.FLAT)        # no packs in the path: only the file count says
    if not files or (files >= THIN_FILES and (files >= THIN_FILES * 20 or by_type or len(packs) >= THIN_PACKS)):
        return []
    from ..packs.curate import MIN_PER_FAMILY
    from ..packs.curate_config import LIBRARY_SCALE, SCALED_MIN_FILES
    lib = f"a small library ({files:,} audio files{_folders_phrase(layout, rels, packs)})"
    if LIBRARY_SCALE:
        return [(WARN, "library size",
                 f"{lib}: the master scales down to it, and a category builds "
                 f"from {SCALED_MIN_FILES} usable samples; the build names the categories it leaves "
                 f"empty, and `fourier why <file>` says why a sample was left out. More packs fill "
                 f"more categories.")]
    return [(WARN, "library size",
             f"{lib}: a build fills only the categories that have at least {MIN_PER_FAMILY} usable "
             f"samples (a folder's minimum) and leaves the rest empty, naming them; "
             f"`fourier why <file>` says why a sample was left out. More packs fill more categories.")]


# --- CLAP ---------------------------------------------------------------------------------


def cpu_only_torch() -> bool:
    """Linux without an NVIDIA GPU: the CPU build of PyTorch, without the CUDA libraries."""
    return sys.platform.startswith("linux") and shutil.which("nvidia-smi") is None


def clap_model_cached() -> bool:
    """Whether the pinned CLAP model is already downloaded (its files in the Hugging Face
    cache; looked up without contacting the Hub)."""
    from .enrich import clap_model_missing
    return not clap_model_missing()


def _say(text: str, **kw) -> None:
    """A line with a path in it: printed as it is (no markup, never folded mid-path; the
    terminal wraps it)."""
    console.print(text, markup=False, highlight=False, soft_wrap=True, **kw)


# --- doctor ------------------------------------------------------------------------------
def check_config() -> list[tuple]:
    from .. import layers
    from ..settings import ConfigError
    try:
        path = layers.find_config()
    except ConfigError as e:
        return [(FAIL, "config", str(e))]
    if path is None:
        return [(WARN, "config", "no fourier.toml (the README shows one); the code's defaults")]
    try:
        r = layers.resolve()
    except ConfigError as e:
        return [(FAIL, "config", f"{path}: {e}")]
    doc = layers._read(path)
    known = {"library", "devices", "overlay", "providers", "sononym_db",
             "output", "advanced", "add_categories"} | set(__import__("fourier.knobs", fromlist=["KNOBS"]).KNOBS)
    extra = sorted(set(doc) - known - set(layers.RETIRED))     # (a retired key warns in resolve)
    own = len(r.sources)
    out = [(OK, "config", f"{path} ("
                          + (f"{own} setting{'' if own == 1 else 's'} of your own; " if own else "")
                          + "`fourier config show` prints what it sets)")]
    if extra:
        out.append((WARN, "config keys", f"not keys fourier reads: {', '.join(extra)}"))
    return out


def _unreadable_files() -> dict:
    """{file: why} under the library folders left out as unreadable (still there)."""
    try:
        from ..ingest.importer import scan_errors
        from ..places import library_roots
        return {p: w for p, w in scan_errors(library_roots()).items() if os.path.lexists(p)}
    except Exception:
        return {}


def check_library(session, demo=None) -> list[tuple]:
    """The library folders, and with a database (session) its schema and samples; without
    one (a new machine), that nothing is scanned yet. In a demo (its folder), whose library is
    small by design and whose builds never scan, the size warning goes, and a database that
    is missing or empty means the demo didn't finish."""
    from sqlalchemy import text

    from ..places import PlacesError, library, library_roots
    try:
        roots, names = library()
    except PlacesError as e:
        return [(FAIL, "library", str(e))]
    if not roots and not names:
        return [(FAIL, "library", "no library in fourier.toml (the README shows one)")]
    out = []
    roots = library_roots()  # type: ignore[assignment]
    for r in roots:
        if not r.is_dir():  # type: ignore[attr-defined]
            out.append((FAIL, "library folder", f"{r}: missing"))
        elif not os.access(r, os.R_OK | os.X_OK):
            out.append((FAIL, "library folder", f"{r}: can't be read (its permissions)"))
        else:
            out.append((OK, "library folder", str(r)))
    from ..places import unplugged_links
    for link, target in unplugged_links(session):
        # why a build stops (cli/build._check_library_roots)
        out.append((FAIL, "linked folder",
                    f"A linked folder is unavailable: {link} -> {target} (a drive that isn't plugged "
                    f"in?). A build without it would leave out every sample there, so it stops until "
                    f"it's back."))
    has_audio = survey(roots, 1)[0] > 0
    if not has_audio and any(r.is_dir() for r in roots):  # type: ignore[attr-defined]
        from ..ingest.formats import readable_exts
        out.append((FAIL, "audio files", f"none in the library folders ({', '.join(readable_exts())})"))
    elif has_audio:
        out += [] if demo else check_thin(roots)
        out.append(check_layout(session, roots))
    unfinished = (FAIL, "samples in the database", "none: the demo didn't finish. "
                  f"`fourier demo --dir {shlex.quote(str(demo))}` makes it again") if demo else None
    if session is None and unfinished:
        return out + [unfinished]
    if session is None:
        from ..db.session import db_path_in_use
        return out + [(NEXT, "samples in the database",
                       f"none yet at {db_path_in_use()}: the first `fourier build` scans the library")]
    from ..db.migrations import LATEST, current
    v = current(session.get_bind())
    out.append((OK if v == LATEST else WARN, "database schema",
                f"version {v}" + ("" if v == LATEST else f"; this code knows {LATEST}: update fourier"
                                  if v > LATEST else f"; {LATEST} is current")))
    from ..metadata.rows import library_unscanned, outside_library
    n = session.execute(text("SELECT COUNT(*) FROM samples")).scalar() or 0
    other = len(outside_library(session)) if n else 0
    n -= other
    if not n and other and library_unscanned(session):
        out.append((NEXT, "samples in the database",
                    "none of this library's yet (the database holds another library's): the first "
                    "`fourier build` scans it"))
    elif not n and unfinished:             # a demo build that failed leaves an empty database
        out.append(unfinished)
    else:
        out.append((OK if n else NEXT, "samples in the database",
                    f"{n:,}" + ("" if n else ": the first `fourier build` scans the library")))
    bad = _unreadable_files()
    if bad:
        shown = "; ".join(f"{p} ({w})" for p, w in list(bad.items())[:3])
        out.append((WARN, "unreadable files",
                    f"{len(bad):,} audio file{'' if len(bad) == 1 else 's'} the analysis couldn't read "
                    f"(damaged), left out of every build: {shown}"
                    + (f"; ... and {len(bad) - 3:,} more" if len(bad) > 3 else "")))
    if other:
        out.append((INFO, "other libraries",
                    f"{other:,} more sample{'' if other == 1 else 's'} in this home's database "
                    f"{'is' if other == 1 else 'are'} under none of this config's library folders "
                    f"(another config's library): builds and these counts leave them out"))
    return out


def check_layout(session, roots) -> tuple:
    """One line on whose vendor cap a sample counts toward (packs/vendors.py): with vendors =
    "auto" the layout detected in each library folder (from the database once scanned, else
    from the files), with "first-folder" that the first folder is the vendor."""
    from ..packs import vendors as V
    if V.mode() != V.AUTO:
        return (OK, "library layout", "vendors = \"first-folder\": the first folder under the library "
                                      "folder is each sample's vendor (\"auto\" detects the layout)")
    return (OK, "library layout", V.describe(V.layouts(session, roots)))


CLOUD_SCAN_MAX = 300_000      # audio files doctor checks for cloud-only placeholders


def check_cloud_only(roots=None, cap: int = CLOUD_SCAN_MAX) -> list[tuple]:
    """How many of the library's audio files a cloud drive keeps only online (one lstat each,
    the first `cap` files of a larger library)."""
    from ..places import PlacesError, library_roots
    if roots is None:
        try:
            roots = library_roots()
        except PlacesError:
            return []
    if not any(os.path.isdir(r) for r in roots):
        return []
    seen, cloud = survey(roots, cap)
    part = f" (the first {seen:,} checked)" if seen >= cap else ""
    if not cloud:
        return [(OK, "cloud-only files", f"none of {seen:,} audio files{part}")]
    return [(WARN, "cloud-only files",
             f"{cloud:,} of {seen:,} audio files{part} aren't on this machine: a build downloads "
             f"the ones it picks and stops if it can't, analysis skips them (fourier tools "
             f"analyze --download fetches them). {CLOUD_HINT}")]


def check_providers(session, demo=None) -> list[tuple]:
    from ..ingest.ableton_tags import latest_live_db
    from ..metadata import providers as P
    from ..places import sononym_db
    from ..ingest.sononym import missing
    out = []
    why = missing()
    out.append((FAIL, "Sononym", why) if why else (OK, "Sononym", str(sononym_db())))
    if demo:                    # the demo's library has no Live tags, whatever this Mac has
        out.append((INFO, "Live's file index", "the demo doesn't use one"))
    else:
        live = latest_live_db()
        out.append((OK, "Live's file index", live or "not found (optional)"))
    try:
        P.configured()
    except P.ProviderError as e:
        return out + [(FAIL, "providers", str(e))]
    if session is None:
        return out
    try:
        out.append((OK, "providers", ", ".join(P.names(session))))
    except Exception as e:           # a provider named in fourier.toml without its data
        out.append((FAIL, "providers", str(e)))
    return out


# the analysis steps whose coverage a column shows (the others run on a subset of samples)
ANALYSIS_COLUMNS = (("derived", "derived_computed_at"), ("librosa", "computed_at"),
                    ("clap", "clap_embedding"))


def _counts(s) -> dict:
    from sqlalchemy import text

    from ..metadata.rows import not_missing
    from .enrich import EVENTS_MAX_S
    # the steps every sample (or every one up to a length) goes through, by the column each fills
    every = (("events", "events_computed_at", f"s.duration_s IS NULL OR s.duration_s <= {EVENTS_MAX_S}"),)
    one = lambda sql: s.execute(text(sql)).scalar() or 0
    # samples marked missing aren't counted: their files aren't there to analyze
    joined = ("FROM samples s LEFT JOIN sample_features f ON f.sample_id = s.id "
              f"WHERE {not_missing('s.id')} AND ")
    total = present_count(s)
    out = {}
    for step, col in ANALYSIS_COLUMNS:
        try:
            out[step] = one(f"SELECT COUNT(*) {joined}f.{col} IS NULL")
        except Exception:
            out[step] = total
    for step, col, where in every:
        out[step] = one(f"SELECT COUNT(*) {joined}({where}) AND f.{col} IS NULL")
    # every sample the quality step's rule hasn't measured (librosa_features.CLIP_RULE): new
    # ones, and once after an update that changes the rule, all of them (but those marked
    # missing, as for every step)
    from ..analysis.librosa_features import CLIP_RULE
    try:
        out["quality"] = one(f"SELECT COUNT(*) {joined}(f.clip_rule IS NULL OR f.clip_rule < {CLIP_RULE})")
    except Exception:
        out["quality"] = one(f"SELECT COUNT(*) {joined}f.is_clipped IS NULL")
    from .enrich import own_pending           # a share of the library: its own count
    out["own"] = own_pending(s)
    return out


def present_count(s) -> int:
    """The samples in the database not marked missing (missing_files)."""
    from sqlalchemy import text

    from ..metadata.rows import not_missing
    return s.execute(text(f"SELECT COUNT(*) FROM samples s WHERE {not_missing('s.id')}")
                     ).scalar() or 0


def pending_analysis(session=None) -> dict:
    """{step: samples it hasn't analyzed yet}, for each step that can count them. Two counts
    apart say how many samples a run of a step read (its rate)."""
    from ..db.session import session_scope
    if session is not None:
        return _counts(session)
    try:
        with session_scope() as s:
            return _counts(s)
    except Exception:
        return {}


def check_analysis(session, demo=None) -> list[tuple]:
    """Each step's coverage: NEXT while it isn't done (a build analyzes what's new first). A
    demo's build analyzes nothing: its analysis is the stand-in the demo wrote."""
    if session is None:
        return []
    total = present_count(session)
    if not total:
        return []
    if demo:
        return [(INFO, "analysis", "the demo's stand-in data, which its builds read as they are "
                                   "(they analyze nothing)")]
    pending = pending_analysis(session)

    return [(OK if pending[step] == 0 else NEXT, f"analysis: {step}",
             f"{total - pending[step]:,} of {total:,}"
             + ("" if pending[step] == 0 else ": `fourier build` analyzes the rest first"))
            for step, _col in ANALYSIS_COLUMNS]


def analysed_count(session) -> int:
    """Samples with a CLAP embedding, less the ones marked missing: the ones a build
    can place (metadata.rows.usable_count, what the library scale counts)."""
    if session is None:
        return 0
    from ..metadata.rows import usable_count
    return usable_count(session)


# a first build's analysis and curation per sample, roughly, on an Apple silicon Mac (CLAP
# on its GPU): what doctor's one line on its time says. Without a GPU CLAP runs on the CPU,
# about NO_GPU_SLOWER times as long.
FIRST_BUILD_S_PER_SAMPLE = 0.1
NO_GPU_SLOWER = 3


def has_gpu() -> bool:
    """Whether CLAP gets a GPU, without importing PyTorch: an Apple silicon Mac's (MPS), or
    an NVIDIA one on Linux (cpu_only_torch)."""
    if sys.platform == "darwin":
        return platform.machine() == "arm64"
    return not cpu_only_torch()


def first_build_time(n: int, gpu: bool = True) -> str:
    """How long a first build of n samples takes, in words, at FIRST_BUILD_S_PER_SAMPLE
    (NO_GPU_SLOWER times that without a GPU)."""
    h = n * FIRST_BUILD_S_PER_SAMPLE * (1 if gpu else NO_GPU_SLOWER) / 3600
    return f"about {h:.0f} hours" if h >= 1.5 else "about an hour" if h >= 0.5 else "under half an hour"


def master_size_row(n: int, analyzed: bool = True) -> tuple:
    """The doctor line on how big the master will be for a library of n samples (analyzed,
    else audio files counted before any analysis): scaled down to a small library (scale =
    "library", packs/scale.py), else the budgets."""
    from ..packs import scale
    budgets = scale.live_budgets()
    f = scale.factor(n)
    if f < 1:
        # (how many categories it fills takes the samples' homes: `fourier build --dry-run`)
        line = scale.describe(n, sum(scale.estimate(budgets, n).values()), f=f)
    else:
        line = scale.describe(n, sum(budgets.values()))
    if not analyzed:
        line = line.replace("usable samples", "audio files", 1)
    return (OK, "master size", line)


def check_size(session=None, demo=None) -> list[tuple]:
    """How big the master will be, and before the first analysis, how long a first build
    takes (first_build_time) for the library's readable audio files. A demo that has no
    analysis didn't finish (check_library says so): no estimate for it."""
    from ..places import PlacesError, library_roots
    from ..settings import ConfigError
    n = analysed_count(session)
    if n:
        return [master_size_row(n)]
    if demo:
        return []
    try:
        files, _cloud = survey(library_roots(), COUNT_CAP)
    except (PlacesError, ConfigError):
        files = 0
    if not files:
        return []
    new = max(0, files - len(_unreadable_files()))
    gpu = has_gpu()
    return [(INFO, "first build", f"a first build of {new:,} samples takes {first_build_time(new, gpu)}"
             + ("" if gpu else " (no GPU, so CLAP runs on the CPU)")),
            master_size_row(files, analyzed=False)]


def check_clap(session, demo=None) -> list[tuple]:
    """The [clap] extra and the model (a build embeds its prompts with the model, and analyze
    its samples; clap_features.MODEL_GET downloads it) and the index: FAIL without the extra, and without
    the model where a build would stop (enrich.model_need), else WARN; WARN when the index is
    behind the database (a build refreshes it). A demo needs no model: its CLAP is a stand-in."""
    from ..paths import clap_index_path
    from ..analysis.clap_features import EXTRA_GET, MODEL_GET
    from .enrich import clap_extra_missing
    if demo:
        out = [(INFO, "CLAP model", "the demo needs none: its CLAP is a stand-in")]
    elif clap_extra_missing():
        out = [(FAIL, "CLAP model", f"not installed, and a build needs it: {EXTRA_GET}")]
    elif not clap_model_cached():
        from .enrich import model_need
        why = model_need()           # the build's own decision: FAIL only where it stops
        text = ("the software is installed; the model isn't downloaded: "
                + MODEL_GET)
        out = [(FAIL, "CLAP model", f"{text}; a build needs it ({why})") if why else
               (WARN, "CLAP model", f"{text}; a build goes on without it, and new samples get "
                                    f"no CLAP readings until then")]
    else:
        out = [(OK, "CLAP model", "installed")]
    idx = clap_index_path()
    n_db = analysed_count(session)
    if idx.exists():
        from ..analysis.clap_features import load_index_fast
        n_idx = len(load_index_fast(ids_only=True)[0])
        out.append((OK if n_idx >= n_db else WARN, "CLAP index",
                    (f"{n_idx:,} of {n_db:,} embeddings" if n_idx <= n_db else
                     f"{n_idx:,} embeddings, {n_db:,} of them this library's usable samples")
                    + ("" if n_idx >= n_db else " (a build refreshes it)")))
    elif n_db:
        out.append((WARN, "CLAP index", f"none at {idx} yet; a build makes it from the {n_db:,} embeddings"))
    else:
        out.append((NEXT, "CLAP index", f"none yet at {idx}: the first `fourier build` makes it"))
    return out


# the package's generic profiles: unverified on purpose (no device, no manual), so doctor
# names them as INFO, where a device's own unverified profile is a WARN
GENERIC_PROFILES = ("generic_folder", "generic_sd_card")


def check_devices(devices: list[str]) -> list[tuple]:
    from ..devices.loader import DeviceLoader
    from ..knobs import limit_problem
    from ..packs.curate_config import CATEGORY_ORDER
    if not devices:
        return [(WARN, "devices", "none in fourier.toml (devices = [...])")]
    out = []
    for d in devices:
        try:
            p = DeviceLoader().load(d)
        except Exception as e:
            out.append((FAIL, f"device: {d}", str(e)))
            continue
        why = limit_problem(p, CATEGORY_ORDER)
        if why:                      # a build stops on it (cli/build.py)
            out.append((FAIL, f"device: {d}", why))
            continue
        detail = f"{p.name}, {p.sample_rate} Hz / {p.bit_depth}-bit, load: {p.load}"
        generic = d in GENERIC_PROFILES
        if not p.verified:
            detail += ("; a generic starting point, unverified by design (it describes no device)"
                       if generic else "; unverified profile (no manual behind it)")
        if p.load == "card-sync" and p.card_dir:
            from ..platforms import mount_points
            mounted = [v for v in mount_points() if (v / p.card_dir.lstrip("/")).is_dir()]
            detail += f"; mounted at {mounted[0]}" if mounted else "; card not mounted"
        out.append((OK if p.verified else INFO if generic else WARN, f"device: {d}", detail))
        for msg in p.warnings:
            out.append((WARN, f"device: {d}", msg))
    return out


def check_output() -> list[tuple]:
    from ..places import PlacesError, master_dir, publish_root, renders_dir
    try:
        where = (("master", master_dir()), ("publish root", publish_root()),
                 ("renders", renders_dir()))
    except PlacesError as e:
        return [(FAIL, "output", str(e))]
    out = []
    for label, p in where:
        near = Path(p)
        while not near.exists() and near != near.parent:      # the nearest folder that exists
            near = near.parent
        ok = near.is_dir() and os.access(near, os.W_OK)
        note = "" if Path(p).exists() else " (will be created)"
        out.append((OK if ok else FAIL, f"output: {label}", p + (note if ok else f": can't write in {near}")))
        if label == "master":
            from ..places import master_library_problem
            got = master_library_problem(p)
            if got and got[0] == "fail":       # a build stops on it before anything is written
                out.append((FAIL, "output: master", got[1]))
        inside = _inside_library(p)
        if inside:
            out.append((INFO, f"output: {label}", f"inside the library folder {inside}: Sononym or Live may "
                        "index it, and the scan skips it, so Fourier never takes its own files back in"))
    return out


def _inside_library(path) -> str | None:
    """The library folder this output folder sits in, else None."""
    from ..places import library_roots
    real = os.path.realpath(os.path.expanduser(str(path)))
    try:
        roots = library_roots()
    except Exception:
        return None
    for r in roots:
        root = os.path.realpath(os.path.expanduser(str(r)))
        if real != root and real.startswith(root.rstrip(os.sep) + os.sep):
            return str(r)
    return None


def doctor_rows() -> list[tuple]:
    """(level, what, detail) for everything a build needs, without creating a database on a
    new machine. In a shell pointed at the demo, what the demo's builds need."""
    from ..db.session import db_exists, session_scope
    from ..demo import active
    from ..places import PlacesError
    from ..places import devices as configured_devices
    demo = active()
    try:
        devs = configured_devices()
    except PlacesError as e:
        devs = []
        _say(str(e), style="red")
    rows = check_config()
    if db_exists():
        with session_scope() as session:
            rows += check_library(session, demo) + check_cloud_only() + check_providers(session, demo)
            rows += check_analysis(session, demo)
            rows += check_clap(session, demo)
            rows += check_size(session, demo)
    else:       # a new machine: say what's missing without creating the database
        rows += check_library(None, demo) + check_cloud_only() + check_providers(None, demo)
        rows += check_clap(None, demo) + check_size(None, demo)
    return rows + check_devices(devs) + check_output()


@main.command("doctor", short_help="Check what a build needs.")
@click.pass_context
def doctor(ctx):
    """Check what a build needs: the config, the library and its database (and how many of
    its files a cloud drive keeps only online), the providers (Sononym, Live), the analysis,
    the CLAP model and index, the master's size and the devices. OK is ready, WARN worth a
    look, NEXT what the first build does itself (scan, analyze, index) and FAIL what would
    stop a build; it exits non-zero only on a FAIL.

    \b
      fourier doctor
    """
    err = (ctx.find_root().obj or {}).get("config_error")
    if err:                        # nothing else can be checked until the config loads
        from ._app import config_args, config_fix
        fix = config_fix(err, config_args(ctx))
        print_rows([(FAIL, "config", err + (f". {fix}" if fix else ""))])
        raise SystemExit(1)
    from ._app import read_only_config
    read_only_config()
    rows = doctor_rows()
    print_rows(rows)
    if any(r[0] == NEXT for r in rows) and not any(r[0] == FAIL for r in rows):
        console.print("NEXT lines are what the first `fourier build` does itself.", highlight=False)
    if any(r[0] == FAIL for r in rows):
        raise SystemExit(1)


def print_rows(rows) -> None:
    """One line per check, never hard-wrapped (a path in it isn't broken mid-path when the
    output is narrow or piped; the terminal folds a long line)."""
    from rich.markup import escape
    for level, what, detail in rows:
        c = LEVEL_STYLE[level]
        console.print(f"[{c}]{level:<4}[/{c}]  {escape(what)}: {escape(str(detail))}", highlight=False,
                      soft_wrap=True)

