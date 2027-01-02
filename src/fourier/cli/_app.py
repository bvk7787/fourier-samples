"""The root command group, config resolution, and what every command module shares."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

import click
from rich.console import Console

from .. import journal

console = Console()
notes = Console(stderr=True)    # notes beside a command's own output, which may be JSON
log = logging.getLogger("fourier")


def _table_cols(table_name: str) -> set[str]:
    """Return column names for a table — cross-DB, no PRAGMA."""
    from ..db.session import get_engine, table_columns
    return table_columns(get_engine(), table_name) or set()


def _resolve_config(ctx, config_path):
    """Resolve the config layers once, before any curation module is imported, and hand
    them to this process and its workers as $FOURIER_RESOLVED_CONFIG (fourier/layers.py).
    A resolved config already in the environment (the golden harness, a parent process)
    wins. Any config error stops here, not mid-build."""
    from ..settings import ENV, ConfigError, load_all_and_check
    try:
        if config_path:
            # the keys that aren't settings (library, output) are read wherever they're
            # needed, workers included, from the fourier.toml find_config() names
            from .. import layers
            os.environ[layers.ENV_CONFIG] = str(layers.find_config(config_path).resolve())
        if os.environ.get(ENV):
            if config_path:
                console.print(f"[yellow]${ENV} is set, so --config is ignored[/yellow]")
        else:
            from .. import layers
            note = None if config_path else layers.demo_config_note()
            if note:
                console.print(note, style="yellow", markup=False, highlight=False, soft_wrap=True)
            if config_path or layers.find_config() is not None:
                r = layers.resolve(config_path)
                ctx.obj["resolved"] = r
                for w in r.warnings:
                    console.print(w, style="yellow", markup=False, highlight=False, soft_wrap=True)
                if r.values:
                    if ctx.invoked_subcommand == "config":
                        # config only reads: its modules still see the values (config explain
                        # categories lists an overlay's added folders), but from a throwaway
                        # file, so it leaves nothing under $FOURIER_HOME/run
                        tmp = tempfile.mkdtemp(prefix="fourier-config-")
                        ctx.call_on_close(lambda: shutil.rmtree(tmp, ignore_errors=True))
                        os.environ[ENV] = str(layers.write(r, Path(tmp)))
                    else:
                        from ..paths import home_path
                        run = home_path("run")
                        made = [d for d in (run.parent, run) if not d.exists()]
                        new = not (run / f"resolved-{r.hash}.json").exists()
                        os.environ[ENV] = str(layers.write(r))
                        # a command that turns out to only read (build --dry-run) takes it back
                        ctx.obj["resolved_written"] = (os.environ[ENV], new, made)
        if os.environ.get(ENV):
            load_all_and_check()
    except ConfigError as e:
        if ctx.invoked_subcommand in CONFIG_ERROR_OK:
            ctx.obj["config_error"] = str(e)
            return
        say_config_error(str(e), config_path)
        raise SystemExit(2) from None


def say_plain(message, **kw) -> None:
    """A line with a path, a file, pack or folder name or a value in it (the curation code's
    log lines too), printed as it is: Rich would read "[bonus]" or a regex's "[a-z]" as
    markup and drop it."""
    console.print(message, markup=False, highlight=False, **kw)


def config_fix(config_path: str | None = None) -> str | None:
    """Where to see a config, when --config (config_path) or $FOURIER_CONFIG names one that
    isn't there. An error in one that's there names its file and line itself."""
    from .. import layers
    from ..settings import ConfigError
    try:
        layers.find_config(config_path)
    except ConfigError:              # named, and not there: nothing to edit yet
        return "Write it first: the README shows one."
    return None


def say_config_error(err: str, config_path: str | None = None) -> None:
    console.print(f"config: {err}", style="red", markup=False, highlight=False, soft_wrap=True)
    fix = config_fix(config_path)
    if fix:
        console.print(fix, markup=False, highlight=False, soft_wrap=True)


def config_args(ctx) -> str | None:
    """The --config the root command was given, if any."""
    return ((ctx.find_root().obj or {}).get("config_args") or (None,))[0]


def config_error_stop(ctx) -> None:
    """For a command that tolerates a broken config (CONFIG_ERROR_OK) but needs it here."""
    err = (ctx.find_root().obj or {}).get("config_error")
    if err:
        say_config_error(err, config_args(ctx))
        raise SystemExit(2)


def read_only_config(ctx=None) -> None:
    """For a command that writes nothing (build --dry-run, doctor, why, diff, render --check
    and --dry-run, publish --dry-run, tools analyze --status): the resolved config this run
    wrote under $FOURIER_HOME/run moves to a temporary folder removed on exit, and the
    folders it made for it go, as `fourier config` has it. Called first thing, so an early
    exit leaves nothing either."""
    from ..settings import ENV
    ctx = ctx or click.get_current_context(silent=True)
    if ctx is None:
        return
    root = ctx.find_root()
    path, new, made = (root.obj or {}).get("resolved_written") or (None, False, [])
    if not path or not new:
        return
    tmp = tempfile.mkdtemp(prefix="fourier-config-")
    moved = Path(tmp) / Path(path).name

    def done():
        shutil.rmtree(tmp, ignore_errors=True)
        if os.environ.get(ENV) == str(moved):     # a later command in this process resolves anew
            os.environ.pop(ENV, None)
    root.call_on_close(done)
    shutil.move(path, moved)
    os.environ[ENV] = str(moved)
    for d in reversed(made):          # the run folder, then the home, when this run made them
        try:
            Path(d).rmdir()
        except OSError:
            pass
    root.obj["resolved_written"] = None


def _check_home() -> None:
    """$FOURIER_HOME naming a folder that isn't there: on a volume that isn't mounted, stop
    before anything is written (a new home would start on the system disk, under the empty
    mount point); elsewhere, say once that this is a new, empty home."""
    env = os.environ.get("FOURIER_HOME")
    if not env:
        return
    from ..paths import fourier_home
    home = fourier_home()
    if home.exists():
        return
    from ..platforms import unmounted_volume
    vol = unmounted_volume(home)
    if vol is not None:
        console.print(f"FOURIER_HOME is {home}, on {vol}, which isn't mounted. Nothing was "
                      f"written: connect that drive (or point FOURIER_HOME at the home you "
                      f"use) and run this again.", style="red", markup=False, highlight=False,
                      soft_wrap=True)
        raise SystemExit(1)
    notes.print(f"Note: FOURIER_HOME is {home}, which doesn't exist yet: this is a new, "
                f"empty Fourier home (no database, analysis or ratings). If your home is "
                f"somewhere else, point FOURIER_HOME there.", style="yellow", markup=False,
                highlight=False, soft_wrap=True)


def _settle() -> None:
    """Finishes an accept or undo that was cut off, before anything reads the settings, in a process of its own, so that this one
    meets only the finished home."""
    from .. import homelock
    if doc := journal.going():
        if homelock.holder():
            notes.print(f"The {doc['kind']} of a trial is being finished right now. Run this again in a moment.", style="yellow")
            raise SystemExit(1)
        # (on stderr, its own process's lines too: this command's output may be JSON)
        notes.print(f"The {doc['kind']} of a trial was cut off: finishing it first.", style="yellow", markup=False, highlight=False)
        env = {k: v for k, v in os.environ.items() if k != "FOURIER_RESOLVED_CONFIG"}
        src = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [src, env.get("PYTHONPATH")]))
        if subprocess.run([sys.executable, "-P", "-m", "fourier", "trial", "finish"], env=env, stdout=sys.stderr, check=False).returncode:
            raise SystemExit(1)
    journal.seen()


def hold_home(ctx=None, outputs=(), reads=()) -> None:
    """For a command that writes the home or what it feeds (build, scan, analyze, render,
    sync, publish): hold the home's lock until the command ends (fourier/homelock.py), or stop
    at once, naming the run that holds it. outputs: the places the command writes, each locked
    exclusively; reads: those it reads that another run may write, each locked shared. A run
    with another home that shares one stops as well:

      build    writes the master it builds into (its .next and .prev sit beside it)
      render   reads the master or release; writes its render folders and the device's lock
      publish  reads the master; writes the publish root
      sync     reads the render and the export of your sets; writes the device's lock and the
               card folders
      export   writes the export of your sets

    Scan and analyze write only the home. Read-only commands and dry runs never call it."""
    from .. import homelock
    ctx = ctx or click.get_current_context(silent=True)
    command = "fourier"
    if ctx is not None:
        command = " ".join(["fourier", *ctx.command_path.split()[1:]])
    try:
        homelock.hold(command, outputs=outputs, reads=reads)
    except (homelock.HomeBusy, homelock.NoLocks) as e:
        console.print(f"{command} stopped: {e}", style="red", markup=False, highlight=False,
                      soft_wrap=True)
        raise SystemExit(1) from None
    if ctx is not None:
        ctx.find_root().call_on_close(homelock.release)
    if journal.moved_on():
        console.print(f"{command} stopped: a trial was accepted or undone just now, and this command had read the settings before. "
                      f"Run it again.", style="red", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1)


def answers_in(always=False) -> None:
    """For a command that reads your ratings: work them out from the answer log, with the listening
    apps' new answers in it (packs/answers.py). Names each answer that isn't used; always: says so when all are."""
    from ..packs import answers
    answers.there()
    if not answers.on():
        return
    took, told = answers.catch_up()
    names = answers.unused(took, told)
    for name in names:
        say_plain(name, soft_wrap=True)
    n = len(took["waiting"]) + len(took["unread"]) + len(told["lost"])
    if n or always:
        say_plain(f"{n:,} answers unused; {len(took['taken']):,} new ones taken in")


# ---------------------------------------------------------------------------
# Root group
# ---------------------------------------------------------------------------

HELP_WIDTH = 100


def _help_width() -> int | None:
    """Help text wraps at the terminal's width (at most HELP_WIDTH); piped or redirected,
    there is no terminal, so at HELP_WIDTH rather than click's 80-column fallback."""
    try:
        return None if sys.stdout.isatty() else HELP_WIDTH
    except (AttributeError, ValueError):     # a replaced or closed stdout
        return HELP_WIDTH


ARGS_KEY = "fourier.command_args"     # what follows the command's name (SectionedGroup.parse_args)


def _help_asked(ctx) -> bool:
    """`fourier <command> ... --help`, or a group named with no command under it: click prints
    help and runs nothing, so the root resolves no config for it (a broken one says so when
    a command runs)."""
    args = ctx.meta.get(ARGS_KEY, [])
    args = args[:args.index("--")] if "--" in args else args
    if any(a in ctx.help_option_names for a in args):
        return True
    cmd = ctx.command.get_command(ctx, ctx.invoked_subcommand or "")
    return isinstance(cmd, click.Group) and not args


# commands that set up their own home and config: the root doesn't resolve the user's
# config or open the user's database for them
SELF_CONTAINED = ("demo",)
# commands that read only the paths they're given: no home, config or database at all
STANDALONE = (("tools", "squid-check"),)
# commands that still run with a config that doesn't load (each says so where it matters)
CONFIG_ERROR_OK = ("config", "doctor")

# `fourier --help` lists the commands in these sections, in this order
SECTIONS = (
    ("Get started", ("demo", "doctor")),
    ("Build and load", ("build", "trial", "render", "sync", "sets")),
    ("Releases", ("publish", "releases")),
    ("Look inside", ("why", "verify", "diff")),
    ("Settings", ("config", "devices")),
    ("Listen and rate", ("review",)),
    ("Advanced", ("tools",)),
)


# what a Ctrl-C at this point of the running command leaves behind, and what carries on
# from there (stop_note); the root prints it when a Ctrl-C stops the command
_STOP_NOTE: list = [None]


def stop_note(note) -> None:
    """Set the line a Ctrl-C from here on ends with: what's kept and the command that carries
    on. note: text, a function returning it (read when the Ctrl-C comes), or None."""
    _STOP_NOTE[0] = note


def stopped_by_user() -> None:
    """The last lines after a Ctrl-C: in place of click's bare "Aborted!", what's kept and the
    command that carries on (stop_note)."""
    note = _STOP_NOTE[0]
    _STOP_NOTE[0] = None
    try:
        note = note() if callable(note) else note
    except Exception:                          # noqa: BLE001 (stopping anyway)
        note = None
    console.print()
    console.print("Stopped (Ctrl-C)." + (f" {note}" if note else ""), style="yellow",
                  markup=False, highlight=False, soft_wrap=True)


def user_errors() -> tuple:
    """The errors that mean a setting or a file of the user's is wrong (a config, a device
    profile, a device lock, the Squid's bank set templates) or that
    the CLAP model isn't downloaded: each says what and where, so it ends
    in its own message, with no bug report."""
    from ..analysis.clap_features import ClapModelMissing
    from ..db.migrations import OlderHomeError
    from ..db.session import DuckDBHomeError
    from ..devices.loader import DeviceProfileError
    from ..packs.device_lock import LockClash
    from ..packs.frozen import FrozenError
    from ..packs.samples_ii import RecipeError
    from ..packs.squid import TemplateError
    from ..journal import Unfinished
    from ..packs.state import Unreadable
    from ..places import PlacesError
    from ..settings import ConfigError
    from ..taxonomy import TaxonomyError
    return (ClapModelMissing, ConfigError, DeviceProfileError, DuckDBHomeError, FrozenError, LockClash, OlderHomeError,
            PlacesError, RecipeError, TaxonomyError, TemplateError, Unfinished, Unreadable)


def _command(ctx, e: BaseException) -> str:
    """`fourier <command>` that was running when e was raised."""
    cmd = " ".join(["fourier", *([ctx.invoked_subcommand] if ctx.invoked_subcommand else [])])
    for frame, _line in traceback.walk_tb(e.__traceback__):     # the command that was running
        c = frame.f_locals.get("ctx")
        if isinstance(c, click.Context) and c.info_name:
            cmd = " ".join(["fourier", *c.command_path.split()[1:]])
    return cmd


def said(ctx, e: Exception) -> None:
    """One plain line for a user error (user_errors), and how to open a config it names."""
    msg = " ".join(str(e).split()) or type(e).__name__
    console.print(f"{_command(ctx, e)} stopped: {msg}", style="red", markup=False,
                highlight=False, soft_wrap=True)
    from ..settings import ConfigError
    fix = config_fix(config_args(ctx)) if ".toml" in msg or isinstance(e, ConfigError) else None
    if fix:
        console.print(fix, markup=False, highlight=False, soft_wrap=True)


def say_unwritable(cmd: str, e: BaseException) -> bool:
    """For a permission error or a read-only drive: one plain line naming the folder, and what
    to do (guards.unwritable). False, saying nothing, for any other error."""
    from ..guards import unwritable
    plain = unwritable(e)
    if not plain:
        return False
    console.print(f"{cmd} stopped: {plain[0]}.", style="red", markup=False, highlight=False,
                  soft_wrap=True)
    console.print(f"{plain[1]}, then run this again.", markup=False, highlight=False,
                  soft_wrap=True)
    return True


def unhandled(ctx, e: Exception) -> None:
    """One plain line for an error no command handled, the traceback kept in a file for a
    bug report."""
    cmd = _command(ctx, e)
    if say_unwritable(cmd, e):            # a folder of the user's: nothing for a bug report
        return
    if isinstance(e, FileNotFoundError) and e.filename:
        what = f"{e.filename} doesn't exist"
    else:
        what = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    saved = None
    try:
        from ..paths import fourier_home
        d = fourier_home() / "logs"
        d.mkdir(parents=True, exist_ok=True)
        saved = d / f"error-{datetime.now().strftime('%Y%m%d-%H%M%S')}.txt"
        saved.write_text("".join(traceback.format_exception(e)))
    except Exception:                            # noqa: BLE001
        saved = None
    console.print(f"{cmd} stopped: {what}", style="red", markup=False, highlight=False,
                  soft_wrap=True)
    console.print("`fourier doctor` checks what's missing." + (
        f" The details, for a bug report: {saved}" if saved else ""), markup=False,
        highlight=False, soft_wrap=True)


class SectionedGroup(click.Group):
    """The root group: `fourier --help` lists its commands under SECTIONS' titles, in that
    order (a command no section names goes under "Other"), with one column width for all.
    An error no command handled ends in one plain line and where the details went, not a
    Python traceback (`fourier -v` shows it)."""

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except KeyboardInterrupt:
            stopped_by_user()
            raise SystemExit(130) from None
        except (click.exceptions.ClickException, click.exceptions.Abort, click.exceptions.Exit,
                SystemExit):
            raise
        except Exception as e:                     # noqa: BLE001 (the last stop before a traceback)
            if ctx.params.get("verbose"):
                raise
            from ..packs.state import as_unreadable
            if isinstance(plain := as_unreadable(e), user_errors()):
                said(ctx, plain)
                raise SystemExit(2) from None
            unhandled(ctx, e)
            raise SystemExit(1) from None

    def parse_args(self, ctx, args):
        rest = super().parse_args(ctx, args)
        ctx.meta[ARGS_KEY] = list(rest)       # click takes them back before main() runs
        return rest

    def list_commands(self, ctx):
        named = [n for _t, names in SECTIONS for n in names if n in self.commands]
        return named + sorted(set(self.commands) - set(named))

    def format_commands(self, ctx, formatter):
        listed = {n: c for n in self.list_commands(ctx)
                  if (c := self.get_command(ctx, n)) is not None and not c.hidden}
        if not listed:
            return
        width = max(map(len, listed))
        limit = formatter.width - 6 - width
        sections = [(title, [n for n in names if n in listed]) for title, names in SECTIONS]
        named = {n for _t, names in sections for n in names}
        sections.append(("Other", sorted(set(listed) - named)))
        for title, names in sections:
            if not names:
                continue
            with formatter.section(title):
                formatter.write_dl([(n.ljust(width), listed[n].get_short_help_str(limit))
                                    for n in names])


@click.group(cls=SectionedGroup,
             context_settings={"max_content_width": HELP_WIDTH, "terminal_width": _help_width()})
@click.version_option(package_name="fourier-samples", prog_name="fourier",
                      message="%(prog)s (Fourier Samples) %(version)s")
@click.option("--db", default=None,
              help="Path to the library database, SQLite (default: $FOURIER_HOME/library.db)")
@click.option("--config", "config_path", default=None,
              help="fourier.toml to use (default: $FOURIER_CONFIG, ./fourier.toml, "
                   "~/.config/fourier/fourier.toml; FOURIER_CONFIG=none for none)")
@click.option("--verbose", "-v", is_flag=True,
              help="Debug logging, and the audio libraries' warnings (librosa, numba)")
@click.pass_context
def main(ctx, db, config_path, verbose):
    """Fourier Samples: curate a sample library into device-ready folders for hardware samplers.

    New here? `fourier demo` tries it on a generated library, and the README sets it up
    for yours. Each command's --help says more.
    """
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if verbose:              # librosa's and numba's warnings too, here and in every worker
        from .. import VERBOSE_ENV, quiet_library_warnings
        os.environ[VERBOSE_ENV] = "1"
        quiet_library_warnings(False)
    ctx.ensure_object(dict)
    if _help_asked(ctx):
        return
    if (ctx.invoked_subcommand, *ctx.meta.get(ARGS_KEY, [])[:1]) in STANDALONE:
        return
    if ctx.invoked_subcommand in SELF_CONTAINED:
        if db or config_path:
            console.print(f"[yellow]fourier {ctx.invoked_subcommand} uses its own database and "
                          f"config: --db and --config are ignored[/yellow]")
        return
    _check_home()
    if (ctx.invoked_subcommand, *ctx.meta.get(ARGS_KEY, [])[:1]) in (("trial", "undo"), ("trial", "finish")):
        journal.seen()
        return                      # (they go by the journal: the settings may be half changed)
    _settle()
    _resolve_config(ctx, config_path)
    ctx.obj["config_args"] = (config_path,)
    from ..db.session import db_exists, use_db
    use_db(db)                # opened on first use: --help and doctor leave no database behind
    try:
        from fourier.paths import clap_index_path as _cip
        _idx = str(_cip())
        if os.path.exists(_idx) and db_exists():
            from fourier.analysis.clap_features import load_index_fast as _lif
            _idx_n = len(_lif(ids_only=True)[0])
            from ..db.session import peek           # read-only: a dry run changes nothing
            from ..metadata.rows import not_missing
            try:
                # waiting for an embedding (less the samples left out as missing or
                # unreadable: no step reads them), and embedded since the index was written
                _wait = peek(f"SELECT COUNT(*) FROM sample_features WHERE clap_embedding IS "
                             f"NULL AND {not_missing('sample_id')}") or 0
                _emb = peek("SELECT COUNT(*) FROM sample_features WHERE clap_embedding IS "
                            "NOT NULL") or 0
                _n = _wait + max(0, _emb - _idx_n)
            except Exception:                        # a database from before those columns
                _n = max(0, (peek("SELECT COUNT(*) FROM sample_features") or 0) - _idx_n)
            if _n > 0:
                notes.print(
                    f"[yellow]Note: {_n:,} sample(s) aren't in the CLAP index yet "
                    f"({_idx_n:,} indexed). `fourier build` refreshes it.[/yellow]")
    except Exception:
        pass


@main.group("tools", short_help="Power tools: scan, analyze, audit and the database.")
def tools():
    """Power tools for the steps `fourier build` runs for you, for looking after the
    library and its database, and for checking a Squid Salmple stick.

    \b
      fourier tools scan                 # bring new and changed files into the database
      fourier tools analyze --status     # how far each analysis step has got
      fourier tools audit                # what the master leaves out of the library
      fourier tools db-stats             # what the database holds
      fourier tools squid-check <stick>  # what a Squid Salmple would load from it
    """
