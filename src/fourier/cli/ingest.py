"""fourier tools scan: samples and provider metadata into the library database."""
from __future__ import annotations

from pathlib import Path

import click

from ..ingest.importer import sync_from_sononym
from ._app import console, say_plain, tools

# ---------------------------------------------------------------------------
# fourier tools scan (and the first stage of fourier build)
# ---------------------------------------------------------------------------
SCAN_STEPS = ("sononym", "ableton")


def require_sononym(ctx=None) -> None:
    """Stop, having written nothing, unless fourier.toml's providers include Sononym and its
    database can be read: one line saying where Fourier looked and which key to set
    (ingest/sononym.missing). Run before the home is held."""
    from ..ingest.sononym import missing
    from ..metadata import providers as P
    from ..places import library, sononym_db_looked
    if not sononym_db_looked() and not any(library()):
        return          # no library set up yet: the build and the scan say that first
    try:
        P.configured()
        why = missing()
    except P.ProviderError as e:
        why = str(e)
    if why:
        from ._app import read_only_config
        read_only_config(ctx)
        console.print(why, style="red", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(2)


def files_back() -> None:
    """Unmark the samples marked missing whose files are back at their paths (scan and build
    run it first, importer.unmark_returned)."""
    from ..ingest.importer import unmark_returned
    n = unmark_returned()
    if n:
        console.print(f"{n:,} file(s) marked missing are back at their paths.", highlight=False)


def run_scan(only=(), prune=False) -> None:
    """Bring the library into the database: Sononym's analysis (new and changed samples;
    the commands check it's there first, require_sononym), then Live's auto-tags when Live's
    file index is there. only: just these SCAN_STEPS; prune: drop samples Sononym no longer
    has."""
    from ..ingest.ableton_tags import latest_live_db
    from ..metadata import providers as P
    from ..places import library, sononym_db
    if not any(library()):
        console.print("[red]No library folder: set library in fourier.toml (the README shows one)[/red]")
        raise SystemExit(2)
    files_back()
    names = P.configured()
    want = set(only) if only else None

    def use(step, available):
        if want is not None:
            return step in want
        if names is not None:
            return step in names
        return available

    sdb = sononym_db()
    if use("sononym", sdb is not None and sdb.exists()):
        console.print("[bold]Sononym[/bold]")
        _sononym_sync(prune=prune)
        _rex_tempos()
    if use("ableton", latest_live_db() is not None):
        console.print("[bold]Live's auto-tags[/bold]")
        _ableton_tags()


@tools.command("scan", short_help="Bring new and changed library files into the database.")
@click.option("--only", "only", multiple=True, type=click.Choice(SCAN_STEPS),
              help="Just this source (repeatable)")
@click.option("--prune", is_flag=True, default=False,
              help="Sononym: also drop samples Sononym no longer has")
def scan(only, prune):
    """Bring the library into the database (`fourier build` does this first): Sononym's
    analysis of new and changed samples, then Live's auto-tags when Live's file index is
    there. Sononym is required: without a readable Sononym database (fourier.toml's
    sononym_db, else sononym.db in a library folder) the scan stops before writing anything.

    \b
      fourier tools scan
      fourier tools scan --only ableton
      fourier tools scan --prune
    """
    from ._app import hold_home, stop_note
    require_sononym()
    hold_home()
    stop_note("The scan stopped part way: `fourier tools scan` (or `fourier build`) scans again.")
    run_scan(only, prune)


def _sononym_sync(prune=False) -> None:
    """Sononym's new and changed samples into the database (and with prune, drop the ones it
    no longer has)."""
    console.print("[cyan]Syncing from Sononym DB (incremental)...[/cyan]")
    if prune:
        console.print("  [yellow]--prune enabled: removed samples will be deleted[/yellow]")
    tick = {"last": 0}

    def progress(current, total, path):
        if current - tick["last"] >= 500 or current == total:
            console.print(f"  {current:,}/{total:,}: {Path(path).name}", markup=False)
            tick["last"] = current

    counts = sync_from_sononym(progress_cb=progress, prune=prune)
    console.print(
        f"[green]Sync complete:[/green] "
        f"{counts['created']} new, {counts['updated']} updated, "
        f"{counts['unchanged']:,} unchanged, {counts['removed']} removed from Sononym"
        + (f", {counts.get('pruned', 0)} pruned" if prune else "")
    )
    if counts.get("changed"):
        console.print(f"  {counts['changed']:,} file(s) changed at their path: analyzed again")
    if counts.get("read_in_full"):
        console.print(f"  {counts['read_in_full']:,} file(s) read in full, to tell each from "
                      f"any that starts the same way")
    if counts.get("times_moved"):
        console.print(f"  {times_moved_line(counts['times_moved'])}", markup=False, highlight=False)
    if counts.get("cloud_only"):
        console.print(f"[yellow]{counts['cloud_only']:,} cloud-only file(s) not hashed yet (not on "
                      f"this machine); a later scan hashes them once they're downloaded[/yellow]")


def times_moved_line(n: int) -> str:
    """What a scan says about rows from before whose times moved with their bytes kept
    (importer._settle_moved_times)."""
    return (f"{n:,} file(s) scanned before this version have new times with the same size, start "
            f"and header (a copy or a restore that didn't keep the times): read in full, their "
            f"analysis kept. If you edited them in place, `fourier tools analyze --force` analyzes "
            f"the whole library again.")


def _rex_tempos() -> None:
    """The tempos the library's REX2 files state, onto the sound files of the same loops
    (ingest/rex.py)."""
    from ..db.session import session_scope
    from ..ingest.rex import import_rex_tempos
    with session_scope() as session:
        import_rex_tempos(session, log=say_plain)


def _ableton_tags(db_path=None) -> None:
    """Live's auto-tags, a second opinion next to Sononym: read from Live's file index and
    stored on each matching sample (Sample.ableton_tags, matched by pack and file name).
    Live's files in every format soundfile reads (formats.readable_exts), or, when the
    database holds Sononym's samples, Live's list as it was (formats.LIVE_TAG_EXTS)."""
    from sqlalchemy import text

    from ..db.session import get_session
    from ..ingest.ableton_tags import import_ableton_tags
    from ..ingest.formats import LIVE_TAG_EXTS, readable_exts
    sess = get_session()
    extended = sess.execute(text("SELECT 1 FROM sononym_meta LIMIT 1")).first() is None
    import_ableton_tags(sess, db_path=db_path, log=say_plain,
                        exts=readable_exts() if extended else LIVE_TAG_EXTS)
    console.print("[green]Done.[/green] Ableton tags stored on Sample.ableton_tags.")
