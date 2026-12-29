"""fourier review rate, import, queue, ratings, score and misfiles: the listening loop."""
from __future__ import annotations

import sys

import click

from ._app import console, main, say_plain
from .build import _print_scorecard


@main.group("review", short_help="The listening loop: rate files, import ratings, queue and score.")
def review():
    """The listening loop: rate files from 4 to 1 or Misfiled, and the next build follows the
    ratings: a 4 (Keep) stays, a 3 goes ahead of similar unrated sounds, a 2 comes in only where
    there's room, a 1 (Drop) goes, and a Misfiled moves. Any scanned file of the library can be
    rated 4 to 1, in the master or not. Rate with `review
    rate` or `review import` (a CSV file), or in Ableton Live's browser with tags
    (Fourier|Keep / Drop / Misfiled / Move-<CAT>) that `review ratings` harvests. All of
    them write the same ratings store ($FOURIER_HOME/ratings.json).

    \b
    Without Live: rate, import, queue, score, misfiles.
    Needs Live:   ratings (it harvests Live's tags; queue, score and builds harvest them
                  too when Live has tagged the master).

    \b
      fourier review rate "Kick 01" keep
      fourier review rate "Snare Tight 03" misfiled --to CLAPS
      fourier review import ratings.csv   # columns: path (or name), rating, category, scope
      fourier review queue                # the next files to listen to, in <master>/_REVIEW
      fourier review score                # a build against the ratings
      fourier review misfiles --dry-run
    """


def _master_or_stop(master_dir):
    import os as _os
    from ..packs.ratings import live_master_dir
    master_dir = master_dir or live_master_dir()
    if not master_dir or not _os.path.exists(_os.path.join(master_dir, "manifest.json")):
        console.print(f"no master with a manifest{' at ' + master_dir if master_dir else ''}: "
                      f"run `fourier build` first, or give --from", style="red",
                      markup=False, highlight=False)
        raise SystemExit(1)
    return master_dir


def _interactive() -> bool:
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


# (what a rating on a file outside the master does at the next build)
_ORDER = {"good": "builds take it ahead of similar unrated sounds",
          "fine": "builds take it only where there's room"}
AFTER_LIBRARY = {"keep": "the next build puts it in {cat}", "drop": "every build leaves it out", **_ORDER}
AFTER = {**_ORDER, "keep": "the next build keeps it in {cat}",
         "drop": "the next build leaves it out",
         "misfiled": "the next build moves it out of {cat}"}


@review.command("rate", short_help="Rate one file 4 to 1 or Misfiled, without Live.")
@click.argument("query")
@click.argument("verdict", type=click.Choice(
    ["4", "3", "2", "1", "keep", "good", "fine", "drop", "misfiled", "clear"], case_sensitive=False))
@click.option("--to", "move_to", default=None, metavar="CATEGORY",
              help="With misfiled: the category it belongs in (the next build puts it there). With "
                   "keep on a file outside the master: the category to put it in")
@click.option("--set", "whole_set", is_flag=True, default=False,
              help="With drop or misfiled: the rating covers the file's whole set (every note of "
                   "the instrument or patch), not one note")
@click.option("--note", "note", default=None, help="A few words to store with the rating")
@click.option("--from", "master_dir", default=None,
              help="Master the file is in (default: your master)")
def rate(query, verdict, move_to, whole_set, note, master_dir):
    """Rate one file: 4 or keep (it stays), 3 or good (it goes ahead of similar unrated
    sounds), 2 or fine (used only where there's room), 1 or drop (the next build leaves it out), or
    misfiled (the next build moves it to another category; --to names which); clear removes
    a rating, and its tag in Live (also one whose file is gone from the master or the
    library). A rating covers every edition of the file's recording (a .wav and its .aif, a
    copy in another pack); a drop covers one note of a multisample set unless --set, and a
    misfiled its multisample set (--set: the patch's takes too). QUERY is what `fourier why`
    takes: a source path, a master path (KICKS/family/file.wav) or a piece of a file name or
    library path. When it matches several files, you pick one.

    The master's files come first. When none matches, any scanned file of the library does: a
    keep brings it into the next build, in the category the last build filed it under or the
    one --to names, and a drop keeps it out.

    \b
      fourier review rate "Kick 01" 4
      fourier review rate "Loop 07" 3 --note "ghost notes, a bit bright"
      fourier review rate KICKS/punchy/Kick_01.wav drop
      fourier review rate "Pad C3" drop --set
      fourier review rate "Snare Tight 03" misfiled --to CLAPS
      fourier review rate "Acme/Breaks/Loop 07.wav" keep --to DRUMLOOPS
      fourier review rate "Kick 01" clear
    """
    from ..packs.library_ratings import Library, aim, lookup
    from ..packs.ratings import (apply_tags, harvest, rateable, rating_label, set_ratings, untag,
                                 uses_live, verdict_named)
    say = lambda m: console.print(m, markup=False, highlight=False)
    verdict = verdict_named(verdict)
    if whole_set and verdict not in ("drop", "misfiled"):
        say(f"--set goes with drop or misfiled, not {verdict}")
        raise SystemExit(2)
    master_dir = _master_or_stop(master_dir)
    if verdict == "clear":
        if move_to:
            say("--to goes with misfiled, not clear")
            raise SystemExit(2)
        if note:
            say("--note goes with a rating, not clear")
            raise SystemExit(2)
        _clear(query, master_dir, say)
        return
    targets = rateable(master_dir)
    try:
        with Library(master_dir, targets) as lib:
            hits = lookup(lib, query, targets)
    except ValueError as e:
        say(str(e))
        raise SystemExit(1) from None
    if not hits:
        say(f"no file in the master or the scanned library matches {query!r} (`fourier tools scan` "
            f"brings in new files)")
        raise SystemExit(1)
    if len(hits) > 1:
        say(f"{query!r} matches {len(hits)} files:")
        for i, t in enumerate(hits[:30], 1):
            say(f"  {i:3d}  {t['path']}" + (f"   ({t['short']})" if t["short"] != t["path"] else ""))
        if len(hits) > 30:
            say(f"  ... and {len(hits) - 30} more")
        if not _interactive():
            say("Give more of the name, or the whole path: a library path or the master path "
                "(CATEGORY/family/file.wav).")
            raise SystemExit(2)
        pick = click.prompt("Which one (number)", type=click.IntRange(1, min(len(hits), 30)))
        hits = [hits[pick - 1]]
    try:
        t, move_to = aim(hits[0], verdict, move_to)
    except ValueError as e:
        say(f"{hits[0]['path']}: {e}")
        raise SystemExit(2) from None
    live = uses_live(master_dir)
    if live:             # Live's tags first, so the stored rating and the tag agree after
        harvest(master_dir, log=lambda m: None)
    try:
        set_ratings(master_dir, [(t, verdict, move_to, "set" if whole_set else None, note)])
    except ValueError as e:
        say(str(e))
        raise SystemExit(2) from None
    if live:
        untag(master_dir, {t["src"]})
        apply_tags(master_dir, log=lambda m: None)
    what = (AFTER_LIBRARY if t.get("library") else AFTER)[verdict].format(cat=t["category"])
    if verdict == "misfiled" and move_to:
        from ..packs.ratings import _category_named
        what = f"the next build moves it to {_category_named(move_to)}"
    word = f"rated {rating_label({'verdict': verdict})}" if verdict in _ORDER else verdict.capitalize()
    say(f"{t['path']}: {word}{' (the whole set)' if whole_set else ''} ({what})")


def _clear(query, master_dir, say) -> None:
    """`review rate QUERY clear`: remove the stored rating of the one file QUERY names (in the
    master, or a stored rating whose file is gone from it), and its tag in Live. A Favorite is
    the user's own, and stays."""
    from ..packs.ratings import (_short_src, clear_ratings, find_rateable, given, load_store,
                                 rated_in_live, stored_matching)
    R = given(load_store())
    found = {t["src"]: R[t["src"]] for t in find_rateable(master_dir, query) if t["src"] in R}
    for src, r in stored_matching(query):
        found.setdefault(src, r)
    if not found:
        say(f"no stored rating matches {query!r} (`fourier review score` lists the rated files)")
        raise SystemExit(1)
    srcs = sorted(found)
    if len(srcs) > 1:
        say(f"{query!r} matches {len(srcs)} rated files:")
        for i, src in enumerate(srcs[:30], 1):
            say(f"  {i:3d}  {_short_src(src)}  ({found[src]['verdict']})")
        if not _interactive():
            say("Give more of the name, or the file's path.")
            raise SystemExit(2)
        pick = click.prompt("Which one (number)", type=click.IntRange(1, min(len(srcs), 30)))
        srcs = [srcs[pick - 1]]
    src = srcs[0]
    r = found[src]
    clear_ratings(master_dir, {src})
    say(f"{_short_src(src)}: {r['verdict'].capitalize()} rating cleared")
    if rated_in_live(master_dir, src):
        say("Live's browser still shows it as a Favorite or with a Fourier tag, which the next build "
            "counts as a rating: take that off there too.")


@review.command("import", short_help="Import ratings from a CSV file, without Live.")
@click.argument("csv_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--from", "master_dir", default=None,
              help="Master the files are in (default: your master)")
@click.option("--teach", "teaching", is_flag=True, default=False,
              help="Only teach builds your taste with them: none is kept in or left out")
@click.option("--dry-run", is_flag=True, default=False, help="Match the rows and report, store nothing")
def import_ratings(csv_path, master_dir, teaching, dry_run):
    """Import ratings from a CSV file with a header row: `path` (or `name`: anything `review
    rate` takes), `rating` (4 to 1, or keep, good, fine, drop, misfiled), an optional `notes`
    (stored with the rating), an optional `category` (for misfiled: the
    category it belongs in; for a keep on a file outside the master: the one to put it in) and
    an optional `scope` (drop or misfiled: `set` for the file's whole set, as `review rate
    --set`; else `file`). Rows that match no file, or several, are listed and skipped (exit 1);
    the rest are stored as `review rate` stores them. Rows that rate one file differently stop
    the import, naming their lines (exit 2). The file is UTF-8 (Excel's "CSV UTF-8").

    With --teach, builds learn what you like from the rows (4 to 1; `category` is the one you
    heard the sound in) and break ties by them: a 4 isn't kept in, nor a 1 left out.

    \b
      path,rating,category,scope,notes
      KICKS/punchy/Kick_01.wav,4,,,
      Loop 07,3,,,"ghost notes, a bit bright"
      Snare Tight 03,misfiled,CLAPS,,
      Pad C3,drop,,set,
      Acme/Breaks/Loop 07.wav,keep,DRUMLOOPS,,
    """
    from ..packs.ratings import (SCALE, VERDICTS, _category_named, apply_tags, harvest, read_ratings_csv, set_ratings,
                                 teach, untag, uses_live)
    say = lambda m: console.print(m, markup=False, highlight=False, soft_wrap=True)
    master_dir = _master_or_stop(master_dir)
    try:
        rated, skipped = read_ratings_csv(csv_path, master_dir, teaching)
    except (ValueError, OSError) as e:
        say(str(e))
        raise SystemExit(2) from None
    for line, q, why in skipped:
        say(f"  line {line}: {q!r}: {why}")
    if teaching:
        if not dry_run and rated:
            teach([(t["src"], SCALE[v], _category_named(to) if to else t["category"], notes) for t, v, to, _s, notes in rated])
        say(f"{'would teach' if dry_run else 'taught'} with {len(rated)} files; {len(skipped)} rows skipped")
        if skipped:
            raise SystemExit(1)
        return
    if not dry_run and rated:
        live = uses_live(master_dir)
        if live:
            harvest(master_dir, log=lambda m: None)
        set_ratings(master_dir, rated, source="csv")
        if live:
            untag(master_dir, {t["src"] for t, *_ in rated})
            apply_tags(master_dir, log=lambda m: None)
    counts = {v: sum(1 for _t, x, *_m in rated if x == v) for v in VERDICTS}
    said = ", ".join(f"{n} {v}" for v, n in counts.items() if n or v not in ("good", "fine"))
    say(f"{'would rate' if dry_run else 'rated'} {len(rated)} files ({said}); {len(skipped)} rows skipped")
    if skipped:
        raise SystemExit(1)

@review.command("unpin", short_help="Turn your ratings into ones that only teach.")
@click.option("--from", "master_dir", default=None, help="The master Live shows (default: your master)")
@click.option("--dry-run", is_flag=True, default=False, help="Count them, change nothing")
def unpin(master_dir, dry_run):
    """Turn every stored 4, 3 and 2 into a rating that only teaches, as `review import --teach` stores
    them: builds learn your taste and break ties by them, and nothing is pinned. A Misfiled that named
    a category no longer moves the sound there, but still keeps it out of the one you heard it in. A
    Drop still leaves its sound out. Live's tags are read first and the old ones come off, and the store
    as it was is saved beside it."""
    import os
    import shutil
    from datetime import datetime

    from ..packs.ratings import apply_tags, default_store, harvest, live_master_dir, mark_clear, only_teach, uses_live
    from ..packs.review import stamps
    say = lambda m: console.print(m, markup=False, highlight=False, soft_wrap=True)
    store = default_store()
    if not dry_run and os.path.exists(store):
        saved = f"{store}.{datetime.now():%Y%m%dT%H%M%S}"
        shutil.copy2(store, saved)
        say(f"saved the ratings as they were: {saved}")
    master_dir = master_dir or live_master_dir()
    live = bool(master_dir) and not dry_run and uses_live(master_dir)
    if live:                                # a tag given since the last harvest is a rating too
        harvest(master_dir, log=lambda m: None)
    n = only_teach(dry_run=dry_run)
    if live:                                # (and once more, to see where no old tag is left)
        apply_tags(master_dir, log=lambda m: None)
        harvest(master_dir, log=lambda m: None)
    elif master_dir and not dry_run:
        mark_clear(stamps(master_dir))
    say(f"{'would only teach' if dry_run else 'only teach now'}: {n['keep']} rated 4, {n['good']} rated 3, {n['fine']} rated 2; "
        f"{n['moves']} moves to a named category {'would go' if dry_run else 'gone'}")


@review.command("hold", short_help="Keep picks you agreed to without rating them.")
@click.argument("list_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--note", default=None, help="Why, kept beside each one")
@click.option("--release", is_flag=True, default=False, help="Stop holding them")
def hold(list_file, note, release):
    """Hold the sounds named in LIST_FILE (library paths, one a line): while they're picked they are as hard to
    lose to new packs as one you rated 4 or 3, and they teach nothing. A loop category's sound
    check (CLAP) can't refuse one either. A rating of 2 or 1 still wins, and so does any other rule.

    \b
      fourier review hold grooves.txt --note "agreed 2026-01-02"
      fourier review hold grooves.txt --release
    """
    from ..packs import ratings
    from ..packs.library_ratings import Library
    from ..places import library_rel
    with open(list_file, encoding="utf-8-sig") as f:
        said = [line.rstrip("\r\n") for line in f if line.strip()]
    # (a file that has gone since can be let go too, by the path it's stored under)
    stored = {k: s for s in ratings.load_store().get("held") or {} for k in (s, library_rel(s))} if release else {}
    found, lost = [], []
    with Library(None, targets=[]) as lib:
        for p in said:
            src = stored.get(p) or lib.source(p)
            found.append(src) if src else lost.append(p)
    if lost:
        what = "Not held, and not a file" if release else "Not a file"
        console.print(f"[red]{what} of the analyzed library, so nothing changed:[/red] {', '.join(lost[:5])}", highlight=False)
        raise SystemExit(1)
    n = ratings.hold(found, note, release=release)
    console.print(f"{'released' if release else 'held'}: {n} of {len(said)}", highlight=False)


@review.command("log", short_help="Your answers in one log, beside ratings.json.")
@click.option("--restore", "copy", type=click.Path(exists=True, dir_okay=False), default=None,
              help="Bring lost or damaged lines back from this copy of the log")
@click.option("--accept", "accepted", is_flag=True, default=False,
              help="Go on without the damaged lines, lost lines and missing files it names")
@click.option("--settle", "settle", type=(str, click.Choice(["newest", "oldest"])), multiple=True, metavar="ID newest|oldest",
              help="Say where a late answer goes among your answers to that sound")
def log(copy, accepted, settle):
    """Take in the listening apps' new answers and compare the log with ratings.json.

    The log ($FOURIER_HOME/answers/log.jsonl) holds every answer once, and ratings.json can be worked
    out from it. This adds what the apps have written since, names each new answer and anything in
    ratings.json the log doesn't explain, and saves the store it works out as answers/ratings.json.
    Builds still read ratings.json. Exits 1 when something needs a look."""
    import json
    import os

    from ..packs import answers as A
    from ..packs.ratings import default_store
    from ..places import library_rel
    say = lambda m: say_plain(m, soft_wrap=True)
    if not (copy or os.path.exists(A.log_path())):
        say(f"no log yet at {A.log_path()}")
        raise SystemExit(1)
    try:
        files = A.Files()
        if copy:
            say(f"{A.restore(copy):,} lines brought back from {copy}")
        if accepted:
            for name in A.accept(files):
                say(f"accepted: {name}")
        took = A.take_in(files, settle=dict(settle))
        _store, told = A.work_out(files)
        rows = A.check()
        with open(default_store(), encoding="utf-8") as f:
            beside = A.compare(json.load(f), rows, files)
    except A.Stop as e:
        for name in e.names[:20]:
            say(name)
        if len(e.names) > 20:
            say(f"... and {len(e.names) - 20:,} more")
        raise SystemExit(1) from None
    for a, act in took["taken"]:
        said = {"rate": f"rated {a.get('rating')}", "undo": "undone"}.get(act, act)
        say(f"new: {library_rel(a['path'])}: {said}" + (f" ({a['list']})" if a.get("list") else ""))
    for a, why in took["waiting"]:
        say(f"waiting: {a['id']} {library_rel(a['path'])}: {why}")
    for i in took["differ"]:
        say(f"changed in the app's log since it was taken in: {i}")
    for p in told["changed"]:
        say(f"the file has changed since you rated it, listen again: {library_rel(p)}")
    for p in told["missing"]:
        say(f"missing: {library_rel(p)}")
    for p in told["disagree"]:
        say(f"a copy of the same sound has another answer: {library_rel(p)}")
    for d in A.review_lists(rows):
        if not d["withdrawn"]:
            say(f"list {d['id']}: {d['answered']} of {d['sounds']} answered" + (", a random draw" if d["draw"] else ""))
    say(f"{len(rows):,} lines; {len({p for _k, p in beside['unused']}):,} answers not in ratings.json yet")
    for k, p, fields in beside["differ"][:20]:
        say(f"differs: {k}: {library_rel(p)}: " + ", ".join(sorted(fields)))
    say(f"{len(beside['differ']):,} other differences from ratings.json")
    if beside["differ"] or took["waiting"] or took["differ"]:
        raise SystemExit(1)


@review.command("ratings", short_help="Harvest the rating tags from Live's browser (needs Live).")
@click.option("--from", "master_dir", default=None,
              help="Master to harvest (default: your master)")
@click.option("--apply", "do_apply", is_flag=True, default=False,
              help="Also write stored ratings back into the master as Live tags")
def ratings(master_dir, do_apply):
    """Harvest Fourier|Keep / Drop / Misfiled tags (Ableton browser) into the ratings store.
    Needs Ableton Live: without it, rate with `review rate` or `review import`. Taking a tag off
    in Live leaves the rating: `review rate <name> clear` removes it.

    A Favorite (red Collection) on an untagged file counts as Keep; --apply then writes
    the Keep tag into Live right away."""
    from ..packs.ratings import apply_tags, harvest, live_master_dir
    master_dir = master_dir or live_master_dir()
    harvest(master_dir, log=say_plain)
    if do_apply:
        apply_tags(master_dir, log=say_plain)


@review.command("score", short_help="Score a build against the ratings.")
@click.option("--from", "master_dir", default=None,
              help="Built master to score (default: your master); e.g. a temp build before swapping it in")
def score(master_dir):
    """Score a built master against your ratings (harvests Live's tags from your master
    first, when it has any)."""
    from ..packs.ratings import harvest, live_master_dir, uses_live
    live = live_master_dir()
    master_dir = _master_or_stop(master_dir)
    if live and uses_live(live):
        harvest(live, log=say_plain)
    _print_scorecard(master_dir, always=True)


@review.command("queue", short_help="Queue the files whose rating teaches the most.")
@click.option("--n", "n", default=40, show_default=True, type=int, help="Files in the queue")
@click.option("--from", "master_dir", default=None,
              help="Master (default: your master)")
def queue(n, master_dir):
    """Build a review queue in <master>/_REVIEW: the samples whose rating teaches Fourier Samples most.

    Saves the previous queue's tags first (harvest + write-back into the master), then
    picks suspected misfiles, shaky placements, neighbors of your Drops, and random spot
    checks. Tag them in Live like anything else, or rate them with `review rate` (a queue
    file's name works as its QUERY)."""
    from ..packs.ratings import apply_tags, harvest, uses_live
    from ..packs.review import build_queue
    master_dir = _master_or_stop(master_dir)
    say = lambda m: console.print(m, markup=False, highlight=False)
    if uses_live(master_dir):                 # the queue's earlier tags, kept before it's replaced
        harvest(master_dir, log=say)
        apply_tags(master_dir, log=say)
    build_queue(master_dir, n=n, log=say)


@review.command("misfiles", short_help="Mark the misfile detector's confident calls.")
@click.option("--margin", default=None, type=float,
              help="Min margin (other-folder minus own-folder similarity); default 0.4")
@click.option("--from", "master_dir", default=None, help="Master (default: your master)")
@click.option("--dry-run", is_flag=True, default=False, help="List detections, store nothing")
@click.option("--clear", is_flag=True, default=False, help="Remove all automatic detections")
def misfiles(margin, master_dir, dry_run, clear):
    """Treat the misfile detector's most confident calls as Misfiled (next build re-homes them).

    Stored apart from your ratings; any rating you give a file wins."""
    from ..packs.ratings import live_master_dir
    from ..packs.review import AUTO_MISFILE_MARGIN, auto_misfile
    say = lambda m: console.print(m, markup=False, highlight=False)
    if not clear:
        master_dir = _master_or_stop(master_dir)
    auto_misfile(master_dir or live_master_dir(),
                 margin=AUTO_MISFILE_MARGIN if margin is None else margin,
                 dry_run=dry_run, clear=clear, log=say)
