"""fourier review rate and log: an answer of yours given in chat, and the log that holds them all."""
from __future__ import annotations

import click

from ..packs.ratings import EFFECT
from ._app import answers_in, main, say_plain


@main.group("review", short_help="Write down an answer about a sound, and read the answer log.")
def review():
    """Every answer of yours is a line in the answer log ($FOURIER_HOME/answers/log.jsonl), and the next build follows it.
    You give them in the listening apps. `rate` is for an agent you told one in chat.

    \b
      fourier review rate "Kick 01" 4
      fourier review rate "Snare Tight 03" misfiled --to CLAPS
      fourier review rate "Kick 01" undo
      fourier review log
    """


# what the next build does with an answer: for a file of the master, and for one outside it
AFTER = {"4": "the next build keeps it in {cat}", "3": EFFECT[3], "2": EFFECT[2], "1": "the next build leaves it out",
         "misfiled": "the next build moves it {to}", "right": "no build moves it out of {cat}",
         "hold": "it stays while the rules allow it, and isn't a rating"}
AFTER_LIBRARY = {**AFTER, "4": "the next build puts it in {cat}", "1": "every build leaves it out"}


@review.command("rate", short_help="Write down one answer: 4 to 1, misfiled, right, hold or undo.")
@click.argument("query", metavar="NAME")
@click.argument("answer", type=click.Choice([*AFTER, "undo"], case_sensitive=False))
@click.option("--to", "move_to", default=None, metavar="CATEGORY",
              help="With misfiled: the category it belongs in. With 4 on a file outside the master: the one to put it in")
@click.option("--band", type=click.Choice(["full", "tops", "fills"]), default=None,
              help="With right, for a drum loop: whether it's a full one, a top (no kick or low end) or a fill")
@click.option("--note", default=None, help="A few words to keep with the answer")
def rate(query, answer, move_to, band, note):
    """Write down one answer about one sound.

    \b
      4         it stays, or comes in
      3         it stays if it's in, and wins when two sounds are close
      2         it never comes in new, and leaves when something good can replace it
      1         it's out
      misfiled  it isn't what its folder says; --to says what it is
      right     it's filed right: no build moves it to another category
      hold      keep it while it's picked, without a rating
      undo      take back the last answer to it, and say what counts now

    NAME is what `fourier why` takes: a library path, a master path (KICKS/family/file.wav) or a piece of either. The
    master's files come first, then any scanned file, which takes 4 to 1 and undo. When it matches several sounds they're
    listed and nothing is written. An answer covers every copy and edition of the sound.

    \b
      fourier review rate "Loop 07" 3 --note "ghost notes, a bit bright"
      fourier review rate "Snare Tight 03" misfiled --to CLAPS
      fourier review rate "Acme/Breaks/Loop 07.wav" 4 --to DRUMLOOPS
      fourier review rate "Loop 07" right --band tops
    """
    import os

    from ..packs import ratings as R
    from ..packs.library_ratings import Library, aim, lookup
    if move_to and answer not in ("misfiled", "4") or note and answer == "undo":
        _stop(f"{'--to' if move_to else '--note'} doesn't go with {answer}", 2)
    if band and answer != "right":
        _stop(f"--band doesn't go with {answer}", 2)
    answers_in()
    master = R.live_master_dir()
    if not master or not os.path.exists(os.path.join(master, "manifest.json")):
        _stop(f"no master with a manifest{f' at {master}' if master else ''}: run `fourier build` first")
    if answer == "undo":
        return _undo(query, master)
    targets = R.rateable(master)
    try:
        with Library(master, targets) as lib:
            hits = lookup(lib, query, targets)
    except ValueError as e:
        _stop(e)
    t = _one(query, hits, "no file in the master or the scanned library matches {} (`fourier tools scan` brings in new files)")
    try:
        if answer in ("right", "hold"):
            if t.get("library"):
                raise ValueError("it isn't in the master: a 4 brings it in")
            if band and t["category"] != "DRUMLOOPS":
                raise ValueError("only a drum loop has a band")
            R.say_of(t["src"], answer, t["category"], note, band)
        else:
            t, move_to = aim(t, answer, move_to)
            R.set_ratings(master, [(t, answer, move_to, note)])
    except ValueError as e:
        _stop(f"{t['path']}: {e}", 2)
    to = f"to {R._category_named(move_to)}" if move_to else f"out of {t['category']}"
    what = (AFTER_LIBRARY if t.get("library") else AFTER)[answer].format(cat=t["category"], to=to)
    say_plain(f"{t['path']}: {answer} ({what})", soft_wrap=True)


def _stop(why, code=1):
    say_plain(str(why), soft_wrap=True)
    raise SystemExit(code)


def _one(query, hits, none):
    """The one sound a name means, or a stop that lists them."""
    if not hits:
        _stop(none.format(repr(query)))
    if len(hits) > 1:
        _stop("\n".join([f"{query!r} matches {len(hits)} sounds:", *(f"  {t['short']}" for t in hits[:30]),
                         *([f"  ... and {len(hits) - 30} more"] if len(hits) > 30 else []),
                         "Give more of the name, or the whole path."]), 2)
    return hits[0]


def _undo(query, master) -> None:
    """Take back the last answer to a sound, in the master or not, its file there or gone."""
    from ..packs import answers, ratings as R
    try:
        t = _one(query, R.answered(master, query), "no answer of yours, and no scanned file, matches {}")
    except ValueError as e:
        _stop(e)
    was = R.standing(t["files"])
    back, last, stays = answers.take_back(t["files"]) if t["said"] else (None, None, "")
    if not back:
        _stop(f"{t['short']}: no answer of yours to take back")
    when = "" if back["act"] == "import" else f" of {(back.get('heard') or back['t'])[:10]}"
    say_plain(f"{t['short']}: took back {R.in_words(back)}{when}. Was: {was}. Now: {R.standing(t['files'])}.", soft_wrap=True)
    if back["act"] == "hold" and last and last["act"] != "hold":
        say_plain(f"Run it again to take back {R.in_words(last)}.", soft_wrap=True)
    if stays:
        say_plain(f"A later answer to it {stays}. It's still there.", soft_wrap=True)


@review.command("log", short_help="Take in new answers, and say which can't be used.")
@click.option("--restore", "copy", type=click.Path(exists=True, dir_okay=False), default=None, help="Put this copy of the log back")
@click.option("--deleted", is_flag=True, default=False, help="You deleted the rated files it names as missing")
def log(copy, deleted):
    """Take in the listening apps' new answers and work your ratings out from the log.

    The log ($FOURIER_HOME/answers/log.jsonl) holds every answer once. A build and every command that reads your ratings do
    this first by themselves; here each new answer is named too. Exits 1 when one needs a look."""
    from ..packs import answers as A
    from ..places import library_rel
    say = lambda m: say_plain(m, soft_wrap=True)
    if not (copy or A.on()):
        say(f"no log yet at {A.log_path()}")
        raise SystemExit(1)
    try:
        if copy:
            back, lost, names = A.restore(copy)
            say(f"{back:,} lines brought back from {copy}" + (f"; {lost:,} lines are lost: neither file has them whole" if lost else ""))
            for name in names:
                say(f"lost, rate it again: {name}")
        took, told = A.catch_up(deleted)
    except A.Stop as e:
        for name in e.names:
            say(name)
        raise SystemExit(1) from None
    for a, act in took["taken"]:
        if a.get("why") == "again":             # (named, it would give away what a blind list is asking about)
            continue
        said = {"rate": f"rated {a.get('rating')}", "undo": "undone"}.get(act, act)
        say(f"new: {library_rel(a['path'])}: {said}" + (f" ({a['list']})" if a.get("list") else ""))
    if again := sum(a.get("why") == "again" for a, _act in took["taken"]):
        say(f"{again:,} to sounds asked again, which change no rating")
    for name in A.unused(took, told):
        say(name)
    say(f"{len(took['waiting']) + len(took['unread']) + len(told['lost']):,} answers unused; {len(took['taken']):,} new ones taken in")
    if took["waiting"] or told["lost"] or copy and (lost or names):
        raise SystemExit(1)
