"""fourier trial: what a build would change, tried on a copy of your home before anything of yours does.

    <home>-trials/NAME/
      trial.json      the mark of a trial's folder: nothing without it is ever emptied
      base.json       what the trial started from: the settings and the size, time and checksum of each file (_base)
      fourier.toml    your config with the trial's settings and its own [output]; overlay.yaml, a copy of yours
      home/ master/   clones of yours; the build runs in these. home/cache/loopread.sqlite is a link to your own
      build.log       what that build printed
      report.md       the report, with every change and its reason; changes.tsv has the same rows

Your home, master, library, locks and releases are only read, but for cache/loopread.sqlite: what a trial reads from your loops is
kept there, so the next trial or build doesn't read them again. On APFS the clones take no space until something in them
changes; elsewhere they're copies.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections import Counter, defaultdict
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import NoReturn

import click

from .. import demo, places
from ..guards import REVIEW_DIR
from ..packs.limits import ROUND_MOST
from ..paths import fourier_home
from ..places import library_rel
from ._app import config_args, console, main, read_only_config, stop_note

NOT_COPIED = {"fourier.lock", "logs", "run", "staging", "cards", "sets", "models", "cache/render", "accepts", "accept.json"}      # no build reads these
LOOPS = "loopread.sqlite"           # (packs/loopread.py; with its -wal and -shm)
# what an accept would replace, or a build starts from. (Not the answer log: it's only ever added to, so you may rate meanwhile)
STATE = {"library.db", "library.db-wal", "clap_index.npz", "builds", "why"}
WORDS = ("accept", "undo", "finish")       # (finish: what a command runs when it finds an accept cut off)
MARK = "trial.json"         # the first thing in a trial's folder: its name and the home it's of. Nothing without it is ever emptied
MADE = {MARK, "fourier.lock", "home", "master", "master.next", "master.prev", "renders", "publish", "start", "without", "base.json", "before.json",
        "fourier.toml", "overlay.yaml", "build.log", "decisions.tsv", "changes.tsv", "changes-release.tsv", "report.md", "base.json.tmp",
        "report.md.tmp", MARK + ".tmp", ".DS_Store", demo.MARKER}
# the variables that would lead a trial's build back to your own places
YOURS = ("FOURIER_HOME", "FOURIER_CONFIG", "FOURIER_RESOLVED_CONFIG", "FOURIER_CURATED_DIR", "FOURIER_LOCK_DIR",
         "FOURIER_RENDER_CACHE", "FOURIER_STAGING_DIR", "FOURIER_ROUND")


@main.command("trial", short_help="Try a build on a copy of your home, and see what it would change.")
@click.argument("words", nargs=-1, required=True, metavar="NAME | accept NAME | undo")
@click.option("--set", "sets", multiple=True, metavar="NAME=VALUE", help="A library rule to try, in place of your value for it (repeatable)")
@click.option("--overlay", type=click.Path(exists=True, dir_okay=False), help="An edited copy of your overlay to try")
@click.option("--round", "share", is_flag=False, flag_value=4, type=click.IntRange(1, ROUND_MOST), metavar="[PERCENT]",
              help=f"An improvement round: swap up to this much of each category for better sounds (4, or up to {ROUND_MOST}). Put it after the name")
@click.option("--jobs", "-j", default=1, show_default=True, help="As for `fourier build`")
@click.option("--no-scan", is_flag=True, help="As for `fourier build`: from the database as it is")
@click.pass_context
def trial(ctx, words, sets, overlay, share, jobs, no_scan):
    """Build in a copy of your home and compare the result with your master and your last release: every change with its
    reason, likes that were lost, answers that weren't used, and settings that did nothing. To know that, each
    setting you change costs one more build, without it. Nothing of yours changes. Exits 1 when a like was lost.

    \b
      fourier trial more-slow-loops --set SLOW_LOOP_SHARE=0.2
      fourier trial new-rules --overlay ~/edited-library.yaml
      fourier trial january --round
      fourier trial accept more-slow-loops
      fourier trial undo

    `accept` puts a finished trial in place of your master, home and settings, and `undo` goes back. An accept stops when anything
    the trial started from has changed, but for answers you gave since, which are all kept, or when it would lose a like.
    """
    from . import accept
    if words[0] in WORDS:
        if len(words) != 1 + (words[0] == "accept") or sets or overlay or share:
            raise click.UsageError("`accept NAME`, `undo` or `finish`, with no settings")
        return getattr(accept, words[0])(ctx, *words[1:])
    if len(words) > 1:
        raise click.UsageError("one name, without spaces")
    if share and (sets or overlay):
        raise click.UsageError("a round goes by itself, so you can tell what changed a sound. Try settings in a trial of their own")
    name = words[0]
    from ..settings import write_resolved
    read_only_config(ctx)
    at = _folder(ctx, name)
    master = Path(places.master_dir())
    _whole(master)
    doc, overlay_was = _config(ctx)
    new = _with(doc, sets)
    _has_files(sets, overlay, _config_path(ctx), overlay_was)
    overlay_now = overlay or overlay_was
    without = _without(ctx, doc, sets, overlay_now)
    stop_note(f"Nothing of yours changed. The unfinished trial is in {at}.")
    _say(f"Copying your home and master to {at}...")
    try:
        base = _base(master, _config_path(ctx), overlay_was, sets, overlay)
        _copy_home(_home(), at / "home")
        _clone(master, at / "master")
    except (OSError, subprocess.CalledProcessError) as e:
        _stop(_cant_copy(e, at, (_home(), master)))
    _write_config(at, new, overlay_now)
    if wrote := changed_since(base):
        _stop(f"{', '.join(wrote[:3])} changed while it was being copied. Run this again when nothing else is writing.")
    _checksums(base, at)
    _save(at / "base.json", json.dumps(base, indent=1))
    shutil.copy2(at / "master/manifest.json", at / "before.json")
    if any(v is not None for v in without.values()):        # (the builds without one setting start from the same files)
        _copy_home(at / "home", at / "start/home")
        _clone(at / "master", at / "start/master")
    build = ["build", "--all", "--verbose", "-j", str(jobs), *(["--no-scan"] if no_scan else [])]
    _say(f"Building it, which takes as long as any build. It's writing {at / 'build.log'}")
    if tail := _failed(at, build, **({"FOURIER_ROUND": str(share)} if share else {})):
        _stop(f"its build failed, and nothing of yours changed. {at / 'build.log'} ends:\n{tail}")
    if share and (over := _past_most(_manifest(at / "before.json"), _manifest(at / "master"), _swapped(at))):
        _stop("\n".join([f"a round may change at most {ROUND_MOST}% of a category, and this one would change more:", *over, "Nothing of yours changed."]))
    effects = dict.fromkeys(without, "did nothing: your settings come out the same without it.")
    for n, (what, values) in enumerate(without.items(), 1):
        if values is None:
            continue
        _say(f"Building it again without {what} ({n} of {len(without)})...")
        other = at / "without"
        _copy_home(at / "start/home", other / "home")
        _clone(at / "start/master", other / "master")
        _write_config(other, new, overlay_now)
        write_resolved(other / "resolved.json", values)
        if tail := _failed(other, build, FOURIER_RESOLVED_CONFIG=str(other / "resolved.json")):
            effects[what] = f"can't be judged: the build without it failed ({tail.splitlines()[-1]})."
        elif apart := _apart(a := _manifest(other / "master"), b := _manifest(at / "master")):
            effects[what] = f"changes {_sounds(apart, a, b)}."
            _decided(at, what, apart)
        else:
            effects[what] = "did nothing: the build is the same without it."
        shutil.rmtree(other)
    shutil.rmtree(at / "start", ignore_errors=True)
    with _in_home(at):
        short, whole, lost = _report(f"{name}, an improvement round of up to {share}%" if share else name, at, base, effects)
    _save(at / "report.md", whole)
    stop_note(None)
    _say("\n" + short + f"\nEvery change with its reason: {at / 'report.md'}")
    raise SystemExit(1 if lost else 0)


def _home() -> Path:
    """The home under its one real path, however $FOURIER_HOME spells it: what a trial and an accept write down."""
    return Path(os.path.realpath(fourier_home()))


def _say(text) -> None:
    console.print(text, markup=False, highlight=False, soft_wrap=True)


def _stop(text) -> NoReturn:
    console.print(f"fourier trial stopped: {text}", style="red", markup=False, highlight=False, soft_wrap=True)
    raise SystemExit(1)


def _save(path: Path, text: str) -> None:
    path.with_name(path.name + ".tmp").write_text(text)
    os.replace(path.with_name(path.name + ".tmp"), path)


def _manifest(where) -> dict:
    from ..packs import manifests
    return manifests.read(where)


# ---- where a trial starts from -------------------------------------------------------------------------------------
def _folder(ctx, name) -> Path:
    """The trial's folder, marked as one (MARK) and locked until the command ends. An unfinished one of this home is emptied and used
    again. Anything else that's there stops the command untouched: it may be a home you copied by hand."""
    from .. import homelock
    from ..guards import rmtree_own
    if not re.fullmatch(r"\w[\w.-]*", name) or name in WORDS:
        _stop(f"{name!r} can't be a trial's name: letters, digits, dots and dashes, and not {', '.join(WORDS)}")
    home = _home()
    at = home.with_name(home.name + "-trials") / name
    mark = _mark(name)
    for p in (at.parent, at):
        if p.is_symlink():
            _stop(f"{p} is a link, to {os.readlink(p)}, and a trial only works in a folder of its own. Nothing was touched")
    at.mkdir(parents=True, exist_ok=True)
    there = sorted(p.name for p in at.iterdir())
    if there and there != [MARK + ".tmp"] and not ((at / MARK).is_file() and (at / MARK).read_text() == mark):
        _stop(f"{at} is there already, with {', '.join(there[:5])} in it, and no trial of {home} made it. Nothing was touched: give this "
              f"one another name")
    if other := [n for n in there if n not in MADE]:
        _stop(f"{at} holds {other[0]}, which no trial made. Nothing was touched: move it out, or give this one another name")
    _save(at / MARK, mark)
    try:
        homelock.hold(f"fourier trial {name}", home=at)
    except homelock.HomeBusy:
        _stop(f"the trial {name} is still running")
    ctx.find_root().call_on_close(homelock.release)
    if (at / "report.md").exists():
        _stop(f"there's a trial {name} already. Give this one another name, or delete {at}")
    if any(homelock.holder(at / h) for h in ("home", "without/home")):      # (its command was killed, and its build goes on)
        _stop(f"a build of the trial {name} is still running")
    for p in at.iterdir():
        if p.is_dir() and not p.is_symlink():
            rmtree_own(p)
        elif p.name not in (MARK, homelock.LOCK_NAME):
            p.unlink()
    return at


def _mark(name) -> str:
    return json.dumps({"trial": name, "of": str(_home())})


def _cant_copy(e, at: Path, tops) -> str:
    """The one line for a copy that failed, with the unfinished one removed when the disk is full."""
    from ..guards import rmtree_own
    if shutil.disk_usage(at).free < 1 << 28:
        for d in ("home", "master"):
            if (at / d).exists():
                rmtree_own(at / d)
        return f"the disk is full, so your home and master couldn't be copied to {at}"
    for top in tops:
        for d, dirs, names in os.walk(top):
            if gone := next((p for n in (*dirs, *names) if (p := Path(d, n)).is_symlink() and not p.exists()), None):
                return f"{gone} is a link to something that isn't there. Remove it, or bring back {os.readlink(gone)}"
    first = e.args[0][0][-1] if isinstance(e, shutil.Error) else e
    return f"your home and master couldn't be copied to {at}: {str(first)[:300]}"


def _whole(master) -> None:
    """Stops when there's nothing whole to copy: no master yet, a build running, or one cut off as it was put in place."""
    from .. import homelock
    from .build import pending_swap
    from .releases import need_master
    need_master(str(master))
    if busy := homelock.holder():
        _stop(homelock.describe(_home(), busy))
    if pending_swap(str(master)):
        _stop(f"the last build was cut off as it was put in place at {master}. `fourier build` finishes it")


def _files(home: Path, master: Path) -> dict:
    """{path: [size, time]} of your state files (STATE) and the master's files."""
    found = {}
    for top in (*(home / n for n in STATE), master):
        for p in [top] if top.is_file() else [Path(d, n) for d, _dirs, names in os.walk(top, followlinks=True) for n in names]:
            if top == master and p.relative_to(top).parts[0].startswith(REVIEW_DIR):        # (`fourier review queue` makes it)
                continue
            st = p.stat()
            # (Live puts an .asd beside a sound it has looked at, and reading the database leaves an empty -wal)
            if p.name != ".DS_Store" and p.suffix.lower() != ".asd" and (st.st_size or p.name != "library.db-wal"):
                found[str(p)] = [st.st_size, st.st_mtime_ns]
    return found


def _base(master: Path, config, overlay_was, sets, overlay) -> dict:
    from ..packs.releases import manifest_counts
    release = _last_release()
    made = _manifest(master)
    return {"v": 1, "made": datetime.now().astimezone().isoformat(timespec="seconds"), "home": str(_home()), "master": str(master),
            "config": config, "overlay": overlay_was, "set": list(sets), "overlay_from": overlay and os.path.abspath(overlay),
            "version": made.get("generated"), "sounds": manifest_counts(made)["files"], "release": release and str(release),
            "files": _files(_home(), master)}


def _checksums(base, at: Path) -> None:
    """Adds the checksums, read from the copies: of the state files and settings an accept would replace, and of the answers so far."""
    home, sums = Path(base["home"]), {}
    for path in base["files"]:
        if (rel := os.path.relpath(path, home))[:2] != "..":
            sums[path] = _sha(at / "home" / rel)
    for path in (base["config"], base["overlay"]):
        if path:
            sums[path] = _sha(path)
    base["sha256"] = sums
    base["answers"] = {}
    for rel in ("answers/log.jsonl", "annotations/log.jsonl"):
        if (p := at / "home" / rel).exists():
            data = p.read_bytes()
            base["answers"][rel] = {"bytes": len(data), "lines": data.count(b"\n"), "sha256": hashlib.sha256(data).hexdigest()}


def _sha(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def changed_since(base) -> list:
    """The files a trial started from that aren't as they were: changed, gone or new. Answers you gave since don't count."""
    now = _files(Path(base["home"]), Path(base["master"]))
    files = {p for p in {*now, *base["files"]} if now.get(p) != base["files"].get(p)}
    settings = {p for p in (base["config"], base["overlay"]) if p and p in base.get("sha256", {}) and
                (not os.path.exists(p) or _sha(p) != base["sha256"][p])}
    return sorted(files | settings)


def _last_release() -> Path | None:
    """The manifest of the last release, or None before the first."""
    root = Path(places.releases_root())
    try:
        last = root / (root / "LATEST.txt").read_text().strip() / "manifest.json"
    except OSError:
        return None
    return last if last.is_file() else None


# ---- the copy ------------------------------------------------------------------------------------------------------
def _clone(src, dst) -> None:
    """A file or folder with its times, links followed: an APFS clone on macOS, a copy elsewhere."""
    if sys.platform == "darwin":
        subprocess.run(["cp", "-cpRL", str(src), str(dst)], check=True)
        subprocess.run(["chflags", "-R", "nouchg", str(dst)], check=True)      # (a file locked in Finder is not in the copy)
    elif os.path.isdir(src):
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)


def _copy_home(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.name == "cache":
            (dst / "cache").mkdir()
            for c in sorted(p.iterdir()):
                if f"cache/{c.name}" not in NOT_COPIED and not c.name.startswith(LOOPS):
                    _clone(c, dst / "cache" / c.name)
        elif p.name not in NOT_COPIED:
            _clone(p, dst / p.name)
    # Your own store of loop readings, there or not yet: SQLite follows the link, and a killed trial's readings stay. It alone is
    # shared, because only its keys hold all the code that reads: another cache would give a changed code's answers to your next build
    store = Path(os.path.realpath(src / "cache" / LOOPS))
    with suppress(OSError):
        store.parent.mkdir(exist_ok=True)
    (dst / "cache").mkdir(exist_ok=True)
    (dst / "cache" / LOOPS).symlink_to(store)


# ---- the settings --------------------------------------------------------------------------------------------------
def _has_files(sets, overlay, config, overlay_was) -> None:
    """Stops when there's no file for an accept to put these settings in."""
    if sets and not config:
        _stop("--set goes in your fourier.toml, and there is none yet. Write one first: the README shows it")
    if overlay and not overlay_was:
        _stop("--overlay stands in for your overlay, and your config names none. Put an overlay line in your fourier.toml first")


def _config_path(ctx) -> str | None:
    from ..layers import find_config
    path = find_config(config_args(ctx))
    return str(path.resolve()) if path else None


def _config(ctx) -> tuple[dict, str | None]:
    """Your fourier.toml as it reads, and the path of its overlay."""
    from ..layers import _overlay, _read
    path = _config_path(ctx)
    doc = _read(Path(path)) if path else {}
    over = _overlay(doc.get("overlay"), Path(path)) if path else None
    return doc, str(over[0]) if over else None


def _with(doc, sets) -> dict:
    """doc with these NAME=VALUE library rules under [advanced], where they beat the overlay's."""
    from ..layers import qualify
    from ..settings import ConfigError
    out = {**doc, "advanced": dict(doc.get("advanced") or {})}
    for item in sets:
        name, eq, text = item.partition("=")
        if not eq:
            raise ConfigError(f"--set {item}: expected NAME=VALUE")
        try:
            value = tomllib.loads(f"v = {text}")["v"]
        except tomllib.TOMLDecodeError:         # (a regex without its quotes, which a shell takes off)
            value = text.strip()
        key = qualify(name.strip())
        for k in (key, key.partition(".")[2]):
            out["advanced"].pop(k, None)
        out["advanced"][key.partition(".")[2]] = value
    return out


def _toml(v) -> str:
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_toml(str(k))} = {_toml(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "[" + ", ".join(map(_toml, v)) + "]"
    return json.dumps(v, ensure_ascii=False)


def _write_config(at: Path, doc, overlay) -> Path:
    """The config a build in this folder runs with: every place Fourier writes is in the folder."""
    doc = {**doc, "output": {k: str(at / k) for k in ("master", "renders", "publish")}}
    if overlay:
        shutil.copyfile(overlay, at / "overlay.yaml")
        doc["overlay"] = str(at / "overlay.yaml")
    if demo.active():                       # (a copy of the demo is one too: its analysis is made up)
        (at / demo.MARKER).touch()
    path = at / "fourier.toml"
    path.write_text("".join(f"{_toml(str(k))} = {_toml(v)}\n" for k, v in doc.items()))
    return path


def _without(ctx, doc, sets, overlay) -> dict:
    """{what you changed: every setting as it would be without that one change, or None when that's no different}."""
    import tempfile

    from .. import layers
    from ..settings import canonical
    with tempfile.TemporaryDirectory() as tmp:
        def resolved(d, over):
            got = layers.resolve(str(_write_config(Path(tmp), d, over))).values
            return {k: v for k, v in got.items() if canonical({k: v}) != canonical({k: layers.defaults()[k]})}
        now = resolved(_with(doc, sets), overlay)
        out = {s: resolved(_with(doc, [x for x in sets if x is not s]), overlay) for s in sets}
        was = resolved(_with(doc, sets), _config(ctx)[1])
    for k in sorted(was.keys() | now.keys()):       # (what the edited overlay changes)
        if canonical({x: was[x] for x in (k,) if x in was}) != canonical({x: now[x] for x in (k,) if x in now}):
            out[k.partition(".")[2]] = {x: v for x, v in {**now, k: was.get(k)}.items() if x != k or k in was}
    return {what: None if canonical(v) == canonical(now) else v for what, v in out.items()}


# ---- the builds ----------------------------------------------------------------------------------------------------
def _env(at: Path, **more) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in YOURS}
    src = str(Path(__file__).resolve().parents[2])
    return {**env, "PYTHONPATH": os.pathsep.join(filter(None, [src, env.get("PYTHONPATH")])),
            "FOURIER_HOME": str(at / "home"), "FOURIER_CONFIG": str(at / "fourier.toml"),
            "FOURIER_NOT_SCANNED": "\n".join([*(places.master_dir() + x for x in ("", ".next", ".prev")), places.renders_dir(), places.publish_root()]),
            **more}


def _failed(at: Path, args, **env) -> str:
    """Runs a fourier command in this folder's home, its output in build.log: "", or the log's end when it fails."""
    with _in_home(at), open(at / "build.log", "w") as f:
        code = subprocess.run([sys.executable, "-P", "-m", "fourier", *args], env=_env(at, **env), stdout=f, stderr=subprocess.STDOUT,
                              check=False).returncode
    return "\n".join((at / "build.log").read_text(errors="replace").rstrip().splitlines()[-12:]) or "no output" if code else ""


def _with_kits(build) -> dict:
    """The build with its sets as categories more, whose files go by their own names."""
    sets = {c: {"entries": [{**e, "src": f"{c}/{e['out']}"} for e in m["entries"]]} for c, m in (build.get("sets") or {}).items()}
    return {**build, "categories": {**build["categories"], **sets}}


def _apart(a, b) -> dict:
    """{(category, path): "in", "out", "folder" or "audio"}: only b has the sound, only a has it, or both have it with another name or folder,
    or with other audio. Kit files are in it under their set."""
    x, y = ({(c, e["src"]): (e["out"], e.get("out_md5")) for c, m in _with_kits(d)["categories"].items() for e in m["entries"]} for d in (a, b))
    return {k: "in" if k not in x else "out" if k not in y else "folder" if x[k][0] != y[k][0] else "audio"
            for k in sorted(x.keys() | y.keys()) if x.get(k) != y.get(k)}


def _swapped(at: Path) -> dict:
    """{category: the old build's picks an improvement round swapped out of it}, by the trial's why log."""
    from ..packs import why_log
    with _in_home(at):
        docs = {c: why_log.read(at / "master", c) or {} for c in _manifest(at / "master")["categories"]}
    return {c: {src for src, i in (d.get("prev") or {}).items() if str(i) in (d.get("out") or {}).get("round", {})} for c, d in docs.items()}


def _past_most(old, new, swapped) -> list:
    """The categories more sounds left than a round may change (ROUND_MOST), a line each, and whose doing it was."""
    lines = []
    for c, m in _followed(old, new, {})["categories"].items():
        now = {e["src"] for e in (new["categories"].get(c) or {}).get("entries", ())}
        gone, n = {e["had"] for e in m["entries"] if e["src"] not in now}, len(m["entries"])
        if 100 * len(gone) > ROUND_MOST * n:
            by = len(gone & swapped.get(c, set()))
            lines.append(f"- {c}: {len(gone)} of {n} leave, {by} of them for the round. " + (
                "Ask for a smaller one" if by else "The rest is what your next build does anyway: run it first, then ask for the round"))
    return lines


def _sounds(apart, new, old) -> str:
    """"12 sounds and 40 kit files"."""
    kits = sum(c in {*(new.get("sets") or {}), *(old.get("sets") or {})} for c, _src in apart)
    return " and ".join(_n(n, what) for n, what in ((len(apart) - kits, "sound"), (kits, "kit file")) if n)


def _decided(at: Path, what, effect) -> None:
    """Adds what a setting did to the list `fourier diff --record` reads as your decisions, so it's the reason those sounds have."""
    with open(at / "decisions.tsv", "a", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="\t", lineterminator="\n").writerows(
            [datetime.now().strftime("%Y-%m-%d"), way, c, library_rel(src), f"the trial's {what}"] for (c, src), way in effect.items() if way in ("in", "out") and os.path.isabs(src))


# ---- the report ----------------------------------------------------------------------------------------------------
@contextmanager
def _in_home(at: Path):
    """A trial's home as this process's, for the functions that look a file up there. The mark an answer log keeps outside its
    home (answers.mark_path) goes before and after, so a trial leaves none and a cut-off one's never misleads the next."""
    from ..packs import answers
    was = os.environ.get("FOURIER_HOME")
    os.environ["FOURIER_HOME"] = str(at / "home")
    mark = Path(answers.mark_path())
    mark.unlink(missing_ok=True)
    try:
        yield
    finally:
        mark.unlink(missing_ok=True)
        os.environ.pop("FOURIER_HOME") if was is None else os.environ.update(FOURIER_HOME=was)


def _where(build, same) -> dict:
    """{file: the categories a build has it in, itself or as a file with the same audio}."""
    out = defaultdict(set)
    for c, m in build["categories"].items():
        for e in m["entries"]:
            for f in same.get(e["src"], [e["src"]]):
                out[f].add(c)
    return out


def _heard(store, same, build) -> tuple:
    """(what you said of a build's picks, a changes.Said; {file: the categories you took its sound out of})."""
    from ..packs.changes import Said
    from ..packs.same_sound import one_sound
    one = one_sound(store, {e["src"] for m in build["categories"].values() for e in m["entries"]})
    wrong = defaultdict(set, {p: set(e["categories"]) for p, e in one["moved_out"].items()})
    for p, c in (*one["misfiled"].items(), *((p, r["category"]) for p, r in one["ratings"].items() if "misfiled" in r)):
        wrong[p].add(c)
    return Said({**one, "held": {f: e for p, e in (store.get("held") or {}).items() for f in same.get(p, [p])}}), wrong


def _ratings(rows) -> tuple[dict, dict, dict]:
    """What these lines of an answer log say of the library as this process's home knows it: (the ratings, same_sound's copies of the
    sounds in them, {a path you rated or a build had: where that file is now}). The trial's home may have seen a file move that yours hasn't."""
    from ..db import session
    from ..packs import answers, same_sound
    files = answers.Files()
    try:
        store = answers.make(rows, files)[0]
        at = answers.replay([r for r in rows if r["act"] != "again"], files.find)[1]
    finally:
        files.close()
    try:
        same = same_sound.copies({p for k in ("ratings", "taught", "held", "moved_out", "right") for p in store.get(k) or {}})
    finally:
        session.get_engine().dispose()
    return store, same, {path: file for (_sound, path), (file, *_how) in at.items() if file != path}


def _followed(old, new, moved) -> dict:
    """The old build with each pick's file where it is now: as the answer log follows it, or as the new build has the same audio under another path."""
    was, now = ({e["src"]: e.get("out_md5") for m in d["categories"].values() for e in m["entries"]} for d in (old, new))
    came = {md5: src for src, md5 in now.items() if md5 and src not in was}
    to = {**{src: came[md5] for src, md5 in was.items() if src not in now and md5 in came}, **moved}
    return {"categories": {c: {"entries": [{**e, "src": to.get(e["src"], e["src"]), "had": e["src"]} for e in m["entries"]]} for c, m in old["categories"].items()}}


def _lost(old, new, store, same, moved, reasons) -> list:
    """The likes that left a category, a line each: what you rated 4 or 3, moved there or hold (_ratings). reasons: {(category, path in the
    library): evidence}, or None where nobody asks why."""
    old = _followed(old, new, moved)
    (said, wrong), now, out = _heard(store, same, old), _where(new, same), []
    for c, m in old["categories"].items():
        for src, had in ((e["src"], e["had"]) for e in m["entries"]):
            stars, r, at = said.stars(src), said.ratings.get(src) or {}, now.get(src, set())
            filed = said.filed.get(src) or {}
            if c in at or c in wrong[src] and at or {r.get("target"), filed.get("category")} & at or stars and stars[0] <= 2:
                continue
            likes = f"you rated it {stars[0]} ({stars[2]})" if stars else f"you moved it to {r['target']} ({r['rated_at'][:10]})" if r.get("target") \
                else "you hold it" if src in said.held and not r else None
            if likes:
                rel = library_rel(src)
                why = f"now in {', '.join(sorted(at))}" if at else reasons.get((c, library_rel(had)), "no reason recorded") if reasons is not None else ""
                out.append(f"{c}: {rel}: " + (why if why.startswith("you ") else f"{likes}; {why}" if why else likes))
    return sorted(out)


def _not_filed(old, new, store, same, moved, swapped) -> list:
    """The sounds the new build has in another category than the one you said is right, or has no more, a line each. That loses no
    like: a filing promises no place, and one an improvement round swapped out (swapped) has its reason there."""
    (said, _wrong), now = _heard(store, same, new), _where(new, same)
    left = {e["src"] for m in _followed(old, new, moved)["categories"].values() for e in m["entries"] if e["had"] not in swapped} - now.keys()
    return sorted(f"{library_rel(src)}: you said it's filed right in {f['category']}, and "
                  + (f"it's in {', '.join(sorted(now[src]))}" if src in now else "it's out")
                  for src in left | {e["src"] for m in new["categories"].values() for e in m["entries"]}
                  if (f := said.filed.get(src)) and f["category"] not in now.get(src, ()) and (said.stars(src) or (4,))[0] > 1)


def _unused(new, store, same, why) -> tuple[list, list]:
    """(the answers the build doesn't show, the sounds rated 2 that are still in), a line each. why(path): why the build left it out."""
    (said, wrong), now, out, waiting = _heard(store, same, new), _where(new, same), [], []
    for src, r in said.ratings.items():
        to, at = r.get("target"), now.get(src, set())
        if to and to not in at or r.get("stars") == 4 and not at:        # (a 4 that only teaches asks for no place)
            gone = why(src) if os.path.lexists(src) else "its file is gone"
            out.append(f"{library_rel(src)}: {'you moved it' if to else 'you rated it 4'}, and it isn't in{f' {to}' if to else ''}: {gone}")
    for c, m in new["categories"].items():
        for src in (e["src"] for e in m["entries"]):
            stars = (said.stars(src) or (4,))[0]
            if c in wrong[src]:
                out.append(f"{library_rel(src)}: you called it misfiled, and it's still in {c}")
            elif stars == 1:
                out.append(f"{library_rel(src)}: you rated it 1, and it's still in {c}")
            elif stars == 2:
                waiting.append(f"{library_rel(src)} ({c})")
    return sorted(out), sorted(waiting)


def _why(at: Path, src) -> str:
    """Why a trial left a sound out, as `fourier why` says it."""
    from ..db.session import session_scope
    from ..packs.why import explain, headline
    with session_scope() as session:
        got = explain(session, src, master_dir=str(at / "master"), limit=1)
    return headline(got[0]) if got else "the library has no such file"


def _compared(at: Path, old: Path, tsv: Path) -> tuple[list, str]:
    """`fourier diff --record` of a build against the trial's: (its rows, its page). It runs in the trial, whose why log has the reasons."""
    tsv.unlink(missing_ok=True)
    decided = ["--decisions", str(at / "decisions.tsv")] if (at / "decisions.tsv").exists() else []
    r = subprocess.run([sys.executable, "-P", "-m", "fourier", "diff", str(old), str(at / "master"), "--record", "--out", str(tsv), *decided],
                       env=_env(at), capture_output=True, text=True, check=False)
    if not tsv.exists():
        _stop(f"the builds couldn't be compared: {(r.stdout + r.stderr).strip()[-600:]}")
    with open(tsv, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t")), r.stdout[max(0, r.stdout.find("# Why")):]


def _changes(old, new, rows) -> list:
    """The table by category, the kits' files too, and the count by reason, as lines."""
    a, b = (_with_kits(d)["categories"] for d in (old, new))
    n = Counter((c, way) for (c, _src), way in _apart(old, new).items())
    if not n:
        return ["Nothing changes."]
    count = lambda d, c: len((d.get(c) or {}).get("entries", ()))
    lines = [f"| {c} | {count(a, c):,} | {count(b, c):,} | " + " | ".join(f"{n[c, w]:,}" if n[c, w] else "" for w in ("in", "out", "folder", "audio")) + " |"
             for c in sorted({c for c, _way in n})]
    kits = [{e["out"].split("/")[0] for e in ((d.get("sets") or {}).get("KITS") or {}).get("entries", ())} for d in (old, new)]
    gone = [f"{_n(len(some), 'kit')} {word}: {', '.join(sorted(some))}." for some, word in ((kits[0] - kits[1], "gone"), (kits[1] - kits[0], "new")) if some]
    said = {"put back": "for no reason of its own", "side effect": "for no reason of its own"}
    why = Counter((r["change"], "by the trial's settings" if r["evidence"].startswith("the trial's ") else said.get(r["reason"], r["reason"]))
                  for r in rows if r["change"] in ("in", "out"))
    return ["| Category | Before | Trial | In | Out | Other folder or name | Other audio |", "|---|---|---|---|---|---|---|", *lines, "", *gone,
            *(f"{words}: " + ", ".join(f"{n:,} {r}" for (ch, r), n in why.most_common() if ch == change) + "."
              for change, words in (("in", "In"), ("out", "Out")) if any(ch == change for ch, _r in why))]


def _n(n, what) -> str:
    return f"{n:,} {what}" + ("" if n == 1 else "s")


def _listed(title, lines, none, most=None) -> list:
    more = [f"- and {len(lines) - most:,} more"] if most and len(lines) > most else []
    return ["", f"## {title}" + (f": {len(lines):,}" if lines else ""), "", *([f"- {x}" for x in lines[:most]] + more or [none])]


def _report(name, at: Path, base, effects) -> tuple[str, str, list]:
    """(the report for the terminal, the whole one, the likes lost from your master). In the trial's home (_in_home)."""
    from ..packs import answers
    from ..packs.builddiff import archived
    from ..packs.releases import manifest_counts
    new, old = _manifest(at / "master"), _manifest(at / "before.json")
    unused = answers.unused(*answers.catch_up()) if answers.on() else []
    store, same, moved = _ratings(answers.check() if answers.on() else [])
    missing, waiting = _unused(new, store, same, lambda src: _why(at, src))
    unused += missing + _not_filed(old, new, store, same, moved, set().union(*_swapped(at).values()))
    against = [("your master", old, at / "before.json", at / "changes.tsv")]
    release = Path(base["release"]) if base["release"] else None
    if release and _apart(last := _manifest(release), old):
        against.append((f"release {release.parent.name}", last, release, at / "changes-release.tsv"))
    head = [f"# Trial {name}", "", f"{_n(manifest_counts(new)['files'], 'sound')}; your master has {base['sounds']:,}"
            + (f" and is release {release.parent.name}." if release and len(against) == 1 else ".")]
    if not (at / "home/answers/log.jsonl").exists():
        head.append("Your home has no answer log yet, so an answer the map has and your ratings don't isn't listed.")
    started = archived()[-2].stem if len(archived()) > 1 else None
    if started and base["version"] and started != re.sub("[:-]", "", base["version"]):
        head.append(f"It carries on from the build {started}, as your next build would. Your master is another one.")
    if since := changed_since(base):
        head.append(f"Out of date: {_n(len(since), 'file')} of yours changed since it started, {', '.join(since[:3])}")
    short, whole, lost_now = list(head), list(head), []
    for n, (what, was, path, tsv) in enumerate(against):
        rows, page = _compared(at, path, tsv)
        reasons = {(r["category"], r["path"]): r["evidence"] for r in rows if r["change"] == "out"}
        lost = _lost(was, new, store, same, moved, reasons)
        lost_now = lost_now if n else lost
        none = "None. Every sound you rated 4 or 3, moved or hold is where it was or where you said."
        for out, most in ((short, 20), (whole, None)):
            out += _listed(f"Likes lost from {what}", lost, none, most)
            if not n:
                out += _listed("Answers not used", unused, "None.", most)
                out += ["", f"Rated 2 and still in: {len(waiting):,}."] if waiting else []
                if effects:
                    out += ["", "## Settings", "", *(f"- `{s}` {did}" for s, did in effects.items())]
            out += ["", f"## Changes from {what}", "", *_changes(was, new, rows)]
        if any(r["reason"] == "improvement round" for r in rows):
            whole += ["", "Each swap of the round brings your sounds nearer to a pick, all added up, by more than is lost when the other leaves. "
                          "A close pick is one that sounds much like it."]
        whole += ["", re.sub(r"(?m)^#", "##", page).rstrip()]
        whole += _listed("Kit files that changed", [f"{src}: {way}" for (_c, src), way in _apart(was, new).items() if not os.path.isabs(src)], "None.")
    whole += _listed("Rated 2 and still in", waiting, "None.")
    return "\n".join(short) + "\n", "\n".join(whole) + "\n", lost_now
