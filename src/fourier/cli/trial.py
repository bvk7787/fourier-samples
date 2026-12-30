"""fourier trial: what a build would change, tried on a copy of your home before anything of yours does.

    <home>-trials/NAME/
      base.json       what the trial started from: the settings and the size, time and checksum of each file (_base)
      fourier.toml    your config with the trial's settings and its own [output]; overlay.yaml, a copy of yours
      home/ master/   clones of yours; the build runs in these
      build.log       what that build printed
      report.md       the report, with every change and its reason; changes.tsv has the same rows

Your home, master, library, locks and releases are only read. On APFS the clones take no space until something in them
changes; elsewhere they're copies.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tomllib
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from unicodedata import normalize

import click

from .. import demo, places
from ..paths import fourier_home, sqlite_uri
from ..places import library_rel
from ._app import config_args, console, main, read_only_config, stop_note

NOT_COPIED = {"fourier.lock", "logs", "run", "staging", "cards", "sets", "cache/render"}      # no build reads these
# what an accept would replace, or a build starts from. (Not the answer log: it's only ever added to, so you may rate meanwhile)
STATE = {"library.db", "library.db-wal", "clap_index.npz", "ratings.json", "builds", "why", "models"}
# the variables that would lead a trial's build back to your own places
YOURS = ("FOURIER_HOME", "FOURIER_CONFIG", "FOURIER_RESOLVED_CONFIG", "FOURIER_CURATED_DIR", "FOURIER_LOCK_DIR",
         "FOURIER_RENDER_CACHE", "FOURIER_STAGING_DIR")
Sound = tuple | str         # one sound, whichever of its byte copies: (hash, size), or its path when it isn't in the database


@main.command("trial", short_help="Try a build on a copy of your home, and see what it would change.")
@click.argument("name")
@click.option("--set", "sets", multiple=True, metavar="NAME=VALUE", help="A library rule to try, in place of your value for it (repeatable)")
@click.option("--overlay", type=click.Path(exists=True, dir_okay=False), help="An edited copy of your overlay to try")
@click.option("--jobs", "-j", default=1, show_default=True, help="As for `fourier build`")
@click.option("--no-scan", is_flag=True, help="As for `fourier build`: from the database as it is")
@click.pass_context
def trial(ctx, name, sets, overlay, jobs, no_scan):
    """Build in a copy of your home and compare the result with your master and your last release: every change with its
    reason, likes that were lost, answers that weren't used, and settings that did nothing. To know that, each
    setting you change costs one more build, without it. Nothing of yours changes. Exits 1 when a like was lost.

    \b
      fourier trial more-slow-loops --set SLOW_LOOP_SHARE=0.2
      fourier trial new-rules --overlay ~/edited-library.yaml
    """
    from ..settings import write_resolved
    read_only_config(ctx)
    at = _folder(name)
    master = Path(places.master_dir())
    _whole(master)
    doc, overlay_was = _config(ctx)
    new = _with(doc, sets)
    overlay_now = overlay or overlay_was
    without = _without(ctx, doc, sets, overlay_now)
    base = _base(master, _config_path(ctx), overlay_was, sets, overlay)
    stop_note(f"Nothing of yours changed. The unfinished trial is in {at}.")
    _say(f"Copying your home and master to {at}...")
    at.mkdir(parents=True)
    _copy_home(fourier_home(), at / "home")
    _clone(master, at / "master")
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
    if tail := _failed(at, build):
        _stop(f"its build failed, and nothing of yours changed. {at / 'build.log'} ends:\n{tail}")
    effects = dict.fromkeys(without, "did nothing: your settings come out the same without it.")
    for n, (what, values) in enumerate(without.items(), 1):
        if values is None:
            continue
        _say(f"Building it again without {what} ({n} of {len(without)})...")
        other = at / "without"
        _clone(at / "start", other)
        _write_config(other, new, overlay_now)
        write_resolved(other / "resolved.json", values)
        if tail := _failed(other, build, FOURIER_RESOLVED_CONFIG=str(other / "resolved.json")):
            effects[what] = f"can't be judged: the build without it failed ({tail.splitlines()[-1]})."
        elif apart := _apart(_manifest(other / "master"), _manifest(at / "master")):
            effects[what] = f"changes {_n(len(apart), 'sound')}."
            _decided(at, what, apart)
        else:
            effects[what] = "did nothing: the build is the same without it."
        shutil.rmtree(other)
    shutil.rmtree(at / "start", ignore_errors=True)
    short, whole, lost = _report(name, at, base, effects)
    _save(at / "report.md", whole)
    stop_note(None)
    _say("\n" + short + f"\nEvery change with its reason: {at / 'report.md'}")
    raise SystemExit(1 if lost else 0)


def _say(text) -> None:
    console.print(text, markup=False, highlight=False, soft_wrap=True)


def _stop(text):
    console.print(f"fourier trial stopped: {text}", style="red", markup=False, highlight=False, soft_wrap=True)
    raise SystemExit(1)


def _save(path: Path, text: str) -> None:
    path.with_name(path.name + ".tmp").write_text(text)
    os.replace(path.with_name(path.name + ".tmp"), path)


def _manifest(where) -> dict:
    from ..packs import manifests
    return manifests.read(where)


# ---- where a trial starts from -------------------------------------------------------------------------------------
def _folder(name) -> Path:
    """The trial's folder, not there yet. One that never got to its report is replaced."""
    if not re.fullmatch(r"\w[\w.-]*", name) or name in ("accept", "undo"):
        _stop(f"{name!r} can't be a trial's name: letters, digits, dots and dashes, and not accept or undo")
    home = Path(os.path.realpath(fourier_home()))
    at = home.with_name(home.name + "-trials") / name
    if (at / "report.md").exists() or at.exists() and not (at / "home").exists():
        _stop(f"there's a trial {name} already. Give this one another name, or delete {at}")
    if at.exists():
        from .. import homelock
        from ..guards import rmtree_own
        if homelock.holder(at / "home"):
            _stop(f"the trial {name} is still being built")
        rmtree_own(at)
    return at


def _whole(master) -> None:
    """Stops when there's nothing whole to copy: no master yet, a build running, or one cut off as it was put in place."""
    from .. import homelock
    from .build import pending_swap
    from .releases import need_master
    need_master(str(master))
    if busy := homelock.holder():
        _stop(homelock.describe(fourier_home(), busy))
    if pending_swap(str(master)):
        _stop(f"the last build was cut off as it was put in place at {master}. `fourier build` finishes it")


def _files(home: Path, master: Path) -> dict:
    """{path: [size, time]} of your state files (STATE) and the master's files."""
    found = {}
    for top in (*(home / n for n in STATE), master):
        for p in [top] if top.is_file() else [Path(d, n) for d, _dirs, names in os.walk(top) for n in names]:
            st = p.stat()
            if p.name != ".DS_Store" and (st.st_size or p.name != "library.db-wal"):     # (reading the database leaves an empty one)
                found[str(p)] = [st.st_size, st.st_mtime_ns]
    return found


def _base(master: Path, config, overlay_was, sets, overlay) -> dict:
    from ..packs.releases import manifest_counts
    release = _last_release()
    made = _manifest(master)
    return {"v": 1, "made": datetime.now().astimezone().isoformat(timespec="seconds"), "home": str(fourier_home()), "master": str(master),
            "config": config, "overlay": overlay_was, "set": list(sets), "overlay_from": overlay and os.path.abspath(overlay),
            "version": made.get("generated"), "sounds": manifest_counts(made)["files"], "release": release and str(release),
            "files": _files(fourier_home(), master)}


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
                if f"cache/{c.name}" not in NOT_COPIED:
                    _clone(c, dst / "cache" / c.name)
        elif p.name not in NOT_COPIED:
            _clone(p, dst / p.name)


# ---- the settings --------------------------------------------------------------------------------------------------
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
            "FOURIER_HOME": str(at / "home"), "FOURIER_CONFIG": str(at / "fourier.toml"), **more}


def _failed(at: Path, args, **env) -> str:
    """Runs a fourier command in this folder's home, its output in build.log: "", or the log's end when it fails."""
    with open(at / "build.log", "w") as f:
        code = subprocess.run([sys.executable, "-P", "-m", "fourier", *args], env=_env(at, **env), stdout=f, stderr=subprocess.STDOUT,
                              check=False).returncode
    return "\n".join((at / "build.log").read_text(errors="replace").rstrip().splitlines()[-12:]) or "no output" if code else ""


def _apart(a, b) -> dict:
    """{(category, path): "in", "out" or "other"} of the sounds only b has, only a has, or both have with another name, folder or audio."""
    x, y = ({(c, e["src"]): (e["out"], e.get("out_md5")) for c, m in d["categories"].items() for e in m["entries"]} for d in (a, b))
    return {k: "in" if k not in x else "out" if k not in y else "other" for k in sorted(x.keys() | y.keys()) if x.get(k) != y.get(k)}


def _decided(at: Path, what, effect) -> None:
    """Adds what a setting did to the list `fourier diff --record` reads as your decisions, so it's the reason those sounds have."""
    with open(at / "decisions.tsv", "a", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="\t", lineterminator="\n").writerows(
            [datetime.now().strftime("%Y-%m-%d"), way, c, library_rel(src), f"the trial's {what}"] for (c, src), way in effect.items() if way != "other")


# ---- the report ----------------------------------------------------------------------------------------------------
@contextmanager
def _in_home(at: Path):
    """The trial's home as this process's, for the functions that look a file up there."""
    was = os.environ.get("FOURIER_HOME")
    os.environ["FOURIER_HOME"] = str(at / "home")
    try:
        yield
    finally:
        os.environ.pop("FOURIER_HOME") if was is None else os.environ.update(FOURIER_HOME=was)


class Answers:
    """What you've said of each sound, from a trial's ratings. Byte copies are one sound, and the latest answer to any counts."""

    def __init__(self, store: dict, samples):
        """samples: (id, path, path inside the library, hash, size) of the library's files."""
        from ..packs.ratings import _when, given
        self.ids = {p: i for i, p, _r, _h, _n in samples}
        self._file = {normalize("NFC", r): p for _i, p, r, _h, _n in samples}
        self._sound = {p: (h, n) for _i, p, _r, h, n in samples if h}
        self.said = {}
        for src, r in sorted(given(store).items(), key=lambda x: _when(x[1])):
            self.said[self.sound(src)] = {**r, "src": src, "when": _when(r)}
        self.held = {self.sound(s) for s in store.get("held") or {}}

    def sound(self, src) -> Sound:
        """src: a file's path, or its path inside the library, as the listening apps write it."""
        src = self._file.get(normalize("NFC", src), src)
        return self._sound.get(src, src)

    def where(self, build) -> dict:
        """{sound: the categories a build has it in}."""
        out = defaultdict(list)
        for c, m in build["categories"].items():
            for e in m["entries"]:
                out[self.sound(e["src"])].append(c)
        return out

    def likes(self, sound) -> str | None:
        """Why a sound may never leave: you rated it 4 or 3, moved it to a category or hold it."""
        from ..packs.ratings import SCALE
        r: dict = self.said.get(sound, {})
        stars, day = SCALE.get(r.get("verdict", "")), (r.get("rated_at") or "")[:10]
        if stars and stars >= 3:
            return f"you rated it {stars} ({day})"
        if r.get("target"):
            return f"you moved it to {r['target']} ({day})"
        return "you hold it" if sound in self.held and not r.get("verdict") else None

    def lost(self, old, new, reasons) -> list:
        """The likes that left a category: [(category, path, a line)]. reasons: {(category, path in the library): evidence}."""
        now, out = self.where(new), []
        for c, m in old["categories"].items():
            for e in m["entries"]:
                s = self.sound(e["src"])
                likes, to = self.likes(s), self.said.get(s, {}).get("target")
                if likes and c not in now[s] and to not in now[s]:
                    rel = library_rel(e["src"])
                    why = f"now in {', '.join(now[s])}" if now[s] else reasons.get((c, rel), "no reason recorded")
                    out.append((c, rel, why if why.startswith("you ") else f"{likes}; {why}"))
        return sorted(out)

    def unused(self, new, why_left) -> tuple[list, list]:
        """(the answers the build doesn't show, the sounds rated 2 that are still in), a line each. why_left(category, id): text."""
        now, out, waiting = self.where(new), [], []
        for s, r in self.said.items():
            c, to, verdict, rel = r.get("category"), r.get("target"), r["verdict"], library_rel(r["src"])
            want = to or (c if verdict == "keep" and r.get("source") != "taught" else None)      # (a 4 that only teaches asks for no place)
            if want and want not in now[s]:
                there = f", it's in {', '.join(now[s])}" if now[s] else ""
                gone = "its file is gone" if not os.path.lexists(r["src"]) else why_left(want, self.ids.get(r["src"]))
                out.append(f"{rel}: {'you moved it' if to else 'you rated it 4'}, and it isn't in {want}{there}: {gone}")
            elif verdict == "misfiled" and c in now[s]:
                out.append(f"{rel}: you called it misfiled, and it's still in {c}")
            elif verdict == "drop" and now[s]:
                out.append(f"{rel}: you rated it 1, and it's still in {', '.join(now[s])}")
            elif verdict == "fine" and now[s]:
                waiting.append(f"{rel} ({', '.join(now[s])})")
        return sorted(out), sorted(waiting)

    def not_taken_in(self, rows, damaged) -> list:
        """The listening apps' answers (answers.app_rows) that the ratings don't have yet."""
        last: dict = {}
        for r in rows:
            if r.get("undoes") and (last.get(r["path"]) or {}).get("id") == r["undoes"]:
                del last[r["path"]]
            if r.get("rating"):
                last[r["path"]] = r
        have = lambda r: self.said.get(self.sound(r["path"]), {"when": -1})["when"] >= int(datetime.fromisoformat(r["t"]).timestamp())     # noqa: E731
        return [f"{library_rel(p)}: you rated it {r['rating']} ({r['t'][:10]}), and your ratings don't have that yet"
                for p, r in sorted(last.items()) if not have(r)] + [why for _n, _p, why in damaged]


def _answers(at: Path, new) -> tuple[Answers, list, list]:
    """A trial's Answers, and what Answers.unused finds."""
    from ..packs import answers, why_log
    from ..packs.ratings import load_store
    db = sqlite3.connect(sqlite_uri(at / "home/library.db", mode="ro"), uri=True)
    try:
        samples = db.execute("SELECT id, path, rel_path, file_hash, file_size_bytes FROM samples").fetchall()
    finally:
        db.close()
    names = {i: os.path.basename(p) for i, p, _r, _h, _n in samples}

    def why_left(category, sid):
        doc = why_log.read(at / "master", category) or {}
        got = why_log.reason_for(doc, sid) if sid is not None else None
        return why_log.describe(*got, {**doc, "category": category}, name_of=lambda i: names.get(i, str(i))) if got else "no reason recorded"
    with _in_home(at):
        said = Answers(load_store(), samples)
        unused, waiting = said.unused(new, why_left)
        return said, said.not_taken_in(*answers.app_rows()) + unused, waiting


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
    """The table by category and the count by reason, as lines."""
    lines = []
    for c in sorted({*old["categories"], *new["categories"]}):
        a, b = ({e["src"]: e for e in (d["categories"].get(c) or {}).get("entries", ())} for d in (old, new))
        both = a.keys() & b.keys()
        n = [len(b.keys() - a.keys()), len(a.keys() - b.keys()), sum(a[s]["family"] != b[s]["family"] for s in both),
             sum(a[s].get("out_md5") != b[s].get("out_md5") for s in both)]
        if any(n):
            lines.append(f"| {c} | {len(a):,} | {len(b):,} | " + " | ".join(f"{x:,}" if x else "" for x in n) + " |")
    if not lines:
        return ["Nothing changes."]
    said = {"put back": "for no reason of its own", "side effect": "for no reason of its own"}
    why = Counter((r["change"], "by the trial's settings" if r["evidence"].startswith("the trial's ") else said.get(r["reason"], r["reason"]))
                  for r in rows if r["change"] in ("in", "out"))
    return ["| Category | Before | Trial | In | Out | Other folder | Other audio |", "|---|---|---|---|---|---|---|", *lines, "",
            *(f"{words}: " + ", ".join(f"{n:,} {r}" for (ch, r), n in why.most_common() if ch == change) + "."
              for change, words in (("in", "In"), ("out", "Out")) if any(ch == change for ch, _r in why))]


def _n(n, what) -> str:
    return f"{n:,} {what}" + ("" if n == 1 else "s")


def _listed(title, lines, none, most=None) -> list:
    more = [f"- and {len(lines) - most:,} more"] if most and len(lines) > most else []
    return ["", f"## {title}" + (f": {len(lines):,}" if lines else ""), "", *([f"- {x}" for x in lines[:most]] + more or [none])]


def _report(name, at: Path, base, effects) -> tuple[str, str, list]:
    """(the report for the terminal, the whole one, the likes lost from your master)."""
    from ..packs.releases import manifest_counts
    new, old = _manifest(at / "master"), _manifest(at / "before.json")
    said, unused, waiting = _answers(at, new)
    against = [("your master", old, at / "before.json", at / "changes.tsv")]
    release = Path(base["release"]) if base["release"] else None
    if release and _apart(last := _manifest(release), old):
        against.append((f"release {release.parent.name}", last, release, at / "changes-release.tsv"))
    head = [f"# Trial {name}", "", f"{_n(manifest_counts(new)['files'], 'sound')}; your master has {base['sounds']:,}"
            + (f" and is release {release.parent.name}." if release and len(against) == 1 else ".")]
    with _in_home(at):
        from ..packs.builddiff import archived
        started = archived()[-2].stem if len(archived()) > 1 else None
    if started and base["version"] and started != re.sub("[:-]", "", base["version"]):
        head.append(f"It carries on from the build {started}, as your next build would. Your master is another one.")
    if since := changed_since(base):
        head.append(f"Out of date: {_n(len(since), 'file')} of yours changed since it started, {', '.join(since[:3])}")
    short, whole, lost_now = list(head), list(head), []
    for n, (what, was, path, tsv) in enumerate(against):
        rows, page = _compared(at, path, tsv)
        reasons = {(r["category"], r["path"]): r["evidence"] for r in rows if r["change"] == "out"}
        lost = [f"{c}: {rel}: {why}" for c, rel, why in said.lost(was, new, reasons)]
        lost_now = lost_now if n else lost
        none = "None. Every sound you rated 4 or 3, moved or hold is where it was."
        for out, most in ((short, 20), (whole, None)):
            out += _listed(f"Likes lost from {what}", lost, none, most)
            if not n:
                out += _listed("Answers not used", unused, "None.", most)
                out += ["", f"Rated 2 and still in: {len(waiting):,}."] if waiting else []
                if effects:
                    out += ["", "## Settings", "", *(f"- `{s}` {did}" for s, did in effects.items())]
            out += ["", f"## Changes from {what}", "", *_changes(was, new, rows)]
        whole += ["", re.sub(r"(?m)^#", "##", page).rstrip()]
    whole += _listed("Rated 2 and still in", waiting, "None.")
    return "\n".join(short) + "\n", "\n".join(whole) + "\n", lost_now
