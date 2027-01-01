"""A home with the answer log beside one without it: random histories of the real commands, answers from a listening app, files
that move, change, go and come in copies. After each step what builds read of every sound must be the same in both.

The home without the log runs ratings.py's own code, with rekey_by_hash as a build runs it, and none of the log's rules are
written here. Where the log differs on purpose the sound is set aside (aside, with the reason) until it's cleared in both."""
from __future__ import annotations

import json
import os
import random
from datetime import datetime as real_datetime
from datetime import timedelta, timezone

import numpy as np
import pytest
from click.testing import CliRunner

from fourier.cli import main
from fourier.db import session as sess
from fourier.db.models import Sample
from fourier.packs import answers as A
from fourier.packs import ratings as R
from fourier.packs.review import auto_misfile

CATS = ["HATS", "SNARES", "FX", "ACOUSTIC"]
KINDS = {"right": {c: [] for c in CATS}, "names": {}}
START = real_datetime(2026, 1, 1, tzinfo=timezone.utc)
SEEDS = int(os.environ.get("PARITY_SEEDS", 25))


class Clock(real_datetime):
    day = 0

    @classmethod
    def now(cls, tz=None):
        return (START + timedelta(days=cls.day)).astimezone(tz)


class Two:
    """The two homes on one library, and what was done."""

    def __init__(self, tmp, monkeypatch, d):
        self.tmp, self.d, self.lib, self.env = tmp, d, tmp / "SampleLibrary", monkeypatch.setenv
        self.homes = {"plain": tmp / "plain", "log": tmp / "log"}
        self.aside: dict = {}                   # {path: why it isn't compared}
        self.were: set = set()                  # quiet, before this step
        self.quiet: set = set()                 # {path}: its note isn't compared
        self.twice: set = set()                 # {path}: moved, and the scan still has the row it had before
        self.held: dict = {}                    # {path: the hashes of what it has held, the last one last}
        self.undo: list = []                    # what can be undone: (the lines' ids, path, plain's entries before, whose note isn't compared)
        self.did: list = []
        monkeypatch.setattr(R, "datetime", Clock)
        monkeypatch.setattr(A, "datetime", Clock)
        self.env("FOURIER_LIBRARY", str(self.lib))
        self.env("FOURIER_CURATED_DIR", str(tmp / "master"))
        self.env("HOME", str(tmp / "user"))
        same = d.randbytes(9000)
        what = {"k/a.wav": same, "p/b.wav": same, "k/c.wav": d.randbytes(9000), "k/d.wav": d.randbytes(9000), "p/e.wav": d.randbytes(7000)}
        what["p/c2.wav"] = what["k/c.wav"] + b"LIST"                    # the same sound under another header: another file
        for home in self.homes:
            self.homes[home].mkdir()
            self.at(home)
            sess.init_db(self.homes[home] / "library.db")
        for rel, data in what.items():
            self.write(rel, data)
        self.files = sorted(str(self.lib / rel) for rel in what)
        self.cat = {p: d.choice(CATS) for p in self.files}
        self.old: dict = {}                     # {the name the master knows a moved file by: where it is}
        cats = {c: {"entries": [{"src": p, "family": "f", "out": f"f/{os.path.basename(p)}"} for p in self.files if self.cat[p] == c]} for c in CATS}
        (tmp / "master").mkdir()
        (tmp / "master" / "manifest.json").write_text(json.dumps({"generated": "2025-12-01T00:00:00+00:00", "categories": cats}))
        self.start()

    def at(self, home):
        self.env("FOURIER_HOME", str(self.homes[home]))
        if sess._engine is not None:
            sess._engine.dispose()
        sess._engine = sess._SessionLocal = sess._PATH = None

    def both(self, do):
        out = []
        for home in self.homes:
            self.at(home)
            out.append(do())
        return out

    def write(self, rel, data, drop=None):
        """A file, and its row as a scan leaves it. drop: the row that goes."""
        p = self.lib / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        self.held.setdefault(str(p), []).append(A.sha(data)[:16])

        def row():
            with sess.session_scope() as s:
                for q in (drop, str(p)):
                    s.query(Sample).filter(Sample.path == q).delete()
                s.add(Sample(path=str(p), rel_path=str(rel), filename=p.name, file_size_bytes=len(data), file_hash=A.sha(data)[:16], quick_hash=A.sha(data[:8192])[:16]))
        self.both(row)

    def start(self):
        """What was said before the log: ratings.json in one home, import lines in the other. Old category names among them."""
        d, store = self.d, {"version": 1, **{k: {} for k in A.SECTIONS}}
        for p in self.files:
            when = f"2025-1{d.choice('01')}-0{d.randint(1, 9)}T00:00:00+00:00"
            h, cat = A.sha(open(p, "rb").read())[:16], d.choice([*CATS, "BELLS", "MALLETS"])
            if d.random() < 0.5:
                v = d.choice(["keep", "drop", "misfiled"])
                store["ratings"][p] = {"verdict": v, "category": cat, "family": None, "out": None, "master": "manual", "source": "csv", "via": None, "rated_at": when, "hash": h,
                                       **({"target": d.choice([c for c in CATS if c != cat])} if v == "misfiled" and d.random() < 0.5 else {}), **({"notes": "old"} if d.random() < 0.3 else {})}
            elif d.random() < 0.5:
                store["taught"][p] = {"stars": d.randint(1, 4), "category": cat, "rated_at": when, "hash": h}
            for k, e, odds in (("held", {"since": when}, 0.3), ("colors", {"colors": ["1"], "category": self.cat[p]}, 0.2), ("unpinned", {"said": ["keep"], "clear_in": []}, 0.2),
                               ("auto_misfiled", {"category": self.cat[p], "other": "PADS", "margin": 0.5}, 0.2)):
                if d.random() < odds:
                    store[k][p] = {**e, "hash": h}
        self.at("plain")
        R.save_store(json.loads(json.dumps(store)))
        self.at("log")
        A.add("kinds", {}, KINDS)
        files = A.Files()
        for p in self.files:
            if said := {k: {f: v for f, v in store[k][p].items() if f != "hash"} for k in A.SECTIONS if p in store[k]}:
                A.add("import", files.subject(p), said)
        self.unpinned = set(store["unpinned"])

    # --- reading both ---
    def raw(self):
        self.at("plain")
        with sess.session_scope() as s:
            R.rekey_by_hash(s, log=lambda m: None)              # (as each build does: a rating follows its file)
        return R.load_store()

    def read(self, home):
        """{path: what a build reads of it}."""
        s = self.raw() if home == "plain" else (self.at(home), A.catch_up(), R.load_store())[2]
        out: dict = {}
        for p, r in R.given(s).items():
            v = r["verdict"]
            keep = ["category"] + (["family", "out", "master", "source", "via", "rated_in", "scope", "target"] if v in R.PRIORITY else [])       # (a 3 or a 2 only teaches in the log)
            out.setdefault(p, {})["said"] = {"verdict": v, "at": A._secs(r["rated_at"]), **{k: r.get(k) for k in keep}, **({} if p in self.quiet else {"notes": r.get("notes")})}
        for p, r in (s.get("held") or {}).items():
            out.setdefault(p, {})["held"] = A._secs(r["since"]), r.get("notes")
        for p, c in R._auto_misfiled(s).items():
            out.setdefault(p, {})["guess"] = c
        for p, r in s["colors"].items():
            out.setdefault(p, {})["colors"] = r["colors"], r["category"]
        for p, r in (s.get("unpinned") or {}).items():
            if "keep" in r["said"] and p in self.unpinned:    # (the ones from Live. With the log, unpin adds none: no tag comes back)
                out.setdefault(p, {})["unpinned"] = True
        return {p: e for p, e in out.items() if p not in self.aside}

    def same(self):
        plain, log = self.read("plain"), self.read("log")
        bad = {p: (plain.get(p), log.get(p)) for p in {*plain, *log} if p not in self.aside and plain.get(p) != log.get(p)}
        assert not bad, "\n".join([*map(str, self.did), "plain | log:", *(f"{p}: {x} | {y}" for p, (x, y) in bad.items())])

    # --- doing something in both ---
    def set_aside(self, why, *paths):
        for p in paths:
            if "copy" not in self.aside.get(p, ""):     # (that one stays: when the copy goes too, they come back)
                self.aside[p] = why

    def copies(self, p, ever=False):
        """The other files there now with these bytes, or with what the file held (by plain, and when it was last there, or ever)."""
        s = self.raw()
        said = {(s.get(k) or {}).get(p, {}).get("hash") for k in A.SECTIONS} | {*self.held.get(p, [])[0 if ever else -1:]} - {None}
        if os.path.exists(p):
            said.add(A.sha(open(p, "rb").read())[:16])
        return [q for q in self.files if q != p and os.path.exists(q) and A.sha(open(q, "rb").read())[:16] in said]

    def command(self, path, *args, note=None):
        """The same command in both homes. path: the sounds it's about."""
        s = self.raw()
        before = {p: {k: s[k][p] for k in s if isinstance(s[k], dict) and p in s[k]} for p in path}
        self.at("log")
        A.catch_up()
        had = {r["id"] for r in A.check()}
        got = self.both(lambda: CliRunner().invoke(main, ["review", *args], terminal_width=300))
        self.did[-1] = (*self.did[-1], [r.exit_code for r in got])
        for r in got:
            assert r.exit_code in (0, 1, 2) and (r.exception is None or isinstance(r.exception, SystemExit)), (self.did, r.output, r.exception)
        if not self.aside.keys() & {*path}:
            assert got[0].exit_code == got[1].exit_code, (self.did, got[0].output, got[1].output)
        self.at("log")
        new = [r["id"] for r in A.check() if r["id"] not in had]
        self.done(path, new, before)

    def done(self, path, new, before):
        self.undo = [u for u in self.undo if not set(u[1]) & set(path)]
        if new and not self.aside.keys() & set(path):
            self.undo.append((new, list(path), before, self.were & set(path)))


def _rule(t, p, teaches, cat, note):
    """Where the log's own rules part from ratings.json, by what plain holds before the answer. teaches: a 3 or a 2, or --teach."""
    s = t.raw()
    r, taught = s["ratings"].get(p), (s.get("taught") or {}).get(p)
    if taught and taught.get("notes") and not note:
        t.quiet.add(p)                          # a note goes on from what only taught, too
    elif note:
        t.quiet.discard(p)
    if r and r["verdict"] == "misfiled" and teaches == "command" and r["category"] != cat:
        t.set_aside("a 3 or a 2 leaves the sound misfiled in another category", p)
    if r and teaches in ("teach", "app") and not (r["verdict"] == "misfiled" and r["category"] != cat):
        t.set_aside("the latest answer counts, also when it only teaches", p)
    if r and r["verdict"] == "misfiled" and teaches in ("teach", "app") and note:
        t.quiet.add(p)                          # (plain shows the misfiled's own)


def _step(t, n):
    d, what = t.d, t.d.choice(["rate"] * 5 + ["csv", "csv", "teach", "app", "app", "app", "app", "hold", "release", "clear", "clear", "unpin", "move", "change", "gone",
                                              "undo", "undo", "undo", "guess", "unguess", "right", "bar", "old name"])
    p, note = d.choice(t.files), d.choice([None, None, f"note {n}"])
    if p in t.aside and d.random() < 0.5:
        what = "clear"
    t.were = {*t.quiet}
    there, cat = os.path.exists(p), t.cat.get(p)        # (cat: None once it moved, for the master doesn't hold it by that name)
    t.did.append((n, what, os.path.relpath(p, t.lib), cat, note))
    if what in ("rate", "csv", "teach", "app", "hold", "release", "clear") and not there and t.copies(p):
        t.set_aside("said of a file that's gone, it's said of its copy", p, *t.copies(p))
    if what in ("rate", "csv", "teach") and p in t.twice:
        t.set_aside("the command names it by the row it had before, where ratings.json never finds it", p, *[k for k, v in t.old.items() if v == p])
    if what == "rate":
        v = d.choice(["4", "3", "2", "1", "1 --set", "misfiled", "misfiled"])
        to = d.choice([c for c in CATS if c != cat]) if v == "misfiled" and d.random() < 0.6 or not cat and v == "4" else None
        if not cat and v[0] in "m1":
            v = "1"
            to = None
        _rule(t, p, "command" if v in ("3", "2") else "", cat, note)
        if not cat and v in ("3", "2"):
            t.set_aside("outside the master a category is a guess", p)
        t.command([p], "rate", p, *v.split(), *(["--to", to] if to else []), *(["--note", note] if note else []))
        t.did[-1] = (*t.did[-1], v, to)
    elif what in ("csv", "teach"):
        some = d.sample([f for f in t.files if f in t.cat], d.randint(1, 3)) if len(t.cat) >= 3 else []
        rows = []
        for q in some:
            v, w = d.choice(["4", "3", "2", "1"] if what == "teach" else ["4", "3", "2", "1", "misfiled"]), d.choice(["", f"csv {n}"])
            to = d.choice([c for c in CATS if c != t.cat[q]]) if what == "teach" or v == "misfiled" else ""
            if not os.path.exists(q) and t.copies(q):
                t.set_aside("said of a file that's gone, it's said of its copy", q, *t.copies(q))
            _rule(t, q, "teach" if what == "teach" else "command" if v in "32" else "", to if what == "teach" else t.cat[q], w)
            rows.append(f'"{q}",{v},{to},{w}')
        f = t.tmp / "r.csv"
        f.write_text("path,rating,category,notes\n" + "\n".join(rows) + "\n")
        t.did[-1] = (*t.did[-1], rows)
        if some:
            t.command(some, "import", str(f), *(["--teach"] if what == "teach" else []))
    elif what == "app" and there:
        stars, asked, wrong = d.choice("1234"), d.choice(CATS), d.random() < 0.25
        _rule(t, p, "app" if stars in "32" and not wrong else "", asked, note)
        s = t.raw()
        before = {p: {k: s[k][p] for k in s if isinstance(s[k], dict) and p in s[k]}}
        target = dict(src=p, category=asked, out=None, family=None)
        if wrong or stars in "14":              # (as the import scripts stored them)
            R.set_ratings(str(t.tmp / "master"), [(target, "misfiled" if wrong else stars, None, None, note)], source="listen")
        if not wrong and stars != "1":
            R.teach([(p, int(stars), asked, note)])
        t.at("log")
        row = {"id": f"app{n}", "t": Clock.now(timezone.utc).isoformat(), "path": os.path.relpath(p, t.lib), "hash": A.sha(open(p, "rb").read())[:16], "shown": asked, "list": "l", "why": "random",
               "rating": stars, "kind": "voice" if wrong else None, "note": note or "", "undoes": None}
        os.makedirs(os.path.dirname(A.app_log_path()), exist_ok=True)
        with open(A.app_log_path(), "a") as f:
            f.write(json.dumps(row) + "\n")
        t.done([p], [row["id"]], before)
        t.did[-1] = (*t.did[-1], stars, asked, wrong)
        if stars == "1" or wrong:               # (the same drop or misfiled again: ratings.json keeps the slot the first one left)
            A.catch_up()
            old = before[p].get("ratings") or {}
            if old.get("verdict") in ("drop", "misfiled"):
                t.set_aside("given again in the app, the later one's category counts", p)
        elif stars == "4" and (before[p].get("ratings") or {}).get("verdict") == "keep":
            t.set_aside("given again in the app, the later one's bookkeeping counts", p)
    elif what in ("hold", "release"):
        f = t.tmp / "l.txt"
        f.write_text(p + "\n")
        t.command([p], "hold", str(f), *(["--release"] if what == "release" else ["--note", note] if note else []))
    elif what == "clear":
        t.command([p], "rate", p, "clear")
        if there and not t.copies(p):           # nothing is left of it in either home
            s = t.raw()
            t.at("log")
            log = R.load_store()
            if p in t.aside and "copy" not in t.aside[p] and not any(p in (x.get(k) or {}) for x in (s, log) for k in ("ratings", "taught")) and _rest(s, p) == _rest(log, p):
                del t.aside[p]
        t.quiet.discard(p)
    elif what == "unpin":
        t.command(t.files, "unpin")
        t.undo = []                             # (a line a sound: undoing the command isn't one undo)
    elif what == "undo" and t.undo:
        u = d.choice(t.undo)
        ids, paths, before, quiet = u
        t.undo.remove(u)
        t.did[-1] = (*t.did[-1], "of", [os.path.basename(q) for q in paths])
        t.at("log")
        A.catch_up()
        undos = [A.add("undo", undoes=i)["id"] for i in ids]
        s = t.raw()
        now = {q: {k: s[k][q] for k in s if isinstance(s[k], dict) and q in s[k]} for q in paths}
        for q in paths:
            for k in A.SECTIONS:
                s.setdefault(k, {}).pop(q, None)
                if k in before[q]:
                    s[k][q] = before[q][k]
        R.save_store(s)
        t.undo.append((undos, paths, now, t.quiet & set(paths)))
        t.quiet |= quiet                        # an undo of an undo gives back what it took
    elif what == "move" and there:
        new = str(t.lib / f"m{n}" / os.path.basename(p))
        data = open(p, "rb").read()
        os.makedirs(os.path.dirname(new))
        os.rename(p, new)
        kept = d.random() < 0.5                 # (a scan without --prune keeps the old row)
        t.write(os.path.relpath(new, t.lib), data, drop=None if kept else p)
        t.twice |= {new} if kept or p in t.twice else set()
        t.files[t.files.index(p)] = new
        t.unpinned |= {new} if p in t.unpinned else set()
        for was in (t.aside, t.cat):
            if p in was:
                was[new] = was[p]
        t.old = {k: new if v == p else v for k, v in t.old.items()}
        if p in t.cat:
            del t.cat[new], t.cat[p]
            t.old[p] = new
        t.quiet |= {new} if p in t.quiet else set()
        if p in t.aside or t.copies(new):       # (ratings.json can't tell which of two copies it went to)
            t.set_aside("moved, with a copy left", p, new, *t.copies(new))
        t.undo = []
    elif what in ("change", "gone") and there and sum(not os.path.exists(q) for q in t.files) < 3:
        if t.copies(p):
            t.set_aside("its answers go to its copy, in the order given", p, *t.copies(p))
        if what == "change":
            t.write(os.path.relpath(p, t.lib), d.randbytes(8800))
        else:
            os.remove(p)
        t.undo = []
    elif what == "guess":
        vecs = {q: np.eye(4)[d.randrange(4)] for q in t.cat}
        t.both(lambda: auto_misfile(str(t.tmp / "master"), margin=0.1, vecs=vecs, log=lambda m: None))
        t.undo = []
    elif what == "unguess":
        t.both(lambda: CliRunner().invoke(main, ["review", "misfiles", "--clear"]))
        t.undo = []
    elif what in ("right", "bar") and there:    # only the log has these: they leave all else be
        r = t.raw()["ratings"].get(p)
        asked = d.choice(CATS)
        if r and (what == "right" and r["verdict"] == "misfiled" and r["category"] == asked or what == "bar" and r["verdict"] not in ("drop", "misfiled")):
            t.set_aside(f"{what} takes that back", p)
        t.at("log")
        A.record([(what, p, {"category": asked} if what == "right" else {}, None)])
        t.done([p], [], {})
    elif what == "old name" and t.old:          # rated in a master from before it moved: ratings.json never finds that file
        name, now = d.choice(sorted(t.old.items()))
        if os.path.exists(now):
            t.set_aside("rated by its old name", name, now, *t.copies(now))
            t.at("log")
            A.catch_up()
            R.set_ratings(str(t.tmp / "master"), [(dict(src=name, category="HATS", out=None, family=None), "1", None)])
            told = A.catch_up()[1]
            assert R.drop_set() & {now, *t.copies(now), *t.copies(name, ever=True)} or name in told["lost"] + told["changed"], (t.did, told)     # it counts, or it's named
            t.undo = []


def _rest(s, p):
    return {k: {f: v for f, v in e.items() if f in ("notes", "category", "colors", "since")} for k in ("held", "colors", "auto_misfiled", "unpinned") if (e := (s.get(k) or {}).get(p))}


@pytest.mark.acceptance("A40")
@pytest.mark.parametrize("seed", range(int(os.environ.get("PARITY_FROM", 0)), int(os.environ.get("PARITY_FROM", 0)) + SEEDS))
def test_a_home_with_the_log_reads_as_one_without(tmp_path, monkeypatch, seed):
    old = sess._engine, sess._SessionLocal, sess._PATH
    try:
        t = Two(tmp_path, monkeypatch, random.Random(seed))
        t.same()
        for n in range(1, 16):
            Clock.day = n
            _step(t, n)
            t.same()
    finally:
        if sess._engine is not None:
            sess._engine.dispose()
        sess._engine, sess._SessionLocal, sess._PATH = old
