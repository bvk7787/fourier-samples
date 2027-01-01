"""One log of every answer (packs/answers.py): ratings.json worked out from it, undo, late answers, damage and loss,
the listening apps' rows, and the ratings every build and command reads once a home has the log."""
from __future__ import annotations

import json
import multiprocessing
import os
import random
import shutil
import signal
import sqlite3
import threading
import time
import unicodedata
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from fourier.cli import main
from fourier.packs import answers as A
from fourier.packs import ratings as R
from fourier.packs.state import Unreadable

KINDS = {"right": {"HATS": ["hat"], "SNARES": ["snare", "rim"], "BLIPS": []}, "names": {"GARAGE": "DRUMLOOPS"}}
FOUR = {"stars": 4, "category": "HATS"}


class Home:
    """A scratch home: a library folder, its database, a master and the log."""

    def __init__(self, tmp):
        self.tmp, self.home, self.lib = tmp, tmp / "home", tmp / "SampleLibrary"
        (self.home / "annotations").mkdir(parents=True)
        self.lib.mkdir()
        self.db = sqlite3.connect(self.home / "library.db")
        self.db.execute("CREATE TABLE samples (path TEXT UNIQUE, rel_path TEXT, file_size_bytes INTEGER, file_hash TEXT)")
        (tmp / "master").mkdir()
        self.master({})

    def master(self, entries, generated="2026-01-01T00:00:00Z"):
        cats = {c: {"entries": [dict(e, family="f") for e in es]} for c, es in entries.items()}
        (self.tmp / "master" / "manifest.json").write_text(json.dumps({"generated": generated, "categories": cats}))

    def wav(self, rel, seed, size=20000, scanned=True):
        p = self.lib / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(random.Random(seed).randbytes(size))
        if scanned:
            self.scan(rel)
        return str(p)

    def scan(self, rel):
        self.db.execute("INSERT OR REPLACE INTO samples VALUES (?, ?, ?, ?)", (str(self.lib / rel), str(rel), os.path.getsize(self.lib / rel), self.hash(rel)))
        self.db.commit()

    def hash(self, rel):
        """As a scan and the apps store it."""
        return A.sha((self.lib / rel).read_bytes())[:16] if (self.lib / rel).exists() else ""

    def say(self, act, path=None, is_=None, **more):
        on = A.Files().subject(path) if path else more.pop("on", {})
        return A.add(act, on, is_, **more)

    def store(self):
        return A.work_out(A.Files())[0]

    def told(self):
        return A.work_out(A.Files())[1]

    def app(self, *rows):
        """Rows as a listening app writes them."""
        with open(self.home / "annotations/log.jsonl", "a") as f:
            for i, path, rating, more in rows:
                f.write(json.dumps({"id": i, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "path": path, "hash": self.hash(path), "shown": "HATS", "list": "l1", "why": "random",
                                    "rating": rating, "kind": None, "note": "", "undoes": None, **more}) + "\n")


@pytest.fixture
def h(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FOURIER_LIBRARY", str(tmp_path / "SampleLibrary"))
    monkeypatch.setenv("FOURIER_CURATED_DIR", str(tmp_path / "master"))
    monkeypatch.setattr(A.places, "master_dir", lambda: str(tmp_path / "master"))
    home = Home(tmp_path)
    home.wav("keep-the-folder", 999)
    A.add("kinds", {}, KINDS)
    return home


def log_bytes():
    with open(A.log_path(), "rb") as f:
        return f.read()


def put(data):
    with open(A.log_path(), "wb") as f:
        f.write(data)


# --- what an answer does ---

@pytest.mark.acceptance("A40")
def test_rate_then_undo_leaves_the_store_as_it_was(h):
    a, b = h.wav("a", 1), h.wav("b", 2)
    h.say("rate", a, {"stars": 3, "category": "HATS", "notes": "crisp"})
    before, bare = h.store(), lambda s: {k: {p: {f: v for f, v in e.items() if f not in ("n", "back")} for p, e in x.items()} for k, x in s.items() if k != "version"}
    one = h.say("rate", a, {"stars": 1, "category": "HATS"})
    four = h.say("rate", b, FOUR)
    s = h.store()
    assert s["ratings"][a]["verdict"] == "drop" and a not in s["taught"]
    assert s["ratings"][b]["verdict"] == "keep" and s["taught"][b]["stars"] == 4
    h.say("undo", undoes=one["id"])
    again = h.say("undo", undoes=four["id"])
    assert bare(h.store()) == bare(before)
    h.say("undo", undoes=again["id"])                               # an undo can be undone
    assert h.store()["ratings"][b]["verdict"] == "keep"


def test_a_line_that_follows_from_an_answer_goes_with_it(h):
    a = h.wav("a", 1)
    r = h.say("rate", a, {**FOUR, "does": "teach"})
    h.say("pin", a, {"verdict": "keep", "category": "HATS"}, **{"from": [r["id"]]})
    h.say("hold", a)
    assert h.store()["ratings"][a]["verdict"] == "keep"
    h.say("undo", undoes=r["id"])
    s = h.store()
    assert not s["ratings"] and not s["taught"] and a in s["held"]      # a hold was asked for by itself


def test_filed_right_pins_nothing_and_wrong_here_ends_it(h):
    a = h.wav("a", 1)
    h.say("misfiled", a, {"category": "FX"})
    h.say("right", a, {"category": "FX"})
    s = h.store()
    assert s["right"][a]["category"] == "FX" and not (s["ratings"] or s["taught"] or s["held"])
    h.say("misfiled", a, {"category": "FX", "target": "PADS"})
    s = h.store()
    assert not s["right"] and s["ratings"][a]["target"] == "PADS"


def test_the_bookkeeping_is_what_todays_code_stores(h):
    """The same answers through ratings.py and through the log: every field, apart from the time and the hash."""
    a, b, c, d = (h.wav(x, i) for i, x in enumerate("abcd"))
    today = str(h.tmp / "today.json")
    t = lambda p: {"src": p, "category": "HATS", "out": None, "family": None}
    R.set_ratings(str(h.tmp / "master"), [(t(a), "keep", None), (t(b), "drop", None, "set", "harsh"), (t(c), "misfiled", "FX", "set")],
                  store_path=today, source="listen")
    R.teach([(a, 4, "HATS"), (d, 2, "HATS", "dull")], store_path=today)
    stored = {"ratings": {"rated_in": "2026-01-01T00:00:00Z"}}
    h.say("rate", a, FOUR, stored=stored)
    h.say("rate", b, {"stars": 1, "category": "HATS", "scope": "set", "notes": "harsh"}, stored=stored)
    h.say("misfiled", c, {"category": "HATS", "target": "FX", "scope": "set"}, stored=stored)
    h.say("rate", d, {"stars": 2, "category": "HATS", "notes": "dull"})
    bare = lambda s: {k: {p: {f: v for f, v in e.items() if f not in ("rated_at", "hash", "n")} for p, e in s[k].items()} for k in ("ratings", "taught")}
    assert bare(h.store()) == bare(R.load_store(today))
    assert all(e["rated_at"] and len(e["hash"]) == 16 for k in ("ratings", "taught") for e in h.store()[k].values())
    made = str(h.home / "answers/ratings.json")
    assert R.keep_pins(made) == {a: "HATS", c: "FX"} and R.rating_scopes(made) == {b: "set", c: "set"}
    assert R.pending_keeps("2026-01-01T00:00:00Z", made) == {a}         # verify doesn't call a new Keep lost


def test_what_the_stars_meant_stays(h, monkeypatch):
    a, b = h.wav("a", 1), h.wav("b", 2)
    h.say("rate", a, FOUR)
    monkeypatch.setitem(A.DOES, 4, "teach")
    h.say("rate", b, FOUR)
    s = h.store()
    assert list(s["ratings"]) == [a] and set(s["taught"]) == {a, b}


# --- which file ---

def test_an_answer_follows_its_file_and_never_a_decoy(h):
    a = h.wav("A/hit.wav", 1)
    h.say("rate", a, FOUR)
    whole = open(a, "rb").read()
    os.makedirs(h.lib / "B")
    os.rename(a, h.lib / "B/renamed.wav")
    h.scan("B/renamed.wav")
    for rel in ("A/hit.wav", "C.wav"):                              # the same size and first 8 KB, one at the old path
        (h.lib / rel).write_bytes(whole[:-1] + bytes([whole[-1] ^ 1]))
        h.scan(rel)
    s, told = A.work_out(A.Files())
    assert list(s["ratings"]) == [str(h.lib / "B/renamed.wav")] and told["moved"] == [a]


def test_a_keep_whose_file_changed_stays_and_is_named(h):
    a = h.wav("a", 1)
    h.say("rate", a, FOUR)
    with open(a, "ab") as f:
        f.write(b"LIST tag")
    s, told = A.work_out(A.Files())
    assert s["ratings"][a]["verdict"] == "keep" and told["changed"] == [a]
    h.say("rate", a, {"stars": 1, "category": "HATS"})              # you listen again: that's the answer
    assert h.store()["ratings"][a]["verdict"] == "drop"


def test_copies_keep_their_own_answers_and_a_files_own_beats_a_missing_copys(h):
    a, c = h.wav("A/x.wav", 1), h.wav("B/x.wav", 1)
    h.say("import", c, {"ratings": {"verdict": "keep", "category": "TOMS"}})
    h.say("import", a, {"ratings": {"verdict": "drop", "category": "PERC"}})
    s, told = A.work_out(A.Files())
    assert s["ratings"][a]["verdict"] == "drop" and s["ratings"][c]["verdict"] == "keep"
    os.remove(a)
    s, told = A.work_out(A.Files())
    assert {p: e["verdict"] for p, e in s["ratings"].items()} == {c: "keep"}
    h.wav("A/x.wav", 1)
    h.say("rate", a, {"stars": 2, "category": "PERC"})              # (what one says of the other is for whoever reads the ratings)
    s = h.store()
    assert list(s["ratings"]) == [c] and list(s["taught"]) == [a]


def test_only_library_files_spelled_as_scanned(h):
    f = A.Files()
    name = unicodedata.normalize("NFD", "caf\u00e9.wav")
    h.wav(name, 1)
    assert f.subject(str(h.lib / unicodedata.normalize("NFC", name)))["path"] == str(h.lib / name)
    assert f.subject("keep-the-folder")["path"] == str(h.lib / "keep-the-folder")
    render = h.tmp / "renders/x.wav"
    render.parent.mkdir()
    render.write_bytes(b"other")
    with pytest.raises(ValueError, match="isn't a scanned file"):
        f.subject(str(render))


@pytest.mark.acceptance("A40")
def test_the_library_away_or_many_files_gone_stops(h):
    ps = [h.wav(f"p{i}", i) for i in range(7)]
    for p in ps:
        h.say("rate", p, FOUR)
    os.rename(h.lib, h.tmp / "away")
    with pytest.raises(A.Stop, match="is missing"):
        h.store()
    h.lib.mkdir()
    with pytest.raises(A.Stop, match="is empty"):
        h.store()
    h.lib.rmdir()
    os.rename(h.tmp / "away", h.lib)
    for p in ps[:5]:
        os.remove(p)
    s, told = A.work_out(A.Files())
    assert len(s["ratings"]) == 7 and sorted(told["missing"]) == ps[:5]     # a missing file keeps its answer, and is named
    os.remove(ps[5])
    with pytest.raises(A.Stop, match="6 rated files are missing"):
        h.store()
    A.work_out(A.Files(), deleted=True)
    assert len(h.told()["gone"]) == 6              # you deleted them


# --- the apps' rows ---

def test_new_rows_are_taken_in_and_named(h):
    ps = [h.wav(f"d/p{i}.wav", i) for i in range(6)]
    rel = [f"d/p{i}.wav" for i in range(6)]
    h.app(("1", rel[0], "4", {"file": "library original", "app": "map", "why": "review", "list": "five"}), ("2", rel[1], "3", {"kind": "kick"}),
          ("3", rel[2], "1", {}), ("4", rel[3], "2", {"shown": "GARAGE", "note": "slow"}), ("5", rel[4], "3", {"shown": "BIRDS", "kind": "voice"}),
          ("6", rel[0], "2", {"list": "six"}))
    told = A.take_in()
    assert [(a["id"], act) for a, act in told["taken"]] == [("1", "rate"), ("2", "misfiled"), ("3", "rate"), ("4", "rate"), ("5", "rate"), ("6", "rate")]
    s = h.store()
    assert s["taught"][ps[0]]["stars"] == 2 and ps[0] not in s["ratings"]       # one sound in two lists: the later counts
    assert s["ratings"][ps[1]]["verdict"] == "misfiled" and s["ratings"][ps[2]]["verdict"] == "drop"
    assert (s["taught"][ps[3]]["category"], s["taught"][ps[3]]["notes"]) == ("DRUMLOOPS", "slow")
    assert s["taught"][ps[4]]["stars"] == 3                         # BIRDS has no list of kinds: nothing is wrong there
    rows = {r["id"]: r for r in A.check()}
    assert (rows["1"]["list"], rows["1"]["why"], rows["1"]["on"]["path"]) == ("five", "review", ps[0])
    assert rows["1"]["row"]["file"] == "library original" and rows["6"]["list"] == "six"
    assert not A.take_in()["taken"]


def test_a_sound_asked_again_is_kept_and_changes_nothing(h):
    _a, b, c = h.wav("a", 1), h.wav("b", 2), h.wav("c", 3)
    h.app(("1", "a", "4", {}), ("2", "b", "1", {}), ("3", "c", "3", {"kind": "snare"}))
    A.catch_up()
    before = open(A.store_path(), "rb").read()
    h.app(("4", "a", "1", {"why": "again"}), ("5", "b", "4", {"why": "again", "kind": "snare"}), ("6", "c", "4", {"why": "again"}),
          ("7", "a", "2", {"why": "again", "undoes": "4"}), ("8", "b", None, {"why": "again", "undoes": "5"}))
    took, told = A.catch_up()
    assert open(A.store_path(), "rb").read() == before and not took["waiting"] and not any(told.values())
    kept = {r["id"]: r for r in A.check() if r["act"] == "again"}
    assert [kept[i]["is"]["stars"] for i in "4567"] == [1, 4, 4, 2] and kept["5"]["is"]["kind"] == "snare"
    assert A.undone(A.check()) == {"4", "5"}
    os.rename(h.lib / "a", h.lib / "a2")                            # a rated file that moved is still followed by its rating
    h.scan("a2")
    assert list(h.store()["ratings"]) == [str(h.lib / "a2"), b, c]


def test_a_contest_learns_nothing_from_a_sound_asked_again(h, monkeypatch):
    from fourier.packs import contest as K
    h.wav("a", 1)
    h.wav("b", 2)
    monkeypatch.setattr(K, "_Heard", lambda _rows, paths: SimpleNamespace(files=A.Files(), vectors={p: (0, [1.0]) for p in paths}, first=lambda ps, n: ps[:n]))
    h.app(("1", "a", "4", {}), ("2", "b", "1", {}))
    taught, hashes = K.ratings()
    h.app(("3", "a", "1", {"why": "again", "list": "twice"}))
    later, same = K.ratings()
    assert A.check()[-1]["act"] == "again" and same == hashes and list(later.stars) == list(taught.stars) and list(later.list) == list(taught.list)


def test_an_answer_that_rates_nothing_never_asks_for_anything_or_names_its_sound(h):
    from fourier.packs import contest as K
    h.wav("Zorbl", 1)
    h.app(("1", "Zorbl", "4", {}))
    A.catch_up()
    h.app(("2", "Zorbl", "3", {"why": "again"}), ("3", "Zorbl", None, {"why": "again", "undoes": "2"}), ("4", "Zorbl", "3", {"why": "again", "hash": "other audio"}))
    r = CliRunner().invoke(main, ["review", "log"], terminal_width=200)
    assert r.exit_code == 0 and "2 to sounds asked again" in r.output and "0 answers unused" in r.output and "Zorbl" not in r.output, r.output
    assert K._log()[-1]["id"] == "3-undo"


def test_a_second_asking_hides_no_warning_that_a_file_changed(h):
    a = h.wav("a", 1)
    for i, seed, why in (("1", 1, "x"), ("2", 2, "x"), ("3", 1, "x"), ("4", 1, "again")):
        h.wav("a", seed)
        h.app((i, "a", i, {"why": why}))
        A.catch_up()
    h.wav("a", 2)
    assert A.catch_up()[1]["changed"] == [a]


def test_a_second_asking_settles_no_answer_that_waits(h):
    h.wav("a", 1)
    h.app(("1", "a", "4", {"hash": "other audio"}), ("2", "a", "4", {"why": "again"}))
    assert [a["id"] for a, _why in A.take_in()["waiting"]] == ["1"]


def test_an_undo_and_a_changed_mind(h):
    a, b = h.wav("a", 1), h.wav("b", 2)
    h.app(("1", "a", "4", {}), ("2", "a", "3", {"undoes": "1"}), ("3", "b", "1", {}), ("4", "b", None, {"undoes": "3"}))
    A.take_in()
    s = h.store()                                                   # row 2 undoes and rates: both count
    assert s["taught"][a]["stars"] == 3 and not s["ratings"] and b not in s["taught"]
    h.app(("5", "a", "4", {"undoes": "2"}))                         # U in the map: back to the 4
    A.take_in()
    assert h.store()["ratings"][a]["verdict"] == "keep"


def test_rows_that_cant_be_read_or_changed_are_named(h):
    h.wav("a", 1)
    h.app(("1", "a", "4", {}), ("2", "not/scanned.wav", "4", {}), ("3", "a", None, {"undoes": "2"}))
    told = A.take_in()
    assert len(told["taken"]) == 1 and not told["waiting"]           # an undone answer has nothing to wait for
    h.app(("4", "not/scanned.wav", "4", {}))
    assert [a["id"] for a, _why in A.take_in()["waiting"]] == ["4"]
    with open(h.home / "annotations/log.jsonl", "a") as f:
        f.write('{"id": "9"')
    assert not A.take_in()["unread"]                                # still being written: it waits


def test_the_two_logs_written_at_once_lose_nothing(h):
    ps = [h.wav(f"p{i}", i) for i in range(6)]
    for i in range(3):
        h.app((str(i), f"p{i}", "1", {}))
        h.say("rate", ps[i + 3], {"stars": 1, "category": "HATS"})
    A.take_in()
    assert sum(e["verdict"] == "drop" for e in h.store()["ratings"].values()) == 6


# ---- random histories, against a reference that reads the answers in true order ----
def _truth(events, sound):
    E = [e for e in sorted(events, key=lambda e: e["true"]) if e["sound"] == sound and not e["dead"]]

    def last(*acts, ok=lambda e: True):
        return max((i for i, e in enumerate(E) if e["act"] in acts and ok(e)), default=-1)
    out = {}
    for e in E:
        act, c, kind = e["act"], e["category"], (out.get("ratings") or ("", ""))
        if act == "rate":
            if e["stars"] in (1, 4) or kind[0] != "misfiled" or kind[1] == c:
                out.pop("ratings", None)
            out.pop("taught", None)
            if e["stars"] > 1:
                out["taught"] = (e["stars"], c)
            if e["stars"] in (1, 4):
                out["ratings"] = ({1: "drop", 4: "keep"}[e["stars"]], c)
        elif act == "misfiled":
            out.pop("taught", None)
            if out.get("right") == c:
                del out["right"]
            out["ratings"] = ("misfiled", c)
        elif act == "right":
            if kind == ("misfiled", c):
                del out["ratings"]
            out["right"] = c
        elif act == "bar" and kind[0] == "keep":
            del out["ratings"]
        elif act == "clear":
            out = {}
    if last("hold") > last("release"):
        out["held"] = True
    if last("bar") > max(last("unbar"), last("rate", ok=lambda x: x["stars"] == 4)):
        out["barred"] = True
    return out


def _seen(rows, sound):
    s = A.replay(rows)[0].get(sound, {})
    out = {"taught": (s["taught"]["stars"], s["taught"]["category"])} if "taught" in s else {}
    out.update({"ratings": (s["ratings"]["verdict"], s["ratings"]["category"])} if "ratings" in s else {})
    out.update({"right": s["right"]["category"]} if "right" in s else {})
    out.update({k: True for k in ("held", "barred") if k in s})
    return out


def _history(seed, sounds=3, steps=40):
    """One random history with undos, straight into the log, with every time in it wrong: how many sounds end wrong."""
    rnd = random.Random(seed)
    rows, ev = [], []

    def add(act, on, is_, **more):
        now = datetime.fromtimestamp(1792800000 + rnd.randrange(-365, 365) * 86400, timezone.utc).isoformat()
        r = A._line(act, on, is_, now=now, id=str(len(rows)), **more)
        if act == "rate":
            r["is"]["does"] = A.DOES[is_["stars"]]
        rows.append({**r, "n": len(rows) + 1})
        return r

    for step in range(steps):
        x, alive, gone = rnd.random(), [e for e in ev if not e["dead"]], [e for e in ev if e["dead"]]
        if x < .12 and alive:
            e = rnd.choice(alive)
            e["dead"] = add("undo", {}, {}, undoes=e["id"])["id"]
        elif x < .16 and gone:
            e = rnd.choice(gone)
            add("undo", {}, {}, undoes=e["dead"])
            e["dead"] = None
        else:
            act, s = rnd.choice("rate rate rate rate misfiled right hold release bar unbar clear".split()), f"s{rnd.randrange(sounds)}"
            e = dict(act=act, sound=s, stars=rnd.randrange(1, 5), category=rnd.choice("ABC"), dead=None, true=step)
            is_ = {"category": e["category"], **({"stars": e["stars"]} if act == "rate" else {})}
            e["id"] = add(act, {"sound": s, "path": s, "size": 1}, is_)["id"]
            ev.append(e)
    return sum(_seen(rows, s) != _truth(ev, s) for s in {e["sound"] for e in ev})


def test_random_histories_end_right_whatever_the_clock_does():
    assert sum(_history(i) for i in range(1500)) == 0


# --- damage, kills and loss ---

def _filled(h, n=20):
    for i in range(n):
        h.say("rate", h.wav(f"f{i}", i), {"stars": 1 + i % 4, "category": "HATS"})
    return h.store()


@pytest.mark.acceptance("A40")
def test_every_damaged_line_is_named_and_comes_back_from_a_copy(h):
    good = _filled(h)
    whole = log_bytes()
    copy = h.tmp / "copy.jsonl"
    copy.write_bytes(whole)
    mark = open(A.mark_path()).read()
    lines, rnd = whole.splitlines(keepends=True), random.Random(1)
    kinds = ["flip", "lose", "cut", "digit", "out", "twice", "blank", "joined", "rubbish", "tail"]
    for i in range(100):
        kind, some = kinds[i % 10], list(lines)
        k = rnd.randrange(len(some) - 2)
        x, at = some[k], k + 1
        j = rnd.randrange(1, len(x) - 2)
        if kind == "flip":
            some[k] = x[:j] + bytes([x[j] ^ (1 << rnd.randrange(8))]) + x[j + 1:]
        elif kind == "lose":
            some[k] = x[:j] + x[j + 1:]
        elif kind == "cut":
            some[k] = x[:j] + b"\n"
        elif kind == "digit":
            j = rnd.choice([a for a, c in enumerate(x) if 48 <= c < 58])
            some[k] = x[:j] + bytes([48 + (x[j] - 47) % 10]) + x[j + 1:]
        elif kind == "out":
            del some[k]
        elif kind == "twice":
            some.insert(k, x)
            at = k + 2
        elif kind == "blank":
            some[k] = b"\n"
        elif kind == "joined":
            some[k] = x[:-1]
        elif kind == "rubbish":
            some.insert(k, b"xx{}\n")
        else:
            some[-1], at = some[-1][:40], len(some)
        put(b"".join(some))
        with pytest.raises(A.Stop) as e:
            h.store()
        assert any(s.startswith(f"line {at} of") for s in e.value.names), (kind, at, e.value.names)
        A.restore(str(copy))
        assert log_bytes() == whole and h.store() == good, kind
        assert open(A.mark_path()).read() == mark


def test_damage_never_stops_an_answer_from_being_saved(h):
    _filled(h, 5)
    whole = log_bytes()
    data = whole.splitlines(keepends=True)
    data[2] = b"xx\n"
    put(b"".join(data))
    a = h.wav("new", 77)
    h.say("rate", a, FOUR)
    with pytest.raises(A.Stop, match="line 3 of the answers"):
        h.store()
    copy = h.tmp / "copy.jsonl"
    copy.write_bytes(whole)
    assert A.restore(str(copy)) == (1, 0, [])
    assert h.store()["ratings"][a]["verdict"] == "keep" and len(h.store()["taught"]) + sum(e["verdict"] == "drop" for e in h.store()["ratings"].values()) == 6


def test_lines_lost_from_the_end_are_noticed_even_with_the_whole_home_restored(h):
    _filled(h, 3)
    shutil.copytree(h.home, h.tmp / "bak")
    b, c = h.wav("b", 50), h.wav("c", 51)
    h.say("rate", b, FOUR)
    full = log_bytes()
    shutil.rmtree(h.home)
    shutil.move(h.tmp / "bak", h.home)
    h.db = sqlite3.connect(h.home / "library.db")
    for rel in ("b", "c"):
        h.scan(rel)
    with pytest.raises(A.Stop, match="had 5 lines and has 4"):
        h.store()
    h.say("rate", c, FOUR)                                          # saved all the same, and the loss still named
    with pytest.raises(A.Stop, match="isn't the one last written"):
        h.store()
    copy = h.tmp / "copy.jsonl"
    copy.write_bytes(full)
    assert A.restore(str(copy)) == (1, 0, [])
    s = h.store()
    assert {b, c} <= set(s["ratings"])


def test_an_older_copy_says_how_many_answers_are_lost(h):
    _filled(h, 5)
    lines = log_bytes().splitlines(keepends=True)
    (h.tmp / "copy.jsonl").write_bytes(b"".join(lines[:3]))
    put(b"".join(lines[:-2]))
    with pytest.raises(A.Stop):
        h.store()
    assert A.restore(str(h.tmp / "copy.jsonl")) == (0, 2, []) and h.store()


def test_a_write_cut_short_at_any_byte_needs_nobody(h):
    a = h.wav("a", 1)
    h.say("rate", a, FOUR)
    whole, mark = log_bytes(), open(A.mark_path()).read()
    h.say("hold", a)
    line = log_bytes()[len(whole):]
    for cut in range(len(line) + 1):
        put(whole + line[:cut])
        with open(A.mark_path(), "w") as f:
            f.write(mark)
        s = h.store()
        assert a in s["ratings"] and (a in s["held"]) == (cut == len(line)), cut
        h.say("release", a)
        assert a not in h.store()["held"]


def _writer(seed):
    rnd = random.Random(seed)
    while True:
        r = A.add("hold", {"sound": "s", "path": "s", "size": 1}, {"notes": "x" * rnd.randrange(400)})
        os.write(1, (r["id"] + "\n").encode())


def test_killed_writers_lose_no_confirmed_answer(h):
    rnd = random.Random(4)
    ctx = multiprocessing.get_context("fork")
    out = os.open(h.tmp / "confirmed", os.O_CREAT | os.O_RDWR | os.O_APPEND)

    def go(seed):
        os.dup2(out, 1)
        _writer(seed)
    for k in range(25):
        ps = [ctx.Process(target=go, args=(k * 10 + w,)) for w in range(2)]
        for p in ps:
            p.start()
        time.sleep(.03 + rnd.random() * .15)
        for p in ps:
            os.kill(p.pid, signal.SIGKILL)
            p.join()
        rows = A.check()
    said = (h.tmp / "confirmed").read_text().split()
    assert len(said) > 25 and set(said) <= {r["id"] for r in rows}


# --- the review of #291: one test for each thing it found ---

@pytest.mark.parametrize("second, category", [("right", "HATS"), ("right", "PERC"), ("rate", "PERC")])
def test_removing_one_of_two_identical_files_loses_no_answer(h, second, category):
    a, b = h.wav("A/x", 1), h.wav("B/y", 1)
    h.say("rate", a, FOUR)
    h.say("hold", a)
    h.say(second, b, {"category": category, **({"stars": 3} if second == "rate" else {})})
    both = h.store()
    os.remove(a)
    s, told = A.work_out(A.Files())
    for k in ("ratings", "taught", "held", "right"):                                        # the later one, where both had one
        assert s[k].get(b) == max((e for e in both[k].values()), key=lambda e: e["n"], default=None) or k == "ratings" and second == "rate", k
    assert told["moved"] == [a] and s["held"] and (second == "right" or not s["ratings"])


def test_the_later_answer_counts_when_a_copy_goes(h):
    a, b = h.wav("A/x", 1), h.wav("B/y", 1)
    h.say("rate", b, FOUR)
    h.say("misfiled", a, {"category": "HATS"})
    assert {p: e["verdict"] for p, e in h.store()["ratings"].items()} == {a: "misfiled", b: "keep"}
    os.remove(a)
    s = h.store()
    assert {p: e["verdict"] for p, e in s["ratings"].items()} == {b: "misfiled"} and not s["taught"]


def test_a_changed_keep_stays_beside_a_filed_right_until_you_rate_it(h):
    a = h.wav("a", 1)
    h.say("rate", a, FOUR)
    with open(a, "ab") as f:
        f.write(b"tag")
    h.say("right", a, {"category": "HATS"})
    s, told = A.work_out(A.Files())
    assert s["ratings"][a]["verdict"] == "keep" and s["right"][a] and told["changed"] == [a]
    h.say("rate", a, {"stars": 1, "category": "HATS"})
    s, told = A.work_out(A.Files())
    assert s["ratings"][a]["verdict"] == "drop" and not told["changed"]         # (it isn't asked again)


@pytest.mark.parametrize("when", [1, 2, 3])
def test_a_restore_killed_or_out_of_space_leaves_a_log(h, monkeypatch, when):
    _filled(h, 5)
    copy = h.tmp / "copy.jsonl"
    copy.write_bytes(log_bytes())
    new = h.say("rate", h.wav("new", 50), FOUR)
    whole, real, n = log_bytes(), os.replace, [0]

    def stop(a, b):
        n[0] += 1
        if n[0] == when:
            raise OSError(28, "No space left on device")
        real(a, b)
    monkeypatch.setattr(A.os, "replace", stop)
    with pytest.raises(OSError):
        A.restore(str(copy))
    monkeypatch.setattr(A.os, "replace", real)
    assert log_bytes() == whole
    A.restore(str(copy))
    assert new["id"] in {r["id"] for r in A.check()}


def test_a_file_replaced_before_its_answer_comes_in_doesnt_get_it(h):
    a, b = h.wav("a", 1), h.wav("b", 2)
    h.app(("1", "a", "4", {}), ("2", "b", "3", {}))
    h.wav("a", 3)
    told = A.take_in()
    assert [(r["id"], why) for r, why in told["waiting"]] == [("1", "the file has changed since you rated it: rate it again")]
    s = h.store()
    assert not s["ratings"] and list(s["taught"]) == [b]                        # the answer behind it isn't held up
    assert A.take_in()["waiting"]                                               # said until it's settled
    h.app(("3", "a", "1", {"undoes": "1"}))                                     # you listen again
    assert not A.take_in()["waiting"] and h.store()["ratings"][a]["verdict"] == "drop"


def test_a_file_known_by_its_first_8_kb_that_changed_since_waits(h):
    a = h.wav("a", 1)
    quick = A.sha(open(a, "rb").read(8192))[:16]
    h.app(("1", "a", "4", {"hash": quick}), ("2", "a", "3", {"hash": quick, "t": "2026-02-03T10:00:00-0600"}))
    told = A.take_in()                                                          # (the second was given before the file's last change)
    assert [r["id"] for r, _act in told["taken"]] == ["1"] and [r["id"] for r, _why in told["waiting"]] == ["2"]


def test_a_file_renamed_or_moved_before_its_answer_comes_in_keeps_it(h):
    a = h.wav("a", 1)
    h.app(("1", "a", "4", {}))
    os.rename(a, h.lib / "z")
    assert A.take_in()["waiting"]                                               # until the library is scanned
    h.db.execute("DELETE FROM samples WHERE rel_path = 'a'")
    h.scan("z")
    assert not A.take_in()["waiting"] and list(h.store()["ratings"]) == [str(h.lib / "z")]


def test_an_answer_undone_while_it_waited_is_settled(h):
    a = h.wav("a", 1)
    h.app(("1", "a", "4", {}), ("2", "a", None, {"undoes": "1"}))
    os.rename(a, h.tmp / "away")
    assert not A.take_in()["waiting"]
    os.rename(h.tmp / "away", a)
    A.take_in()
    s = h.store()
    assert not s["ratings"] and not s["taught"]


def test_a_damaged_row_of_the_apps_is_named_and_holds_nothing_up(h):
    a, b = h.wav("a", 1), h.wav("b", 2)
    log = h.home / "annotations/log.jsonl"
    h.app(("1", "a", "4", {}))
    row = log.read_text()
    log.write_text(row[:-4] + "\n" + '{"id": "2", "t": "2026\n')                # one says which sound it was, one doesn't
    h.app(("3", "b", "1", {}))
    for _ in range(2):
        told = A.take_in()
        assert [(r["path"], why.split(":")[0]) for r, why in told["waiting"]] == [("a", "line 1 of the listening apps' log can't be read")]
        assert len(told["unread"]) == 1 and told["unread"][0].startswith("line 2 of")
        assert h.store()["ratings"][b]["verdict"] == "drop"
    h.app(("4", "a", "3", {}))                                                  # (a later rating settles it, an earlier one doesn't)
    assert not A.take_in()["waiting"] and h.store()["taught"][a]["stars"] == 3


def test_a_rating_no_app_gives_waits_and_holds_nothing_up(h):
    h.wav("a", 1)
    b = h.wav("b", 2)
    h.app(("1", "a", "5", {}), ("2", "b", "4", {}))
    assert [r["id"] for r, _why in A.take_in()["waiting"]] == ["1"] and list(h.store()["ratings"]) == [b]


def test_threads_of_one_app_lose_nothing(h):
    """Both listening apps answer from threads: some rate, some take rows in and work the store out."""
    on, said, wrong = A.Files().subject(h.wav("a", 1)), [], []
    h.app(*[(str(i), "a", "3", {}) for i in range(20)])

    def rate():
        said.extend(A.add("rate", on, {"stars": 3, "category": "HATS"})["id"] for _ in range(20))

    def read():
        for _ in range(8):
            A.take_in()
            A.work_out()

    def go(f):
        try:
            f()
        except BaseException as e:
            wrong.append(e)
    ts = [threading.Thread(target=go, args=(f,)) for f in (rate, read) * 4]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    ids = [r["id"] for r in A.check()]
    assert not wrong and len(said) == 80 and {*said, *map(str, range(20))} <= set(ids) and len(ids) == 101


@pytest.mark.parametrize("first, then, says", [
    (("4", "HATS", None), ("1", "SNARES", "kick"), "misfiled"), (("1", "HATS", None), ("4", "HATS", "kick"), "misfiled"),
    (("4", "HATS", "kick"), ("1", "SNARES", None), "drop"), (("1", "HATS", "kick"), ("4", "SNARES", None), "keep"),
    (("4", "HATS", None), ("3", "SNARES", None), None), (("1", "HATS", None), ("2", "SNARES", None), None),
    (("3", "HATS", "kick"), ("3", "HATS", None), None), (("3", "HATS", "kick"), ("3", "SNARES", None), "misfiled"), (("4", "HATS", None), ("1", "SNARES", None), "drop")])
def test_the_latest_answer_counts_whichever_list_or_category(h, first, then, says):
    a = h.wav("a", 1)
    h.app(*[(str(i), "a", stars, {"list": str(i), "shown": shown, "kind": kind}) for i, (stars, shown, kind) in enumerate((first, then))])
    A.take_in()
    s = h.store()
    assert (s["ratings"].get(a) or {}).get("verdict") == says
    assert (s["taught"].get(a) or {}).get("category") in ((then[1],) if then[0] != "1" and not then[2] else (None,))


def test_a_restore_names_every_answer_it_cant_bring_back(h):
    _filled(h, 8)
    whole = log_bytes().splitlines(keepends=True)
    copy = h.tmp / "copy.jsonl"
    copy.write_bytes(b"".join(whole[:7]))
    put(b"".join(whole[:5]))                                                    # the end is lost: lines 6 to 9
    for i in range(3):
        h.say("rate", h.wav(f"n{i}", 70 + i), FOUR)
    now = log_bytes().splitlines(keepends=True)
    now[6] = now[6].replace(b'"act":"rate"', b'"act":"rat ')                    # and an answer given since is damaged
    put(b"".join(now))
    with pytest.raises(A.Stop, match="n1"):                                     # it says which sound
        A.check()
    back, lost, names = A.restore(str(copy))
    assert (back, lost) == (2, 3) and len(names) == 1 and "n1" in names[0]
    s = h.store()
    assert {str(h.lib / "n0"), str(h.lib / "n2")} <= set(s["ratings"])


def test_a_restore_keeps_an_undo_of_a_line_only_the_copy_has(h):
    a = h.wav("a", 1)
    r = h.say("rate", a, FOUR)
    copy = h.tmp / "copy.jsonl"
    copy.write_bytes(log_bytes())
    h.say("undo", undoes=r["id"])
    now = log_bytes().splitlines(keepends=True)
    put(now[0] + b"xx\n" + now[2])
    assert A.restore(str(copy)) == (2, 0, []) and not h.store()["ratings"]


def test_a_full_disk_leaves_the_log_whole(h, monkeypatch):
    """A write that stops part way, for want of space: the answer is refused aloud, and nothing before it is hurt."""
    a, b = h.wav("a", 1), h.wav("b", 2)
    h.say("rate", a, FOUR)
    real = os.fsync

    def full(fd):
        os.ftruncate(fd, os.fstat(fd).st_size - 20)
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(A.os, "fsync", full)
    with pytest.raises(OSError):
        h.say("rate", b, FOUR)
    monkeypatch.setattr(A.os, "fsync", real)
    assert list(h.store()["ratings"]) == [a]
    h.say("rate", b, FOUR)
    assert list(h.store()["ratings"]) == [a, b]

# --- the command ---

@pytest.mark.acceptance("A40")
def test_review_log_names_each_new_answer_and_each_one_it_cant_use(h):
    run = lambda *a: CliRunner().invoke(main, ["review", "log", *a], terminal_width=200)
    h.wav("b", 2)
    c = h.wav("c", 3)
    h.app(("1", "b", "4", {"list": "five"}), ("2", "c", "4", {"hash": "other audio"}))
    r = run()
    assert r.exit_code == 1 and "new: b: rated 4 (five)" in r.output and "waiting: c: the file has changed" in r.output, r.output
    assert "1 answers unused; 1 new ones taken in" in r.output
    h.app(("3", "c", "3", {}))
    r = run()
    assert r.exit_code == 0 and "0 answers unused" in r.output and R.stars_by_source()[c] == (3, "HATS")
    put(log_bytes()[:-9] + b"\n")
    r = run()
    assert r.exit_code == 1 and "line 3 of the answers" in r.output


def test_review_log_takes_new_answers_in_first_and_says_what_a_restore_lost(h):
    run = lambda *a: CliRunner().invoke(main, ["review", "log", *a], terminal_width=200)
    a = h.wav("a", 1)
    h.wav("b", 2)
    h.say("rate", a, FOUR)
    copy = h.tmp / "copy.jsonl"
    copy.write_bytes(log_bytes())
    os.remove(a)
    h.app(("1", "b", "3", {}))
    assert run("--deleted").exit_code == 0
    assert [r["act"] for r in A.check()] == ["kinds", "rate", "rate", "gone"]
    put(log_bytes().replace(b'"act":"gone"', b'"act":"gon "'))
    r = run()
    assert r.exit_code == 1 and "line 4 of the answers: its checksum is wrong" in r.output and "SampleLibrary/a)" in r.output, r.output
    r = run("--restore", str(copy))
    assert r.exit_code == 1 and "1 lines are lost" in r.output and "lost, rate it again: line 4: " in r.output, r.output
    r = run()                                                       # said once; the log as it was stays beside the new one
    assert r.exit_code == 0 and any("before-restore" in n for n in os.listdir(h.home / "answers")), r.output


def test_no_log_yet(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path))
    r = CliRunner().invoke(main, ["review", "log"])
    assert r.exit_code == 1 and "no log yet" in r.output and not os.listdir(tmp_path)


# --- once a home has the log, it's the only record ---

def _t(path, cat="HATS"):
    return {"src": path, "category": cat, "out": None, "family": None}


@pytest.mark.acceptance("A40")
def test_ratings_given_to_fourier_are_lines_after_the_apps_own(h):
    a, b, c, d = (h.wav(x, i) for i, x in enumerate("abcd"))
    old = h.home / "ratings.json"
    old.write_text("Your ratings moved")
    h.app(("1", "a", "1", {}))
    R.set_ratings(str(h.tmp / "master"), [(_t(a), "keep", None, None, "round"), (_t(b), "misfiled", "FX"), (_t(c), "3", None), (_t(d), "drop", None, "set")])
    assert [r["act"] for r in A.check()] == ["kinds", "rate", "rate", "misfiled", "rate", "rate"]       # his 1 came first, so the 4 counts
    s = R.load_store()
    assert R.keep_pins() == {a: "HATS", b: "FX"} and s["ratings"][a]["notes"] == "round" and s["ratings"][a]["source"] == "cli"
    assert c not in s["ratings"] and R.leans()[c] == 1                                      # a 3 teaches, as from the apps
    assert R.drop_categories() == {d: "HATS"} and R.rating_scopes() == {d: "set"}
    assert R.pending_keeps("2026-01-01T00:00:00Z") == {a}
    assert R.hold([c, d], "agreed") == 2 and R.hold([d], release=True) == 1 and R.agreed() == {c}
    assert R.teach([(d, 4, "HATS", "warm")]) == 1 and d not in R.drop_categories() and R.stars_by_source()[d] == (4, "HATS")
    assert R.clear_ratings(None, {c, "not rated"}) == 1 and c not in R.stars_by_source() and R.agreed() == {c}
    assert R.only_teach() == {"keep": 1, "good": 0, "fine": 0, "moves": 1}
    assert R.keep_pins() == {} and R.misfiled_map() == {b: "HATS"} and R.stars_by_source()[a] == (4, "HATS")
    assert old.read_text() == "Your ratings moved"


def test_a_file_that_has_gone_can_still_be_cleared_and_released(h):
    a = h.wav("a", 1)
    h.say("rate", a, FOUR)
    h.say("hold", a)
    h.store()
    os.remove(a)
    assert R.clear_ratings(None, {a}) == 1 and R.hold([a], release=True) == 1
    assert not R.load_store()["ratings"] and not R.agreed()


def test_nothing_else_writes_the_ratings(h):
    a = h.wav("a", 1)
    h.say("rate", a, FOUR)
    h.store()
    was = log_bytes(), open(A.store_path(), "rb").read()
    for writes in (lambda: R.harvest(str(h.tmp / "master")), lambda: R.apply_tags(str(h.tmp / "master")), lambda: R.mark_clear(["x"]),
                   lambda: R.rekey_by_hash(None), lambda: R.save_store({"version": 1})):
        with pytest.raises(A.Stop):
            writes()
    assert (log_bytes(), open(A.store_path(), "rb").read()) == was and not (h.home / "ratings.json").exists()
    assert not R.writes_sidecars(str(h.tmp / "master")) and not R.uses_live(str(h.tmp / "master"))
    other = str(h.tmp / "other.json")                                                       # (a store of its own is anyone's)
    R.teach([(a, 2, "HATS")], store_path=other)
    assert R.leans(other) == {a: -1}


def test_the_detectors_guesses_have_a_file_of_their_own(h):
    import numpy as np
    from fourier.packs.review import auto_misfile
    a, b, c = (h.wav(x, i) for i, x in enumerate("abc"))
    h.master({"HATS": [{"src": a, "out": "f/a.wav"}, {"src": c, "out": "f/c.wav"}], "FX": [{"src": b, "out": "f/b.wav"}]})
    h.store()
    was = log_bytes()
    vecs = {a: np.array([1.0, 0.0]), c: np.array([0.0, 1.0]), b: np.array([0.0, 1.0])}
    auto_misfile(str(h.tmp / "master"), margin=0.1, vecs=vecs, log=lambda m: None)
    assert R.misfiled_map() == {c: "HATS"} and log_bytes() == was
    h.store()
    assert R.auto_misfiled_srcs() == {c}
    h.say("rate", c, FOUR)
    h.store()
    assert R.misfiled_map() == {}
    auto_misfile(str(h.tmp / "master"), clear=True, log=lambda m: None)
    assert R.load_store()["auto_misfiled"] == {}


@pytest.mark.parametrize("later", [[("rate", 4)], [("rate", 4), ("rate", 3)], [("rate", 1), ("rate", 3)], [("misfiled", None), ("rate", 2)]])
def test_a_sound_you_moved_stays_out_whatever_you_say_of_it_elsewhere(h, later):
    from fourier.packs.curate.reach import _misfiled_index
    a = h.wav("a", 1)
    h.say("misfiled", a, {"category": "SNARES"})
    for act, stars in later:
        h.say(act, a, {"category": "HATS", **({"stars": stars} if stars else {})})
    copy = h.wav("copy", 1)
    h.store()
    out = lambda p, hash=None: "SNARES" in _misfiled_index(R.misfiled_map()).categories(p, file_hash=hash)
    assert out(a) and out(copy, A.sha(open(a, "rb").read())[:16]) and not out(h.wav("else", 9))
    h.say("rate", a, {"category": "SNARES", "stars": 3})                                   # an answer there takes it back
    h.store()
    assert not out(a) and not out(copy)


def test_a_move_ends_where_you_put_it_back(h):
    a = h.wav("a", 1)
    h.say("misfiled", a, {"category": "SNARES", "target": "HATS"})
    m = h.say("misfiled", a, {"category": "HATS", "target": "SNARES"})
    assert h.store()["moved_out"][a]["categories"] == ["HATS"]
    h.say("undo", undoes=m["id"])
    assert h.store()["moved_out"][a]["categories"] == ["SNARES"]
    h.say("right", a, {"category": "SNARES"})
    assert h.store()["moved_out"] == {}


def test_damaged_or_missing_ratings_stop_every_reader(h):
    a = h.wav("a", 1)
    h.say("rate", a, FOUR)
    h.store()
    readers = (R.keep_pins, R.drop_set, R.levels, R.leans, R.stars_by_source, R.rating_scopes, R.misfiled_map, R.auto_misfiled_srcs,
               R.agreed, R.moved_out, lambda: R.pending_keeps("x"))
    whole = open(A.store_path()).read()
    for text in (whole[:40], '{"held": null}', None):
        if text is None:
            os.remove(A.store_path())
        else:
            open(A.store_path(), "w").write(text)
        for read in readers:
            with pytest.raises(Unreadable):
                read()
    os.rename(A.log_path(), A.log_path() + ".away")                                         # the note left at the old path
    (h.home / "ratings.json").write_text(json.dumps(R.moved_note("Your ratings moved to answers/log.jsonl")))
    with pytest.raises(Unreadable, match="^Your ratings moved"):
        R.keep_pins()


def test_a_command_takes_new_answers_in_and_stops_on_a_damaged_log(h):
    h.wav("a", 1)
    h.app(("1", "a", "4", {}))
    run = lambda *a: CliRunner().invoke(main, [*a], terminal_width=200)
    r = run("review", "score")
    assert r.exit_code == 0 and list(R.keep_pins()) == [str(h.lib / "a")], r.output
    put(log_bytes().replace(b'"stars":4', b'"stars":1'))
    for cmd in (("review", "score"), ("verify", "--quick"), ("publish", "--dry-run"), ("why", "a")):
        r = run(*cmd)
        assert r.exit_code == 2 and "its checksum is wrong" in " ".join(r.output.split()), (cmd, r.output)


def test_a_row_with_ids_that_arent_text_holds_nothing_up(h):
    a = h.wav("a", 1)
    h.app(("1", "a", "4", {"undoes": ["x"]}), (["2"], "a", "4", {}), ("3", "a", "3", {}))
    A.take_in()
    assert h.store()["taught"][a]["stars"] == 3


# --- with the log as without it (test_answers_parity.py runs whole histories) ---

def _no_log(h):
    os.remove(A.log_path())
    os.remove(A.mark_path())


@pytest.mark.parametrize("log", [True, False])
def test_a_retired_category_is_the_one_it_became(h, log):
    a = h.wav("a", 1)
    e = {"verdict": "misfiled", "category": "BELLS", "rated_at": "2026-01-01T00:00:00+00:00"}
    if log:
        h.say("import", a, {"ratings": e})
        h.store()
    else:
        _no_log(h)
        R.save_store({"version": 1, "ratings": {a: e}})
    assert R.misfiled_map() == {a: "ACOUSTIC"}
    R.set_ratings(str(h.tmp / "master"), [(_t(a), "4", None)])
    assert R.moved_out().get(a) == ({"ACOUSTIC"} if log else None)          # (only the log remembers it)
    R.set_ratings(str(h.tmp / "master"), [(_t(a, "ACOUSTIC"), "3", None)])
    assert R.misfiled_map() == {} == R.moved_out()


@pytest.mark.parametrize("log", [True, False])
def test_a_file_that_is_gone_doesnt_refuse_the_rest_of_an_import(h, log):
    paths = [h.wav(f"f{i}", i) for i in range(9)]
    if not log:
        _no_log(h)
    for p in paths[1:]:
        os.remove(p)
    R.set_ratings(str(h.tmp / "master"), [(_t(p), "4", None) for p in paths])
    assert set(R.keep_pins()) == set(paths)
    if log:                                                     # more than MISSING_MOST: they were never there, so nothing is away
        h.wav("f3", 3)
        said = A.unused(*A.catch_up())
        assert len(said) == 8 and sum("rate that one" in x for x in said) == 7 and "listen again" in said[-1] and "f3" in said[-1]


def test_a_guess_from_before_can_be_cleared(h):
    from fourier.packs.review import auto_misfile
    a = h.wav("a", 1)
    h.say("import", a, {"auto_misfiled": {"category": "HATS", "other": "FX"}})
    h.store()
    assert R.auto_misfiled_srcs() == {a}
    auto_misfile(str(h.tmp / "master"), clear=True, log=lambda m: None)
    assert R.auto_misfiled_srcs() == set()


def test_files_of_the_wrong_shape_and_a_log_that_is_gone_are_named(h):
    import pickle
    h.say("rate", h.wav("a", 1), FOUR)
    h.store()
    open(A.Files().cache, "w").write("[]")
    assert h.store()["ratings"]
    for text in ("null", "[]", '{"a": 1}'):
        open(A.guesses_path(), "w").write(text)
        with pytest.raises(A.Stop, match="guesses"):
            A.work_out()
    os.remove(A.guesses_path())
    os.remove(A.log_path())
    with pytest.raises(Unreadable, match="log.jsonl, are gone"):
        R.load_store()
    r = CliRunner().invoke(main, ["review", "score"], terminal_width=300)
    assert r.exit_code == 2 and "are gone" in " ".join(r.output.split()), r.output
    assert "x; y" in str(pickle.loads(pickle.dumps(A.Stop(["x", "y"]))))


@pytest.mark.parametrize("app", [True, False])
def test_unpin_keeps_a_3_given_to_a_copy(h, app):
    a, b = h.wav("a", 1), h.wav("b", 1)
    R.set_ratings(str(h.tmp / "master"), [(_t(a, "SNARES"), "misfiled", "HATS")])
    h.app(("1", "b", "3", {})) if app else R.teach([(b, 3, "HATS")])
    R.only_teach()
    s = R.load_store()
    assert s["taught"][b]["stars"] == 3 and s["ratings"][a]["verdict"] == "misfiled" and "target" not in s["ratings"][a]


@pytest.mark.parametrize("row", [True, False])
def test_an_answer_by_a_files_old_name_counts_or_is_named(h, row):
    """A master from before the file moved still calls it x/a. The scan's old row, if it's still there, says what it held."""
    a = h.wav("x/a", 1)
    (h.lib / "y").mkdir()
    os.rename(a, h.lib / "y/a")
    if not row:
        h.db.execute("DELETE FROM samples WHERE rel_path = 'x/a'")
    h.scan("y/a")
    R.set_ratings(str(h.tmp / "master"), [(_t(a), "1", None)])
    names = A.unused(*A.catch_up())
    assert (R.drop_set() == {str(h.lib / "y/a")} and not names) if row else (len(names) == 1 and "x/a" in names[0] and "rate that one" in names[0]), names
    if not row:
        r = CliRunner().invoke(main, ["review", "log"], terminal_width=300)
        assert r.exit_code == 1 and "1 answers unused" in r.output
        R.clear_ratings(None, {a})
        assert not A.unused(*A.catch_up())


def test_answers_follow_a_file_that_changed_and_then_moved(h):
    a = h.wav("x/a", 1)
    h.say("rate", a, FOUR)
    h.store()
    h.wav("x/a", 2)
    assert h.told()["changed"] == [a]
    (h.lib / "y").mkdir()
    os.rename(a, h.lib / "y/a")
    h.scan("y/a")
    s, told = A.work_out()
    assert list(s["ratings"]) == [str(h.lib / "y/a")] and told["changed"] == [a]
    n = len(A.check())
    assert h.store() == s and len(A.check()) == n                   # said once


def test_unpin_says_nothing_of_audio_you_havent_heard(h):
    a = h.wav("a", 1)
    R.set_ratings(str(h.tmp / "master"), [(_t(a), "4", None)])
    h.wav("a", 2)
    R.only_teach()
    assert R.stars_by_source()[a] == (4, "HATS") and h.told()["changed"] == [a]


def test_a_rating_of_what_a_changed_file_held_is_named_when_it_doesnt_count(h):
    """It came by the file's old name, from a master with the audio of before; you've rated what the file holds now."""
    a = h.wav("a", 1)
    h.say("rate", a, FOUR)
    h.store()
    os.rename(a, h.lib / "b")
    h.db.execute("DELETE FROM samples WHERE path = ?", (a,))
    h.scan("b")
    h.store()
    b = h.wav("b", 2)
    h.say("rate", b, {"stars": 3, "category": "HATS"})
    assert h.told()["changed"] == []
    R.set_ratings(str(h.tmp / "master"), [(_t(a), "drop", None)])
    assert h.store()["taught"][b]["stars"] == 3 and h.told()["changed"] == [a]
    h.say("rate", b, {"stars": 3, "category": "HATS"})
    assert h.told()["changed"] == []


def test_a_guess_follows_a_file_that_moved_and_then_changed(h):
    a = h.wav("a", 1)
    A.keep_guesses({a: {"category": "HATS", "other": "FX", "margin": 0.5}})
    os.rename(a, h.lib / "b")
    h.scan("b")
    assert list(h.store()["auto_misfiled"]) == [str(h.lib / "b")]
    b = h.wav("b", 2)
    assert list(h.store()["auto_misfiled"]) == [b]
    os.rename(b, h.lib / "c")                                   # and moved once more, with what it holds now
    h.scan("c")
    assert list(h.store()["auto_misfiled"]) == [str(h.lib / "c")]


def test_verify_names_a_moved_sound_back_in_its_old_category(h):
    from fourier.packs.verify.master import Master, check_ratings
    a = h.wav("a", 1)
    h.say("misfiled", a, {"category": "HATS", "target": "SNARES"})
    h.say("rate", a, {"stars": 4, "category": "SNARES"})        # (no misfiled rating is left to say so)
    h.store()

    def found(cat):
        h.master({cat: [{"src": a, "out": "f/a.wav"}]})
        return [r for r in check_ratings(Master(h.tmp / "master")) if "Misfiled" in r.check]
    assert [r.level for r in found("SNARES")] == ["PASS"]
    bad = found("HATS")
    assert [r.level for r in bad] == ["FAIL"] and "HATS/f/a.wav" in str(bad)


def test_a_render_takes_new_answers_in(h):
    a = h.wav("a", 1)
    h.master({"HATS": [{"src": a, "out": "f/a.wav"}]})
    h.app(("1", "a", "4", {}))
    CliRunner().invoke(main, ["render", "m8_tracker", "--dry-run"], terminal_width=200)
    assert [r["id"] for r in A.check()][1:] == ["1"]


def test_a_build_sees_which_answers_are_new_since_the_last_one(h):
    """Each entry has its line's number, whatever time it was given at, and one that an undo brings back the undo's too."""
    b = [h.wav(x, i) for i, x in enumerate("abc", 1)][1]

    def seen():
        A.catch_up()
        s = R.load_store()
        return {(os.path.basename(p), e.get("stars") or e["verdict"]): e.get("back") or e["n"] for k in ("ratings", "taught") for p, e in s[k].items()}
    h.app(("1", "a", "2", {}), ("2", "b", "3", {}))
    first = seen()
    assert first == {("a", 2): 2, ("b", 3): 3}
    h.app(("3", "a", "1", {}))
    knew = max(seen().values())
    assert knew == 4
    h.app(("4", "a", None, {"undoes": "3"}), ("5", "c", "3", {"t": "2020-01-01T00:00:00+0000"}))
    now = seen()
    assert now == {("a", 2): 5, ("b", 3): 3, ("c", 3): 6}       # the 2 is back, and new to that build. So is one that came in late
    A.add("undo", undoes="4-undo")                              # and the drop is back
    assert seen() == {("a", "drop"): 7, ("b", 3): 3, ("c", 3): 6}
    h.say("hold", b)
    A.add("undo", undoes=h.say("release", b)["id"])
    s = h.store()
    assert (s["held"][b]["n"], s["held"][b]["back"]) == (8, 10) and s["taught"][b]["n"] == 3 and "back" not in s["taught"][b]      # only what the undo brought back


@pytest.mark.parametrize("log", [True, False])
def test_a_rating_without_a_category_counts_where_its_sound_belongs(h, monkeypatch, log):
    """As the first rounds of loops were stored: a 2 and a 1 that don't say which category they were heard in."""
    from fourier.packs.curate import taste
    two, one = h.wav("a", 1), h.wav("b", 2)
    when = "2026-09-01T00:00:00+00:00"
    said = {"taught": {two: {"stars": 2, "category": None, "rated_at": when}}, "ratings": {one: {"verdict": "drop", "category": None, "rated_at": when}}}
    if log:
        for section, entries in said.items():
            for path, e in entries.items():
                h.say("import", path, {section: e})
        h.store()
    else:
        _no_log(h)
        R.save_store({"version": 1, **said})
    assert R.leans() == {two: -1} and R.drop_set() == {one} and R.stars_by_source() == {two: (2, None), one: (1, None)}
    rows = {1: SimpleNamespace(id=1, path=two, rel_path="a", file_hash="x"), 2: SimpleNamespace(id=2, path=one, rel_path="b", file_hash="y")}
    monkeypatch.setattr(taste, "MIN_RATED", 1)
    monkeypatch.setattr(taste, "_fetch_rows_by_id", lambda session, ids: [rows[i] for i in ids])
    monkeypatch.setattr(taste, "_mkrec", lambda r, *a: r.path)
    learns = lambda c: taste.rated_records(SimpleNamespace(execute=lambda q: [(1, two), (2, one)]), c, {1: "DRUMLOOPS", 2: "DRUMLOOPS"}, None, {1: 0, 2: 1})      # noqa: E731
    assert learns("DRUMLOOPS") == ([two, one], [2, 1]) and learns("HATS") == ([], [])
