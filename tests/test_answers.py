"""One log of every answer (packs/answers.py): ratings.json worked out from it, undo, late answers, damage and loss,
the listening apps' rows, and `fourier review log` beside today's store."""
from __future__ import annotations

import json
import multiprocessing
import os
import random
import shutil
import signal
import sqlite3
import time
import unicodedata
from datetime import datetime, timedelta, timezone

import pytest
from click.testing import CliRunner

from fourier.cli import main
from fourier.packs import answers as A
from fourier.packs import ratings as R

KINDS = {"right": {"HATS": ["hat"], "SNARES": ["snare", "rim"], "BLIPS": []}, "names": {"GARAGE": "DRUMLOOPS"}}
FOUR = {"stars": 4, "category": "HATS"}
DAY = 86400


class Home:
    """A scratch home: a library folder, its database, a master and the log."""

    def __init__(self, tmp):
        self.tmp, self.home, self.lib = tmp, tmp / "home", tmp / "SampleLibrary"
        (self.home / "annotations").mkdir(parents=True)
        self.lib.mkdir()
        self.db = sqlite3.connect(self.home / "library.db")
        self.db.execute("CREATE TABLE samples (path TEXT UNIQUE, rel_path TEXT, file_size_bytes INTEGER)")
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
        self.db.execute("INSERT OR REPLACE INTO samples VALUES (?, ?, ?)", (str(self.lib / rel), str(rel), os.path.getsize(self.lib / rel)))
        self.db.commit()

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
                f.write(json.dumps({"id": i, "t": "2026-02-03T10:00:00-0600", "path": path, "shown": "HATS", "list": "l1", "why": "random",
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
    before = h.store()
    one = h.say("rate", a, {"stars": 1, "category": "HATS"})
    four = h.say("rate", b, FOUR)
    s = h.store()
    assert s["ratings"][a]["verdict"] == "drop" and a not in s["taught"]
    assert s["ratings"][b]["verdict"] == "keep" and s["taught"][b]["stars"] == 4
    h.say("undo", undoes=one["id"])
    again = h.say("undo", undoes=four["id"])
    assert h.store() == before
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
    bare = lambda s: {k: {p: {f: v for f, v in e.items() if f not in ("rated_at", "hash")} for p, e in s[k].items()} for k in ("ratings", "taught")}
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


def test_scenes_and_annoyances(h):
    on = {"set": "scenes", "version": 3, "item": "scene-04", "heard": "ab12"}
    A.add("rate", on, {"stars": 2})
    A.add("rate", {**on, "version": 4}, {"stars": 4})               # the next version sounds the same: one rating
    n = A.add("annoy", {}, {"says": "names get cut"})
    s = h.store()
    assert [x["stars"] for x in s["items"]] == [4] and len(s["annoyances"]) == 1 and not s["ratings"]
    A.add("fixed", {}, {"note": n["id"]})
    assert not h.store()["annoyances"]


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


def test_copies_share_an_answer_and_a_files_own_beats_a_missing_copys(h):
    a, c = h.wav("A/x.wav", 1), h.wav("B/x.wav", 1)
    h.say("import", c, {"score": {"verdict": "keep", "category": "TOMS"}})
    h.say("import", a, {"score": {"verdict": "drop", "category": "PERC"}})
    s, told = A.work_out(A.Files())
    assert s["ratings"][a]["verdict"] == "drop" and s["ratings"][c]["verdict"] == "keep" and told["disagree"] == [a]
    os.remove(a)
    s, told = A.work_out(A.Files())
    assert {p: e["verdict"] for p, e in s["ratings"].items()} == {c: "keep"} and told["disagree"]
    h.wav("A/x.wav", 1)
    h.say("rate", a, {"stars": 2, "category": "PERC"})              # a new answer is for the sound, both copies
    s = h.store()
    assert not s["ratings"] and list(s["taught"]) == [a]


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
    a = h.wav("a.wav", 2)
    out = h.tmp / "master/HATS/f/a.wav"
    out.parent.mkdir(parents=True)
    out.write_bytes(b"made louder")
    h.master({"HATS": [{"out": "f/a.wav", "src": a}]})
    on = A.Files().subject(str(out))                                # a master file is its source
    assert on["path"] == a and on["sound"] == A.sha(open(a, "rb").read())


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
    assert len(A.accept()) == 6 and len(h.told()["gone"]) == 6              # you deleted them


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
    assert rows["1"]["played"] == {"as": "library original", "sound": rows["1"]["on"]["sound"]} and rows["6"]["list"] == "six"
    assert not A.take_in()["taken"]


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
    assert len(told["taken"]) == 1 and [a["id"] for a, _why in told["waiting"]] == ["2", "3"]
    log = h.home / "annotations/log.jsonl"
    log.write_text(log.read_text().replace('"rating": "4"', '"rating": "1"', 1))
    assert A.take_in()["differ"] == ["1"]
    with open(log, "a") as f:
        f.write('{"id": "9"')
    A.take_in()                                                     # still being written: it waits
    with open(log, "a") as f:
        f.write("\n")
    with pytest.raises(A.Stop, match="line 4 of"):
        A.take_in()


def test_the_two_logs_written_at_once_lose_nothing(h):
    ps = [h.wav(f"p{i}", i) for i in range(6)]
    for i in range(3):
        h.app((str(i), f"p{i}", "1", {}))
        h.say("rate", ps[i + 3], {"stars": 1, "category": "HATS"})
    A.take_in()
    assert sum(e["verdict"] == "drop" for e in h.store()["ratings"].values()) == 6


def test_a_row_beside_an_answer_given_elsewhere_waits_for_you(h):
    a = h.wav("a", 1)
    h.app(("1", "a", "2", {}))
    h.say("rate", a, FOUR)                                          # straight into the log: before or after it?
    told = A.take_in()
    assert not told["taken"] and "was it before or after line" in told["waiting"][0][1]
    assert A.take_in(settle={"1": "oldest"})["taken"] and h.store()["ratings"][a]["verdict"] == "keep"
    h.app(("2", "a", "1", {}))
    assert A.take_in(settle={"2": "newest"})["taken"] and h.store()["ratings"][a]["verdict"] == "drop"


def test_the_apps_order_holds_whatever_its_clock_said(h):
    """Rows lost and taken in again go back between their neighbours, with every time in the log wrong."""
    a = h.wav("a", 1)
    h.app(*((str(i), "a", str(1 + i % 4), {"t": f"20{30 - i}-02-03T10:00:00-0600"}) for i in range(8)))
    A.take_in()
    want = h.store()
    lines = log_bytes().splitlines(keepends=True)
    for lost in range(1, 9):
        rows = [json.loads(x) for n, x in enumerate(lines) if n != lost]
        put(b"".join(A._text({**{k: v for k, v in r.items() if k != "sum"}, "n": n}) for n, r in enumerate(rows, 1)))
        os.remove(A.mark_path())
        assert len(A.take_in()["taken"]) == 1 and h.store() == want
    assert want["ratings"][a]["verdict"] == "keep"


def test_rows_from_before_the_log_are_never_read_by_todays_rule(h):
    h.wav("a", 1)
    h.app(("1", "a", "4", {}), ("2", "a", "3", {}))
    A.add("kinds", {}, {**KINDS, "past": 1})
    told = A.take_in()
    assert [a["id"] for a, _act in told["taken"]] == ["2"] and "from before the log" in told["waiting"][0][1]


def test_a_late_answer_goes_where_you_say(h):
    a, b = h.wav("a", 1), h.wav("b", 2)
    old = "2020-01-01T12:00:00-06:00"
    last = h.say("rate", a, FOUR)
    with pytest.raises(A.Unsure, match="before or after line"):
        h.say("rate", a, {"stars": 1, "category": "HATS"}, heard=old)
    h.say("rate", a, {"stars": 1, "category": "HATS"}, heard=old, before=last["id"])
    h.say("rate", b, {"stars": 3, "category": "HATS"}, heard=old)   # the only answer about b: nothing to ask
    s = h.store()
    assert s["ratings"][a]["verdict"] == "keep" and s["taught"][b]["rated_at"] == old


# ---- random histories, against a reference that reads the answers in true order ----
def _truth(events, sound):
    E = [e for e in sorted(events, key=lambda e: e["true"]) if e["sound"] == sound and not e["dead"]]

    def last(*acts, ok=lambda e: True):
        return max((i for i, e in enumerate(E) if e["act"] in acts and ok(e)), default=-1)
    out = {}
    clear, rate, wrong, right = last("clear"), last("rate"), last("misfiled"), last("right")
    if rate > clear:
        s, c = E[rate]["stars"], E[rate]["category"]
        if s > 1:
            out["taught"] = (s, c)
        if s == 1:
            out["score"] = ("drop", c)
        if s == 4 and max(last("bar"), last("misfiled", ok=lambda x: x["category"] == c)) < rate:
            out["score"] = ("keep", c)
    if wrong > clear:
        c = E[wrong]["category"]
        if max(last("right", ok=lambda x: x["category"] == c), last("rate", ok=lambda x: x["stars"] == 4 and x["category"] == c)) < wrong:
            out["wrong"] = c
    if right > clear and last("misfiled", ok=lambda x: x["category"] == E[right]["category"]) < right:
        out["right"] = E[right]["category"]
    if last("hold") > last("release"):
        out["held"] = True
    if last("bar") > max(last("unbar"), last("rate", ok=lambda x: x["stars"] == 4)):
        out["barred"] = True
    return out


def _seen(rows, sound):
    s = A.replay(rows)["sounds"].get((sound, sound), {})
    out = {"taught": (s["taught"]["stars"], s["taught"]["category"])} if "taught" in s else {}
    out.update({"score": (s["score"]["verdict"], s["score"]["category"])} if "score" in s else {})
    out.update({k: s[k]["category"] for k in ("wrong", "right") if k in s})
    out.update({k: True for k in ("held", "barred") if k in s})
    return out


def _history(seed, jumps, sounds=3, steps=40):
    """One random history with undos, late answers and wrong clocks, straight into the log: (sounds that end wrong, late
    answers, how many had to be asked about)."""
    rnd = random.Random(seed)
    rows, ev, late, asked = [], [], 0, 0
    true, skew, left = 1792800000.0, 0, 0
    at = lambda s, z: datetime.fromtimestamp(s, timezone(timedelta(hours=z))).isoformat(timespec="seconds")

    def add(act, on, is_, now, heard=None, before="look", **more):
        r = A._line(act, on, is_, now=now, id=str(len(rows)), **more)
        if act == "rate":
            r["is"]["does"] = A.DOES[is_["stars"]]
        if heard:
            r["heard"] = heard
            if spot := A.place(rows, r) if before == "look" else before:
                r["before"] = spot
        rows.append({**r, "n": len(rows) + 1})
        return r

    for i in range(12):
        add("annoy", {}, {"says": "x"}, at(true + i * 3600, -5))
    true += 86400
    for step in range(steps):
        true += rnd.choice([30, 300, 7200, 90000, 200000])
        zone = -5 if true < 1793520000 else -6                      # the clocks go back during the run
        left = max(0, left - 1)
        skew = skew if left else 0
        if step < steps - 6 and not skew and rnd.random() < .08:
            skew, left = rnd.choice(jumps), rnd.randrange(1, 4) + 1
        now, x = at(true + skew, zone), rnd.random()
        alive, gone = [e for e in ev if not e["dead"]], [e for e in ev if e["dead"]]
        if x < .12 and alive:
            e = rnd.choice(alive)
            e["dead"] = add("undo", {}, {}, now, undoes=e["id"])["id"]
        elif x < .16 and gone:
            e = rnd.choice(gone)
            add("undo", {}, {}, now, undoes=e["dead"])
            e["dead"] = None
        else:
            act, s = rnd.choice("rate rate rate rate misfiled right hold release bar unbar clear".split()), f"s{rnd.randrange(sounds)}"
            e = dict(act=act, sound=s, stars=rnd.randrange(1, 5), category=rnd.choice("ABC"), dead=None, true=true)
            is_ = {"category": e["category"], **({"stars": e["stars"]} if act == "rate" else {})}
            on = {"sound": s, "path": s, "size": 1}
            if len(ev) > 3 and rnd.random() < .25:
                late += 1
                h = at(true - rnd.random() * 6 * 86400, zone)
                e["true"] = A._secs(h) - .5
                try:
                    r = add(act, on, is_, now, heard=h)
                except A.Unsure:                                    # you're asked, and say which answer came first
                    asked += 1
                    after = [f["id"] for f in sorted(ev, key=lambda f: f["true"]) if f["sound"] == s and f["true"] > e["true"]]
                    r = add(act, on, is_, now, heard=h, before=after[0] if after else None)
            else:
                r = add(act, on, is_, now)
            e["id"] = r["id"]
            ev.append(e)
    return sum(_seen(rows, s) != _truth(ev, s) for s in {e["sound"] for e in ev}), late, asked


@pytest.mark.parametrize("jumps", [(365 * DAY, -365 * DAY), (DAY, -DAY, 3600, -3600), (600, -600, 7 * DAY, -7 * DAY)])
def test_random_histories_end_right_whatever_the_clock_does(jumps):
    wrong, late, _asked = (sum(x) for x in zip(*[_history(i, jumps) for i in range(500)]))
    assert wrong == 0 and late > 3000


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
    data = log_bytes().splitlines(keepends=True)
    data[2] = b"xx\n"
    put(b"".join(data))
    a = h.wav("new", 77)
    h.say("rate", a, FOUR)
    with pytest.raises(A.Stop, match="line 3 of the answers"):
        h.store()
    names = A.accept()
    assert any(n.startswith("line 3") for n in names)
    assert h.store()["ratings"][a]["verdict"] == "keep" and not A.accept()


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
    assert A.restore(str(copy)) == 1
    s = h.store()
    assert {b, c} <= set(s["ratings"])


def test_lost_lines_without_a_copy_can_be_let_go(h):
    _filled(h, 5)
    put(b"".join(log_bytes().splitlines(keepends=True)[:-2]))
    with pytest.raises(A.Stop):
        h.store()
    assert "had 6 lines" in A.accept()[0]
    assert A.check()[-1]["is"] == {"had": 6} and h.store()


def test_a_copy_that_mends_only_some_leaves_the_rest_named(h):
    _filled(h, 8)
    lines = log_bytes().splitlines(keepends=True)
    copy = h.tmp / "copy.jsonl"
    copy.write_bytes(b"".join(lines[:4]))
    put(b"".join([*lines[:2], b"xx\n", *lines[3:6], b"yy\n", *lines[7:]]))    # lines 3 and 7, and the copy has 3
    A.restore(str(copy))
    with pytest.raises(A.Stop) as e:
        h.store()
    assert e.value.names[0] == "line 7 of the answers: it can't be read"
    put(b"".join([*lines[:5], *lines[6:]]))                         # line 6 is gone, and the copy hasn't got it
    A.restore(str(copy))
    with pytest.raises(A.Stop, match="missing or extra"):
        h.store()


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
        assert a in s["ratings"] and (a in s["held"]) == (cut >= len(line) - 1), cut      # (whole but for its line end counts)
        h.say("release", a)
        assert a not in h.store()["held"]


def _writer(seed):
    rnd = random.Random(seed)
    while True:
        r = A.add("annoy", {}, {"says": "x" * rnd.randrange(400)})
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


# --- the command ---

@pytest.mark.acceptance("A40")
def test_review_log_names_what_todays_store_hasnt_got(h):
    run = lambda *a: CliRunner().invoke(main, ["review", "log", *a], terminal_width=200)
    a, b = h.wav("a", 1), h.wav("b", 2)
    A.add("import", A.Files().subject(a), {"taught": {"stars": 3, "category": "HATS", "rated_at": "2026-01-01T00:00:00Z"}}, by="migration")
    today = h.home / "ratings.json"
    e = {"stars": 3, "category": "HATS", "rated_at": "2026-01-01T00:00:00Z", "hash": A._first_8k(a)}
    today.write_text(json.dumps({"version": 1, "ratings": {}, "taught": {a: e}}))
    was = today.read_bytes()
    r = run()
    assert r.exit_code == 0 and "0 answers not in ratings.json yet" in r.output and "0 other differences" in r.output, r.output
    h.app(("1", "b", "4", {"list": "five"}))
    (h.home / "annotations/review").mkdir()
    (h.home / "annotations/review/five.json").write_text(json.dumps(
        dict(id="five", title="Five", blind=True, added="2026-02-01", sounds=[{"path": "b"}, {"path": "secret one"}])))
    A.add("list", {}, {"id": "five", "draw": "random"})
    r = run()
    assert r.exit_code == 0 and "new: b: rated 4 (five)" in r.output and "1 answers not in ratings.json yet" in r.output, r.output
    assert "list five: 1 of 2 answered, a random draw" in r.output and "secret" not in r.output
    assert [x["on"]["path"] for x in A.random_answers(A.check())] == [b]
    e["category"] = "FX"
    today.write_text(json.dumps({"version": 1, "ratings": {}, "taught": {a: e}}))
    r = run()
    assert r.exit_code == 1 and "differs: taught: a: category" in r.output
    today.write_bytes(was)
    put(log_bytes()[:-9] + b"\n")
    r = run()
    assert r.exit_code == 1 and "line 4 of the answers" in r.output
    assert today.read_bytes() == was                                # it never writes ratings.json


def test_no_log_yet(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path))
    r = CliRunner().invoke(main, ["review", "log"])
    assert r.exit_code == 1 and "no log yet" in r.output and not os.listdir(tmp_path)
