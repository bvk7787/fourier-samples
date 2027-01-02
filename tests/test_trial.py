"""fourier trial (cli/trial.py): a build tried on a copy of a home, and what its report says."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tomllib
from pathlib import Path

import click
import numpy as np
import pytest
import soundfile as sf

from childproc import run_child
from helpers import says
from fourier import homelock
from fourier.cli import main
from fourier.cli import trial as T
from fourier.settings import ConfigError

ROOT = Path(__file__).resolve().parents[1]
LIB = "/x/SampleLibrary/"


def _build(**cats):
    return {"categories": {c: {"entries": [{"src": LIB + s, "out": f"f/{s}", "family": "f", "out_md5": s} for s in srcs]} for c, srcs in cats.items()}}


@pytest.fixture
def heard(monkeypatch):
    """heard(answers...) -> (the likes lost from one build to another, the answers a build doesn't show). Answers: (name, 4 to 1 or "misfiled", category,
    day[, target]) and (name, stars, category, day). copies: names with the same audio. moved_out: (name, category)."""
    from fourier.packs import same_sound
    from fourier.packs.curate import sticky

    def make(ratings=(), taught=(), held=(), copies=(), moved_out=(), right=()):
        when = lambda d: f"2026-01-{d:02}T00:00:00+00:00"
        store = {"ratings": {LIB + n: {**says(v), "category": c, "rated_at": when(d), **({"target": to[0]} if to else {})} for n, v, c, d, *to in ratings},
                 "taught": {LIB + n: {"stars": k, "category": c, "rated_at": when(d)} for n, k, c, d in taught},
                 "held": {LIB + n: {"since": when(1)} for n in held}, "moved_out": {LIB + n: {"categories": [c], "n": 1} for n, c in moved_out},
                 "right": {LIB + n: {"category": c, "rated_at": when(3), "n": 3} for n, c in right}}
        if right:                       # (only the answer log has filings, and there every answer has its line's number)
            for e in (*store["ratings"].values(), *store["taught"].values()):
                e["n"] = int(e["rated_at"][8:10])
        same = dict.fromkeys([LIB + n for n in copies], {LIB + n for n in copies})
        monkeypatch.setattr(same_sound, "copies", lambda paths: {p: fs for p, fs in same.items() if fs & set(paths)})
        monkeypatch.setattr(sticky, "_previous_places", dict)
        lost = (lambda old, new, reasons=(), moved=(): T._lost(old, new, store, same, {LIB + a: LIB + b for a, b in dict(moved).items()}, dict(reasons)))
        lost.not_filed = lambda old, new: T._not_filed(old, new, store, same, {}, set())
        return lost, (lambda new: T._unused(new, store, same, lambda src: "too long"))
    return make


def test_a_3_a_4_and_a_hold_are_never_lost_without_being_named(heard):
    lost, _ = heard([("a", 4, "KICKS", 1), ("b", 2, "KICKS", 1), ("c", 1, "KICKS", 1), ("d", 3, "KICKS", 1)],
                    [("e", 3, "KICKS", 1), ("f", 1, "KICKS", 1), ("g", 4, "KICKS", 1), ("i", 2, "KICKS", 1), ("j", 3, "TOMS", 1)], held=["h", "i"])
    old = _build(KICKS=["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "unrated"])
    assert [x.split(":")[1].strip() for x in lost(old, _build(KICKS=[]))] == list("adeghj")
    assert lost(old, old) == []
    assert lost(_build(KICKS=["h"]), _build(), {("KICKS", "h"): "over the budget"}) == ["KICKS: h: you hold it; over the budget"]


def test_a_like_that_changed_category_is_lost_unless_you_moved_it(heard):
    lost, _ = heard([("a", 4, "KICKS", 1), ("b", "misfiled", "KICKS", 1, "TOMS")])
    assert lost(_build(KICKS=["a", "b"]), _build(TOMS=["a", "b"])) == ["KICKS: a: you rated it 4 (2026-01-01); now in TOMS"]
    assert lost(_build(TOMS=["b"]), _build()) == ["TOMS: b: you moved it to TOMS (2026-01-01); no reason recorded"]
    lost, _ = heard([("a", 4, "TOMS", 2)], moved_out=[("a", "KICKS")])      # (you moved it, and rated it since)
    assert lost(_build(KICKS=["a"]), _build(TOMS=["a"])) == []


@pytest.mark.parametrize("on", ["a", "copy"])
def test_a_sound_you_filed_is_no_lost_like_and_is_named_where_it_isnt(heard, on):
    lost, _ = heard([("a", 4, "KICKS", 1)], copies=["a", "copy"], right=[(on, "TOMS")])
    assert lost(_build(KICKS=["a"]), _build(TOMS=["a"])) == []
    assert lost(_build(KICKS=["a"]), _build(FX=["a"])) == ["KICKS: a: you rated it 4 (2026-01-01); now in FX"]
    lost, _ = heard([("b", 2, "KICKS", 1), ("low", 1, "KICKS", 4)], copies=["a", "copy"], right=[(on, "KICKS"), ("b", "KICKS"), ("low", "KICKS")])
    old, says = _build(KICKS=["a", "b", "low"]), "{}: you said it's filed right in KICKS, and it's {}"
    for new, how in ((_build(TOMS=["a", "b"]), "in TOMS"), (_build(), "out")):
        assert lost(old, new) == [] and lost.not_filed(old, new) == [says.format("a", how), says.format("b", how)]
    assert lost.not_filed(old, _build(KICKS=["copy", "b"])) == []


def test_a_like_is_followed_to_where_its_file_is_now(heard):
    lost, _ = heard([("new/a", 4, "KICKS", 1)], copies=["new/a", "b"])
    old = _build(KICKS=["a"])
    assert lost(old, _build(KICKS=["new/a"]), moved={"a": "new/a"}) == [] and lost(old, _build(KICKS=["b"]), moved={"a": "new/a"}) == []
    assert lost(old, _build(KICKS=[]), {("KICKS", "a"): "gone"}, {"a": "new/a"}) == ["KICKS: new/a: you rated it 4 (2026-01-01); gone"]
    lost, _ = heard([("a", 4, "KICKS", 1)])                                # (the build has seen it move, and the log hasn't)
    came = _build(KICKS=["new/a"])
    came["categories"]["KICKS"]["entries"][0]["out_md5"] = "a"
    assert lost(old, came) == []


def test_files_with_the_same_audio_are_one_sound_and_the_last_answer_counts(heard):
    lost, _ = heard([("a", 4, "KICKS", 1)], copies=["a", "b"])
    assert lost(_build(KICKS=["b"]), _build(KICKS=["a"])) == []                  # its copy sits in its place
    assert len(lost(_build(KICKS=["b"]), _build(KICKS=[]))) == 1
    lost, unused = heard([("a", 4, "KICKS", 1), ("b", 1, "KICKS", 2)], copies=["a", "b"])
    assert lost(_build(KICKS=["a"]), _build(KICKS=[])) == [] and unused(_build(KICKS=[])) == ([], [])


def test_an_answer_the_build_doesnt_show_is_named(heard, tmp_path, monkeypatch):
    monkeypatch.setattr(T.os.path, "lexists", lambda p: not p.endswith("gone"))
    _, unused = heard([("in", 4, "KICKS", 1), ("out", 4, "KICKS", 1), ("gone", 4, "KICKS", 1), ("low", 1, "KICKS", 1),
                       ("two", 2, "KICKS", 1), ("wrong", "misfiled", "KICKS", 1), ("moved", "misfiled", "KICKS", 1, "TOMS")],
                      [("taught", 4, "KICKS", 1)], moved_out=[("in", "TOMS")])
    assert unused(_build(KICKS=["in", "low", "two", "wrong"], TOMS=["in"])) == (
        ["gone: you rated it 4, and it isn't in: its file is gone",
         "in: you called it misfiled, and it's still in TOMS",
         "low: you rated it 1, and it's still in KICKS",
         "moved: you moved it, and it isn't in TOMS: too long",
         "out: you rated it 4, and it isn't in: too long",
         "wrong: you called it misfiled, and it's still in KICKS"], ["two (KICKS)"])


def test_a_setting_goes_in_the_trials_config_and_every_output_is_its_own(tmp_path):
    doc = {"library": ["~/Säm\"ples"], "output": {"master": "/mine"}, "advanced": {"curate_config.SLOW_LOOP_SHARE": 0.4, "PACK_HOME": {"a b": "PADS"}}}
    new = T._with(doc, ["SLOW_LOOP_SHARE=0.3", "PACK_MOST=[['a', 9]]", "NEVER_PICK=a|b c"])
    got = tomllib.loads(T._write_config(tmp_path, new, None).read_text())
    assert got["library"] == doc["library"]
    assert got["advanced"] == {"PACK_HOME": {"a b": "PADS"}, "SLOW_LOOP_SHARE": 0.3, "PACK_MOST": [["a", 9]], "NEVER_PICK": "a|b c"}
    assert {str(Path(p).parent) for p in got["output"].values()} == {str(tmp_path)} and len(got["output"]) == 3
    assert "PACK_MOST" not in doc["advanced"]
    for wrong in ("SLOW_LOOP_SHARE", "NOT_A_SETTING=1", "output=1"):
        with pytest.raises(ConfigError):
            T._with(doc, [wrong])


def test_only_a_setting_that_differs_costs_a_build_of_its_own(tmp_path, monkeypatch):
    """Each --set, and each rule an edited overlay changes, with the settings a build without it has."""
    (tmp_path / "mine.yaml").write_text("advanced:\n  SLOW_LOOP_SHARE: 0.1\n  NEVER_PICK: old\n")
    (tmp_path / "edited.yaml").write_text("advanced:\n  SLOW_LOOP_SHARE: 0.1\n  NEVER_PICK: new\n  PIANO_PACKS: grand\n")
    (tmp_path / "fourier.toml").write_text('overlay = "mine.yaml"\nlibrary = ["/x"]\n')
    monkeypatch.setenv("FOURIER_CONFIG", str(tmp_path / "fourier.toml"))
    ctx = click.Context(main, obj={})
    doc, overlay = T._config(ctx)
    assert overlay == str(tmp_path / "mine.yaml")
    got = T._without(ctx, doc, ["SLOW_LOOP_SHARE=0.1", "PACK_HOME={}", "SLOW_LOOP_SHARE=0.3"], str(tmp_path / "edited.yaml"))
    assert got.pop("SLOW_LOOP_SHARE=0.1") is None and got.pop("PACK_HOME={}") is None
    plain = {what: {k.partition(".")[2]: getattr(v, "pattern", v) for k, v in values.items()} for what, values in got.items()}
    assert plain == {"SLOW_LOOP_SHARE=0.3": {"SLOW_LOOP_SHARE": 0.1, "NEVER_PICK": "new", "PIANO_PACKS": "grand"},
                     "NEVER_PICK": {"SLOW_LOOP_SHARE": 0.3, "NEVER_PICK": "old", "PIANO_PACKS": "grand"},
                     "PIANO_PACKS": {"SLOW_LOOP_SHARE": 0.3, "NEVER_PICK": "new"}}


def test_what_changed_since_it_started_is_named_but_new_answers_arent(tmp_path):
    home, master = tmp_path / "home", tmp_path / "master"
    for p in ("home/library.db", "home/clap_index.npz", "home/builds/1.json", "home/answers/log.jsonl", "home/cache/x", "master/KICKS/f/a.wav", "conf.toml"):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("x")
    conf = str(tmp_path / "conf.toml")
    base = {"home": str(home), "master": str(master), "config": conf, "overlay": None, "files": T._files(home, master), "sha256": {conf: T._sha(conf)}}
    for p in ("home/answers/log.jsonl", "home/cache/x", "home/library.db-shm", "home/library.db-wal", "home/logs.txt", "master/.DS_Store"):
        (tmp_path / p).write_text("" if p.endswith("-wal") else "more")
    assert T.changed_since(base) == []
    for p in ("home/library.db", "home/library.db-wal", "home/builds/2.json", "master/KICKS/f/a.wav", "conf.toml"):
        (tmp_path / p).write_text("other")
    (home / "clap_index.npz").unlink()
    assert [str(Path(p).relative_to(tmp_path)) for p in T.changed_since(base)] == [
        "conf.toml", "home/builds/2.json", "home/clap_index.npz", "home/library.db", "home/library.db-wal", "master/KICKS/f/a.wav"]


def test_a_name_is_one_trials_until_it_ends(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))

    def stops(name, why):
        with pytest.raises(SystemExit):
            T._folder(click.Context(main), name)
        assert why in " ".join(capsys.readouterr().out.split())
    at = T._folder(click.Context(main), "new")
    assert at == tmp_path / "home-trials/new"
    (at / "master").mkdir()
    other = [sys.executable, "-c", f"import click, sys\nfrom fourier.cli import main, trial as T\nT._folder(click.Context(main), {'new'!r})"]
    r = run_child(other, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})    # (a second command, while the first one copies)
    assert r.returncode == 1 and "still running" in r.stdout and (at / "master").exists()
    homelock.release()
    (at / ".DS_Store").write_text("Finder's")
    assert T._folder(click.Context(main), "new") == at and not (at / "master").exists()          # an unfinished one is used again
    homelock.release()
    (at / "report.md").write_text("x")
    stops("new", "there's a trial new already")
    homelock.release()
    for name in ("accept", "../out", ""):
        stops(name, "can't be a trial's name")
    assert (at / "report.md").exists()


def test_only_an_unfinished_trial_of_this_home_is_ever_emptied(tmp_path, monkeypatch, capsys):
    """A home kept by hand where a trial would go, a link to one, another home's trial, and a file of yours in a trial all stay."""
    home, trials = tmp_path / "home", tmp_path / "home-trials"
    monkeypatch.setenv("FOURIER_HOME", str(home))
    for top in (home, trials / "copied", tmp_path / "elsewhere"):
        for n in ("fourier.lock", "library.db", "ratings.json", "builds/1.json", "home/library.db"):
            (top / n).parent.mkdir(parents=True, exist_ok=True)
            (top / n).write_text("mine")
    (trials / "linked").symlink_to(tmp_path / "elsewhere")
    (trials / "others/home").mkdir(parents=True)
    (trials / "others" / T.MARK).write_text(json.dumps({"trial": "others", "of": str(tmp_path / "another")}))
    (trials / "renamed/home").mkdir(parents=True)
    (trials / "renamed" / T.MARK).write_text(json.dumps({"trial": "first", "of": str(home)}))
    (trials / "added/home").mkdir(parents=True)
    (trials / "added" / T.MARK).write_text(json.dumps({"trial": "added", "of": str(home)}))
    (trials / "added/my notes.txt").write_text("mine")
    look = lambda: {p: p.read_text() for p in tmp_path.rglob("*") if p.is_file()} | {p: None for p in tmp_path.rglob("*") if p.is_dir()}     # noqa: E731
    before = look()
    for name, why in (("copied", "no trial of"), ("linked", "is a link"), ("others", "no trial of"), ("renamed", "no trial of"), ("added", "holds my notes.txt")):
        with pytest.raises(SystemExit):
            T._folder(click.Context(main), name)
        assert why in " ".join(capsys.readouterr().out.split())
        homelock.release()
    assert look() == before
    (tmp_path / "far").mkdir()
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "h2"))
    (tmp_path / "h2-trials").symlink_to(tmp_path / "far")           # (the folder of all trials as a link)
    with pytest.raises(SystemExit):
        T._folder(click.Context(main), "x")
    assert not any((tmp_path / "far").iterdir())


def test_a_copy_that_fails_says_why_in_one_line(tmp_path, monkeypatch):
    home, at = tmp_path / "home", tmp_path / "trial"
    (home / "why").mkdir(parents=True)
    (home / "why/lost").symlink_to(tmp_path / "nowhere")
    at.mkdir()
    with pytest.raises((OSError, subprocess.CalledProcessError)) as e:
        T._copy_home(home, at / "home")
    assert T._cant_copy(e.value, at, [home]) == f"{home / 'why/lost'} is a link to something that isn't there. Remove it, or bring back {tmp_path / 'nowhere'}"
    with pytest.raises(OSError) as e:                               # (one in the master, met while its files are listed)
        T._files(tmp_path / "none", home)
    assert "is a link to something that isn't there" in T._cant_copy(e.value, at, [home])
    monkeypatch.setattr(T.shutil, "disk_usage", lambda p: type("U", (), {"free": 9}))
    assert T._cant_copy(e.value, at, [home]).startswith("the disk is full") and not (at / "home").exists()


KEEP = """
import sys
from fourier.packs import loopread as L
who, n = sys.argv[1], int(sys.argv[2])
for i in range(n or 10**9):
    assert L._kept((who, i), lambda: [who, i]) == [who, i]
    if i == 50:
        print("up", flush=True)
        n or sys.stdin.readline()
"""


def _home_env(home, src=ROOT / "src"):
    return {**{k: v for k, v in os.environ.items() if k != "FOURIER_NO_AUDIO_CACHE"}, "FOURIER_HOME": str(home), "PYTHONPATH": str(src)}


def _keeping(home, who, n):
    """A process that keeps n readings in a home: with 0, it stops at 51 until it's told to go on, and never ends."""
    return subprocess.Popen([sys.executable, "-c", KEEP, who, str(n)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=_home_env(home))


def _rows(home):
    with sqlite3.connect(home / "cache/loopread.sqlite") as c:
        assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        return c.execute("SELECT count(*) FROM kept").fetchone()[0]


def _files_in(top):
    return {str(p.relative_to(top)): (p.stat().st_mode, p.read_bytes()) for p in top.rglob("*") if p.is_file()}


@pytest.mark.parametrize("first", ["no cache", "no store"])
def test_loop_readings_are_kept_in_your_home_by_trials_and_a_build_at_once(tmp_path, first):
    """Your home has no store yet. The first trial makes it, and what SQLite writes beside it is there too."""
    home, one, two = tmp_path / "home", tmp_path / "one/home", tmp_path / "two/home"
    (home / "builds").mkdir(parents=True)
    if first == "no store":
        (home / "cache/pitch").mkdir(parents=True)
    T._copy_home(home, one)
    T._copy_home(one, two)                              # (a build without one setting starts from a copy of the copy)
    c = _keeping(one, "first", 0)
    assert c.stdout and c.stdout.readline() == "up\n"
    assert {p.name for p in (home / "cache").glob("loop*")} == {"loopread.sqlite", "loopread.sqlite-wal", "loopread.sqlite-shm"}
    assert [p.name for p in (one / "cache").glob("loop*")] == ["loopread.sqlite"]
    c.kill()                                            # (and what a killed trial read stays)
    c.communicate()
    assert _rows(home) == 51
    ran = [_keeping(h, who, 300) for h, who in ((home, "build"), (one, "one"), (two, "two"))]
    for c in ran:
        c.communicate()
    assert [c.returncode for c in ran] == [0, 0, 0] and _rows(home) == 951


@pytest.mark.parametrize("how", ["deleted", "replaced", "damaged"])
def test_your_store_changed_under_a_running_trial_gives_no_wrong_reading(tmp_path, how):
    home, at = tmp_path / "home", tmp_path / "t/home"
    store = home / "cache/loopread.sqlite"
    (home / "cache").mkdir(parents=True)
    T._copy_home(home, at)
    c = _keeping(at, "trial", 0)
    assert c.stdin and c.stdout and c.stdout.readline() == "up\n"
    for p in store.parent.glob("loop*") if how != "damaged" else ():
        p.unlink()
    if how == "replaced":
        assert _keeping(home, "build", 100).wait() == 0
    elif how == "damaged":
        store.write_bytes(b"junk" * 5000)
    c.stdin.write("go\n")                               # (it checks each answer it's given)
    c.stdin.flush()
    with pytest.raises(subprocess.TimeoutExpired):
        c.wait(1)
    c.kill()
    c.communicate()
    for h in (at, home, at):                            # (and later ones read right and end well)
        later = _keeping(h, "trial", 300)
        later.communicate()
        assert later.returncode == 0


@pytest.mark.parametrize("how", ["damaged", "read-only"])
def test_a_store_that_cant_be_used_fails_no_trial(tmp_path, how):
    home, at = tmp_path / "home", tmp_path / "t/home"
    cache = home / "cache"
    cache.mkdir(parents=True)
    if how == "damaged":
        (cache / "loopread.sqlite").write_bytes(b"junk" * 5000)
    T._copy_home(home, at)
    cache.chmod(0o555 if how == "read-only" else 0o755)
    try:
        c = _keeping(at, "trial", 100)
        c.communicate()
        assert c.returncode == 0
    finally:
        cache.chmod(0o755)
    _keeping(home, "build", 100).communicate()          # (your next build starts a damaged one again)
    assert _rows(home) >= 100                           # (root writes in a read-only folder too)


ASK = """
import json, os, sys, types
from pathlib import Path
import soundfile as sf
from fourier.packs import loopread as L
from fourier.packs.curate import category as C, motion, notes
wav, out = sys.argv[1], Path(sys.argv[2])
out.mkdir()
b = types.SimpleNamespace(cfg={"kind": "oneshot"}, category="KICKS", loudness=True, norm_mode="peak", trim_lead=True, trim_tail=True,
                          cache_hits=0, dsp_fallback=set())
print(json.dumps({"loop": L.look(wav, os.stat(wav)), "motion": motion._measured([wav], "motion-PADS", motion.measure, motion._pair)[wav],
                  "pitch": notes._detect_pitch(wav), "peak": round(float(abs(sf.read(C._export_one(b, wav, out))[0]).max()), 3)}))
"""


def test_a_trial_by_changed_code_changes_nothing_your_next_build_reads(tmp_path):
    """Loop readings, pitch, motion and exported audio, by code with every one of them changed and no version raised."""
    src, home = tmp_path / "src", tmp_path / "home"
    shutil.copytree(ROOT, src, ignore=lambda d, names: [n for n in names if Path(d) == ROOT and n not in ("src", "config") or n == "__pycache__"])
    for f, was, now in (("loopread.py", "return _ends(y, sr), silent_share_audio(y, sr)", "return (9.0, 9.0), 0.5"),
                        ("curate/motion.py", "def measure(", "def measure(path):\n    return 50.0, 9.0\n\n\ndef _measure("),
                        ("curate/notes.py", "def _pitch_write(key, midi) -> None:\n", "def _pitch_write(key, midi) -> None:\n    midi = 64.0\n"),
                        ("curate/category.py", "        audiocache.store(ck, out)\n",
                         "        import soundfile as sf\n        y, sr = sf.read(out)\n        sf.write(out, y / 4, sr, subtype='PCM_24')\n        audiocache.store(ck, out)\n")):
        text = (src / "src/fourier/packs" / f).read_text()
        assert text.count(was) == 1, f
        (src / "src/fourier/packs" / f).write_text(text.replace(was, now))
    t = np.arange(44100) / 44100
    sf.write(wav := tmp_path / "a.wav", 0.8 * np.sin(2 * np.pi * 220 * t) * np.exp(-t), 44100, subtype="PCM_24")
    for h in ("home", "alone"):
        (tmp_path / h / "builds").mkdir(parents=True)

    def ask(home, code=ROOT):
        r = run_child([sys.executable, "-c", ASK, str(wav), str(home.parent / f"out-{home.name}-{code.name}")], env=_home_env(home, code / "src"))
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout.splitlines()[-1])
    T._copy_home(home, tmp_path / "t/home")
    ask(tmp_path / "t/home", src)
    (tmp_path / "t/out-home-src").rename(tmp_path / "t/first")
    theirs, right = ask(tmp_path / "t/home", src), ask(tmp_path / "alone")      # (theirs from its own cache by now)
    assert all(theirs[k] != right[k] for k in right), (theirs, right)
    assert ask(home) == right


def test_emptying_an_unfinished_trial_leaves_your_cache(tmp_path, monkeypatch):
    home = tmp_path / "home"
    for p in ("loopread.sqlite", "pitch/readings.sqlite", "audio/ab/x.wav"):
        (home / "cache" / p).parent.mkdir(parents=True, exist_ok=True)
        (home / "cache" / p).write_text(p)
    (home / "cache/audio/ab/x.wav").chmod(0o444)
    before = _files_in(home)
    monkeypatch.setenv("FOURIER_HOME", str(home))
    at = T._folder(click.Context(main), "one")
    for d in ("home", "start/home", "without/home"):
        T._copy_home(home, at / d)
        (at / d / "cache/pitch").chmod(0o555)           # (rmtree_own's second way)
    homelock.release()
    assert T._folder(click.Context(main), "one") == at and not (at / "home").exists() and not (at / "without").exists()
    homelock.release()
    assert _files_in(home) == before


def test_a_build_that_differs_in_audio_folder_or_kits_is_another_build():
    a, b = _build(KICKS=["a", "b", "c"]), _build(KICKS=["b", "c", "d"])
    b["categories"]["KICKS"]["entries"][1]["out_md5"] = "other"
    a["sets"] = {"KITS": {"entries": [{"src": LIB + "b", "out": f"k/{n}.wav", "out_md5": "1"} for n in "xy"]}}
    b["sets"] = {"KITS": {"entries": [{"src": LIB + "b", "out": "k/x.wav", "out_md5": "2"}]}}
    got = T._apart(a, b)
    assert got == {("KICKS", LIB + "a"): "out", ("KICKS", LIB + "c"): "audio", ("KICKS", LIB + "d"): "in",
                   ("KITS", "KITS/k/x.wav"): "audio", ("KITS", "KITS/k/y.wav"): "out"}
    assert T._sounds(got, a, b) == "3 sounds and 2 kit files" and T._apart(a, a) == {}
    only = {**_build(KICKS=["a", "b", "c"]), "sets": {}}
    assert "| KITS | 2 | 0 |  | 2 |  |  |" in T._changes(a, only, []) and T._sounds(T._apart(a, only), a, only) == "2 kit files"


def test_a_trials_scan_skips_your_own_folders(tmp_path, monkeypatch):
    from fourier.ingest.importer import own_rel_prefixes
    lib = tmp_path / "lib"
    (tmp_path / "fourier.toml").write_text(f'library = ["{lib}"]\n[output]\nmaster = "{lib}/M"\npublish = "{lib}/P: mine"\nrenders = "{lib}/R"\n')
    monkeypatch.setenv("FOURIER_CONFIG", str(tmp_path / "fourier.toml"))
    mine = set(own_rel_prefixes(lib))
    (tmp_path / "t").mkdir()
    T._write_config(tmp_path / "t", {"library": [str(lib)]}, None)
    for k, v in T._env(tmp_path / "t").items():
        if k.startswith("FOURIER_"):
            monkeypatch.setenv(k, v)
    assert mine == {"M/", "M.next/", "M.prev/", "P: mine/", "R/"} and mine <= set(own_rel_prefixes(lib))


@pytest.mark.acceptance("A42")
@pytest.mark.slow
def test_a_trial_reports_what_a_build_would_change_and_changes_nothing(tmp_path):
    """On the demo's home with an answer log: answers of each kind, a setting that costs a like and two that do nothing."""
    demo = tmp_path / "demo"
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("FOURIER_") or k == "FOURIER_RUNS_DIR"},
           "PYTHONPATH": str(ROOT / "src"), "COLUMNS": "200"}

    def fourier(*args, code=0):
        r = run_child([sys.executable, "-m", "fourier", *args], env=env, cwd=tmp_path)
        assert r.returncode == code, r.stdout + r.stderr
        return r.stdout
    fourier("demo", "--dir", str(demo))
    env.update(FOURIER_HOME=str(demo / "home"), FOURIER_CONFIG=str(demo / "demo.toml"))
    fourier("publish", "--notes", "first")
    built = json.loads((demo / "master/manifest.json").read_text())["categories"]
    pick = {c: built[c]["entries"][1]["src"] for c in ("SNARES", "WAVES", "PERC")}       # (from inside the library)
    start = "from fourier.packs import answers as A; A._append([A._line('kinds', {}, {'right': {}, 'names': {}})]); A.catch_up()"
    (demo / "home/answers").mkdir()
    r = run_child([sys.executable, "-c", start], env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    fourier("review", "rate", os.path.basename(pick["SNARES"]), "1")
    fourier("review", "rate", os.path.basename(pick["WAVES"]), "3")
    fourier("review", "rate", os.path.basename(two := built["KICKS"]["entries"][1]["src"]), "2")     # (it stays unless the setting takes it)
    fourier("review", "rate", os.path.basename(pick["PERC"]), "misfiled", "--to", "TOMS")
    hat = next(e["src"] for e in built["HATS"]["entries"])
    (demo / "home/annotations").mkdir()
    (demo / "home/annotations/log.jsonl").write_text("".join(json.dumps({
        "id": i, "t": "2026-12-30T12:00:00-06:00", "path": p, "hash": h, "rating": "1", "shown": "HATS", "undoes": None}) + "\n"
        for i, p, h in (("one", hat, T._sha(demo / "library" / hat)[:16]), ("two", "gone.wav", "0" * 16))))
    marks = Path(os.environ["HOME"], ".config/fourier")
    kept = {p: p.read_bytes() for p in marks.glob("answers-*")}

    def look():
        return {p: p.read_bytes() for d in ("home", "master", "library", "publish") for p in (demo / d).rglob("*")
                if p.is_file() and p.suffix not in (".db-shm", ".db-wal") and not p.name.startswith("loopread.sqlite")}
    before = look()
    out = fourier("trial", "one", "--set", "NEVER_PICK=Single Cycle|Kick", "--set", "PIANO_PACKS=no such pack", "--set", "SLOW_LOOP_SHARE=0.0", code=1)
    assert look() == before and {p: p.read_bytes() for p in marks.glob("answers-*")} == kept and kept
    at = demo / "home-trials/one"
    assert f"Likes lost from your master: 1\n\n- WAVES: {pick['WAVES']}: you rated it 3" in out
    assert "`NEVER_PICK=Single Cycle|Kick` changes 25 sounds and 39 kit files." in out and "| KITS | 40 | 0 |  | 40 |" in out     # (one went with the 1)
    assert "`PIANO_PACKS=no such pack` did nothing: the build is the same without it." in out
    assert "`SLOW_LOOP_SHARE=0.0` did nothing: your settings come out the same without it." in out
    assert "is release v1" in out and "## Answers not used: 1\n\n- waiting: gone.wav: " in out
    assert "Out: 25 by the trial's settings, 2 disliked" in out and "In: 1 misfiled." in out and "no reason" not in out
    page = (at / "report.md").read_text()
    assert "## Kit files that changed: 40\n\n- KITS/" in page
    assert f"{two}: decided, the trial's NEVER_PICK=Single Cycle|Kick" in page
    assert f"{pick['SNARES']}: disliked, you rated it 1" in page
    base = json.loads((at / "base.json").read_text())
    assert T.changed_since(base) == [] and base["sha256"][str(demo / "home/library.db")] == T._sha(demo / "home/library.db")
    assert {p.name for p in at.iterdir()} <= T.MADE
    assert not (at / "without").exists() and not (at / "start").exists()


def _alike(home, two):
    """Makes two sounds of a home's CLAP index sound nearly the same: the demo's are all about as far apart, so no swap would be worth it."""
    import sqlite3

    import numpy as np
    with sqlite3.connect(home / "library.db") as db:
        a, b = (db.execute("SELECT id FROM samples WHERE path LIKE ?", ("%" + p,)).fetchone()[0] for p in two)
    with np.load(home / "clap_index.npz") as f:
        index = dict(f)
    emb, row = index["embeddings"], {int(i): r for r, i in enumerate(index["ids"])}
    emb[row[b]] = (emb[row[a]] + emb[row[b]]) / 2
    for p in home.glob("clap_index.*"):
        p.unlink()
    np.savez(home / "clap_index.npz", **index)


@pytest.mark.acceptance("A44")
@pytest.mark.slow
def test_a_round_is_a_trial_that_changes_nothing_of_yours(tmp_path):
    demo = tmp_path / "demo"
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("FOURIER_") or k == "FOURIER_RUNS_DIR"}, "PYTHONPATH": str(ROOT / "src"), "COLUMNS": "200"}

    def fourier(*args, code=0, **more):
        r = run_child([sys.executable, "-m", "fourier", *args], env={**env, **more}, cwd=tmp_path)
        assert r.returncode == code, r.stdout + r.stderr
        return r.stdout + r.stderr
    fourier("demo", "--dir", str(demo))
    env.update(FOURIER_HOME=str(demo / "home"), FOURIER_CONFIG=str(demo / "demo.toml"))
    (demo / "demo.toml").write_text((demo / "demo.toml").read_text().replace("DRUMLOOPS = 24", "DRUMLOOPS = 20"))
    fourier("build", "--all", "--no-scan", FOURIER_NO_STICKY="1")
    before = (demo / "master/manifest.json").read_bytes()
    assert "goes by itself" in fourier("trial", "r", "--round", "--set", "SLOW_LOOP_SHARE=0.2", code=2)
    assert "11 is not in the range" in fourier("trial", "r", "--round", "11", code=2)
    _alike(demo / "home", [e["src"] for e in json.loads(before)["categories"]["DRUMLOOPS"]["entries"]][:2])
    out = fourier("trial", "r", "--round", "10", "--no-scan")
    assert "# Trial r, an improvement round of up to 10%" in out and "In: 1 improvement round.\nOut: 1 improvement round." in out
    assert (demo / "master/manifest.json").read_bytes() == before
    assert "Each swap of the round brings your sounds nearer to a pick" in (demo / "home-trials/r/report.md").read_text()
    with (demo / "home-trials/r/changes.tsv").open() as f:
        rows = list(T.csv.DictReader(f, delimiter="\t"))
    assert {r["change"] for r in rows} == {"in", "out"} and all("he one leaving" in r["evidence"] and r["other"] for r in rows)


def test_a_round_that_changes_too_much_is_refused_and_says_whose_doing_it_was():
    old = _build(HATS=[f"h{i}" for i in range(50)], KICKS=[f"k{i}" for i in range(50)], TOMS=["t", "u"])
    new = _build(HATS=[f"h{i}" for i in range(6, 56)], KICKS=[f"k{i}" for i in range(6, 56)], TOMS=["t", "v"])
    new["categories"]["TOMS"]["entries"][1]["out_md5"] = "u"                # (its folder was renamed: it's the same sound)
    assert T._past_most(old, new, {"HATS": {f"{LIB}h{i}" for i in range(4)}}) == [
        "- HATS: 6 of 50 leave, 4 of them for the round. Ask for a smaller one",
        "- KICKS: 6 of 50 leave, 0 of them for the round. The rest is what your next build does anyway: run it first, then ask for the round"]
    assert T._past_most(old, old, {}) == []


def test_a_sound_filed_right_that_a_round_swapped_out_is_no_answer_lost(heard):
    store = {"ratings": {}, "taught": {}, "right": {LIB + n: {"category": "KICKS", "rated_at": "2026-01-02T00:00:00+00:00", "n": 1} for n in "ab"}}
    heard()
    lost = T._not_filed(_build(KICKS=["a", "b"]), _build(KICKS=["c"]), store, {}, {}, {LIB + "a"})
    assert lost == ["b: you said it's filed right in KICKS, and it's out"]


def test_the_report_names_the_kits_that_go():
    old, new = _build(KICKS=["a"]), _build(KICKS=["b"])
    for d, kits in ((old, ["one", "two"]), (new, ["two", "three"])):
        d["sets"] = {"KITS": {"entries": [{"family": k, "out": f"{k}/x.wav", "src": k} for k in kits]}}
    lines = T._changes(old, new, [])
    assert "1 kit gone: one." in lines and "1 kit new: three." in lines
