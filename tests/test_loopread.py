"""packs/loopread.py keeps what a build reads from its loops. A kept answer that is wrong looks like any other, so
these try to make it give one: files edited or swapped, code edited, workers racing or killed, a damaged store."""
import ast
import importlib
import os
import random
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import fourier
from fourier import platforms
from fourier.packs import loopread as L, sets, tempo
from fourier.packs.curate import audio

SR = 44100
SRC = Path(fourier.__file__).parents[1]


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FOURIER_NO_AUDIO_CACHE", raising=False)
    L._ask.cache_clear()
    L._code.cache_clear()
    yield tmp_path / "home/cache/loopread.sqlite"
    _close()
    L._ask.cache_clear()
    L._code.cache_clear()


def _close():
    for c in L._DB.values():
        if c:
            c.close()
    L._DB.clear()


def _loop(path, lead=0.0):
    """Two bars of eighths at 120 BPM (4 seconds), all `lead` seconds late."""
    y = np.zeros(SR * 4)
    hit = np.arange(SR // 10)
    for k in range(16):
        at = int(SR * (lead + k / 4))
        n = min(len(hit), len(y) - at)
        y[at:at + n] += 0.6 * np.exp(-hit[:n] / (SR * 0.03)) * np.sin(hit[:n] * 0.3)
    sf.write(str(path), y, SR, subtype="PCM_24")
    return path


def _kept(p):
    """What the build is told of a loop, as a new process would ask."""
    L._ask.cache_clear()
    return tempo._quiet_ends(str(p)), tempo._silent_share(str(p)), tempo._low_share(str(p)), tempo._length_tempo(str(p))


def _read(p):
    return *L._silence(str(p)), L._length_tempo(str(p))


def _slices(p):
    return audio._rotate_and_slice(p, 120, "L.wav")


def _same_time(*paths):
    for p in paths:
        os.utime(p, ns=(10**18, 10**18))


def _child(code, *args, **env):
    return subprocess.Popen([sys.executable, "-c", code, *map(str, args)], stdout=subprocess.PIPE, text=True,
                            env={**os.environ, "PYTHONPATH": str(SRC), **env})


def test_it_imports_nothing_that_could_change_an_answer():
    """Its answers are keyed by its own bytes, so it may reach no other fourier code."""
    for n in ast.walk(ast.parse(Path(L.__file__).read_text())):
        assert not isinstance(n, ast.ImportFrom) or not n.level or n.module == "paths", ast.dump(n)
        assert not isinstance(n, ast.ImportFrom | ast.Import) or not any(
            x.startswith("fourier") for x in [getattr(n, "module", None) or "", *(a.name for a in n.names)])


def test_a_kept_answer_is_used(tmp_path, monkeypatch):
    p = _loop(tmp_path / "a.wav", lead=0.03)
    y, _ = sf.read(p)
    want, onsets = _kept(p), sets._onsets(y, SR)
    assert want[0][0] == pytest.approx(0.03, abs=0.001) and want[2] == 120 and len(onsets) == 16
    for reader in ("_silence", "_length_tempo", "_onsets"):
        monkeypatch.setattr(L, reader, None)
    assert _kept(p) == want and np.array_equal(sets._onsets(y, SR), onsets)


def test_a_file_edited_in_place_is_read_again(tmp_path):
    p = _loop(tmp_path / "a.wav")
    st = os.stat(p)
    was = _kept(p)
    _loop(p, lead=0.05)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(p).st_size == st.st_size and _kept(p) == _read(p) != was


def test_two_files_that_swap_names_are_read_again(tmp_path):
    a, b = _loop(tmp_path / "a.wav"), _loop(tmp_path / "b.wav", lead=0.05)
    _same_time(a, b)
    was = _kept(a), _kept(b)
    os.rename(a, tmp_path / "t")
    os.rename(b, a)
    os.rename(tmp_path / "t", b)
    assert (_kept(a), _kept(b)) == (_read(a), _read(b)) == was[::-1]


def test_files_with_the_same_first_8_kb_are_told_apart(tmp_path):
    a, b = _loop(tmp_path / "a.wav"), tmp_path / "b.wav"
    y, _ = sf.read(a)
    y[SR:SR * 3] = 0
    sf.write(b, y, SR, subtype="PCM_24")
    _same_time(a, b)
    assert _kept(a) == _read(a) != _read(b) == _kept(b)


def test_an_edit_to_the_code_or_a_new_library_version_reads_again(monkeypatch):
    was = L._code()
    for m in ("numpy", "scipy", "librosa", "numba", "soundfile"):
        with monkeypatch.context() as mp:
            mp.setattr(importlib.import_module(m), "__version__", "9")
            L._code.cache_clear()
            assert L._code() != was, m
    monkeypatch.setattr(L, "_SOURCE", L._SOURCE + b"#")
    L._code.cache_clear()
    assert L._code() != was


def test_code_edited_during_a_build_keys_what_the_build_runs(tmp_path):
    src = tmp_path / "src"
    shutil.copytree(SRC, src, ignore=shutil.ignore_patterns("__pycache__"))
    f = src / "fourier/packs/loopread.py"
    code = ("import sys\nfrom fourier.packs import loopread as L\nprint('up', flush=True)\nsys.stdin.readline()\n"
            "print(L._code(), L.LOOP_QUIET_DB)")
    env = {**os.environ, "PYTHONPATH": str(src), "PYTHONDONTWRITEBYTECODE": "1"}

    def start():
        c = subprocess.Popen([sys.executable, "-c", code], env=env, text=True, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE)
        assert c.stdout.readline() == "up\n"
        return c
    old = start()
    f.write_text(f.read_text().replace("LOOP_QUIET_DB = -60.0", "LOOP_QUIET_DB = -30.0"))
    (old_key, old_db), (new_key, new_db) = (c.communicate("go\n")[0].split() for c in (old, start()))
    assert (old_db, new_db) == ("-60.0", "-30.0") and old_key != new_key


RACE = """
import os, sys, time
from fourier.packs import loopread as L
gone = os.unlink
os.unlink = lambda p: (time.sleep(int(sys.argv[1]) / 50), gone(p))     # workers that meet a damaged store overlap
L._code()
while time.time() < float(sys.argv[2]):
    pass
wrong = sum(L._kept((who, i), lambda: [who, i, "x" * 900]) != [who, i, "x" * 900]
            for i in range(800) for who in ("all", sys.argv[1]))
print(wrong, L._open() is not None)
"""


def test_eight_workers_open_a_new_store_together(tmp_path):
    for r in range(2):
        home = tmp_path / f"h{r}"
        t = time.time() + 3
        got = [c.communicate()[0].split() for c in [_child(RACE, i, t, FOURIER_HOME=str(home)) for i in range(8)]]
        assert got == [["0", "True"]] * 8
        with sqlite3.connect(home / "cache/loopread.sqlite") as c:
            assert c.execute("SELECT count(*) FROM kept").fetchone()[0] == 800 * 9


def test_eight_workers_find_a_damaged_store_together(tmp_path):
    """One deletes it while others have it open, and SQLite can then give one key's row for another's."""
    for r in range(2):
        home = tmp_path / f"h{r}"
        (home / "cache").mkdir(parents=True)
        (home / "cache/loopread.sqlite").write_bytes(b"junk" * 5000)
        t = time.time() + 3
        got = [c.communicate()[0].split() for c in [_child(RACE, i, t, FOURIER_HOME=str(home)) for i in range(8)]]
        later = _child(RACE, 0, 0, FOURIER_HOME=str(home)).communicate()[0].split()
        assert [g[0] for g in [*got, later]] == ["0"] * 9


def test_another_loops_answer_is_not_taken(tmp_path):
    a, b = _loop(tmp_path / "a.wav"), _loop(tmp_path / "b.wav", lead=0.05)
    want = _kept(a), _kept(b)
    c = L._open()
    rows = dict(c.execute("SELECT key, answer FROM kept"))
    for k, other in zip(rows, reversed(rows.values()), strict=True):
        c.execute("UPDATE kept SET answer = ? WHERE key = ?", (other, k))
    assert (_kept(a), _kept(b)) == want


@pytest.mark.parametrize("bad", [np.nan, np.inf, None])
def test_a_loop_with_no_sound_to_measure_counts_as_silent(tmp_path, bad):
    """Not as one without silence, which a build would take: too quiet to hear, or not all numbers."""
    p, y = tmp_path / "a.wav", np.full(SR * 4, 1e-5)
    if bad is not None:
        y = np.sin(np.arange(SR * 4) * 0.05)
        y[SR] = bad
    sf.write(p, y, SR, subtype="FLOAT")
    assert _kept(p) == ((0.0, 0.0), 1.0, None)


def test_a_killed_build_leaves_the_store_whole(store):
    code = ("from fourier.packs import loopread as L\ni = 0\nwhile 1:\n    L._kept(i, lambda: [i])\n"
            "    print(i, flush=True) if i == 50 else 0\n    i += 1")
    for _ in range(2):
        workers = [_child(code) for _ in range(3)]
        for w in workers:
            assert w.stdout.readline() == "50\n"
        time.sleep(random.random() / 2)
        for w in workers:
            w.send_signal(signal.SIGKILL)
        for w in workers:
            w.communicate()
    with sqlite3.connect(store) as c:
        assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert all(L._kept(i, lambda: "new") == [i] for i in range(50))


@pytest.mark.parametrize("how", ["half", "tail", "zeros", "garbage", "empty"])
def test_a_damaged_store_gives_no_wrong_answer(tmp_path, store, how):
    loops = [_loop(tmp_path / f"{i}.wav", lead=i * 0.004) for i in range(5)]
    want = [_kept(p) for p in loops]
    for i in range(3000):
        L._kept(i, lambda: "x" * 80)
    _close()
    b = store.read_bytes()
    half = len(b) // 2
    store.write_bytes({"half": b[:half], "tail": b[:-100], "zeros": b[:8192] + bytes(half) + b[8192 + half:],
                       "garbage": b"junk" * 9999, "empty": b""}[how])
    for _ in range(2):
        assert [_kept(p) for p in loops] == [_read(p) for p in loops] == want
        _close()
    assert L._open() is not None


@pytest.mark.parametrize("answer", ["null", "[0.5]", "7", "[[9.9, 9.9], 0.0]", "NaN", "{}", None, b"7"])
def test_a_damaged_entry_is_read_again(tmp_path, answer):
    p, q = _loop(tmp_path / "a.wav", lead=0.03), tmp_path / "q.wav"
    want = _kept(p)
    shutil.copy(p, q)
    sliced = _slices(q)
    L._open().execute("UPDATE kept SET answer = ?", (answer,))
    assert _kept(p) == want
    L._open().execute("UPDATE kept SET answer = ?", (answer,))
    shutil.copy(p, q)
    assert _slices(q) == sliced


def test_a_file_that_cant_be_read_is_asked_again(tmp_path, monkeypatch):
    p = _loop(tmp_path / "a.wav", lead=0.03)
    nothing = (0.0, 0.0), 0.0, None
    with monkeypatch.context() as mp:
        mp.setattr(platforms, "cloud_only", lambda _: True)
        assert _kept(p) == nothing
    with monkeypatch.context() as mp:
        mp.setattr(sf, "read", lambda *a, **k: 1 / 0)
        assert _kept(p) == nothing
    assert L._open().execute("SELECT count(*) FROM kept").fetchone()[0] == 0
    assert _kept(p) == _read(p) != nothing


def test_kept_onsets_are_the_ones_read():
    rng = np.random.default_rng(0)
    for n in rng.integers(3000, 90000, 20):
        y = rng.standard_normal(n) * np.repeat(rng.uniform(0, 1, 90), 1000)[:n]
        want = L._onsets(y, SR)
        for got in (sets._onsets(y, SR), sets._onsets(y, SR)):
            assert np.array_equal(got, want) and got.dtype == want.dtype
