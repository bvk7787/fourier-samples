"""Processed-audio cache (packs/audiocache.py)."""
import os
import time

import pytest

from fourier.packs import audiocache as A


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))       # the cache: <home>/cache/audio
    monkeypatch.delenv("FOURIER_NO_AUDIO_CACHE", raising=False)


def test_key_depends_on_args_and_source(tmp_path):
    src = tmp_path / "a.wav"
    src.write_bytes(b"1234")
    k1 = A.key(str(src), kind="oneshot", mono=False)
    assert k1 == A.key(str(src), kind="oneshot", mono=False)
    assert k1 != A.key(str(src), kind="oneshot", mono=True)
    os.utime(src, ns=(1, 1))
    assert k1 != A.key(str(src), kind="oneshot", mono=False)
    assert A.key(str(tmp_path / "missing.wav")) is None


def test_fingerprint_is_stable_and_nonempty():
    assert A.dsp_fingerprint() == A.dsp_fingerprint()
    assert len(A.dsp_fingerprint()) == 16


def test_store_then_hit_links(tmp_path):
    src = tmp_path / "a.wav"; src.write_bytes(b"x")
    k = A.key(str(src), kind="oneshot")
    out1 = tmp_path / "b1" / "a.wav"; out1.parent.mkdir(); out1.write_bytes(b"processed")
    assert A.lookup(k, tmp_path / "nowhere.wav") is None
    A.store(k, out1)
    out2 = tmp_path / "b2" / "a.wav"; out2.parent.mkdir()
    assert A.lookup(k, out2) == "hit"
    assert out2.read_bytes() == b"processed"


def test_an_entry_another_process_prunes_as_its_read_is_processed_again(tmp_path, monkeypatch):
    src = tmp_path / "a.wav"; src.write_bytes(b"x")
    k = A.key(str(src), kind="oneshot")
    A.store(k, src)
    monkeypatch.setattr(A.os, "chmod", lambda p, mode: os.unlink(p))
    assert A.lookup(k, tmp_path / "out.wav") is None and not (tmp_path / "out.wav").exists()


def test_a_cached_file_and_the_master_files_linked_to_it_are_read_only(tmp_path):
    """They share their audio: an edit saved into a master file in place would change the
    cache, and every later build would reuse it."""
    import stat
    mode = lambda p: stat.S_IMODE(os.stat(p).st_mode)
    src = tmp_path / "a.wav"; src.write_bytes(b"x")
    k = A.key(str(src), kind="oneshot")
    out1 = tmp_path / "b1" / "a.wav"; out1.parent.mkdir(); out1.write_bytes(b"processed")
    A.store(k, out1)
    cached = A._path(k).with_suffix(".wav")
    assert mode(cached) == mode(out1) == 0o444
    out2 = tmp_path / "b2" / "a.wav"; out2.parent.mkdir()
    os.chmod(cached, 0o644)                      # as an older version stored it
    assert A.lookup(k, out2) == "hit"
    assert mode(cached) == mode(out2) == 0o444


def test_the_passes_over_a_master_file_leave_the_cache_alone(tmp_path):
    """A pass that changes a master file (leveling here) writes a new one in its place: the
    cached audio stays as it was."""
    import numpy as np
    import soundfile as sf
    from fourier.packs.curate.audio import _level_folder
    kroot, entries = tmp_path / "PADS", []
    for i, amp in enumerate((0.05, 0.3, 0.3, 0.3)):            # the first 15 dB under the rest
        p = kroot / "fam" / f"p{i}.wav"; p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p), amp * np.sin(np.arange(44100) / 20.0), 44100, subtype="PCM_16")
        A.store(A.key(str(p), n=i), p)
        entries.append({"out": f"fam/p{i}.wav"})
    cached = A._path(A.key(str(kroot / "fam" / "p0.wav"), n=0)).with_suffix(".wav")
    before = cached.read_bytes()
    assert _level_folder(kroot, entries) >= 1
    assert cached.read_bytes() == before and not os.path.samefile(cached, kroot / "fam" / "p0.wav")


def test_quiet_verdict_cached(tmp_path):
    src = tmp_path / "q.wav"; src.write_bytes(b"x")
    k = A.key(str(src), kind="oneshot")
    A.store(k, None)
    assert A.lookup(k, tmp_path / "o.wav") == "quiet"
    assert not (tmp_path / "o.wav").exists()


def test_disabled(tmp_path, monkeypatch):
    src = tmp_path / "a.wav"; src.write_bytes(b"x")
    k = A.key(str(src))
    out = tmp_path / "o.wav"; out.write_bytes(b"p")
    A.store(k, out)
    monkeypatch.setenv("FOURIER_NO_AUDIO_CACHE", "1")
    assert A.lookup(k, tmp_path / "o2.wav") is None


def test_prune_keeps_linked_and_recent(tmp_path):
    src = tmp_path / "a.wav"; src.write_bytes(b"x")
    ka, kb = A.key(str(src), n=1), A.key(str(src), n=2)
    a = tmp_path / "a_out.wav"; a.write_bytes(b"a")
    b = tmp_path / "b_out.wav"; b.write_bytes(b"b")
    A.store(ka, a); A.store(kb, b)
    b.unlink()                                   # no master links kb any more
    old = time.time() - 30 * 86400
    for k in (ka, kb):
        p = A._path(k).with_suffix(".wav")
        os.utime(p, (old, old))
    assert A.prune(log=lambda *x: None) == 1
    assert A._path(ka).with_suffix(".wav").exists()
    assert not A._path(kb).with_suffix(".wav").exists()


def test_fingerprint_sees_default_arguments(monkeypatch):
    from fourier.packs.curate import audio
    A._FP = None
    a = A.dsp_fingerprint()
    old = audio._end_fade.__defaults__
    monkeypatch.setattr(audio._end_fade, "__defaults__", tuple(x + 1 if isinstance(x, (int, float)) else x for x in old))
    A._FP = None
    assert A.dsp_fingerprint() != a
    monkeypatch.setattr(audio._end_fade, "__defaults__", old)
    A._FP = None


def test_dsp_fingerprint_sees_every_constant_the_dsp_reads():
    """The fingerprint hashes the DSP code and the plain constants it names (not the whole
    config); a set, list, regex or nested dict it reads would change output unseen."""
    import inspect
    import types
    from fourier.packs import audiocache as A
    from fourier.packs.curate import audio
    seen, parts, bad = set(), [], []
    for f in (audio._process_audio, audio._clamp_rms, audio._rms_db):
        A._reach(f, audio, seen, parts)
    for fn in seen:
        mod = inspect.getmodule(fn) or audio
        stack, names = [fn.__code__], set()
        while stack:
            co = stack.pop()
            names |= set(co.co_names)
            stack += [c for c in co.co_consts if isinstance(c, types.CodeType)]
        for n in names:
            v = getattr(mod, n, None)
            if isinstance(v, (set, list)) or hasattr(v, "pattern") or (
                    isinstance(v, dict) and not all(isinstance(x, (int, float, str, type(None))) for x in v.values())):
                bad.append((fn.__name__, n))
    assert not bad, bad
