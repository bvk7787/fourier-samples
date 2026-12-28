"""Loops cut out of a longer recording at its silences, which run one hit past their last bar.
Every pack and file here is invented."""
import re
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from fourier.metadata import resolve
from fourier.packs import extra_hit, tempo
from fourier.packs.curate import category, gate

from .test_curate import _row
from .test_offered_where_they_belong import _break

SR = 44100


def loop(tmp_path, bpm=110, bars=1, more=0.12, name="a.wav", **kw):
    """A break and, `more` seconds of it, the start of its next bar."""
    folder = tmp_path / "Zorbl Split"
    folder.mkdir(exist_ok=True)
    y, _ = sf.read(_break(folder / name, bpm, bars, **kw), dtype="float32")
    sf.write(folder / name, np.concatenate([y, y[:int(more * SR)]]), SR)
    return str(folder / name)


@pytest.fixture
def split(monkeypatch):
    monkeypatch.setattr(extra_hit, "EXTRA_HIT_RE", re.compile("Zorbl Split/"))


@pytest.mark.parametrize("bpm, bars", [(110, 1), (125, 2), (170, 4)])
def test_the_extra_hit_is_found_and_a_whole_loop_kept(tmp_path, bpm, bars):
    length = 240 * bars / bpm
    got, n = extra_hit.loop_cut(loop(tmp_path, bpm, bars))
    assert got == pytest.approx(length, abs=0.003) and n == bars
    got, n = extra_hit.loop_cut(loop(tmp_path, bpm, bars, more=0, name="b.wav"))
    assert got == pytest.approx(length, abs=0.001) and n == bars


def test_no_cut_is_guessed(tmp_path):
    assert extra_hit.loop_cut(loop(tmp_path, hits=(0, 4, 8), name="few.wav")) is None
    assert extra_hit.loop_cut(loop(tmp_path, more=0.4, name="long.wav")) is None        # (most of a beat more: another loop's)
    assert extra_hit.loop_cut(str(tmp_path / "gone.wav")) is None
    odd = loop(tmp_path, more=0, name="odd.wav")
    y, _ = sf.read(odd)
    other = np.sin(np.arange(int(0.12 * SR)) * 0.02) * np.exp(-np.arange(int(0.12 * SR)) / 900)
    sf.write(odd, np.concatenate([y, other]), SR)
    assert extra_hit.loop_cut(odd) is None                                               # (a hit unlike the first)
    assert extra_hit.loop_cut(loop(tmp_path, 120, 3, more=0, name="three.wav")) is None  # (three bars, not four at 160)
    y, _ = sf.read(loop(tmp_path, 120, 4, more=0, name="four.wav"))
    sf.write(odd, np.concatenate([y, other[:int(0.1 * SR)]]), SR)
    assert extra_hit.loop_cut(odd) is None


def test_a_slice_point_past_the_cut_goes_with_it(tmp_path):
    from fourier.packs.curate import audio

    from .test_pack_rules import marked
    p = marked(tmp_path / "a.wav", [0.0, 0.5, 0.75, 1.25, 1.85], seconds=2.0)
    assert audio._own_cuts(p, 1.8, {"cut_s": 1.8, "rotate_ms": 20.0})["cuts"] == pytest.approx([0.0, 0.48, 0.73, 1.23, 1.78], abs=0.001)


def test_only_a_named_packs_drum_loops_are_judged_so(tmp_path, split):
    path = loop(tmp_path)
    r = _row(id=1, filename="a.wav", path=path, duration_s=sf.info(path).duration, bpm=104.2, tempo_bpm=None)
    got, src = resolve.loop_tempo(r, by_length=True)
    assert got.value == pytest.approx(110, abs=0.2) and src == "cut"
    assert resolve.loop_tempo(r)[0].value == pytest.approx(104.2, abs=0.2)               # (a phrase's stays its analyzer's)
    few = loop(tmp_path, hits=(0, 4, 8), name="few.wav")
    r = _row(id=2, filename="few.wav", path=few, duration_s=sf.info(few).duration, bpm=104.2, tempo_bpm=None)
    assert resolve.loop_tempo(r, by_length=True)[0].value is None                        # no whole bars: left out as no_tempo
    odd = loop(tmp_path, 120, 3, more=0, name="Qzv 120bpm.wav")
    r = _row(id=3, filename="Qzv 120bpm.wav", path=odd, duration_s=6.0, bpm=None, tempo_bpm=None)
    got, src = resolve.loop_tempo(r, by_length=True)
    assert got.value == 120 and src == "name"                                            # (a stated tempo stands)
    long = loop(tmp_path, 120, 4, name="Plim 120bpm.wav")
    r = _row(id=4, filename="Plim 120bpm.wav", path=long, duration_s=8.12, bpm=None, tempo_bpm=None)
    got, src = resolve.loop_tempo(r, by_length=True)
    assert got.value == pytest.approx(120, abs=0.1) and src == "cut"                     # (unless the extra hit moved it)


def test_the_pick_is_cut_to_its_bars(tmp_path, split, monkeypatch):
    monkeypatch.setenv("FOURIER_NO_AUDIO_CACHE", "1")
    path = loop(tmp_path)
    r = _row(id=1, filename="a.wav", path=path, rel_path="Zorbl Split/a.wav", duration_s=sf.info(path).duration, bpm=104.2,
             tempo_bpm=None, ableton_tags=["Drum Loop"])
    d = gate._mkrec(r, "Zorbl Split", "Zorbl Split/a.wav", "DRUMLOOPS", None, {1: 0})
    assert d["cut_s"] == pytest.approx(240 / 110, abs=0.003) and d["bpm"] == pytest.approx(110, abs=0.2)
    b = SimpleNamespace(cfg={"kind": "loop"}, category="DRUMLOOPS", loudness=True, norm_mode="loop", trim_lead=False, trim_tail=False,
                        cache_hits=0, dsp_fallback=set())
    (tmp_path / "out").mkdir()
    out = category._export_one(b, path, tmp_path / "out", cut_s=d["cut_s"])
    assert sf.info(str(out)).duration == pytest.approx(d["cut_s"], abs=0.001) and not b.dsp_fallback
    assert sf.info(path).duration == pytest.approx(240 / 110 + 0.12, abs=0.001)          # the original is as it was
    assert tempo._bar_fit(sf.info(str(out)).duration, d["bpm"])
    whole = loop(tmp_path, more=0, name="b.wav")
    r = _row(id=2, filename="b.wav", path=whole, rel_path="Zorbl Split/b.wav", duration_s=sf.info(whole).duration)
    assert "cut_s" not in gate._mkrec(r, "Zorbl Split", "Zorbl Split/b.wav", "DRUMLOOPS", None, {2: 0})
