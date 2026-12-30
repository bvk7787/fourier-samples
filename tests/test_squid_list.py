"""A bank set made from your own list of scenes (packs/squid_list.py)."""
import os
import re

import numpy as np
import pytest
import soundfile as sf
import yaml

from fourier.devices import squid_check as C
from fourier.devices import squid_meta as SM
from fourier.packs import render as R
from fourier.packs import squid as Q
from fourier.packs import squid_list as L

from .test_squid_device import _dev, _master

SR = 44100
TEMPLATES = """
layout:
  1: {role: break, choke: 2}
  2: {role: break, choke: 1}
  3: {role: shadow, flags: [cue_random], level: 15}
  4: {role: shots, flags: [cue_random]}
  5: {role: atmos, loop: gate, xfade: 20, decay: 20}
  6: {role: tonal, quant: chromatic}
  7: {role: tonal, quant: chromatic}
  8: {role: tonal, quant: chromatic}
cv:
  1: {to: [1], cue_set: 99}
  7: {to: [6, 7, 8], decay: 60}
Scenes: {set: Mine, list: squid_scenes.yaml, channels: [1, 2, 3, 4, 5, 6, 7, 8]}
"""


def _scene(name="ZORBL", bpm=174):
    return dict(name=name, bpm=bpm,
                breaks=[dict(file="DRUMLOOPS/a/Rollé One.wav", bars=4), dict(file="DRUMLOOPS/a/stomp.wav", bars=2)],
                shots=["VOX/a/hey.wav", "FX/a/boom.wav"], atmos="PADS/a/drift.wav",
                voices=[{"file": "VOX/a/ooh_e3.wav", "as": "voice", "tune": -4},
                        {"file": "PIANO/a/soft.wav", "as": "key"},
                        {"file": "SUB/a/low.wav", "as": "bass", "tune": 12}])


def _tone(hz, seconds, fade=0.0):
    t = np.arange(int(seconds * SR)) / SR
    return .4 * np.sin(2 * np.pi * hz * t) * np.exp(-t * fade)


def _loop(bars, bpm, extra=0):
    n = round(bars * 240 / bpm * SR) + extra
    y, rng = np.zeros(n), np.random.default_rng(1)
    for k in range(int(bars * 8)):
        at = round(k * n / (bars * 8))
        hit = rng.normal(0, .3, 4000) * np.exp(-np.arange(4000) / 700)
        y[at:at + 4000] += hit[:n - at]
    return y


@pytest.fixture
def mine(tmp_path, monkeypatch):
    """A release holding the scenes' files, a templates file with a list, and a render of a
    master that holds none of them."""
    pub = tmp_path / "pub"
    root = pub / "releases" / "v5"
    for name, y in {"DRUMLOOPS/a/Rollé One": _loop(4, 174, 900), "DRUMLOOPS/a/stomp": _loop(2, 172),
                    "VOX/a/hey": _tone(500, .4, 5), "FX/a/boom": _tone(80, 3, 2),
                    "PADS/a/drift": _tone(261.63, 6), "VOX/a/ooh_e3": _tone(329.63, 2.5),
                    "PIANO/a/soft": _tone(261.63, 5, 3), "SUB/a/low": _tone(65.41, 1, 1)}.items():
        f = root / f"{name}.wav"
        f.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(f), np.stack([y, y], 1) if "stomp" in name else y, SR, subtype="PCM_24")
    d = tmp_path / "devices"
    d.mkdir()
    (d / "squid_templates.yaml").write_text(TEMPLATES)
    monkeypatch.setenv("FOURIER_DEVICES", str(d))
    monkeypatch.setattr(L.places, "publish_root", lambda: str(pub))
    master = _master(tmp_path / "master")

    def write(*scenes, **top):
        (d / "squid_scenes.yaml").write_text(yaml.safe_dump(
            dict(dict(release="v5", scenes=list(scenes)), **top), allow_unicode=True))

    def render(out="out"):
        said = []
        got = R.render_master_to_device(master, _dev(), tmp_path / out, log=said.append)
        return tmp_path / out, said, got
    render.write, render.root, render.dir, render.out = write, root, d, tmp_path / "out"
    write(_scene(), _scene("QZV", 170))
    return render


def _chan(out, bank, ch):
    f = next((out / "Set Mine" / f"Bank {bank}" / str(ch)).iterdir())
    return (f.name, *SM.read_wav(f, ch - 1)[:2])


@pytest.mark.acceptance("A35")
def test_a_list_writes_its_banks_in_its_order(mine):
    out, _said, got = mine()
    assert (got["banks"]["sets"], got["banks"]["banks"]) == (1, 2)
    assert [(out / "Set Mine" / f"Bank {n}" / "info.txt").read_text() for n in (1, 2)] == ["174 ZORB", "170 QZV"]
    assert [_chan(out, 1, c)[0] for c in range(1, 9)] == [
        "B1rolle_one.wav", "B2stomp.wav", "J3rolle_one.wav", "Q4hey.wav", "X5drift.wav",
        "T6ooh_e3.wav", "T7soft.wav", "T8low.wav"]
    assert not [i for i in C.check(out).findings if i.severity == "ERROR"]


def test_breaks_are_stretched_to_the_bar_and_sliced_on_8ths(mine):
    out, _said, _got = mine()
    for bank, bpm in ((1, 174), (2, 170)):
        for ch, bars in ((1, 4), (2, 2)):
            _n, y, s = _chan(out, bank, ch)
            assert len(y) == round(bars * 240 / bpm * SR)
            assert len(s.cue_sets) == 1 + bars * 8 and s.cue_sets[0] == (0, 0, 2 * len(y))
            assert s.choke == {1: 1, 2: 0}[ch]
            assert abs(L.lufs(y / 32768) - L.BREAK_LUFS) < .1
    _n, lead, _s = _chan(out, 1, 1)
    _n, shadow, s = _chan(out, 1, 3)
    assert (lead == shadow).all() and len(s.cue_sets) == 32 and s.level == Q.panel_raw(15)


def _hz(y):
    p = np.abs(np.fft.rfft(y * np.hanning(len(y)), 1 << 19))
    return np.argmax(p) * SR / (1 << 19)


def test_a_held_voice_is_tuned_and_loops_while_its_gate_is_high(mine):
    out, _said, _got = mine()
    _n, y, s = _chan(out, 1, 6)
    cue = s.cue_sets[0]
    assert s.loop_mode == Q.LOOPS.index("gate") and s.xfade == 0 and s.decay == Q.panel_raw(L.HOLD_DECAY)
    assert cue.start == 0 < cue.loop < cue.end == 2 * len(y)
    held = np.tile(y[cue.loop // 2:].astype(float), 4)
    assert abs(12 * np.log2(_hz(held) / 261.63)) < .1               # an E3 tuned down to C
    step = np.abs(np.diff(held))
    n = len(y) - cue.loop // 2
    assert step[n - 2:n + 2].max() <= step.max() * 1.01 and step.max() < 1200     # no click at the seam
    _n, y, s = _chan(out, 1, 7)                                     # a key plays once
    assert s.loop_mode == 0 and len(s.cue_sets) == 1 and len(y) == int(L.ONE_SHOT_S * SR)
    assert abs(12 * np.log2(_hz(_chan(out, 1, 8)[1]) / 130.81)) < .2


def test_an_atmosphere_loops_without_a_seam_and_shots_are_a_cue_set_each(mine):
    out, _said, _got = mine()
    _n, _y, s = _chan(out, 1, 5)
    assert s.loop_mode == Q.LOOPS.index("gate") and s.xfade == 0 and s.decay == Q.panel_raw(20)
    _n, y, s = _chan(out, 1, 4)
    assert len(s.cue_sets) == 2 and s.cue_sets[-1].end == 2 * len(y) and s.channel_flags == SM.CUE_RANDOM


def test_sounds_of_a_kind_sit_at_one_level(mine):
    out, _said, _got = mine()
    for bank in (1, 2):
        at = [L.loud(_chan(out, bank, ch)[1] / 32768, shaped) for ch, shaped in ((6, False), (7, True), (8, True))]
        assert np.allclose(at, [L.GOAL["voice"], L.GOAL["key"], L.GOAL["bass"]], atol=.3)


def test_the_same_list_makes_the_same_banks(mine):
    a, b = mine()[0], mine("again")[0]
    files = sorted(p.relative_to(a) for p in (a / "Set Mine").rglob("*") if p.is_file())
    assert files and all((a / f).read_bytes() == (b / f).read_bytes() for f in files)


@pytest.mark.acceptance("A35")
def test_a_missing_file_stops_the_render_before_it_starts_and_keeps_the_last(mine):
    out = mine()[0]
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*")}
    (mine.root / "FX/a/boom.wav").unlink()
    with pytest.raises(Q.TemplateError, match=r"ZORBL: FX/a/boom\.wav isn't in release v5, and 1 more"):
        mine()
    assert {p: p.stat().st_mtime_ns for p in out.rglob("*")} == before
    mine.write(_scene(), release="v9")
    with pytest.raises(Q.TemplateError, match="there's no release v9"):
        mine()


def _bad(**kw):
    return dict(_scene(), **kw)


@pytest.mark.parametrize("scenes, says", [
    ([_bad(name="lower")], "scene 1: name 'lower'"),
    ([_bad(bpm=True)], "ZORBL: bpm"),
    ([_bad(kit="x")], "ZORBL: unknown kit"),
    ([_bad(breaks=_scene()["breaks"][:1])], "breaks: 2 of them"),
    ([_bad(breaks=[dict(file="a.wav")] * 2)], "bars: how many"),
    ([_bad(shots=[])], "shots: a list"),
    ([_bad(atmos=None)], "atmos: a file"),
    ([_bad(atmos="../v4/PADS/x.wav")], "inside the release"),
    ([_bad(voices=[dict(_scene()["voices"][0], **{"as": "choir"})] * 3)], "as: one of"),
    ([_bad(voices=[dict(_scene()["voices"][0], tune=30)] * 3)], "tune: semitones"),
    ([_scene("ZORBA"), _scene("ZORBL")], "would show '174 ZORB', as ZORBA's does"),
    ([_bad(breaks=[dict(file="DRUMLOOPS/a/stomp.wav", bars=16)] * 2)], "16 bars at 174 BPM"),
])
def test_a_mistake_in_the_list_stops_with_one_line(mine, scenes, says):
    mine.write(*scenes)
    with pytest.raises(Q.TemplateError, match=re.escape(says)) as e:
        mine()
    assert "\n" not in str(e.value)
    assert not mine.out.exists()


def test_a_listed_template_takes_only_what_a_scene_holds(mine):
    f = mine.dir / "squid_templates.yaml"
    for old, new, says in (("list: squid_scenes.yaml", "list: ../x.yaml", "beside this one"),
                           ("list: squid_scenes.yaml", "list: squid_scenes.yaml, banks: 4", "give set, channels, list and cv"),
                           ("5: {role: atmos, loop: gate, xfade: 20, decay: 20}", "5: {role: vox}", "role one of break"),
                           ("list: squid_scenes.yaml", "list: gone.yaml", "gone.yaml")):
        f.write_text(TEMPLATES.replace(old, new))
        with pytest.raises(Q.TemplateError, match=re.escape(says)):
            Q.load_templates()


def test_eighths_leave_room_for_the_whole_loop():
    assert L.eighths(800, 1) == [0, 100, 200, 300, 400, 500, 600, 700]
    assert len(L.eighths(10 ** 6, 8)) == 32 and len(L.eighths(10 ** 6, 7)) == 56


def _put(mine, rel, y):
    sf.write(str(mine.root / rel), y, SR, subtype="FLOAT")


def test_a_long_held_voice_tuned_down_ends_inside_the_channel(mine):
    swell = _tone(329.63, 11) * np.linspace(.05, 1, 11 * SR)        # steadiest at its end
    _put(mine, "VOX/a/ooh_e3.wav", swell)
    out, _said, _got = mine()
    _n, y, s = _chan(out, 1, 6)
    room = Q.max_frames(_dev())
    assert 0 < s.cue_sets[0].loop < s.cue_sets[0].end == 2 * len(y) <= 2 * room
    assert not [f for f in C.check(out).findings if f.severity != "INFO"]


@pytest.mark.parametrize("rel, y, says", [
    ("VOX/a/ooh_e3.wav", _tone(330, .18), "too short to hold"),
    ("VOX/a/hey.wav", np.r_[_tone(500, .1), np.nan], "isn't a number"),
    ("VOX/a/hey.wav", np.zeros(0), "is empty or isn't audio"),
])
def test_a_sound_it_cant_use_is_named_with_its_scene(mine, rel, y, says):
    _put(mine, rel, y)
    with pytest.raises(Q.TemplateError, match=f"ZORBL: {re.escape(rel)}.*{re.escape(says)}"):
        mine()
    assert not mine.out.exists()


def test_a_file_that_isnt_audio_stops_before_the_render(mine):
    (mine.root / "PADS/a/drift.wav").write_bytes(b"not a wav")
    with pytest.raises(Q.TemplateError, match=r"ZORBL: PADS/a/drift\.wav is empty or isn't audio"):
        mine()


def test_a_key_given_twice_and_a_file_that_isnt_utf8_stop(mine):
    f = mine.dir / "squid_scenes.yaml"
    text = f.read_text()
    f.write_text(text + "release: v9\n")
    with pytest.raises(Q.TemplateError, match="release is there twice"):
        mine()
    f.write_bytes(text.encode("latin-1"))
    with pytest.raises(Q.TemplateError, match="UTF-8"):
        mine()


def test_shots_longer_than_a_channel_stop_before_the_render(mine):
    doc = Q.load_templates()[0].listed
    with pytest.raises(Q.TemplateError, match="its shots are 1.9 s, and a channel holds 1 s"):
        L.check(doc, SR)


def test_a_dry_run_checks_the_list_and_counts_its_scenes(mine, tmp_path, monkeypatch):
    from click.testing import CliRunner

    from fourier.cli import main
    run = lambda: CliRunner().invoke(main, ["--db", str(tmp_path / "lib.db"), "render", "squid_salmple", "--from",
                                            str(tmp_path / "master"), "--out", str(tmp_path / "out"), "--dry-run"])
    r = run()
    assert r.exit_code == 0 and "Set Mine: 2 scenes of squid_scenes.yaml" in r.output, r.output
    (mine.root / "FX/a/boom.wav").unlink()
    r = run()
    assert r.exit_code != 0 and "boom" in r.output
    assert not mine.out.exists()


@pytest.mark.parametrize("name", ["squid_templates.yaml", "squid_scenes.yaml"])
@pytest.mark.parametrize("how", ["a link to nothing", "a folder", "no permission", "not UTF-8"])
def test_a_file_of_yours_that_cannot_be_read_stops_the_render(mine, name, how):
    """Taken for no templates at all, a broken link left the sets out of the render, and the
    next `sync --delete` would have taken them off the stick."""
    mine()
    before = {p: p.read_bytes() for p in mine.out.rglob("*") if p.is_file()}
    f = mine.dir / name
    if how == "no permission":
        f.chmod(0)
        if os.access(f, os.R_OK):
            pytest.skip("this user reads everything")
    elif how == "not UTF-8":
        f.write_bytes(b"# caf\xe9\n" + f.read_bytes())
    else:
        f.unlink()
        f.symlink_to(mine.dir / "gone.yaml") if how == "a link to nothing" else f.mkdir()
    with pytest.raises(Q.TemplateError, match=re.escape(str(f))):
        mine()
    assert {p: p.read_bytes() for p in mine.out.rglob("*") if p.is_file()} == before      # the last one stays
    assert Q.where_to_edit() == str(mine.dir / "squid_templates.yaml")


def test_a_channel_the_set_leaves_unused_is_empty_and_flat(mine):
    """Bank N/chan-00N.wav with no numbered folder (the Squid loads it when folder N doesn't
    exist, p.22): no audio and a new channel's busy chunk, as the module's own saves hold one,
    so loading the bank clears that channel."""
    f = mine.dir / "squid_templates.yaml"
    f.write_text(f.read_text().replace("channels: [1, 2, 3, 4, 5, 6, 7, 8]", "channels: [1, 2]"))
    mine.write({k: v for k, v in _scene().items() if k in ("name", "bpm", "breaks")} | dict(voices=[]))
    out, _said, got = mine()
    b = out / "Set Mine" / "Bank 1"
    assert sorted(p.name for p in b.iterdir()) == ["1", "2", *(f"chan-00{c}.wav" for c in range(3, 9)), "info.txt"]
    assert got["banks"]["files"] == 8
    for ch in range(3, 9):
        y, s, _busy = SM.read_wav(b / f"chan-00{ch}.wav", ch - 1)
        assert len(y) == 0 and s == Q.empty_channel(ch) and s.speed == Q.SPEED == 32750


def test_max_mb_counts_the_banks(mine, tmp_path):
    """--max-mb caps the whole image: the banks get what the Pool's files leave, and the bank
    that would pass the cap is left out with every one after it, and a line says so."""
    out, _said, _got = mine()
    size = lambda d, glob: sum(p.stat().st_size for p in d.glob(glob))
    cap = (size(out, "Pool/**/*.wav") + size(out, "Set Mine/Bank 1/**/*.wav") + 1000) / 2**20
    said = []
    got = R.render_master_to_device(tmp_path / "master", _dev(), tmp_path / "cap", max_mb=cap, log=said.append)
    assert got["banks"]["banks"] == 1 and size(tmp_path / "cap", "**/*.wav") <= cap * 2**20
    assert "  WARNING: --max-mb is spent, so the banks from Set Mine/Bank 2 on are left out" in said


def test_an_atmosphere_with_a_loud_click_isnt_clipped():
    x = _tone(200, 4) * .001
    x[60000] = 1
    assert np.abs(L.atmos_audio(x)).max() <= L.PEAK + 1e-9


def test_a_loop_longer_than_a_channel_is_stretched_whole(mine):
    slow = _loop(4, 84)                                             # 11.4 s, and 10.9 s at 88
    _put(mine, "DRUMLOOPS/a/Rollé One.wav", slow)
    mine.write(_scene(bpm=88) | dict(breaks=[dict(file="DRUMLOOPS/a/Rollé One.wav", bars=4)] * 2))
    out, _said, _got = mine()
    _n, y, _s = _chan(out, 1, 1)
    want = L.break_audio(slow, 4, 88)
    assert len(y) == len(want) and np.corrcoef(y, want)[0, 1] > .999


@pytest.mark.parametrize("held, over", [(4, 0), (8, 0), (4, 300), (12, -200)])
def test_a_file_that_holds_more_bars_gives_its_first_ones(mine, held, over):
    """Not all of them in the time of the listed ones, at twice the speed."""
    whole = _loop(held, 172, over)
    whole[len(whole) * 2 // held:] *= .2                            # after the first two bars
    _put(mine, "DRUMLOOPS/a/stomp.wav", whole)
    out, _said, _got = mine()
    _n, y, _s = _chan(out, 1, 2)
    want = L.break_audio(whole[:round(len(whole) * 2 / held)], 2, 174)
    assert len(y) == round(2 * 240 / 174 * SR) and np.corrcoef(y, want)[0, 1] > .999


@pytest.mark.parametrize("held, at, bars", [(4, 140, 1), (8, 140, 1), (1, 140, .25), (4, 120, .25)])
def test_a_longer_file_still_has_to_fit(held, at, bars):
    assert L.times(held * 240 / at * SR, bars, 174) == 0
    with pytest.raises(ValueError, match="doesn't hold"):
        L.break_audio(_loop(held, at), bars, 174)


def test_a_break_that_does_not_hold_its_bars_stops_the_render(mine):
    for bars, says in ((3, "lasts 3.00 bars at 174 BPM, and the list says 2"), (1, "lasts 1.00 bars")):
        _put(mine, "DRUMLOOPS/a/stomp.wav", _loop(bars, 174))
        with pytest.raises(Q.TemplateError, match=re.escape(says)):
            mine()
    assert not mine.out.exists()


@pytest.mark.parametrize("n", [220, 2205, 10585])
def test_smoothing_is_the_mean_around_each_sample(n):
    x = np.random.default_rng(1).random(12000)
    assert np.allclose(L._smooth(x, n), np.convolve(x, np.ones(n) / n, "same"), atol=1e-9)


def test_a_held_voice_never_convolves(monkeypatch):
    """A long np.convolve starts BLAS threads for every sample, which stalled a busy machine."""
    monkeypatch.setattr(L.np, "convolve", lambda *a, **k: pytest.fail("np.convolve"))
    y, start = L.voice_audio(_tone(330, 5), "voice", 0, Q.max_frames(_dev()))
    assert start and np.isfinite(y).all()
