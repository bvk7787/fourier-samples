"""paths.pool_prepare (packs/pool_prepare.py): sounds fitted to the Squid in the render, the master as it was."""
import hashlib
import json

import numpy as np
import pytest
import soundfile as sf

from fourier.devices.loader import DeviceProfile, DeviceProfileError
from fourier.devices.squid_check import check
from fourier.packs import pool_prepare as P
from fourier.packs import render as R
from fourier.packs import squid as Q
from fourier.packs.verify import FAIL
from fourier.packs.verify.device import check_render

from .test_squid_device import _dev

SR = 44100
HOW = dict(SUB="tuned", ACOUSTIC="note", BIRDS="clip", PADS="loop", WAVES="table")


def _sine(hz, s, sr=SR):
    return .4 * np.sin(2 * np.pi * hz * np.arange(int(s * sr)) / sr)


@pytest.fixture
def master(tmp_path):
    cats: dict = {}

    def add(cat, fam, name, y, sr=SR, **e):
        f = tmp_path / "master" / cat / fam / f"{name}.wav"
        f.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(f), y, sr, subtype="PCM_24")
        cats.setdefault(cat, dict(entries=[]))["entries"].append(dict(
            dict(family=fam, out=f"{fam}/{name}.wav", src=f"Acme/{cat}/{name}.wav", labels=[],
                 out_md5=hashlib.md5(f.read_bytes()).hexdigest()), **e))
    add("SUB", "low", "Qzv_C1", _sine(32.7, 1), retune=0.0)
    add("SUB", "low", "Zorbl", _sine(41, 1), retune=None)
    add("SUB", "low", "Qzv_Line", _sine(41, 1), retune=1.0, loop_row=True)
    add("ACOUSTIC", "bowed", "Qzv_D4", _sine(293.66, 2))
    add("ACOUSTIC", "bowed", "Qzv_E4", _sine(261.63, 2))                  # the name is wrong: left as it is
    add("ACOUSTIC", "bowed", "Zorbl_Long", _sine(261.63, 12))
    add("ACOUSTIC", "bowed", "Zorbl_Hiss", np.random.default_rng(0).normal(0, .1, SR))
    calls = np.zeros(20 * SR)
    calls[14 * SR:16 * SR] = _sine(3000, 2)
    add("BIRDS", "chirpy", "Zorbl_Wren", calls)
    add("BIRDS", "chirpy", "Zorbl_Rook", np.concatenate([np.zeros(6 * SR), _sine(900, 14)]))
    add("BIRDS", "chirpy", "Zorbl_Empty", np.zeros(20 * SR))
    chirps = np.zeros(30 * SR)
    for k in range(15):
        chirps[k * 2 * SR:k * 2 * SR + SR // 20] = _sine(3000, .05)
    add("BIRDS", "chirpy", "Zorbl_Sparse", chirps + 1e-5)
    add("ACOUSTIC", "bowed", "Qzv_Loop_D4", _sine(293.66, 4), loop_row=True)          # a loop keeps its speed
    add("ACOUSTIC", "bowed", "Qzv_Slow_D4", _sine(293.66, 9.9))                         # past 11 s once tuned down
    add("ACOUSTIC", "bowed", "Qzv_Amin", _sine(329.63, 2))                              # its fifth: the name stands
    add("ACOUSTIC", "bowed", "Zorbl_Amin", _sine(311.13, 2))                            # no note of the chord
    add("ACOUSTIC", "bowed", "Zorbl_Judged_D4", _sine(293.66, 2), pitch_conflict=61.0)
    t = np.arange(20 * SR) / SR
    add("PADS", "held", "Zorbl_G2", _sine(98, 20) * np.exp(-t / 10))          # 5.6 dB before tuning, more after
    add("PADS", "held", "Zorbl_Short", _sine(130.81, .3))
    add("PADS", "held", "Zorbl_[Amin]", _sine(110, 20) * (.7 + .2 * np.sin(2 * np.pi * t / 7)))
    add("PADS", "held", "Zorbl_Decay", _sine(130.81, 20) * np.exp(-t / 3))
    for i in range(3):
        n = np.arange(2048) / 2048
        add("WAVES", "wave", f"Zorbl_{i}", .5 * np.sin(2 * np.pi * n) + .1 * i * np.sin(6 * np.pi * n),
            src=f"Acme/Glass Table/Zorbl_{i}.wav")
    (tmp_path / "master/manifest.json").write_text(json.dumps(dict(categories=cats)))
    return tmp_path / "master"


@pytest.fixture
def pool(master, tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "load_templates", lambda *_: [])
    d = _dev()
    d.pool_prepare = HOW
    before = {p: p.read_bytes() for p in master.rglob("*") if p.is_file()}
    lines: list[str] = []
    R.render_master_to_device(master, d, tmp_path / "out", log=lines.append)
    assert {p: p.read_bytes() for p in master.rglob("*") if p.is_file()} == before
    assert not [x for x in check_render(master, tmp_path / "out", d) if x.level == FAIL]
    assert not check(tmp_path / "out").count("ERROR")
    got = {p.name: sf.read(str(p)) for p in (tmp_path / "out/Pool").rglob("*.wav")}
    assert all(sr == SR and x.ndim == 1 and len(x) <= 11 * SR for x, sr in got.values())
    return {k: x for k, (x, _sr) in got.items()}, lines, tmp_path / "out"


def _hz(x):
    f = np.abs(np.fft.rfft(x * np.hanning(len(x)), 4 * len(x)))
    return np.argmax(f) * SR / (4 * len(x))


def test_only_what_fits_goes_in_tuned_and_named_for_its_note(pool):
    got, lines, _out = pool
    assert set(got) == {"qzv_c1.wav", "qzv_c4.wav", "qzv_e4.wav", "zorbl_hiss.wav", "zorbl_wren.wav", "zorbl_rook.wav",
                        "zorbl_sparse.wav", "zorbl_[cmin].wav", "glass_table.wav", "qzv_loop_d4.wav", "qzv_slow_d4.wav", "qzv_cmin.wav",
                        "zorbl_amin.wav", "zorbl_judged_d4.wav"}
    for name, hz in (("qzv_loop_d4", 293.66), ("qzv_slow_d4", 293.66), ("zorbl_amin", 311.13), ("zorbl_judged_d4", 293.66),
                     ("qzv_cmin", 392.0)):
        assert abs(_hz(got[f"{name}.wav"]) - hz) < .5, name
    assert abs(_hz(got["qzv_c4.wav"]) - 261.63) < .5 and abs(_hz(got["qzv_e4.wav"]) - 261.63) < .5
    assert abs(_hz(got["zorbl_[cmin].wav"]) - 130.81) < .5
    for says in ("SUB: 2 not in the Pool on their own (no known note)", "ACOUSTIC: 1 not in the Pool on their own (over 11 s)",
                 "BIRDS: 1 not in the Pool on their own (mostly silence)", "PADS: 2 not in the Pool on their own (decays",
                 "too short to loop"):
        assert any(says in x for x in lines), says


def test_a_clip_is_mostly_sound_and_fades(pool):
    got = pool[0]
    for name, s in (("zorbl_wren.wav", 4), ("zorbl_rook.wav", 11), ("zorbl_sparse.wav", .5)):
        x = got[name]
        lev = P._frames(x, SR, .25)
        assert len(x) == s * SR and (lev > -30).mean() >= .5 and max(abs(x[0]), abs(x[-1])) < .01


def test_a_loop_has_no_click_and_no_step(pool):
    x = pool[0]["zorbl_[cmin].wav"]
    two = np.concatenate([x, x])
    kink, at = np.abs(np.diff(two, 2)), len(x)
    assert len(x) > 10 * SR and kink[at - 5:at + 5].max() < 1.5 * np.percentile(kink, 99.9)
    lev = P._frames(two[at - 3 * SR:at + SR], SR, .1)
    assert np.abs(np.diff(lev)).max() < 1


def test_a_table_is_64_cycles_at_c_with_a_marker_each(pool):
    from fourier.packs.curate.audio import _cue_points
    x, out = pool[0]["glass_table.wav"], pool[2]
    assert len(x) == 64 * Q.CYCLE and _cue_points(next(out.rglob("glass_table.wav")))[0] == [i * Q.CYCLE for i in range(64)]
    assert abs(_hz(np.tile(x[:Q.CYCLE], 200)) - 130.86) < .1


def test_a_loop_holds_its_level_however_alike_its_ends_are():
    rng = np.random.default_rng(1)
    for y in (.2 * rng.standard_normal(20 * SR), _sine(110, 20)):
        z, share = P.loop(y, SR, 11.0)
        lev = P._frames(np.concatenate([z, z])[len(z) - 3 * SR:len(z) + SR], SR, .25)
        assert share == 1 and lev.max() - lev.min() < .6


def test_two_readings_make_a_note_when_the_name_has_none(master, monkeypatch):
    from fourier.packs.curate import notes as N
    f = master / "ACOUSTIC/bowed/Qzv_D4.wav"
    monkeypatch.setattr(N, "_detect_pitch", lambda *_: 62.0)
    monkeypatch.setattr(N, "_second_reading", lambda *_: 62.1)
    assert P.known_shift(f, "Plain.wav") == (-2.0, 62.0)
    monkeypatch.setattr(N, "_second_reading", lambda *_: 65.0)
    assert P.known_shift(f, "Plain.wav") is None


def test_a_change_to_a_sound_or_the_code_makes_the_file_again(master, monkeypatch):
    d = _dev()
    d.pool_prepare = HOW
    one = P.plan(master, d)
    f = master / "manifest.json"
    man = json.loads(f.read_text())
    man["categories"]["WAVES"]["entries"][1]["out_md5"] = "changed"
    f.write_text(json.dumps(man) + " ")
    two, w, b = P.plan(master, d), "WAVES/wave/Zorbl_0.wav", "BIRDS/chirpy/Zorbl_Wren.wav"
    assert one.how[w] != two.how[w] and one.how[b] == two.how[b]
    monkeypatch.setattr(P, "_code", lambda: "new")
    P._PLANS.clear()
    assert P.plan(master, d).how[b] != two.how[b]


def test_the_family_cap_picks_from_what_goes_in(master, tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "load_templates", lambda *_: [])
    d = _dev()
    d.pool_prepare, d.pool_family_max = HOW, {"default": 1}
    R.render_master_to_device(master, d, tmp_path / "out", log=lambda *_: None)
    assert [p.name for p in (tmp_path / "out").rglob("*_SUB/*/*.wav")] == ["qzv_c1.wav"]


def test_a_file_it_cannot_read_is_one_failed_line(master, tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "load_templates", lambda *_: [])
    d = _dev()
    d.pool_prepare = HOW
    (master / "PADS/held/Zorbl_[Amin].wav").write_bytes(b"junk")
    lines: list[str] = []
    try:
        R.render_master_to_device(master, d, tmp_path / "out", log=lines.append)
    except RuntimeError:                # what a render does with a file that fails
        pass
    assert sum("FAILED" in x for x in lines) == 1


def test_a_profile_says_what_it_cannot_do(master, tmp_path):
    import yaml

    from fourier.paths import config_dir
    doc = yaml.safe_load((config_dir() / "devices/squid_salmple.yaml").read_text())
    for bad, says in ((dict(PADS="stretch"), "must map categories"), (dict(PADS="table"), "only from WAVES"),
                      (dict(BIRDS="clip"), "names BIRDS")):
        doc["paths"]["pool_prepare"] = dict(value=bad, status="convention")
        with pytest.raises(DeviceProfileError, match=says):
            DeviceProfile.from_dict(doc)
    d = _dev()
    d.pool_prepare = HOW
    with pytest.raises(Q.TemplateError, match="PADS, WAVES"):          # the package's own bank sets draw on them
        R.render_master_to_device(master, d, tmp_path / "out", log=lambda *_: None)
