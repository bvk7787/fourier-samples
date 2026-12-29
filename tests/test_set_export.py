"""`fourier sets export` (packs/set_export.py): frozen sets as folders of stereo, full-length WAVs."""
# ruff: noqa: F811 (fixtures of other test files, asked for by name)
import hashlib
import shutil

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner

from fourier.cli import main
from fourier.guards import UnsafePath
from fourier.packs import frozen as F
from fourier.packs import set_export as E
from fourier.packs import squid_list as L
from fourier.packs import take_rules as R

from .test_frozen_sets import _make, _publish, home, scenes  # noqa: F401 (fixtures)
from .test_samples_ii import SR, rig  # noqa: F401 (rig is a fixture)
from .test_squid_list import _hz, _loop, _tone, mine  # noqa: F401 (mine is a fixture)

STOMP, HEY = "BREAK" "2_stomp", "SHOT" "1_hey"


def _wide(x, side=.5):
    return np.stack([x, side * x], 1)


@pytest.fixture
def wide(scenes):
    """The scenes with stereo files at three rates, all longer than the Squid plays."""
    long = _loop(8, 172)
    for name, y, sr in (("DRUMLOOPS/a/stomp", _wide(long), SR), ("PADS/a/drift", _wide(_tone(261.63, 15)), SR),
                        ("FX/a/boom", _wide(_tone(80, 6, 1)), 96000), ("PIANO/a/soft", _wide(_tone(261.63, 8, 1)), 48000)):
        sf.write(str(scenes.root / f"{name}.wav"), y, sr, subtype="PCM_24")
    _publish(scenes.root.parent)
    assert _make("my-scenes")[0].label == "my-scenes/v1"
    shutil.rmtree(scenes.root.parent)                   # nothing but the set is read
    return scenes


def _out(tmp_path, *args):
    r = CliRunner().invoke(main, ["sets", "export", str(tmp_path / "x"), *args])
    assert r.exit_code == 0, r.output
    return tmp_path / "x" / E.FOLDER


def _read(f):
    x, sr = sf.read(str(f), always_2d=True)
    return x, sr


@pytest.mark.acceptance("A38")
def test_scenes_are_folders_named_by_tempo_with_the_part_first(wide, tmp_path):
    base = _out(tmp_path, "my-scenes/v1")
    assert (base / "versions.txt").read_text() == "my-scenes/v1\n"
    assert sorted(p.name for p in (base / "SCENES").iterdir()) == ["170 QZV", "174 ZORBL"]
    assert sorted(p.name for p in (base / "SCENES/174 ZORBL").iterdir()) == [
        "ATMOS_drift.wav", "BASS_low.wav", "BREAK1_Rollé_One.wav", f"{STOMP}.wav", "KEY_soft.wav",
        f"{HEY}.wav", "SHOT2_boom.wav", "VOICE_ooh_e3.wav"]
    info = {f.name: sf.info(str(f)) for f in (base / "SCENES/174 ZORBL").iterdir()}
    assert {i.subtype for i in info.values()} == {"PCM_24"}
    assert (info["SHOT2_boom.wav"].samplerate, info["KEY_soft.wav"].samplerate) == (96000, 48000)
    assert info["KEY_soft.wav"].channels == 2 and info["VOICE_ooh_e3.wav"].channels == 1
    assert info["ATMOS_drift.wav"].duration > 14.9 and info["KEY_soft.wav"].duration > 7.3


@pytest.mark.acceptance("A38")
def test_a_scene_keeps_its_tempo_tuning_and_balance(wide, tmp_path):
    d = _out(tmp_path, "my-scenes/v1") / "SCENES/174 ZORBL"
    x, sr = _read(d / f"{STOMP}.wav")
    assert len(x) == round(2 * 240 / 174 * sr)          # two of the file's eight bars
    assert abs(1200 * np.log2(_hz(_read(d / "VOICE_ooh_e3.wav")[0][:, 0]) / 261.63)) < 3    # E, 4 down
    assert abs(1200 * np.log2(_hz(_read(d / "BASS_low.wav")[0][:, 0]) / 130.81)) < 3        # an octave up
    lev = {STOMP: L.BREAK_LUFS - L.lufs(x)}
    for name, goal, shaped in ((HEY, "shot", False), ("KEY_soft", "key", True), ("BASS_low", "bass", True)):
        y, sr = _read(d / f"{name}.wav")
        lev[name] = L.GOAL[goal] - L.loud(E._at(y, sr, SR)[:3 * SR], shaped)
    trims = list(lev.values())
    assert max(trims) - min(trims) < .4, lev            # one trim, so one distance from the bank's levels
    peaks = [np.abs(_read(f)[0]).max() for f in d.parent.rglob("*.wav")]
    assert abs(R.db(max(peaks)) - E.PEAK_DB) < .01


def test_a_retuned_sound_keeps_the_name_the_release_gave_it(scenes, tmp_path):
    m = scenes.root / "manifest.json"
    m.write_text(m.read_text().replace("Acme/Raw/soft.wav", "Acme/Raw/soft_Am7.wav"))
    _make("my-scenes")
    assert (_out(tmp_path, "my-scenes/v1") / "SCENES/174 ZORBL/KEY_soft.wav").is_file()


def test_a_device_gets_its_own_rate_and_depth(wide, tmp_path):
    for dev, rate in (("m8_tracker", 44100), ("digitakt_2", 48000)):
        base = _out(tmp_path / dev, "my-scenes/v1", "--for", dev, "--only", "QZV")
        assert [p.name for p in (base / "SCENES").iterdir()] == ["170 QZV"]
        assert {(sf.info(str(f)).samplerate, sf.info(str(f)).subtype) for f in base.rglob("*.wav")} == {(rate, "PCM_16")}
        assert sf.info(str(base / f"SCENES/170 QZV/{STOMP}.wav")).frames == round(2 * 240 / 170 * rate)


def test_one_note_on_three_channels_is_one_file():
    a = {"file": "a", "as": "voice", "tune": -4}
    assert E._voices(dict(voices=[a, dict(a), dict(a, tune=0)])) == [a, dict(a, tune=0)]


@pytest.mark.acceptance("A38")
def test_a_kit_has_every_take_as_the_module_plays_it(rig, tmp_path):
    rig.render()
    _make("my-kits", "samples_ii")
    base = _out(tmp_path, "my-kits/v1") / "KITS"
    folder = next(p for p in rig.out.iterdir() if p.name.startswith("01_"))
    d = base / folder.name[3:]
    names = sorted(p.name for p in d.iterdir())
    assert len(names) == len(list(folder.glob("*.wav"))) and names[0].startswith("HAT1_")
    off = []
    for ch, (piece, role) in enumerate(E.PIECE.items(), 1):
        for n, mine_ in enumerate(sorted(folder.glob(f"{ch}_*.wav")), 1):
            a = sf.read(str(mine_))[0]
            x, sr = _read(next(d.glob(f"{role}{n}_*.wav")))
            b = E._at(x, sr, SR).mean(1)
            m = min(len(a), len(b))
            assert abs(len(a) - len(b)) <= 2 and np.corrcoef(a[:m], b[:m])[0, 1] > .99, (piece, n)
            off.append(R.level(b) - R.level(a))
    assert max(off) - min(off) < .5, off


def test_an_export_replaces_only_an_export(wide, tmp_path):
    base = _out(tmp_path, "my-scenes/v1")
    (base / "SCENES/174 ZORBL/old.wav").write_bytes(b"x")
    assert not (_out(tmp_path, "my-scenes/v1") / "SCENES/174 ZORBL/old.wav").exists()
    (base / "versions.txt").unlink()
    with pytest.raises(F.FrozenError, match="isn't an export of sets"):
        E.export(["my-scenes/v1"], tmp_path / "x", log=lambda *_: None)
    assert (base / "SCENES").is_dir()
    with pytest.raises(F.FrozenError, match="no scene or kit named NOPE"):
        E.export(["my-scenes/v1"], tmp_path / "y", only=["QZV", "NOPE"], log=lambda *_: None)
    assert not list((tmp_path / "y").iterdir())


def test_an_export_that_cannot_be_put_in_place_leaves_the_last_one(wide, tmp_path, monkeypatch):
    base = _out(tmp_path, "my-scenes/v1")
    before = sorted(p.name for p in base.rglob("*"))
    real, calls = E.os.rename, []

    def rename(a, b):
        calls.append(b)
        if len(calls) == 2:
            raise OSError(5, "no")
        real(a, b)
    monkeypatch.setattr(E.os, "rename", rename)
    with pytest.raises(OSError):
        E.export(["my-scenes/v1"], tmp_path / "x", log=lambda *_: None)
    assert sorted(p.name for p in base.rglob("*")) == before and [p.name for p in base.parent.iterdir()] == [E.FOLDER]


def test_an_export_stays_out_of_the_sets_and_never_merges_two(wide, tmp_path, home):
    with pytest.raises(UnsafePath):
        E.export(["my-scenes/v1"], home / "sets/my-scenes/v1", log=lambda *_: None)
    shutil.copytree(home / "sets/my-scenes", home / "sets/other")
    p = home / "sets/other/v1"
    p.joinpath("manifest.json").chmod(0o644)
    p.joinpath("manifest.sha256").chmod(0o644)
    text = p.joinpath("manifest.json").read_text().replace('"name": "my-scenes"', '"name": "other"')
    p.joinpath("manifest.json").write_text(text)
    p.joinpath("manifest.sha256").write_text(hashlib.sha256(text.encode()).hexdigest())
    with pytest.raises(F.FrozenError, match="two of these sets have SCENES/174 ZORBL"):
        E.export(["my-scenes/v1", "other/v1"], tmp_path / "z", log=lambda *_: None)


def test_levels_hold_for_what_loops_and_what_starts_late(scenes, tmp_path):
    late = np.concatenate([np.zeros(int(.2 * SR)), _tone(261.63, 6, .5)])
    swell = _tone(329.63, 8) * np.linspace(.2, 1, int(8 * SR))
    for name, y, sr in (("PIANO/a/soft", _wide(late), SR), ("VOX/a/ooh_e3", _wide(swell), SR),
                        ("PADS/a/drift", _wide(_tone(261.63, 15), -.5), SR)):
        sf.write(str(scenes.root / f"{name}.wav"), y, sr, subtype="PCM_24")
    _publish(scenes.root.parent)
    _make("my-scenes")
    d = _out(tmp_path, "my-scenes/v1") / "SCENES/174 ZORBL"
    got = {n: _read(d / f"{n}.wav") for n in ("ATMOS_drift", "KEY_soft", "VOICE_ooh_e3", STOMP)}
    key = got["KEY_soft"][0]
    assert np.argmax(np.abs(key[:, 0]) > .1 * np.abs(key).max()) < .006 * SR                 # not .2 s of silence
    trim = L.lufs(got[STOMP][0]) - L.BREAK_LUFS
    rms = R.db(np.sqrt((got["ATMOS_drift"][0][:E.ROOM] ** 2).mean()))
    assert abs(rms - L.ATMOS_DB - trim) < .2
    assert abs(L.loud(got["VOICE_ooh_e3"][0], False) - L.GOAL["voice"] - trim) < 1.5
    assert abs(L.loud(key[:3 * SR]) - L.GOAL["key"] - trim) < .3


def test_a_take_at_another_rate_starts_on_its_hit(rig, tmp_path):
    for p in sorted(rig.folder.glob("*nare*.wav")):
        x, sr = sf.read(str(p), always_2d=True)
        x = np.concatenate([np.zeros((int(.2 * sr), x.shape[1])), x])
        sf.write(str(p), E._at(x, sr, 96000), 96000, subtype="PCM_24")
    rig.render()
    _make("my-kits", "samples_ii")
    base = _out(tmp_path, "my-kits/v1") / "KITS"
    folder = next(p for p in rig.out.iterdir() if p.name.startswith("01_"))
    a = sf.read(str(next(folder.glob("2_01_*.wav"))))[0]
    x, sr = _read(min((base / folder.name[3:]).glob("SNARE*.wav")))
    b = E._at(x, sr, SR).mean(1)
    m = min(len(a), len(b))
    assert sr == 96000 and np.corrcoef(a[:m], b[:m])[0, 1] > .97
