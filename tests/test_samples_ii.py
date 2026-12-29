"""The Samples II's kits (packs/samples_ii.py, packs/take_rules.py), from invented drums made here."""
import json
import os

import numpy as np
import pytest
import soundfile as sf
import yaml
from click.testing import CliRunner

from fourier import places
from fourier.cli import main
from fourier.devices.loader import DeviceLoader
from fourier.packs import samples_ii as S
from fourier.packs import take_rules as R

SR = 44100
KIT = dict(kick="Acme/Tape/Kick *.wav", snare="Acme/Tape/Snare *.wav", hat="Acme/Tape/Closed *.wav",
           open="Acme/Tape/Open *.wav", ride="Acme/Tape/Ride *.wav")


def hit(f=200.0, amp=.5, decay=.05, noise=.3, seed=0, length=.6):
    t = np.arange(int(length * SR)) / SR
    x = np.sin(2 * np.pi * f * t) + noise * np.random.default_rng(seed).standard_normal(len(t))
    return amp * x * np.exp(-t / decay) / 2


def put(path, x):
    os.makedirs(path.parent, exist_ok=True)
    sf.write(str(path), x, SR, subtype="PCM_24")


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """A library with one pack, a recipe folder and a lock folder of their own."""
    lib, mine = tmp_path / "Library", tmp_path / "devices"
    pack = lib / "Acme" / "Tape"
    for i in range(8):
        a = .5 + .01 * i
        put(pack / f"Kick {i}.wav", hit(55, a, .04, .01, i))
        put(pack / f"Snare {i}.wav", hit(200, a, .03, .4, 10 + i))
        put(pack / f"Closed {i}.wav", hit(6000, a / 4, .02, 1, 20 + i))
        put(pack / f"Open {i}.wav", hit(6000, a / 4, .2, 1, 30 + i, 2))
        put(pack / f"Ride {i}.wav", hit(4000, a / 4, .3, 1, 40 + i, 3))
    mine.mkdir(exist_ok=True)               # test_set_export.py has scenes there too
    monkeypatch.setenv("FOURIER_LIBRARY", str(lib))
    monkeypatch.setenv("FOURIER_DEVICES", str(mine))
    monkeypatch.setenv("FOURIER_LOCK_DIR", str(tmp_path / "locks"))
    places.reset()

    class Rig:
        library, folder, out, recipe = lib, pack, tmp_path / "out", mine / S.RECIPE

        def write(self, *kits):
            self.recipe.write_text(yaml.safe_dump(dict(kits=list(kits))))

        def render(self):
            said = []
            r = S.render(DeviceLoader().load("samples_ii"), self.out, log=said.append)
            return r, "\n".join(said)

        def files(self, kit="01_ACME"):
            return {p.name: p.read_bytes() for p in sorted((self.out / kit).glob("*.wav"))}

        def takes(self, piece, kit="ACME"):
            return [os.path.basename(t["file"]) for t in S.load_lock("samples_ii")[kit][piece]["takes"]]
    r = Rig()
    r.write(dict(KIT, name="ACME"))
    yield r
    places.reset()


@pytest.mark.acceptance("A31")
def test_a_kit_folder_is_what_the_module_plays(rig):
    r, _said = rig.render()
    files = rig.files()
    assert r["kits"] == 1 and len(files) == 5 + 7 + 7 + 5 + 5
    assert {f[0] for f in files} == set("12345")
    assert S.kit_problems(rig.out / "01_ACME") == []
    for f in files:
        i = sf.info(str(rig.out / "01_ACME" / f))
        assert (i.channels, i.samplerate, i.subtype) == (1, SR, "PCM_16")


# firmware 2.0 compares these lines, counted from 1, and nothing else in the file
LINES = {5: "1/2 pair:", 6: "STEREO_DISABLE", 8: "3/4 pair:", 9: "STEREO_DISABLE",
         12: "//--Loading beep sound:--//", 15: "OFF",
         40: "CH1 modulation with Input 2: OFF", 42: "CH3 modulation with Input 4: OFF",
         62: "Loading the next sample folder with INPUT: OFF"}
for _ch in range(1, 6):
    LINES |= {18 + 3 * _ch: f"CH{_ch}:", 19 + 3 * _ch: "multi_sample_locked",
              46 + 2 * _ch: f"CH{_ch} mute source: {'CH3' if _ch == 4 else 'OFF'}",
              66 + 2 * _ch: f"CH{_ch} multi-sample looping: OFF",
              80 + 2 * _ch: f"CH{_ch} reshuffle with INPUT: OFF",
              94 + 2 * _ch: f"CH{_ch} multi-sample play to end: OFF",
              108 + 2 * _ch: f"CH{_ch} next sample with INPUT: OFF"}


@pytest.mark.acceptance("A31")
def test_the_sticks_settings_are_on_the_lines_the_module_reads(rig):
    rig.render()
    data = (rig.out / S.SETTINGS).read_bytes()
    lines = data.decode("ascii").split("\r\n")
    assert lines.pop() == "" and data.count(b"\n") == data.count(b"\r") == len(lines) == 118
    assert {n: lines[n - 1] for n in LINES} == LINES
    assert all(x == x.strip() for x in lines)


def test_a_render_never_deletes_settings_you_changed(rig):
    rig.render()
    mine = rig.out / S.SETTINGS
    mine.write_bytes(mine.read_bytes().replace(b"CH4 mute source: CH3", b"CH4 mute source: OFF"))
    changed = mine.read_bytes()
    with pytest.raises(RuntimeError, match="changed after it was rendered"):
        rig.render()
    assert mine.read_bytes() == changed


@pytest.mark.acceptance("A31")
def test_a_kit_keeps_its_takes_when_the_library_grows(rig):
    rig.render()
    before = rig.files()
    for i in range(8):                  # a louder set, which a fresh pick would take
        put(rig.folder / f"Snare 9{i}.wav", hit(200, .9 + .005 * i, .03, .4, 60 + i))
    _r, said = rig.render()
    assert rig.files() == before and "as locked" in said
    S.lock_path("samples_ii").unlink()
    rig.render()
    assert rig.files() != before


@pytest.mark.acceptance("A31")
def test_the_library_is_only_read_and_a_render_repeats(rig):
    lib = {p: p.read_bytes() for p in rig.library.rglob("*.wav")}
    rig.render()
    first = rig.files()
    S.lock_path("samples_ii").unlink()
    rig.render()
    assert rig.files() == first
    assert {p: p.read_bytes() for p in rig.library.rglob("*.wav")} == lib


def test_a_changed_take_or_source_is_picked_again_and_said(rig):
    rig.render()
    f = rig.folder / rig.takes("snare")[0]
    put(f, sf.read(str(f))[0] * .9)
    _r, said = rig.render()
    assert "snare: picked again" in said and "changed" in said
    rig.write(dict(KIT, name="ACME", ride=["Acme/Tape/Ride *.wav"]))
    _r, said = rig.render()
    assert "ride: picked again, its source in the recipe changed" in said
    assert "kick: picked again" not in said


def test_a_kit_that_breaks_a_rule_leaves_the_last_render_and_lock(rig):
    rig.render()
    before, lock = rig.files(), S.lock_path("samples_ii").read_bytes()
    rig.write(dict(KIT, name="ACME"), dict(KIT, name="THIN", snare="Acme/Tape/Snare [0-2].wav"))
    with pytest.raises(RuntimeError, match="THIN: snare: 3 matching takes, it needs 5"):
        rig.render()
    assert rig.files() == before and S.lock_path("samples_ii").read_bytes() == lock
    assert not list(rig.out.parent.glob(".*partial*"))


def test_kits_are_numbered_in_the_recipes_order(rig):
    rig.write(dict(KIT, name="ZORBL"), dict(KIT, name="ACME"))
    rig.render()
    assert sorted(p.name for p in rig.out.iterdir() if p.is_dir()) == ["01_ZORBL", "02_ACME"]


def test_a_snare_on_another_note_is_left_out_unless_the_kit_says(rig):
    put(rig.folder / "Snare 3.wav", hit(230, .53, .03, .1, 13))
    rig.render()
    assert "Snare 3.wav" not in rig.takes("snare")
    pool = [R.Take(str(p)) for p in sorted(rig.folder.glob("Snare *.wav"))]
    assert R.load(pool, "snare") == (None, [])
    notes = [round(R.snare_note(t.audio)) for t in pool]
    assert max(notes) / min(notes) > 1.1


def test_a_double_hit_and_a_copy_are_left_out(rig):
    x = hit(200, .53, .03, .4, 13)
    x[int(.2 * SR):int(.4 * SR)] += x[: int(.2 * SR)]
    put(rig.folder / "Snare 3.wav", x)
    put(rig.folder / "Snare 4.wav", hit(200, .5, .03, .4, 10))          # Snare 0's audio
    put(rig.folder / "Snare 5-1.wav", hit(200, .55, .03, .4, 15))       # a host's copy, by name
    rig.render()
    got = set(rig.takes("snare"))
    assert not got & {"Snare 3.wav", "Snare 5-1.wav"} and not {"Snare 0.wav", "Snare 4.wav"} <= got


def test_a_kick_that_booms_is_shortened(rig):
    for i in range(8):
        put(rig.folder / f"Kick {i}.wav", hit(55, .5 + .01 * i, .2, .01, i, 2))
    rig.render()
    kicks = [sf.read(str(p))[0] for p in (rig.out / "01_ACME").glob("1_*.wav")]
    assert R.ring(hit(55, .5, .2, .01, 0, 2)) > .5
    assert all(R.ring(k) <= R.RING["kick"][0] for k in kicks)


def test_hits_are_cut_from_one_long_recording(rig):
    gap = np.zeros(int(.5 * SR))
    parts = [np.concatenate([hit(200, .5 + .01 * i, .03, .4, 10 + i), gap]) for i in range(8)]
    put(rig.folder / "Long.wav", np.concatenate([gap, *parts]))
    rig.write(dict(KIT, name="ACME", snare=dict(file="Acme/Tape/Long.wav", within=6)))
    rig.render()
    rec = S.load_lock("samples_ii")["ACME"]["snare"]["takes"]
    assert len(rec) == 7 and len({t["at"] for t in rec}) == 7


def test_the_first_source_with_enough_takes_wins_and_two_are_never_mixed(rig):
    for i in range(3):
        put(rig.folder / f"Rim {i}.wav", hit(200, .6, .03, .4, 90 + i))
    rig.write(dict(KIT, name="ACME", snare=["Acme/Tape/Rim *.wav", "Acme/Tape/Snare *.wav"]))
    rig.render()
    assert all(t.startswith("Snare") for t in rig.takes("snare"))


def strengths(rig, seed=70):
    """One snare and one hat hit at each of five strengths, soft ones duller."""
    for i, amp in enumerate((.02, .05, .15, .35, .6)):
        put(rig.folder / f"Zorbl {i}.wav", hit(200 + i, amp, .03, .1 + .3 * i, seed + i))
        put(rig.folder / f"Vhat {i}.wav", hit(6000, amp / 4, .02, 1, seed + 10 + i))
    return dict(KIT, name="ACME", snare="Acme/Tape/Zorbl *.wav", hat="Acme/Tape/Vhat *.wav",
                level=dict(snare=5, hat=3))


@pytest.mark.acceptance("A31")
def test_a_leveled_drum_takes_the_hardest_hits_at_one_level(rig):
    kit = strengths(rig)
    rig.write({k: v for k, v in kit.items() if k != "level"})
    with pytest.raises(RuntimeError, match="snare: . matching"):
        rig.render()
    rig.write(kit)
    rig.render()
    assert rig.takes("snare") == [f"Zorbl {i}.wav" for i in range(5)]
    assert rig.takes("hat") == [f"Vhat {i}.wav" for i in (2, 3, 4)]
    for ch in "23":
        lv = [R.level(sf.read(str(p))[0]) for p in (rig.out / "01_ACME").glob(f"{ch}_*.wav")]
        assert max(lv) - min(lv) < .3


def test_a_leveled_kit_stays_leveled_and_keeps_its_takes(rig):
    kit = strengths(rig)
    rig.write(kit)
    rig.render()
    before = rig.files()
    put(rig.folder / "Zorbl 9.wav", hit(202, .8, .03, 1.3, 99))
    _r, said = rig.render()
    assert rig.files() == before and "picked again" not in said
    rig.write(dict(kit, level=dict(snare=3, hat=3)))
    _r, said = rig.render()
    assert "snare: picked again, its source in the recipe changed" in said and "hat: picked" not in said
    assert rig.takes("snare") == ["Zorbl 3.wav", "Zorbl 4.wav", "Zorbl 9.wav"]


def test_leveling_still_leaves_out_doubled_hits_copies_and_other_notes(rig):
    kit = strengths(rig)
    double = hit(204, .7, .03, 1.3, 81)
    double[int(.2 * SR):int(.4 * SR)] += double[: int(.2 * SR)]
    put(rig.folder / "Zorbl 5.wav", double)
    put(rig.folder / "Zorbl 6.wav", hit(204, .6, .03, .1 + .3 * 4, 74))       # Zorbl 4 again
    put(rig.folder / "Zorbl 7.wav", hit(260, .9, .03, .1, 83))
    put(rig.folder / "Vhat 8.wav", hit(6000, .2, .3, 1, 84, 2))                # half open
    rig.write(kit)
    rig.render()
    assert rig.takes("snare") == [f"Zorbl {i}.wav" for i in range(5)]
    assert "Vhat 8.wav" not in rig.takes("hat")
    rig.write(dict(kit, level=dict(snare=7, hat=3)))
    with pytest.raises(RuntimeError, match="ACME: snare: 5 matching takes, it needs 7"):
        rig.render()


def loaded(folder, pattern, piece):
    takes = [R.Take(str(p)) for p in sorted(folder.glob(pattern))]
    R.load(takes, piece)
    return takes


def names(takes):
    return [os.path.basename(t.path) for t in takes]


def test_leveling_keeps_the_louder_of_two_copies_and_of_two_notes(rig):
    for i in range(1, 7):
        put(rig.folder / f"C {i}.wav", hit(200, .1 * i, .03, .1 + .2 * i, 30 + i))
    put(rig.folder / "C 0.wav", sf.read(str(rig.folder / "C 6.wav"))[0] * .05)
    assert names(R.hardest(loaded(rig.folder, "C *.wav", "snare"), "snare", 3)) == [
        "C 4.wav", "C 5.wav", "C 6.wav"]
    for i in range(6):
        put(rig.folder / f"N {i}.wav", hit(200 if i < 3 else 260, .1 + .1 * i, .03, .1, 50 + i))
    assert names(R.hardest(loaded(rig.folder, "N *.wav", "snare"), "snare", 3)) == [
        "N 3.wav", "N 4.wav", "N 5.wav"]


def test_leveling_keeps_kicks_on_one_pitch_and_snare_rules_false_lifts_the_snares(rig):
    for i in range(5):
        put(rig.folder / f"K {i}.wav", hit(55 if i < 4 else 90, .2 + .1 * i, .06, .01, 40 + i))
        put(rig.folder / f"S {i}.wav", hit(200 if i < 4 else 260, .2 + .1 * i, .03, .1, 60 + i))
    assert "K 4.wav" not in names(R.hardest(loaded(rig.folder, "K *.wav", "kick"), "kick", 3))
    snares = loaded(rig.folder, "S *.wav", "snare")
    assert "S 4.wav" not in names(R.hardest(snares, "snare", 3))
    assert "S 4.wav" in names(R.hardest(snares, "snare", 3, snare_rules=False))


def test_a_long_leveled_snare_is_shortened_first_and_the_same_from_the_lock(rig):
    kit = strengths(rig)
    for i, amp in enumerate((.02, .05, .15, .35, .6)):
        put(rig.folder / f"Zorbl {i}.wav", hit(200 + i, amp, .1 + .04 * (4 - i), .1, 70 + i, 2))
    rig.write(kit)
    rig.render()
    lv = [R.level(sf.read(str(p))[0]) for p in (rig.out / "01_ACME").glob("2_*.wav")]
    assert len(lv) == 5 and max(lv) - min(lv) < .05
    before = rig.files()
    rig.render()
    assert rig.files() == before


def test_the_lock_of_a_kit_without_level_reads_as_before(rig):
    rig.render()
    kit = dict(KIT, name="ACME")
    assert S.load_lock("samples_ii")["ACME"]["snare"]["source"] == S._source_id(kit["snare"])
    before = rig.takes("snare")
    rig.write(dict(kit, level=dict(hat=3)))
    _r, said = rig.render()
    assert "hat: picked again" in said and "snare: picked again" not in said
    assert rig.takes("snare") == before


def test_kits_play_at_one_loudness(rig):
    quiet = rig.library / "Acme" / "Quiet"
    for p in rig.folder.glob("*.wav"):
        put(quiet / p.name, sf.read(str(p))[0] * .2)
    rig.write(dict(KIT, name="ACME"), dict({k: v.replace("Tape", "Quiet") for k, v in KIT.items()},
                                           name="QUIET"))
    rig.render()
    lv = [np.median([R.level(sf.read(str(p))[0]) for p in (rig.out / k).glob("2_*.wav")])
          for k in ("01_ACME", "02_QUIET")]
    assert abs(lv[0] - lv[1]) < .2


@pytest.mark.parametrize("text,says", [
    ("kits: []", "list of kits"),
    ("kits: [{name: lower}]", "capitals"),
    ("kits: [{name: A, kick: x}]", "no snare"),
    ("kits: [{name: A, kick: x, snare: x, hat: x, open: x, ride: x, level: 3}]", "level: 3, 5 or 7"),
    ("kits: [{name: A, kick: x, snare: x, hat: x, open: x, ride: x, level: {snare: 4}}]", "level: 3, 5 or 7"),
    ("kits: [{name: A, kick: x, snare: x, hat: x, open: x, ride: x, level: {snare: 3.0}}]", "level: 3, 5 or 7"),
    ("kits: [{name: A, kick: x, snare: x, hat: x, open: x, ride: x, level: {clap: 3}}]", "level: 3, 5 or 7"),
    ("kits: [{name: A, kick: x, snare: x, hat: x, open: x, ride: x, clap: x}]", "unknown clap"),
    ("kits: [{name: A, kick: {file: x, near: 2}, snare: x, hat: x, open: x, ride: x}]", "kick: a file"),
    ("kits: [{name: A, kick: {file: x, time: [3, 1]}, snare: x, hat: x, open: x, ride: x}]", "time"),
    ("kits: [", "line")])
def test_a_recipe_it_cannot_build_says_why(tmp_path, text, says):
    p = tmp_path / "r.yaml"
    p.write_text(text)
    with pytest.raises(S.RecipeError, match=says):
        S.load_recipe(p)


def test_no_recipe_says_where_to_write_one(rig):
    rig.recipe.unlink()
    with pytest.raises(S.RecipeError, match=r"write a recipe in .*samples_ii_kits\.yaml"):
        rig.render()


def test_a_lock_it_cannot_read_stops(rig):
    p = S.lock_path("samples_ii")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(fourier_kits_lock=99)))
    with pytest.raises(RuntimeError, match="isn't a kits lock"):
        rig.render()


def test_a_render_never_replaces_the_library_or_a_folder_it_did_not_make(rig):
    dev = DeviceLoader().load("samples_ii")
    with pytest.raises(RuntimeError, match="overlaps"):
        S.render(dev, rig.library / "kits", log=lambda m: None)
    rig.out.mkdir()
    (rig.out / "mine.txt").write_text("x")
    with pytest.raises(RuntimeError, match="isn't a Fourier render"):
        rig.render()


@pytest.mark.parametrize("opts", [["--release", "v1"], ["--check"], ["--dry-run"], ["--max-mb", "5"]])
def test_options_about_the_master_are_refused(rig, opts):
    r = CliRunner().invoke(main, ["render", "samples_ii", *opts])
    assert r.exit_code == 2 and f"{opts[0]} doesn't apply" in " ".join(r.output.split())


def test_verify_renders_no_master_for_it(rig, tmp_path):
    from fourier.packs.verify.device import render_scratch
    got = list(render_scratch(tmp_path / "no master", ["samples_ii"]))
    assert len(got) == 1 and "your recipe" in str(got[0])


def test_a_render_never_deletes_what_was_packed_in_the_last_one(rig):
    rig.render()
    lock = S.lock_path("samples_ii").read_bytes()
    packed = rig.out / "01_ACME" / "CH1.multi2"
    packed.write_bytes(b"packed")
    with pytest.raises(RuntimeError, match="1 added .*01_ACME/CH1.multi2.*move "):
        rig.render()
    assert packed.read_bytes() == b"packed" and S.lock_path("samples_ii").read_bytes() == lock
    packed.unlink()
    (rig.out / "01_ACME" / "1_01_kick.wav").unlink()            # moved into a packed channel's folder
    with pytest.raises(RuntimeError, match="changed after it was rendered: 1 missing"):
        rig.render()


def test_a_stop_as_the_render_is_put_in_place_keeps_the_picks(rig, monkeypatch):
    from fourier.packs import render as RD
    real = RD.put_render_in_place
    monkeypatch.setattr(RD, "put_render_in_place", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        rig.render()
    picks = S.load_lock("samples_ii")
    monkeypatch.setattr(RD, "put_render_in_place", real)
    for i in range(8):
        put(rig.folder / f"Snare 9{i}.wav", hit(200, .9 + .005 * i, .03, .4, 60 + i))
    rig.render()
    assert picks["ACME"] and S.load_lock("samples_ii") == picks


def test_another_devices_unsaved_lock_in_the_folder_is_settled_first(rig, monkeypatch):
    from fourier.packs import render as RD
    order = []
    monkeypatch.setattr(RD, "settle_lock", lambda *a, **k: order.append("settle"))
    monkeypatch.setattr(S, "render", lambda *a, **k: order.append("render"))
    RD.render_device("samples_ii", None, rig.out, log=lambda m: None)
    assert order == ["settle", "render"]


def test_a_library_folder_that_is_not_mounted_stops_the_render(rig, tmp_path, monkeypatch):
    rig.render()
    monkeypatch.setattr(places, "library_roots", lambda: [rig.library, tmp_path / "Drive"])
    with pytest.raises(RuntimeError, match="Drive isn't there: mount it"):
        rig.render()


def test_a_silent_or_broken_file_is_left_out_and_named(rig):
    put(rig.folder / "Snare 8.wav", np.zeros(SR // 2))
    (rig.folder / "Snare 9.wav").write_bytes(b"not audio")
    _r, said = rig.render()
    assert "left out Snare 8.wav: silent" in said and "left out Snare 9.wav: can't be read" in said


def test_mono_and_phase_flipped_stereo_takes_make_one_set(rig):
    for i in range(4):
        y, _sr = sf.read(str(rig.folder / f"Snare {i}.wav"))
        sf.write(str(rig.folder / f"Snare {i}.wav"), np.stack([-.9 * y, y], 1), SR, subtype="PCM_24")
    rig.render()
    assert S.load_lock("samples_ii")["ACME"]["snare"]["side"] == 1


def test_numbered_round_robins_are_no_copies(rig):
    for i in range(8):
        os.rename(rig.folder / f"Snare {i}.wav", rig.folder / f"Snare 1-{i}.wav")
    rig.render()
    assert len(rig.takes("snare")) == 7


@pytest.mark.parametrize("path", ["/Volumes/X/Kick*.wav", "../Kick*.wav", "~/Kick*.wav"])
def test_a_source_outside_the_library_is_refused(rig, path):
    rig.write(dict(KIT, name="ACME", kick=path))
    with pytest.raises(S.RecipeError, match="under your library folder"):
        rig.render()


def test_a_folder_packed_while_a_render_runs_stays(rig, monkeypatch):
    rig.render()
    real, packed = S.build_kit, rig.out / "01_ACME" / "CH1.multi2"

    def build(*a, **k):
        packed.write_bytes(b"packed")
        return real(*a, **k)
    monkeypatch.setattr(S, "build_kit", build)
    with pytest.raises(RuntimeError, match="1 added .*CH1.multi2"):
        rig.render()
    assert packed.read_bytes() == b"packed"


def test_another_device_never_renders_over_a_packed_folder(rig, tmp_path):
    from fourier.packs.render import _check_out_dir
    rig.render()
    _check_out_dir(rig.out, tmp_path / "master")            # untouched: it can go
    (rig.out / "01_ACME" / "CH1.multi2").write_bytes(b"packed")
    with pytest.raises(RuntimeError, match="1 added"):
        _check_out_dir(rig.out, tmp_path / "master")


def test_a_known_take_that_cannot_be_read_stops_and_keeps_the_lock(rig, monkeypatch):
    rig.render()
    lock = S.lock_path("samples_ii").read_bytes()
    monkeypatch.setattr(S, "content_hash", lambda p: None)
    with pytest.raises(RuntimeError, match="can't be read, and a kit you know uses it"):
        rig.render()
    assert S.lock_path("samples_ii").read_bytes() == lock


def test_the_lock_is_saved_before_the_render_counts_as_finished(rig, monkeypatch):
    from fourier.packs import render as RD
    seen = []
    monkeypatch.setattr(RD, "write_render_marker", lambda *a, **k: (
        seen.append(S.lock_path("samples_ii").is_file()), (_ for _ in ()).throw(KeyboardInterrupt))[0])
    with pytest.raises(KeyboardInterrupt):
        rig.render()
    assert seen == [True] and not rig.out.exists()


def test_sync_says_the_folders_are_copied_by_hand(rig, tmp_path):
    r = CliRunner().invoke(main, ["sync", "samples_ii", str(tmp_path), "--dry-run"])
    assert r.exit_code == 1 and "copied to the stick by hand" in " ".join(r.output.split())


# --- each rule on its own ---------------------------------------------------------------------

def _set(*hits):
    out = [R.Take(f"/x/{i}.wav") for i in range(len(hits))]
    for t, y in zip(out, hits):
        t.audio = y
    return out


def _chosen(takes, piece, **kw):
    return [int(t.label.split(".")[0]) for t in R.choose(takes, piece, **kw)[0]]


def _snare(i, f=200, amp=.5, noise=.05, decay=.05):
    return hit(f, amp, decay, noise, 200 + i)


def test_a_snares_note_decides_only_while_the_rule_is_on():
    takes = _set(*[_snare(i) for i in range(6)], _snare(6, f=215), _snare(7, f=215))
    assert not {6, 7} & set(_chosen(takes, "snare"))
    assert {6, 7} & set(_chosen(takes, "snare", snare_rules=False))


@pytest.mark.parametrize("piece,f", [("kick", 55), ("snare", 200)])
def test_takes_far_apart_in_level_are_never_mixed_and_the_loud_ones_win(piece, f):
    takes = _set(*[_snare(i, f, .15) for i in range(5)], *[_snare(i, f, .5) for i in range(5, 10)])
    assert _chosen(takes, piece) == [5, 6, 7, 8, 9]


def test_a_take_of_another_tone_is_left_out():
    takes = _set(*[_snare(i) for i in range(6)], _snare(6, noise=1.2, amp=.3))
    assert abs(R.level(takes[6].audio) - R.level(takes[0].audio)) < 4       # its level fits
    assert 6 not in _chosen(takes, "snare", snare_rules=False)


def test_a_half_open_hat_is_no_closed_one():
    shut = [hit(6000, .2, .02, 1, i) for i in range(5)]
    takes = _set(*shut, *[hit(6000, .2, .16, 1, 50 + i) for i in range(2)])
    got, said = R.choose(takes, "hat")
    assert "2 half open" in said and len(got) == 5


def test_a_set_is_always_an_odd_number():
    assert [len(_chosen(_set(*[_snare(i) for i in range(n)]), "snare")) for n in (5, 6, 7, 8)] == [5, 5, 7, 7]


def test_the_limiter_touches_only_the_peak():
    y = .3 * np.sin(np.arange(SR) * .05)
    y[20000:20010] = 1.2
    z, over = R.limit(y)
    assert 2.4 < over < 2.7 and np.abs(z).max() <= 10 ** (R.CEILING_DB / 20) + 1e-9
    assert np.allclose(z[:19000], y[:19000], atol=1e-9) and np.allclose(z[24000:], y[24000:], atol=1e-4)
    assert R.limit(.5 * y)[1] == 0


def _kit_db(sets, gain):
    e = sum(S.HITS[p] * np.median([(R.weighted(t.audio * 10 ** (gain[p] / 20)) ** 2).sum() for t in sets[p]])
            for p in S.PIECES) / (4 * 60 / S.BPM * SR)
    return 10 * np.log10(e)


def test_a_kit_is_trimmed_to_its_loudness_or_says_how_far_under():
    long = dict(kick=_set(_snare(0, 55, decay=.12)), snare=_set(_snare(1, noise=.3, decay=.12)),
                hat=_set(hit(6000, .1, .03, 1, 2)), open=_set(hit(6000, .1, .2, 1, 3)),
                ride=_set(hit(4000, .1, .3, 1, 4)))
    gain, under = S._gains(long)
    assert under == 0 and abs(_kit_db(long, gain) - S.KIT_DB) < .05
    click = dict(long, snare=_set(_snare(1, decay=.002)), kick=_set(_snare(0, 55, decay=.006)))
    gain, under = S._gains(click)
    assert under > 1 and abs(_kit_db(click, gain) + under - S.KIT_DB) < .05


@pytest.mark.parametrize("before", [np.zeros(8820), .004 * np.random.default_rng(1).standard_normal(8820)],
                         ids=["silence", "noise"])
def test_a_hit_that_starts_late_is_found(rig, before):
    x = hit(200, .53, .03, .4, 13)
    put(rig.folder / "Late.wav", np.concatenate([before, x]))
    t = [R.Take(str(rig.folder / "Late.wav"))]
    R.load(t, "snare")
    assert np.argmax(np.abs(t[0].audio) > .1 * np.abs(t[0].audio).max()) <= 50
    assert abs(R.level(t[0].audio) - R.level(x)) < .3


def test_takes_silent_on_the_sets_side_or_too_short_are_left_out(tmp_path):
    y = hit(200, .5, .03, .4, 1)
    for n, x in (("a", np.stack([y, 0 * y], 1)), ("b", np.stack([y, 0 * y], 1)),
                 ("c", np.stack([0 * y, .5 * y], 1)), ("d", y[:15])):
        put(tmp_path / f"{n}.wav", x)
    takes = [R.Take(str(tmp_path / f"{n}.wav")) for n in "abcd"]
    side, said = R.load(takes, "snare")
    assert side == 0 and [t.label for t in takes] == ["a.wav", "b.wav"]
    assert sorted(x.split(":")[0] for x in said) == ["c.wav", "d.wav"]


def test_a_recording_that_starts_on_a_hit_gives_that_one_too(tmp_path):
    gap = np.zeros(int(.5 * SR))
    put(tmp_path / "L.wav", np.concatenate([np.concatenate([hit(200, .5, .03, .4, i), gap]) for i in range(4)]))
    assert len(R.find_hits(str(tmp_path / "L.wav"), "snare")) == 4


def test_a_kit_named_with_a_bare_number_says_to_quote_it(tmp_path):
    p = tmp_path / "r.yaml"
    p.write_text("kits: [{name: 808}]")
    with pytest.raises(S.RecipeError, match='needs quotes, "808"'):
        S.load_recipe(p)
