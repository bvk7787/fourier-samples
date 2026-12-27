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
    mine.mkdir()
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
