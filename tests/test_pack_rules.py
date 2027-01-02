"""Rules for a pack that's new to you: what its folders are, folders no category takes, and a break's own
slice points kept to the device. Every pack and file here is invented."""
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from fourier import settings
from fourier.devices.convert import add_cue_markers
from fourier.packs import packtable as T
from fourier.packs import render, rules
from fourier.packs.curate import audio

from helpers import packs


@pytest.mark.parametrize("row, says", [
    ("Vqx", "each row names its folder"), ({"is": "piano"}, "each row names its folder"), ({"folder": "/"}, "each row names its folder"),
    ({"folder": "Vqx", "home": "SUB"}, "'home' isn't one of"), ({"folder": "Vqx", "is": "grand"}, "is 'grand': one of"),
    ({"folder": "Vqx", "is": {"piano": 1}}, "a word or a list of them"), ({"folder": "Vqx", "is": ["piano", "synth"]}, "it can't be piano and synth"),
    ({"folder": "Vqx", "in": ["SUB"]}, "each one word or name"), ({"folder": "Vqx", "word": 5}, "each one word or name"), ({"folder": "Vqx", "word": ""}, "each one word or name"),
    ({"folder": "Vqx", "in": "SUB", "never": ["SUB"]}, "it can't be in SUB and never there"), ({"folder": "Vqx", "in": "all"}, "in is one category"),
    ({"folder": "Vqx", "names": "two"}, "one of one, each, chords, versions"),
    ({"folder": "Vqx", "style": "tops"}, "not classic, full or tops"), ({"folder": "Vqx", "style": "UK Garage"}, "one word")])
def test_a_row_that_cant_be_read_stops_at_the_config(tmp_path, row, says):
    r = _config(tmp_path, [row], "import fourier.packs.curate_config")
    assert r.returncode and "packs: " in r.stderr and says in r.stderr, r.stderr


def test_a_folder_has_one_row():
    with pytest.raises(settings.ConfigError, match="vqx/plim/: it has two rows"):
        T.check([{"folder": "Vqx/Plim", "in": "SUB"}, {"folder": "vqx/plim/", "never": ["FX"]}])
    T.check([{"folder": "Vqx"}, {"folder": "Vqx", "word": "hum"}, {"folder": "Vqx", "word": "buzz"}])


def test_the_deeper_row_wins_field_by_field(monkeypatch):
    packs(monkeypatch, {"folder": "Vqx", "names": "one", "never": ["SUB"], "is": ["maker", "driven"]}, {"folder": "vqx/Plim/", "names": "each", "is": "synth"},
          {"folder": "Vqx/Hums", "in": "SUB", "names": "chords"}, {"folder": "Vqx/Hums", "word": "hum", "in": "PADS"})
    assert T.says("VQX/plim/a.wav", "names") == "each" and T.says("Vqx/a.wav", "names") == "one" and T.says("Vqx2/a.wav", "names") is None
    assert T.never("Vqx/Plim/a.wav") == {"SUB"} and T.never("") == set()                     # (the deeper one says nothing of it)
    assert T.is_a("Vqx/Plim/Deep/a.wav", "synth") and not T.is_a("Vqx/Plim/a.wav", "driven") and T.is_a("Vqx/a.wav", "driven")
    assert T.top_is("Vqx/Plim/a.wav", "maker") and T.folders("synth") == ["vqx/Plim"] and not T.is_a("Vqx/Plim.wav", "synth")
    assert T.says("Vqx/Hums/Low Hum 2.wav", "in") == "PADS" and T.says("Vqx/Hums/Humble.wav", "in") == "SUB"      # a whole word of the name
    assert T.says("Vqx/Hums/Low Hum 2.wav", "names") == "chords" and T.never("Vqx/Hums/Humble.wav") == set()     # (in beats a wider never)


def test_a_row_for_no_file_and_two_words_that_clash_are_named(monkeypatch):
    packs(monkeypatch, {"folder": "Vqx", "is": "driven"}, {"folder": "Vqz", "is": "driven"}, {"folder": "Vqx", "word": "hum", "in": "PADS"},
          {"folder": "Vqx", "word": "buzz", "in": "SUB"}, {"folder": "Vqx", "word": "zap", "in": "FX"})
    got = T.misfits(["Vqx/Hum 1.wav", "Vqx/Buzz 1.wav", "Vqx/Buzz Hum 1.wav"])
    assert len(got) == 3 and got[0] == "packs: Vqz: no file of the library is in it" and got[1].endswith("with the word 'zap'")
    assert "its words 'hum' and 'buzz' say different things of Vqx/Buzz Hum 1.wav" in got[2]
    packs(monkeypatch)
    assert T.misfits(["Vqx/Hum 1.wav"]) == []


def test_a_pack_that_is_in_no_category(monkeypatch):
    packs(monkeypatch, {"folder": "Vqx/Whole", "never": "all"}, {"folder": "Vqx/Plim", "never": ["SUB"]})
    assert {"KICKS", "SUB", "DRUMLOOPS"} <= rules.barred_from("Vqx/Whole/1.wav") and rules.barred_from("Vqx/Plim/1.wav") == {"SUB"}


def test_a_folder_under_the_star_is_in_no_category(monkeypatch):
    monkeypatch.setattr(rules, "NEVER_IN", {"*": "^Vqx/Whole", "SUB": "^Vqx/Plim"})
    assert rules.never_here("KICKS", "Vqx/Whole/1.wav") and not rules.never_here("KICKS", "Vqx/Plim/1.wav")
    assert {"KICKS", "SUB", "DRUMLOOPS"} <= rules.barred_from("Vqx/Whole/1.wav") and rules.barred_from("Vqx/Plim/1.wav") == {"SUB"}


def test_a_packs_own_clipping_doesnt_count(monkeypatch):
    from fourier.packs.curate import gate
    r = SimpleNamespace(is_clipped=True, rel_path="Vqx/Plim/1.wav", path="/l/Vqx/Plim/1.wav")
    assert gate._clipped(r, "KICKS") and not gate._clipped(r, "DRUMLOOPS")
    packs(monkeypatch, {"folder": "Vqx", "is": "driven"})
    assert not gate._clipped(r, "KICKS")


# --- a break's own slice points -----------------------------------------------------------------------

def marked(path, at, seconds=2.0, sr=48000):
    sf.write(path, np.zeros((int(seconds * sr), 2)), sr, subtype="PCM_16")
    add_cue_markers(path, [int(t * sr) for t in at])
    return str(path)


def test_a_breaks_own_slices_are_read_and_moved_with_it(tmp_path):
    p = marked(tmp_path / "a.wav", [0.0, 0.5, 0.75, 1.25, 1.252, 1.9999])
    assert audio._own_cuts(p, 2.0, {}) == {"cuts": [0.0, 0.5, 0.75, 1.25]}             # (one a hit, and none at the end)
    assert audio._own_cuts(p, 1.75, {"trim_ms": 250.0}) == {"cuts": [0.0, 0.25, 0.5, 1.0]}
    assert audio._own_cuts(p, 2.0, {"rotate_ms": 500.0})["cuts"] == pytest.approx([0.0, 0.25, 0.75, 1.5], abs=0.001)
    assert audio._own_cuts(marked(tmp_path / "b.wav", [0.0, 0.8, 1.6]), 2.0, {}) == {}      # too few to be slices
    sf.write(tmp_path / "c.wav", np.zeros(4800), 48000)
    assert audio._own_cuts(str(tmp_path / "c.wav"), 0.1, {}) == {} and audio._own_cuts("/no/such.wav", 1.0, {}) == {}


def test_the_device_file_keeps_them(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, np.zeros(96000), 48000)
    d = SimpleNamespace(cue_sets=64, max_duration_s=11, sample_rate=44100)
    e = {"bpm": 120.0, "cuts": [0.0, 0.3, 0.7, 0.75, 1.5]}
    assert render.loop_plan(d, "DRUMLOOPS", e, p)["markers"] == [round(t * 44100) for t in e["cuts"]]
    d.cue_sets = 5                                                          # four and the whole loop: every 2nd
    assert render.loop_plan(d, "DRUMLOOPS", e, p)["markers"] == [round(t * 44100) for t in (0.0, 0.7, 1.5)]
    d.cue_sets, d.max_duration_s = 64, 1.0                                  # cut to a bar (2 beats): none on its end
    plan = render.loop_plan(d, "DRUMLOOPS", {**e, "cuts": [0.0, 0.3, 0.7, 0.995, 1.5]}, p)
    assert plan["markers"] == [round(t * 44100) for t in (0.0, 0.3, 0.7)]
    d.max_duration_s = 11
    assert len(render.loop_plan(d, "DRUMLOOPS", {"bpm": 120.0}, p)["markers"]) == 8      # without its own, the beat grid


# --- a style's own folder ---------------------------------------------------------------------------------

def _config(tmp_path, value, code):
    settings.write_resolved(tmp_path / "r.json", {"packtable.PACKS": value})
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, settings.ENV: str(tmp_path / "r.json")})


def test_a_styles_loops_get_a_folder_of_their_own_at_any_tempo(tmp_path):
    r = _config(tmp_path, [{"folder": "Vqx/Zorbl 1", "style": "garage"}], """
from fourier.packs import naming, rules
from fourier.packs.curate import families, homes
from fourier.packs.curate_config import CATEGORIES
cfg = CATEGORIES["DRUMLOOPS"]
assert [rules.loop_band("Amen 140.wav", [], p) for p in ("Vqx/Zorbl 1/Amen 140.wav", "Vqx/Plim/Amen 140.wav", None)] == ["garage", "classic", "classic"]
assert homes.BAND_ORDER["loop"][-1] == "garage" and set(cfg["keep_all_bands"]) == {"classic", "garage"}
assert cfg["band_tempo"]["garage"] == (0, 1000) and not homes._band_phrase_ok("loop", "garage", "funk drum break")
body, lead = naming._body_and_lead({"band_type": "loop", "band": "garage", "bpm": 140.0}, "DRUMLOOPS", cfg, None, "loop")
assert lead + body == ["garage", "beats"]
print("ok")
""")
    assert r.stdout.strip() == "ok", r.stderr


def test_a_styles_hat_loop_is_a_top(monkeypatch):
    packs(monkeypatch, {"folder": "Vqx", "style": "garage"})
    assert rules.loop_band("Hat Loop 130.wav", [], "Vqx/Hat Loop 130.wav") == "tops"
    assert rules.loop_band("Qzv 130.wav", ["Closed Hihat"], "Vqx/Qzv 130.wav") == "garage"


# --- how a category divides over its bands ------------------------------------------------------------------

def _shares_of(tmp_path, value, code="print(json.dumps({c: C[c]['band_share'] for c in ('PHRASES', 'FX')}))"):
    import json
    settings.write_resolved(tmp_path / "r.json", {"curate_config.BAND_SHARES": value})
    r = subprocess.run([sys.executable, "-c", f"import json\nfrom fourier.packs.curate_config import CATEGORIES as C\n{code}"],
                       capture_output=True, text=True, env={**os.environ, settings.ENV: str(tmp_path / "r.json")})
    return json.loads(r.stdout) if not r.returncode else r.stderr


def test_a_library_sets_how_a_category_divides_over_its_bands(tmp_path):
    from fourier.packs.curate_config import FX_BAND_SHARE
    got = _shares_of(tmp_path, {"PHRASES": {"acid": 1, "bass": 2, "chords": 3, "lead": 4, "live": 10}})
    assert got["PHRASES"] == pytest.approx({"acid": .05, "bass": .1, "chords": .15, "lead": .2, "live": .5})
    assert got["FX"] == FX_BAND_SHARE
    part = _shares_of(tmp_path, {"FX": {"sweep": 1, "noise": 3}})["FX"]             # the two share what they had
    assert part["sweep"] == pytest.approx(0.05) and part["noise"] == pytest.approx(0.15) and part["riser"] == pytest.approx(0.1)
    assert sum(part.values()) == pytest.approx(1)


@pytest.mark.parametrize("value, says", [({"KICKS": {"x": 1}}, "KICKS has no band shares"), ({"FX": {"swoop": 1, "riser": 1}}, "more of riser"),
                                         ({"FX": {"riser": 1, "sweep": 0}}, "above 0"), ({"FX": {"riser": 1, "sweep": float("inf")}}, "above 0"),
                                         ({"PHRASES": {"live": 5}}, "two or more"), ({"FX": 3}, "two or more")])
def test_band_shares_that_cant_work_stop_at_the_config(tmp_path, value, says):
    err = _shares_of(tmp_path, value)
    assert "BAND_SHARES" in err and says in err
