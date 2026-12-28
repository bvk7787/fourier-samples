"""Rules for a pack that's new to you: the most files it may give, folders no category takes, and a break's own
slice points kept to the device. Every pack and file here is invented."""
import os
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from fourier import settings
from fourier.devices.convert import add_cue_markers
from fourier.packs import render, rules
from fourier.packs.curate import audio
from fourier.packs.curate import listen as L

from .test_listen import SURE, gate, reasons


def kicks(n, pack):
    return [(f"/l/{pack}/Qzv{i:02}.wav", ("drum", "kick", SURE), {}) for i in range(n)]


def paths(g):
    return [d["path"] for d in g.rec]


@pytest.fixture
def most(monkeypatch):
    monkeypatch.setattr(L, "library_rel", lambda p: p[3:])
    monkeypatch.setattr(L, "CATEGORIES", {"KICKS": {}, "SNARES": {}, "PHRASES": {}, "SUB": {}})
    monkeypatch.setattr(L, "live_budgets", lambda: {"KICKS": 100, "SNARES": 300, "PHRASES": 100, "SUB": 100})
    monkeypatch.setattr(L, "PACK_MOST", [("^Vqx/", 18)])


def test_a_pack_gives_its_share_of_the_most_it_may(most):
    g = gate("KICKS", kicks(8, "Vqx") + kicks(5, "Acme"), budget=100)
    L.listen(g)
    got = paths(g)
    assert sum("/Vqx/" in p for p in got) == 3 and sum("/Acme/" in p for p in got) == 5         # (a quarter of the budget)
    assert set(reasons(g).values()) == {"pack_most"} and set(g.why["pack_most"].values()) == {3}


def test_the_previous_builds_picks_and_your_keeps_come_first(most):
    files = kicks(8, "Vqx")
    for i in (5, 7):
        files[i][2]["incumbent"] = True
    files[6][2]["pin"] = True
    g = gate("KICKS", files, budget=100)
    L.listen(g)
    assert {p[-6:-4] for p in paths(g)} == {"05", "06", "07"}


def test_a_category_nothing_listens_to_counts_too(most):
    g = SimpleNamespace(category="PHRASES", cfg={"budget": 100}, rec=[dict(id=i, row=i, path=f"/l/Vqx/{i}.wav") for i in range(6)],
                        emb_n=np.eye(6, dtype="float32"), stats={}, why={}, ear=None, floor=5)
    L.listen(g)
    assert len(g.rec) == 3 and g.stats["pack_most"] == 3             # (the category's minimum doesn't bring them back)


@pytest.mark.parametrize("value, says", [([["zorbl(", 5]], "bad regex"), ([["zorbl", -1]], "expected [a regex"), (["zorbl"], "expected [a regex"),
                                         ([["zorbl", 5, {"KICKS": "2"}]], "expected [a regex"), ([["zorbl", 5, 3]], "expected [a regex"),
                                         ([["zorbl", 5, {"KICKS": 4, "SUB": 2}]], "more than 5")])
def test_a_most_that_cant_work_stops_at_the_config(value, says):
    with pytest.raises(settings.ConfigError, match=re.escape(says)):
        settings._coerce("curate_config.PACK_MOST", value, [])


def test_a_folder_under_the_star_is_in_no_category(monkeypatch):
    monkeypatch.setattr(rules, "NEVER_IN", {"*": "^Vqx/Whole", "SUB": "^Vqx/Plim"})
    assert rules.never_here("KICKS", "Vqx/Whole/1.wav") and not rules.never_here("KICKS", "Vqx/Plim/1.wav")
    assert {"KICKS", "SUB", "DRUMLOOPS"} <= rules.barred_from("Vqx/Whole/1.wav") and rules.barred_from("Vqx/Plim/1.wav") == {"SUB"}


def test_a_packs_own_clipping_doesnt_count(monkeypatch):
    from fourier.packs.curate import gate
    r = SimpleNamespace(is_clipped=True, rel_path="Vqx/Plim/1.wav", path="/l/Vqx/Plim/1.wav")
    assert gate._clipped(r, "KICKS") and not gate._clipped(r, "DRUMLOOPS")
    monkeypatch.setattr(gate, "DRIVEN_RE", re.compile("^Vqx/"))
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


def test_the_minimum_brings_none_back_past_the_most(most, monkeypatch):
    from fourier.packs.curate import motion
    monkeypatch.setattr(motion, "moving", lambda paths, cat: set(paths))
    of = lambda pack, kind, n: [(f"/l/{pack}/Qzv{kind}{i}.wav", ("drum" if kind == "kick" else "tone", kind, SURE), {}) for i in range(n)]    # noqa: E731
    g = gate("SUB", of("Vqx", "bass", 6) + of("Vqx", "kick", 5) + of("Acme", "kick", 5), floor=6, budget=100)
    L.listen(g)
    got = paths(g)
    assert len(got) == 6 and sum("/Vqx/" in p for p in got) == 3


def test_the_shares_add_up(monkeypatch):
    budgets = {c: b for c, b in zip("ABCDEFG", (825, 750, 360, 755, 300, 340, 90))}
    monkeypatch.setattr(L, "live_budgets", lambda: budgets)
    monkeypatch.setattr(L, "CATEGORIES", {**budgets, "ZORBL": {}, "OFF": {}})      # ZORBL sets no budget
    monkeypatch.setattr(L, "CATEGORIES_OFF", ["OFF"])
    for files in (0, 5, 10, 150):
        monkeypatch.setattr(L, "PACK_MOST", [("^Vqx/", files)])
        assert sum(L._shares(c)[0][1] for c in (*budgets, "ZORBL")) == files
    assert L._shares("ZORBL")[0][1] == 8 and L._shares("OFF")[0][1] == 0
    monkeypatch.setattr(L, "PACK_MOST", [("^Vqx/", 150, {"A": 0, "B": 60})])
    got = {c: L._shares(c)[0][1] for c in (*budgets, "ZORBL")}
    assert got["A"] == 0 and got["B"] == 60 and sum(got.values()) == 150 and got["D"] > got["C"]
    monkeypatch.setattr(L, "PACK_MOST", [("^Vqx/", 150, {"OFF": 60})])
    assert sum(L._shares(c)[0][1] for c in (*budgets, "ZORBL")) == 150 and L._shares("OFF")[0][1] == 0


def test_a_banks_break_keeps_the_beat_grid(tmp_path, monkeypatch):
    from fourier.devices import squid_meta as SM
    from fourier.packs import squid
    master, stage = tmp_path / "m", tmp_path / "s"
    for d in (master / "DRUMLOOPS", stage):
        d.mkdir(parents=True)
    sf.write(master / "DRUMLOOPS/a.wav", np.zeros(88200), 44100)
    for n in "ab":
        marked(stage / f"{n}.wav", [0.1, 0.33, 0.7], sr=44100)
    e = {"bpm": 120.0, "cuts": [0.0, 0.1, 0.33, 0.7]}
    monkeypatch.setattr(render, "_loop_entries", lambda m: {str(master / "DRUMLOOPS/a.wav"): e, str(master / "DRUMLOOPS/b.wav"): {"bpm": 120.0}})
    marks = squid._bank_markers(master, stage, {"DRUMLOOPS/a.wav": "a.wav", "DRUMLOOPS/b.wav": "b.wav"},
                                SimpleNamespace(cue_sets=64, max_duration_s=11, sample_rate=44100))
    assert marks(stage / "a.wav") == tuple(k * 11025 for k in range(8))
    monkeypatch.setattr(SM, "wav_markers", lambda p: ("its own",))
    assert marks(stage / "b.wav") == ("its own",)


# --- a style's own folder ---------------------------------------------------------------------------------

def _config(tmp_path, value, code):
    settings.write_resolved(tmp_path / "r.json", {"curate_config.LOOP_STYLES": value})
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, settings.ENV: str(tmp_path / "r.json")})


def test_a_styles_loops_get_a_folder_of_their_own_at_any_tempo(tmp_path):
    r = _config(tmp_path, {"garage": "^Vqx/Zorbl "}, """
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


def test_a_styles_hat_loop_is_a_top_and_its_folder_keeps_its_name(monkeypatch):
    from fourier.packs.curate import sticky
    monkeypatch.setattr(rules, "LOOP_STYLES", {"garage": "^Vqx/"})
    assert rules.loop_band("Hat Loop 130.wav", [], "Vqx/Hat Loop 130.wav") == "tops"
    assert rules.loop_band("Qzv 130.wav", ["Closed Hihat"], "Vqx/Qzv 130.wav") == "garage"
    still = lambda band: sticky._name_still_true("garage-beats", {"band": band}, ["Vqx/Qzv 1.wav"] * 4, [""] * 4, "DRUMLOOPS")   # noqa: E731
    assert still("garage") and not still("full")


@pytest.mark.parametrize("value, says", [({"tops": "x"}, "not classic, full or tops"), ({"UK Garage": "x"}, "one word"), ({"garage": "x("}, "bad regex")])
def test_a_style_that_cant_work_stops_at_the_config(tmp_path, value, says):
    if says == "bad regex":
        with pytest.raises(settings.ConfigError, match=says):
            settings._coerce("curate_config.LOOP_STYLES", value, {})
    else:
        r = _config(tmp_path, value, "import fourier.packs.curate_config")
        assert r.returncode and "LOOP_STYLES" in r.stderr and says in r.stderr


# --- how a category divides over its bands ------------------------------------------------------------------

def _shares_of(tmp_path, value, code="print(json.dumps({c: C[c]['band_share'] for c in ('PHRASES', 'FX')}))"):
    import json
    settings.write_resolved(tmp_path / "r.json", {"curate_config.BAND_SHARES": value})
    r = subprocess.run([sys.executable, "-c", f"import json\nfrom fourier.packs.curate_config import CATEGORIES as C\n{code}"],
                       capture_output=True, text=True, env={**os.environ, settings.ENV: str(tmp_path / "r.json")})
    return json.loads(r.stdout) if not r.returncode else r.stderr


def test_a_library_sets_how_a_category_divides_over_its_bands(tmp_path):
    from fourier.packs.curate_config import FX_BAND_SHARE
    got = _shares_of(tmp_path, {"PHRASES": {"acid": 50, "bass": 100, "chords": 140, "lead": 150, "live": 40}})
    assert got["PHRASES"] == pytest.approx({"acid": 50 / 480, "bass": 100 / 480, "chords": 140 / 480, "lead": 150 / 480, "live": 40 / 480})
    assert got["FX"] == FX_BAND_SHARE
    part = _shares_of(tmp_path, {"FX": {"sweep": 1, "noise": 1}})["FX"]             # the two share what they had
    assert part["sweep"] == part["noise"] == pytest.approx(0.11) and part["riser"] == pytest.approx(0.15)
    assert sum(part.values()) == pytest.approx(1)


@pytest.mark.parametrize("value, says", [({"KICKS": {"x": 1}}, "KICKS has no band shares"), ({"FX": {"swoop": 1, "riser": 1}}, "more of riser"),
                                         ({"FX": {"riser": 1, "sweep": 0}}, "above 0"), ({"FX": {"riser": 1, "sweep": float("inf")}}, "above 0"),
                                         ({"PHRASES": {"live": 5}}, "two or more"), ({"FX": 3}, "two or more")])
def test_band_shares_that_cant_work_stop_at_the_config(tmp_path, value, says):
    err = _shares_of(tmp_path, value)
    assert "BAND_SHARES" in err and says in err


# --- files never to pick -----------------------------------------------------------------------------------

def test_a_file_on_the_list_isnt_picked_and_keeps_its_home_and_its_say(monkeypatch):
    from fourier.demo import fake_embed_text
    from fourier.packs import ratings
    from fourier.packs.curate import gate, prompts
    from fourier.packs.curate_config import CATEGORIES

    from .test_curate import _row
    monkeypatch.setattr(prompts, "embed_text", fake_embed_text)
    monkeypatch.setattr(gate, "NEVER_PICK", re.compile(r"^Vqx/(?:Plim/(?:1|2)\.wav)$", re.I))
    names = [f"Vqx/Plim/{i}.wav" for i in (1, 2, 3)]
    rows = [_row(id=i, rel_path=p, path=f"/l/{p}", filename=p.split("/")[-1], file_hash=f"h{i}") for i, p in enumerate(names)]
    emb = np.eye(3, 512, dtype="float32")

    def picked(why):
        return {d["path"] for d in gate._select_records(rows, CATEGORIES["KICKS"], emb, {0: 0, 1: 1, 2: 2}, category="KICKS",
                                                        homes=dict.fromkeys(range(3), "KICKS"), support={}, why=why)[0]}
    why = {}
    assert picked(why) == {"/l/Vqx/Plim/3.wav"} and set(why["never_pick"]) == {0, 1}
    monkeypatch.setattr(ratings, "keep_pins", lambda s=None: {"/l/Vqx/Plim/1.wav": "KICKS"})
    assert picked({}) == {"/l/Vqx/Plim/1.wav", "/l/Vqx/Plim/3.wav"}                       # (a Keep still wins)
    assert not rules.barred_from(names[0])                                              # routing doesn't read the list: its home stays
    # a Keep in another category is what keeps it out of this one, and a listed copy still says what you like
    monkeypatch.setattr(ratings, "keep_pins", lambda s=None: {"/l/Vqx/Plim/1.wav": "SNARES"})
    why, asked = {}, []
    monkeypatch.setattr(gate, "_patch_leans", lambda rec, category: asked.extend(d["path"] for d in rec) or {})
    gate._select_records(rows, CATEGORIES["KICKS"], emb, {0: 0, 1: 1, 2: 2}, category="KICKS", support={}, why=why,
                         homes={0: "SNARES", 1: "KICKS", 2: "KICKS"})
    assert set(why["never_pick"]) == {1} and "/l/Vqx/Plim/2.wav" in asked
