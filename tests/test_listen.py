"""The listening step (packs/curate/ear.py, listen.py, motion.py) and what counts as one patch
(packs/patches.py). Every pack and file here is invented."""
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from fourier.packs import patches, vendors, why_log
from fourier.packs.curate import ear as E
from fourier.packs.curate import listen as L
from fourier.packs.curate import motion
from fourier.packs.curate.homes import _band_of, _band_phrase_ok

SURE = 0.95


class FakeEar(E.Ear):
    """Hears what each row says it is: {row: ("drum"|"tone", kind, probability)}."""

    def __init__(self, said):
        self.said = said

    def __bool__(self):
        return True

    def drum(self, row):
        what, kind, p = self.said.get(row, ("tone", "bass", 1.0))
        return {kind: p, "tone": 1 - p} if what == "drum" else {"tone": 1.0}

    def tone(self, row):
        what, kind, p = self.said.get(row, ("tone", "bass", 1.0))
        return {kind: p} if what == "tone" else {"fx": 0.0}


def gate(category, files, floor=0, drops=(), budget=None):
    """A gate at the listening step. files: [(path, (what, kind, p), extra record keys)]."""
    rec = [{**dict(id=i, path=p, row=i, ab=[], dur=1.0, level=None, incumbent=False), **extra}
           for i, (p, _said, extra) in enumerate(files)]
    return SimpleNamespace(category=category, cfg={"budget": budget} if budget else {}, rec=rec, stats={}, why={},
                           emb_n=np.eye(len(files), dtype=np.float32), places=budget or 825, floor=floor, drops=set(drops), ear=FakeEar({i: s for i, (_p, s, _x) in enumerate(files)}))


def names(g):
    return sorted(d["path"].split("/")[-1] for d in g.rec)


def reasons(g):
    return {why_i: r for r, got in g.why.items() for why_i in got}


# --- patches ---------------------------------------------------------------

def test_notes_and_chords_of_one_patch_are_one_and_numbered_sounds_are_not():
    t = patches.table(["Acme/Qzv/Zorbl Lead C3.wav", "Acme/Qzv/Zorbl Lead D#4.wav", "Acme/Qzv/Stab 04.wav",
                       "Acme/Qzv/Stab 05.wav", "Acme/Qzv/Warm Amin7.wav", "Acme/Qzv/Warm Cmaj7.wav",
                       "Northwind/Qzv/Zorbl Lead C3.wav"])
    patch = {p.split("/", 2)[-1] if p.startswith("Acme") else p: k for p, (k, _n) in t.items()}
    assert patch["Zorbl Lead C3.wav"] == patch["Zorbl Lead D#4.wav"] != patch["Northwind/Qzv/Zorbl Lead C3.wav"]
    assert patch["Stab 04.wav"] != patch["Stab 05.wav"]
    assert patch["Warm Amin7.wav"] == patch["Warm Cmaj7.wav"]
    assert t["Acme/Qzv/Zorbl Lead C3.wav"][1] == 60 and t["Acme/Qzv/Zorbl Lead D#4.wav"][1] == 75


def test_a_closing_number_is_a_key_only_as_part_of_a_set():
    t = patches.table([f"Acme/Qzv/Glim {n}.wav" for n in (36, 48, 60)] + ["Acme/Qzv/Plonk 1.wav", "Acme/Qzv/Plonk 2.wav"])
    assert {t[f"Acme/Qzv/Glim {n}.wav"] for n in (36, 48, 60)} == {("Acme/Qzv :: glim", n) for n in (36, 48, 60)}
    assert t["Acme/Qzv/Plonk 1.wav"][0] != t["Acme/Qzv/Plonk 2.wav"][0]


def test_a_long_numbered_run_is_one_patch_only_where_asked():
    run = [f"Acme/Qzv/saw-cut{i}-mod{j}.wav" for i in range(5) for j in range(6)]
    assert len({k for k, _ in patches.table(run, runs=True).values()}) == 1
    assert len({k for k, _ in patches.table(run).values()}) == len(run)


# --- drum hits ----------------------------------------------------------------

@pytest.mark.acceptance("A32")
def test_the_surest_hits_come_first_and_doubtful_ones_only_fill():
    files = [(f"Acme/Qzv/BD {i}.wav", ("drum", "kick", 0.95), {}) for i in range(6)] + \
            [("Acme/Qzv/maybe.wav", ("drum", "kick", 0.6), {}), ("Acme/Qzv/clappy.wav", ("drum", "clap", 0.99), {})]
    g = gate("KICKS", files, budget=2)
    L.listen(g)
    assert names(g) == [f"BD {i}.wav" for i in range(6)]
    assert g.why == {"less_sure": {6: None}, "sounds_like": {7: "clap"}}
    g = gate("KICKS", files, budget=100)            # too few: the doubtful ones fill
    L.listen(g)
    assert len(g.rec) == 8


@pytest.mark.acceptance("A32")
def test_a_rating_of_3_or_a_keep_passes_whatever_the_ear_hears():
    g = gate("KICKS", [("Acme/Qzv/a.wav", ("drum", "clap", SURE), dict(level="good")),
                       ("Acme/Qzv/b.wav", ("drum", "clap", SURE), dict(pin=True)),
                       ("Acme/Qzv/c.wav", ("drum", "clap", SURE), {}),
                       *[(f"Acme/Qzv/k{i}.wav", ("drum", "kick", SURE), {}) for i in range(4)]], budget=1)
    L.listen(g)
    assert "a.wav" in names(g) and "b.wav" in names(g) and "c.wav" not in names(g)


def test_rim_shots_are_told_from_snares_by_ear_and_need_enough_for_a_folder():
    files = [(f"Acme/Qzv/SD {i}.wav", ("drum", "rim" if i < 20 else "snare", SURE), {}) for i in range(40)]
    g = gate("SNARES", files)
    L.listen(g)
    assert sum(d["band"] == "rim" for d in g.rec) == 20
    L.settle_bands(g.rec, ("snare",))
    assert sum(d["band"] == "rim" for d in g.rec) == 20
    few = [dict(d, band="rim" if d["id"] < 3 else "snare") for d in g.rec]
    L.settle_bands(few, ("snare",))
    assert {d["band"] for d in few} == {"snare"}


def test_a_shaker_is_no_hat():
    g = gate("HATS", [("Acme/Qzv/Shaker 2.wav", ("drum", "hat", SURE), {}), ("Acme/Qzv/HH 2.wav", ("drum", "hat", SURE), {})])
    L.listen(g)
    assert names(g) == ["HH 2.wav"]


# --- melodic sounds -------------------------------------------------------------

@pytest.mark.acceptance("A32")
@pytest.mark.parametrize("category,path,said,extra,ok", [
    ("SUB", "Acme/Qzv/Fat Bass C2.wav", ("tone", "lead", 0.9), {}, True),               # named so
    ("SUB", "Acme/Qzv/Glim C2.wav", ("tone", "bass", 0.8), {}, True),                   # surely heard so
    ("SUB", "Acme/Qzv/Glim C2.wav", ("tone", "bass", 0.5), {}, False),
    ("SUB", "Acme/Qzv/Basses/Glim C2.wav", ("tone", "bass", 0.5), {}, True),            # the folder says so
    ("SUB", "Acme/Qzv/Percussion/Bass 2.wav", ("tone", "bass", 0.9), {}, False),        # and it can say no
    ("SUB", "Acme/Qzv/Low Strings C2.wav", ("tone", "bass", 0.9), {}, False),
    ("SYNTH", "Acme/Qzv/Zorbl C3.wav", ("tone", "lead", 0.9), dict(ab=["Lead"]), True),
    ("SYNTH", "Acme/Qzv/Bass/Zorbl C3.wav", ("tone", "lead", 0.9), dict(ab=["Lead"]), False),
    ("SYNTH", "Acme/Qzv/Zorbl C3.wav", ("drum", "perc", 0.9), dict(ab=["Lead"]), False),
    ("STABS", "Acme/Qzv/Stab 3.wav", ("tone", "pad", 0.9), {}, True),
    ("STABS", "Acme/Qzv/Chord 3.wav", ("tone", "stab", 0.9), dict(dur=6.0), False),     # over 4 s it's a pad
    ("PADS", "Acme/Qzv/Chord 3.wav", ("tone", "stab", 0.9), dict(dur=6.0), True),
    ("PADS", "Acme/Qzv/Chord 3.wav", ("tone", "stab", 0.9), dict(dur=2.0), False),
    ("FX", "Acme/Qzv/tick.wav", ("tone", "fx", 0.9), dict(dur=0.2), False),             # a short hit
    ("FX", "Acme/Qzv/Riser.wav", ("tone", "fx", 0.9), dict(dur=0.2), True),
    ("VOX", "Acme/Qzv/Loops/Voice 3.wav", ("tone", "voice", 0.9), {}, False),
    ("PIANO", "Acme/Qzv/Upright C3.wav", ("tone", "keys", 0.9), {}, True),
    ("PIANO", "Acme/Qzv/Church Organ C3.wav", ("tone", "keys", 0.5), {}, True),
    ("PIANO", "Acme/Qzv/Organ Bass C3.wav", ("tone", "keys", 0.5), {}, False),
    ("PIANO", "Acme/Qzv/Organ C3.wav", ("tone", "lead", 0.9), {}, False),               # a synth's organ patch
])
def test_a_melodic_sound_is_its_categorys_kind(category, path, said, extra, ok):
    g = gate(category, [(path, said, extra)])
    L.listen(g)
    assert bool(g.rec) is ok, g.why
    if not ok:
        assert set(g.why) <= {"sounds_like", "folder_says"}


@pytest.mark.acceptance("A32")
def test_one_file_a_patch_at_the_key_nearest_the_middle():
    g = gate("STABS", [(f"Acme/Qzv/Zorbl Stab {n}.wav", ("tone", "stab", SURE), {}) for n in ("C1", "C3", "D3", "C6")])
    L.listen(g)
    assert names(g) == ["Zorbl Stab C3.wav"]
    assert set(g.why["same_patch"].values()) == {1}


def test_the_previous_builds_key_of_a_patch_stays():
    g = gate("STABS", [(f"Acme/Qzv/Zorbl Stab {n}.wav", ("tone", "stab", SURE), dict(incumbent=n == "E3")) for n in ("C3", "E3")])
    L.listen(g)
    assert names(g) == ["Zorbl Stab E3.wav"]


def test_a_drop_takes_the_patchs_other_keys(monkeypatch):
    monkeypatch.setattr(motion, "moving", lambda paths, cat: set(paths))
    files = [("Acme/Qzv/Glim Bass C2.wav", ("tone", "bass", SURE), {}), ("Acme/Qzv/Other Bass C2.wav", ("tone", "bass", SURE), {})]
    g = gate("SUB", files, drops=["Acme/Qzv/Glim Bass D2.wav"])
    L.listen(g)
    assert names(g) == ["Other Bass C2.wav"] and g.why == {"patch_dropped": {0: None}}


def test_basses_that_move_come_before_still_ones(monkeypatch):
    files = [(f"Acme/Qzv/Bass n{chr(97 + i)}x.wav", ("tone", "bass", SURE), {}) for i in range(12)]
    monkeypatch.setattr(motion, "moving", lambda paths, cat: set(sorted(paths)[:3]))
    g = gate("SUB", files, budget=5)
    L.listen(g)
    assert len(g.rec) == int(L.STILL_POOL * 5)
    assert {files[i][0].split("/")[-1] for i in range(3)} <= set(names(g))
    assert len(g.why["static"]) == 4


def test_it_never_takes_a_category_under_its_minimum():
    g = gate("STABS", [(f"Acme/Qzv/drone {i}.wav", ("tone", "atmos", SURE), {}) for i in range(9)], floor=6)
    L.listen(g)
    assert len(g.rec) == 6 and len(reasons(g)) == 3


def test_no_ear_no_change():
    g = gate("KICKS", [("Acme/Qzv/clappy.wav", ("drum", "clap", SURE), {})])
    g.ear = E.Ear(None, (), None, ())
    L.listen(g)
    assert len(g.rec) == 1 and not g.why


def test_a_vendor_or_pack_name_is_no_folder(monkeypatch):
    monkeypatch.setattr(vendors, "pack_key", lambda rel: "Acme/Bass Tones")
    assert L.folder_kind("Acme/Bass Tones/Leads/Zorbl C3.wav") is None
    assert L.folder_kind("Acme/Bass Tones/Chords/Zorbl C3.wav") == "chord"
    monkeypatch.setattr(vendors, "pack_key", lambda rel: None)
    assert L.folder_kind("Bass/Zorbl C3.wav") == "bass"


@pytest.mark.parametrize("reason,detail", [("sounds_like", "clap"), ("never_pick", None), ("less_sure", None), ("shakers_full", None), ("part_full", 10), ("pack_most", 10), ("one_drum", 3), ("folder_says", "bass"), ("same_patch", 3),
                                           ("a_loop", None), ("another_drum", None),
                                           ("patch_dropped", None), ("static", None), ("never_here", None)])
@pytest.mark.acceptance("A32")
def test_every_reason_reads_as_a_sentence(reason, detail):
    assert reason in why_log.FILTER_WORDS
    said = why_log.describe(reason, detail, {"category": "SUB"}, name_of=lambda i: f"Qzv {i}")
    assert "check" not in said and "None" not in said


# --- bands ----------------------------------------------------------------------

def test_keyboards_and_rims_have_bands_of_their_own():
    assert _band_of("keys", "Rhodes C3.wav") == "electric"
    assert _band_of("keys", "Zorbl C3.wav", ab_tags=["Organ"]) == "organ"
    assert _band_of("keys", "Upright Piano C3.wav", ab_tags=["Electric Piano"], chroma=9.0) == "note"
    assert _band_of("snare", "Rimshot 3.wav") == "rim" and _band_of("snare", "SD Trim.wav") == "snare"
    assert _band_phrase_ok("keys", "organ", "drawbar organ") and not _band_phrase_ok("keys", "note", "rhodes note")
    assert _band_phrase_ok("snare", "snare", "fat snare") and not _band_phrase_ok("snare", "snare", "rimshot snare")


# --- the ear --------------------------------------------------------------------

def _library(packs, each, seed=0):
    """Rows and embeddings of an invented library whose kinds sit apart: every drum and tone kind,
    clearly named, plus one mislabelled file (a clap called 'glorp')."""
    word = dict(kick="Kick", snare="Snare", rim="Rimshot", clap="Clap", hat="Hihat", tom="Tom", cymbal="Crash", perc="Conga",
                voice="Vox", tone="Synth", pad="Pad", stab="Stab", atmos="Foley", bass="Bass", lead="Pluck", keys="Rhodes",
                wind="Flute", string="Cello", fx="Riser")
    rng = np.random.default_rng(seed)
    at = {k: v / np.linalg.norm(v) for k, v in zip(word, rng.normal(size=(len(word), 64)))}
    rows, emb = [], []
    for k, w in word.items():
        for pack in range(packs):
            for i in range(each):
                rows.append((len(emb), f"Acme/Pack {pack}/{w} {i:02d}.wav", 1.0))
                emb.append(at[k] + rng.normal(scale=0.05, size=64))
    rows.append((len(emb), "Acme/Pack 0/glorp.wav", 1.0)); emb.append(at["clap"])
    X = np.array(emb, dtype=np.float32)
    return rows, X / np.linalg.norm(X, axis=1, keepdims=True)


@pytest.fixture
def taught(monkeypatch, tmp_path):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path))
    E._HEARD.clear()
    monkeypatch.setattr(E._vendors, "pack_key", lambda rel: "/".join(rel.split("/")[:2]))
    yield monkeypatch
    E._HEARD.clear()


def _hear(monkeypatch, rows, X):
    E._HEARD.clear()
    monkeypatch.setattr(E, "_rows", lambda session, id2row: rows)
    said = []
    return E.hear(None, X, {i: i for i in range(len(X))}, said.append), said


def test_the_ear_learns_from_clear_names_and_hears_an_unclear_one(taught):
    rows, X = _library(5, 10)
    ear, said = _hear(taught, rows, X)
    assert ear and ear.drum(len(X) - 1)["clap"] > 0.8 and len(said) == 2
    again, said = _hear(taught, rows, X)                # from the file
    assert not said and np.array_equal(again.drums, ear.drums) and again.tone_kinds == ear.tone_kinds


@pytest.mark.parametrize("packs,each,noise", [(3, 20, 0.0), (5, 4, 0.0), (5, 10, 9.0)])
@pytest.mark.acceptance("A32")
def test_a_library_that_cant_teach_it_has_no_ear(taught, packs, each, noise):
    """Too few packs, too few files, or names that say nothing about the sound."""
    rows, X = _library(packs, each)
    X = X + np.random.default_rng(1).normal(scale=noise, size=X.shape).astype(np.float32) if noise else X
    assert not _hear(taught, rows, X)[0]


@pytest.mark.parametrize("name,tags,first,goes_on,ok", [
    ("Zorbl Chime 02", ["Loop", "Chime"], False, True, True),       # a one-shot first: Live's tag alone isn't enough
    ("Zorbl 27", ["Loop", "Lead"], True, False, True),              # over before the file is
    ("Zorbl 27", ["Loop", "Lead"], True, True, False),
    ("Zorbl C3", ["Loop", "Lead"], True, True, True),               # a played note
    ("Zorbl C-03", ["Loop", "Lead"], True, True, True),
    ("Arp 4 Zorbl", ["Loop", "Lead"], False, False, False),         # its name says so
    ("Zorbl Pat 155.5bpm", ["Loop", "Lead"], False, False, False),
    ("Zorbl Arpeggio 3", ["Loop", "Lead"], False, False, False),
    ("ARP 2600 Zorbl", ["Loop", "Lead"], False, False, True),       # (the synth)
    ("ARP2600 Zorbl", ["Loop", "Lead"], False, False, True),
    ("Arp 4 Zorbl", ["Lead"], False, True, True),                   # and Live doesn't
])
def test_a_loop_or_a_phrase_is_no_synth(monkeypatch, name, tags, first, goes_on, ok):
    monkeypatch.setattr(motion, "moving", lambda paths, cat: set(paths))
    monkeypatch.setattr(motion, "looping", lambda paths: set(paths) if goes_on else set())
    file = (f"Acme/Qzv/{name}.wav", ("tone", "lead", SURE), dict(ab=tags, loop_first=first))
    g = gate("SYNTH", [file])
    L.listen(g)
    assert bool(g.rec) is ok and (ok or g.why == {"a_loop": {0: None}})
    g = gate("SYNTH", [(file[0], file[1], {**file[2], "level": "good"})])       # a 3 always passes
    L.listen(g)
    assert g.rec


@pytest.mark.parametrize("name,ok", [("Zorblchord3", False), ("Zorbl Qchords 13", False), ("Zorbl Harpsichord 3", True),
                                     ("Zorbl Omnichord", True), ("Zorbl 3", True)])
def test_a_chord_glued_into_a_name_is_no_synth(monkeypatch, name, ok):
    monkeypatch.setattr(motion, "moving", lambda paths, cat: set(paths))
    g = gate("SYNTH", [(f"Acme/Qzv/{name}.wav", ("tone", "lead", SURE), dict(ab=["Lead"]))])
    L.listen(g)
    assert bool(g.rec) is ok


def test_a_kick_with_another_drum_in_it_comes_last(monkeypatch):
    files = [(f"Acme/Qzv/k{i}.wav", ("drum", "kick", SURE), dict(incumbent=i == 0)) for i in range(4)] + \
            [("Acme/Qzv/doubtful.wav", ("drum", "kick", 0.3), {})]
    asked = []
    monkeypatch.setattr(motion, "with_another_drum", lambda paths: asked.append(paths) or {"Acme/Qzv/k0.wav"} & set(paths))
    g = gate("KICKS", files, budget=1)
    L.listen(g)
    assert names(g) == ["k1.wav", "k2.wav", "k3.wav"] and g.why["another_drum"] == {0: None}
    g = gate("KICKS", files, budget=9)              # too few: it fills
    L.listen(g)
    assert len(g.rec) == 5
    files[0][2]["level"] = "good"                   # a 3 always passes, and isn't measured
    g = gate("KICKS", files, budget=1)
    L.listen(g)
    assert "k0.wav" in names(g) and "Acme/Qzv/k0.wav" not in asked[-1]
    asked.clear()
    L.listen(gate("SNARES", [("Acme/Qzv/s.wav", ("drum", "snare", SURE), {})]))
    assert not asked


def test_an_unusual_pick_of_the_last_build_holds_one_of_their_places(monkeypatch):
    files = [("Acme/Qzv/old.wav", ("drum", "kick", 0.6), dict(incumbent=True))] + \
            [(f"Acme/Qzv/k{i}.wav", ("drum", "kick", SURE), {}) for i in range(30)]
    g = gate("KICKS", files, budget=10)
    L.listen(g)
    assert "old.wav" in names(g) and not g.rec[0].get("unusual")
    monkeypatch.setitem(L.UNUSUAL_SHARE, "KICKS", 0.15)
    g = gate("KICKS", files, budget=10)
    L.listen(g)
    assert "old.wav" in names(g) and next(d for d in g.rec if d["id"] == 0)["unusual"]


# --- motion ---------------------------------------------------------------------

def test_a_held_tone_sits_still_and_a_swell_or_a_filter_moves(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path))
    sr = 22050
    t = np.arange(2 * sr) / sr
    held = 0.4 * np.sin(2 * np.pi * 110 * t)
    bright = sum(np.sin(2 * np.pi * 110 * k * t) / k * np.clip(t * 20 - k, 0, 1) for k in range(1, 25)) * 0.2
    for name, y in dict(held=held, swell=held * (0.05 + t / 2), opening=bright).items():
        sf.write(tmp_path / f"{name}.wav", y, sr)
    paths = [str(tmp_path / f"{n}.wav") for n in ("held", "swell", "opening", "gone")]
    assert motion.moving(paths, "SUB") == set(paths[1:3])
    monkeypatch.setattr(motion, "measure", lambda p: pytest.fail("measured twice"))
    assert motion.moving(paths, "SUB") == set(paths[1:3])


def test_the_treble_left_in_a_kick_and_a_file_that_stops_mid_sound(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path))
    sr = 44100
    t = np.arange(sr) / sr
    kick = 0.8 * np.sin(2 * np.pi * 55 * t) * np.exp(-t * 8)
    click = np.random.default_rng(0).normal(0, 0.3, sr)
    lead_in = np.zeros(sr // 5)                     # (it's measured from where it sounds)
    for name, y in dict(plain=kick + click * (t < 0.01), hat=kick + click * np.exp(-t * 10) * 0.3, held=0.5 * np.sin(2 * np.pi * 220 * t),
                        fades=0.5 * np.sin(2 * np.pi * 220 * t) * np.exp(-t * 9)).items():
        sf.write(tmp_path / f"{name}.wav", np.concatenate([lead_in, y]), sr)
    sf.write(tmp_path / "short.wav", kick[:1500], sr)
    p = {n: str(tmp_path / f"{n}.wav") for n in ("plain", "hat", "held", "fades", "short", "gone")}
    assert motion.with_another_drum([p["plain"], p["hat"], p["short"], p["gone"]]) == {p["hat"]}
    assert motion.late_treble(p["short"]) == motion.QUIET_DB and motion.late_treble(p["gone"]) is None
    hits = sum(np.roll(kick, k * sr // 4) * (t >= k / 4) for k in range(4))
    sf.write(tmp_path / "hits.wav", hits, sr)
    p["hits"] = str(tmp_path / "hits.wav")
    assert motion.ending(p["held"])[0] > 0.9 and motion.ending(p["fades"])[0] < 0.05 and motion.ending(p["hits"])[1] == 4
    assert motion.looping(p.values()) == {p["hits"]}         # one held hit is no loop, still sounding or not
    monkeypatch.setattr(motion, "late_treble", lambda q: pytest.fail("measured twice"))
    assert motion.with_another_drum([p["plain"], p["hat"], p["short"]]) == {p["hat"]}


def test_the_folder_of_a_rated_file_is_read_once_and_alone(tmp_path, monkeypatch):
    from fourier.db import session as S
    from fourier.db.models import Sample
    from fourier.packs.curate import reach
    old = (S._engine, S._SessionLocal)
    S._engine = S._SessionLocal = None
    try:
        S.init_db(tmp_path / "t.db")
        paths = [f"/l/Acme/{f}/Blip {i}.wav" for f in ("Qzv_1", "Qzv_1/Sub", "QzvX1") for i in range(3)]
        with S.session_scope() as s:
            for i, p in enumerate(paths):
                s.add(Sample(id=i + 1, path=p, rel_path=p[3:], filename=os.path.basename(p), duration_s=1.0))
        assert reach._folder_mates({"/l/Acme/Qzv_1/Blip 1.wav"}) == set(paths[:3])
        monkeypatch.setattr(reach, "_under_folder", lambda f: pytest.fail("read twice"))
        assert reach._folder_mates({"/l/Acme/Qzv_1/Blip 2.wav"}) == set(paths[:3])
    finally:
        if S._engine is not None:
            S._engine.dispose()
        S._engine, S._SessionLocal = old
        reach._MATES.clear()


@pytest.mark.parametrize("attack", [0.002, 0.05, 0.1, 0.2, 0.5])
def test_a_soft_attack_is_one_hit_and_gated_notes_are_many(tmp_path, attack):
    sr = 44100
    t = np.arange(2 * sr) / sr
    f = str(tmp_path / "a.wav")
    sf.write(f, 0.5 * np.sin(2 * np.pi * 220 * t) * np.clip(t / attack, 0, 1), sr)
    assert motion.ending(f)[1] == 1
    for bpm in (100, 125, 147, 174):
        for gate in (0.5, 0.65):               # (a gap under 30 ms is too short to hear as one)
            step = 15 / bpm
            on = np.clip((t % step) / 0.002, 0, 1) * ((t % step) < gate * step)
            sf.write(f, 0.5 * np.sin(2 * np.pi * 220 * t) * on, sr)
            assert abs(motion.ending(f)[1] - np.ceil(2 / step)) <= 1, (bpm, gate)


@pytest.mark.parametrize("bad", ["[]", "null", "5", "{", '{"P": 5}', '{"P": [S]}', '{"P": [S, null]}', '{"P": [S, "x"]}', '{"P": [S, 0.9]}',
                                 '{"P": [S, [0.9]]}'])
def test_a_cache_another_version_left_or_a_damaged_one_is_measured_again(tmp_path, monkeypatch, bad):
    import json
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path))
    f = tmp_path / "a.wav"
    f.write_bytes(b"x")
    (tmp_path / "cache" / "ear").mkdir(parents=True)
    text = bad.replace("P", str(f)).replace("S", json.dumps(motion._stamp(str(f))))
    for name in ("motion-SUB", "treble-KICKS", "hits-SYNTH"):
        (tmp_path / "cache" / "ear" / f"{name}.json").write_text(text)
    monkeypatch.setattr(motion, "measure", lambda p: (9.0, None))
    monkeypatch.setattr(motion, "ending", lambda p: (0.9, 5))
    monkeypatch.setattr(motion, "late_treble", lambda p: -10.0)
    assert motion.moving([str(f)], "SUB") == motion.looping([str(f)]) == {str(f)}
    if "0.9]}" not in bad or "[0.9]" in bad:        # (a lone number is what the kicks' cache holds)
        assert motion.with_another_drum([str(f)]) == {str(f)}


def test_a_kick_with_another_drum_is_the_last_to_come_back():
    files = [("Acme/Qzv/k.wav", ("drum", "kick", SURE), {})] + [(f"Acme/Qzv/d{i}.wav", ("drum", "kick", 0.3), {}) for i in range(6)] + \
            [("Acme/Qzv/mixed.wav", ("drum", "kick", SURE), dict(incumbent=True))]
    g = gate("KICKS", files, budget=0.4, floor=7)
    g.cfg["budget"] = 1
    with pytest.MonkeyPatch.context() as m:
        m.setattr(L, "DRUM_POOL", 1.0)
        m.setattr(motion, "with_another_drum", lambda paths: {"Acme/Qzv/mixed.wav"})
        L.listen(g)
    assert len(g.rec) == 7 and "mixed.wav" not in names(g)


@pytest.mark.parametrize("classes,tags,first", [(["Loop", "OneShot"], ["Loop"], True), (["OneShot", "Loop"], ["Loop"], False),
                                                (None, ["Loop"], False), (["OneShot"], [], None)])
def test_the_record_says_whether_sononym_calls_it_a_loop_first(classes, tags, first):
    from fourier.metadata.rows import CANDIDATE_FIELDS
    from fourier.packs.curate.gate import _mkrec
    r = SimpleNamespace(**{**{f: None for f in CANDIDATE_FIELDS}, **dict(id=1, filename="Zorbl 27.wav", rel_path="Acme/Qzv/Zorbl 27.wav",
                                                                         duration_s=2.0, classes=classes, ableton_tags=tags)})
    assert _mkrec(r, "Acme/Qzv", r.rel_path, "SYNTH", None, {1: 0}).get("loop_first") == first


def test_a_2_counts_against_its_whole_patch(tmp_path, monkeypatch):
    from fourier.packs import ratings as R
    from fourier.packs.curate import reach
    from fourier.packs.curate.reach import _patch_leans
    monkeypatch.setattr(R, "leans", lambda s=None: {f"Acme/Qzv/{n}.wav": v for n, v in said.items()})
    monkeypatch.setattr(R, "keep_pins", lambda s=None: {})
    monkeypatch.setattr(R, "levels", lambda s=None: {})

    def against(category, *names):
        rec = [dict(path=f"Acme/Qzv/{x}.wav", **own.get(x, {})) for x in names]
        return [n for n in names if f"Acme/Qzv/{n}.wav" in _patch_leans(rec, category)]
    own: dict = {}
    said = {"60 Zorbl Lead C3": -1}
    assert against("SYNTH", "60 Zorbl Lead C3_0001", "72 Zorbl Lead C4", "60 Glim Lead C3") == ["60 Zorbl Lead C3_0001", "72 Zorbl Lead C4"]
    said["48 Zorbl Lead C2"] = 1                    # you also liked a key of it: no say
    assert against("SYNTH", "60 Zorbl Lead C3_0001") == []
    said = {"Warm Stab Cmaj": -1, "Kit C 04": -1, "Plonk 1": -1}
    assert against("STABS", "Warm Stab Fmaj", "Kit C 05", "Plonk 2") == ["Warm Stab Fmaj"]      # numbers are other sounds
    said = {"BD Zorbl C1": -1}
    assert against("KICKS", "BD Zorbl D1") == [] and against("SUB", "BD Zorbl D1") == ["BD Zorbl D1"]
    said = {"Zorbl Lead C3": -1}
    own = {"Zorbl Lead C4": dict(level="fine")}     # one with a rating of its own keeps it
    assert against("SYNTH", "Zorbl Lead C4", "Zorbl Lead D4") == ["Zorbl Lead D4"]
    own = {"Zorbl Lead C4": dict(level="good")}     # a copy of it is rated 3: you like a key of this patch
    assert against("SYNTH", "Zorbl Lead C4", "Zorbl Lead D4") == []
    own, said = {}, {"Blip 24": -1}                 # part of a numbered series looks like keys, the whole folder doesn't
    assert against("WAVES", "Blip 21", "Blip 33") == []
    monkeypatch.setattr(reach, "_folder_mates", lambda paths: {f"Acme/Qzv/Blip {i:02d}.wav" for i in range(1, 41)})
    assert against("BLIPS", "Blip 21", "Blip 33") == []


def test_an_earlier_pick_just_past_a_mark_stays_and_a_new_one_doesnt():
    for incumbent in (True, False):
        g = gate("KICKS", [("Acme/Qzv/a.wav", ("drum", "kick", 0.55), dict(incumbent=incumbent)),
                           *[(f"Acme/Qzv/k{i}.wav", ("drum", "kick", SURE), {}) for i in range(5)]], budget=1)
        L.listen(g)
        assert ("a.wav" in names(g)) is incumbent
        g = gate("STABS", [("Acme/Qzv/Glim.wav", ("tone", "stab", 0.3), dict(incumbent=incumbent))])
        L.listen(g)
        assert bool(g.rec) is incumbent


def test_a_program_kits_open_hat_rides_with_open_hats():
    from fourier.packs.curate.category import _Category, _seat_kit_files
    rec = [dict(id=i, path=f"/l/h{i}.wav", row=i, band="open" if i == 2 else "closed") for i in range(3)]
    folders = [dict(idxs=[0, 1], _pick=[0, 1], band="closed"), dict(idxs=[2], _pick=[2], band="open")]
    hit = dict(id=9, path="/l/oh.wav", row=0, band="open", program="Qzv", rider=True)     # sounds just like a closed one
    b = _Category.__new__(_Category)
    b.rec, b.clusters, b.riders, b.why, b.emb_n, b.cfg = rec, folders, [hit], {}, np.eye(3, dtype=np.float32), {"band": "hats"}
    _seat_kit_files(b)
    assert folders[1]["_pick"] == [2, 3] and folders[0]["_pick"] == [0, 1]


# --- the gate around it -----------------------------------------------------------

def _row(i, path, **kw):
    base = dict(id=i, rel_path=path, path=f"/l/{path}", filename=path.split("/")[-1], file_hash=None, file_format="wav",
                duration_s=0.5, brightness=0.5, noisiness=0.3, harmonicity=0.7, crest_factor=4.3, base_note=None,
                base_note_confidence=None, attack_time_ms=20.0, decay_time_ms=350.0, sub_weight=0.0, is_clipped=0,
                tempo_bpm=None, bpm_reliable=0, onset_rate_hz=None, chroma_concentration=None, spectral_flatness_mean=0.5,
                rms_mean=0.2, dc_offset_ratio=0.0, ableton_tags=None)
    return SimpleNamespace(**{**base, **kw})


def test_an_overlays_never_in_reads_the_path_and_lives_tags(monkeypatch):
    from fourier.packs import rules
    from fourier.packs.curate import gate as G
    from fourier.packs.curate_config import CATEGORIES
    monkeypatch.setattr(rules, "NEVER_IN", {"KICKS": r"/zorbl[^/]*\[|\[.*Cowbell"})
    rows = [_row(1, "Acme/Qzv/Zorbl 1.wav"), _row(2, "Acme/Zorbl Kit/BD 2.wav"), _row(3, "Acme/Qzv/BD 3.wav", ableton_tags=["Cowbell"]),
            _row(4, "Acme/Qzv/BD 4.wav")]
    why = {}
    rec, _fm, stats = G._select_records(rows, CATEGORIES["KICKS"], np.eye(4, dtype="float32"), {i + 1: i for i in range(4)},
                                        category="KICKS", why=why)
    assert sorted(d["id"] for d in rec) == [2, 4] and why["never_here"] == {1: None, 3: None} and stats["never_here"] == 2


def test_the_vendor_caps_draw_stays_put_when_files_come_and_go():
    from fourier.packs.curate.gate import _cap_vendor_share

    def pool(n, skip=()):
        return [dict(id=i, path=f"/l/Acme/q{i}.wav", vendor="Acme", qual=0.5) for i in range(n) if i not in skip] + \
               [dict(id=1000 + i, path=f"/l/V{i % 3}/q{i}.wav", vendor=f"V{i % 3}", qual=0.5) for i in range(60)]
    first = {d["id"] for d in _cap_vendor_share(pool(200), None, 0.4) if d["vendor"] == "Acme"}
    later = {d["id"] for d in _cap_vendor_share(pool(202, skip=(5,)), None, 0.4) if d["vendor"] == "Acme"}
    assert len(first) == len(later) == 40 and len(first & later) >= 37


# --- ratings that only teach settle ties -------------------------------------------

@pytest.mark.acceptance("A33")
def test_a_teaching_rating_settles_a_tie_and_nothing_else():
    rows = [(f"Acme/Qzv/k{i}.wav", ("drum", "kick", 0.75), dict(lean={3: 1, 5: -1}.get(i))) for i in range(9)]
    g = gate("KICKS", rows, budget=2)                              # equally sure: 6 of the 9 fit
    L.listen(g)
    assert "k3.wav" in names(g) and "k5.wav" not in names(g)
    g = gate("KICKS", [*[(f"Acme/Qzv/k{i}.wav", ("drum", "kick", 0.95), {}) for i in range(6)],
                       ("Acme/Qzv/liked.wav", ("drum", "kick", 0.75), dict(lean=1))], budget=2)
    L.listen(g)
    assert "liked.wav" not in names(g)                             # a 4 the ear is less sure of isn't pinned


@pytest.mark.acceptance("A33")
def test_a_folders_near_tie_goes_to_the_liked_file_and_a_clear_win_stands():
    from fourier.packs.curate import families as F
    P = np.array([[0.0, 0.0], [0.05, 0.0], [1.0, 0.0], [-1.05, 0.0]])

    def won(**lean):
        rec = [dict(path=f"/l/{i}", clip=0, sup=1, qual=0.5, fav=0, lean=lean.get(f"r{i}")) for i in range(4)]
        return F._stable_pick(range(4), 1, rec, P)
    assert won() == [0] and won(r1=1) == [1] and won(r0=-1) == [1]
    assert won(r2=1) == [0]                                        # far from the folder's middle


def test_an_earlier_pick_rated_two_has_to_win_its_place_again():
    from fourier.packs.curate import families as F
    P = np.array([[0.0], [0.02], [0.04]])
    rec = [dict(path=f"/l/{i}", clip=0, sup=1, qual=0.5, fav=0, incumbent=i == 0) for i in range(3)]
    assert F._stable_pick(range(3), 1, rec, P) == [0]
    rec[0]["lean"] = -1
    assert F._stable_pick(range(3), 1, rec, P) == [1]


@pytest.mark.acceptance("A33")
def test_loops_settle_near_ties_by_rating_in_a_folder_and_in_a_packs_share():
    from fourier.packs.curate import families as F
    from fourier.packs.curate import taste as T
    P = np.array([[0.0, 0.0], [0.05, 0.0], [1.0, 0.0], [-1.05, 0.0]], dtype=np.float32)

    def loops(**lean):
        return [dict(id=i, row=i, path=f"/lib/SampleLibrary/Acme/Qzv/{i}.wav", clip=0, sup=1, qual=0.5, fav=0, chance=0.6,
                     lean=lean.get(f"r{i}")) for i in range(4)]
    for lean, won in (({}, 0), (dict(r1=1), 1), (dict(r0=-1), 1), (dict(r2=1), 0)):
        rec = loops(**lean)
        assert F._stable_pick(range(4), 1, rec, P) == [won]
        assert set(range(4)) - set(T.seat_packs(rec, P, 1)) == {won}
    rec = loops(r2=1)
    rec[2]["chance"] = 0.1                                         # rated 4, but its kind is a long shot: no pin
    assert F._stable_pick(range(4), 2, rec, P) != [2]


def test_a_two_that_won_its_place_with_that_rating_keeps_it():
    from fourier.packs.curate.notes import _stays
    assert _stays(dict(incumbent=True)) and _stays(dict(incumbent=True, lean=1)) and not _stays(dict(lean=1))
    assert not _stays(dict(incumbent=True, lean=-1))               # rated 2 since: it has to win again
    assert _stays(dict(incumbent=True, lean=-1, stood=True))       # it did, in the last build
    assert _stays(dict(incumbent=True, lean=-1, settled=True))


def test_the_manifest_says_who_stood_against_a_two(monkeypatch):
    from fourier.packs.curate import sticky
    entries = [dict(family="a", src="/l/1.wav", lean=-1), dict(family="a", src="/l/2.wav")]
    monkeypatch.setattr(sticky, "_PREV_FAMS", {"doc": {"categories": {"KICKS": {"entries": entries}}}, "moves": {"/l/1.wav": "/l/new.wav"}})
    assert sticky._stood("KICKS") == {"/l/new.wav"} and sticky._stood("HATS") == set()


# --- the caches, the names and the settings around it ---------------------------------

def test_a_damaged_ear_cache_is_heard_again(tmp_path, monkeypatch):
    from fourier.packs.curate import ear as E
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path))
    monkeypatch.setattr(E, "TEACH_MIN", 1)
    monkeypatch.setattr(E, "_rows", lambda s, i: [])
    monkeypatch.setattr(E, "_teach", lambda *a: (np.ones((6, 2), np.float32), ["kick", "snare"]))
    emb, ids = np.eye(6, 4, dtype=np.float32), {i: i for i in range(6)}

    def hear():
        E._HEARD.clear()
        return E.hear(None, emb, ids, lambda *a: None)
    assert hear().drum_kinds == ["kick", "snare"]
    f, = (tmp_path / "cache" / "ear").glob("*.npz")
    whole = f.read_bytes()
    for bad in (b"", whole[:len(whole) // 2], b"not a zip", whole[:80] + bytes([whole[80] ^ 255]) + whole[81:]):
        f.write_bytes(bad)
        assert hear().drum_kinds == ["kick", "snare"]
    before = E._key([], emb)
    emb[4, 1] = 0.5                                                # any one file read again is another library
    assert E._key([], emb) != before
    E._HEARD.clear()


def test_a_cloud_file_isnt_read_for_its_movement_and_a_failed_read_isnt_kept(tmp_path, monkeypatch):
    from fourier import platforms
    from fourier.packs.curate import motion
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path))
    a = tmp_path / "a.wav"
    a.write_bytes(b"x")
    monkeypatch.setattr(platforms, "cloud_only", lambda p: True)
    monkeypatch.setattr(motion, "measure", lambda p: pytest.fail("read a file that is still in the cloud"))
    assert motion.moving([str(a)], "SUB") == set()
    monkeypatch.setattr(platforms, "cloud_only", lambda p: False)
    monkeypatch.setattr(motion, "measure", lambda p: None)
    assert motion.moving([str(a)], "SUB") == set()
    monkeypatch.setattr(motion, "measure", lambda p: (9.0, None))
    assert motion.moving([str(a)], "SUB") == {str(a)}


def test_a_file_with_no_numbers_in_it_sits_still(tmp_path):
    import soundfile as sf
    from fourier.packs.curate import motion
    sf.write(tmp_path / "n.wav", np.full(44100, np.nan, np.float32), 44100, subtype="FLOAT")
    assert motion.measure(str(tmp_path / "n.wav")) == (0.0, None) and motion.measure(str(tmp_path / "gone.wav")) is None


def test_a_snare_folder_keeps_its_name_and_never_takes_a_rims(monkeypatch):
    from fourier.packs.curate import sticky
    from fourier.packs.curate_config import CATEGORIES
    monkeypatch.setattr(sticky, "_name_still_true", lambda *a: True)

    def named(old, new):
        monkeypatch.setattr(sticky, "_PREV_FAMS", {"doc": {"categories": {"SNARES": {"entries": [
            dict(family=old, src=f"/l/{i}.wav") for i in range(20)]}}}, "moves": {}})
        rec = [dict(path=f"/l/{i}.wav", band="snare") for i in range(20)]
        c = [dict(name=new, idxs=list(range(20)))]
        sticky._apply_sticky_names(c, "SNARES", rec, CATEGORIES["SNARES"])
        return c[0]["name"]
    assert named("tight-gritty", "dark-gritty") == "tight-gritty"
    assert named("rim-rimshot-dark", "dark-gritty") == "dark-gritty" and named("dark-gritty", "rim-tight") == "rim-tight"


@pytest.mark.parametrize("value, says", [({"SUB": "zorbl("}, "NEVER_IN: SUB: bad regex"), ({"SUB": ["a", "b"]}, "expected one regex")])
def test_a_never_in_that_cant_work_stops_at_the_config(value, says):
    from fourier import settings
    with pytest.raises(settings.ConfigError, match=re.escape(says)):
        settings._coerce("curate_config.NEVER_IN", value, {})
    assert settings._coerce("curate_config.NEVER_IN", {"SUB": "zorbl"}, {}) == {"SUB": "zorbl"}


@pytest.mark.parametrize("name, value", [("NEVER_IN", {"SUBS": "zorbl"}), ("PACK_MOST", [["zorbl", 5, {"SUBS": 2}]])])
def test_a_rule_for_no_category_stops_at_the_config(tmp_path, name, value):
    import subprocess
    import sys
    from fourier import settings
    settings.write_resolved(tmp_path / "r.json", {f"curate_config.{name}": value})
    r = subprocess.run([sys.executable, "-c", "import fourier.packs.curate_config"], capture_output=True, text=True,
                       env={**os.environ, settings.ENV: str(tmp_path / "r.json")})
    assert r.returncode and f"{name}: no category SUBS" in r.stderr


@pytest.mark.parametrize("value", ["", "zorbl/1|"])
def test_a_list_of_files_not_to_pick_that_takes_every_file_stops_at_the_config(tmp_path, value):
    import subprocess
    import sys
    from fourier import settings
    settings.write_resolved(tmp_path / "r.json", {"curate_config.NEVER_PICK": re.compile(value, re.I)})
    r = subprocess.run([sys.executable, "-c", "import fourier.packs.curate_config"], capture_output=True, text=True,
                       env={**os.environ, settings.ENV: str(tmp_path / "r.json")})
    assert r.returncode and "NEVER_PICK: it matches every file" in r.stderr


def test_a_kits_open_hat_stays_out_where_there_are_only_closed_folders():
    from fourier.packs.curate.category import _Category, _seat_kit_files
    rec = [dict(id=i, path=f"/l/h{i}.wav", row=i, band="closed") for i in range(2)]
    hit = dict(id=9, path="/l/oh.wav", row=0, band="open", program="Qzv", rider=True)
    for cfg, picks in (({"band": "hats"}, [0, 1]), ({"band": "snare", "band_whole": ("closed",)}, [0, 1, 2])):
        folders = [dict(idxs=[0, 1], _pick=[0, 1], band="closed")]
        b = _Category.__new__(_Category)
        b.rec, b.clusters, b.riders, b.why, b.emb_n, b.cfg = list(rec), folders, [dict(hit)], {}, np.eye(3, dtype=np.float32), cfg
        _seat_kit_files(b)
        assert folders[0]["_pick"] == picks and (9 in b.why["kit_unseated"]) == (len(picks) == 2)


# --- the build calls them ---------------------------------------------------------------

def test_the_gate_joins_a_few_rims_to_the_snares_and_remembers_who_stood(monkeypatch):
    from fourier.packs.curate import gate as G
    from fourier.packs.curate import sticky
    from fourier.packs.curate_config import CATEGORIES
    rows = [_row(i, f"Acme/Qzv {i}/{'Rimshot' if i < 4 else 'Snare'} {i}.wav") for i in range(1, 30)]
    entries = [dict(family="tight", src=r.path, **({"lean": -1} if r.id == 7 else {})) for r in rows]
    monkeypatch.setattr(sticky, "_PREV_FAMS", {"doc": {"categories": {"SNARES": {"entries": entries}}}, "moves": {}})
    emb = np.random.default_rng(3).standard_normal((29, 64)).astype(np.float32)
    rec, _fm, _stats = G._select_records(rows, CATEGORIES["SNARES"], emb / np.linalg.norm(emb, axis=1, keepdims=True),
                                         {r.id: i for i, r in enumerate(rows)}, category="SNARES")
    assert {1, 2, 3} <= {d["id"] for d in rec} and {d["band"] for d in rec} == {"snare"}
    assert [d["id"] for d in rec if d["stood"]] == [7]


def test_a_build_leaves_a_bell_untuned_and_the_manifest_says_so(tmp_path, monkeypatch):
    from fourier.packs import curate
    from fourier.packs.curate import category, notes, prompts
    rows, rng = [], np.random.default_rng(5)
    for i in range(1, 25):
        p = tmp_path / "SampleLibrary" / "Acme" / f"Pack{i % 4}" / f"Zorbl Lead {i}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        t = np.arange(22050) / 44100
        sf.write(p, 0.4 * np.sin(2 * np.pi * (200 + 9 * i) * t) * np.exp(-3 * t), 44100, subtype="PCM_16")
        rows.append(_row(i, f"Acme/Pack{i % 4}/{p.name}"))
        rows[-1].path = str(p)
    emb = rng.standard_normal((24, 16)).astype("float32")
    monkeypatch.setattr(category, "index_stale", lambda s: (False, 24, 24))
    monkeypatch.setattr(category, "load_index", lambda: (np.arange(1, 25), emb))
    monkeypatch.setattr(category, "_fetch_rows", lambda *a, **k: list(rows))
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.ones(16, np.float32))
    monkeypatch.setattr(notes, "_detect_pitch", lambda p: 62.0)
    monkeypatch.setattr(notes, "_second_reading", lambda p, s=0.0: (67.6 if p.endswith("8.wav") else 62.0) + s)
    _s, entries = curate.build_taxonomy(None, "SYNTH", str(tmp_path / "out"), homes={r.id: "SYNTH" for r in rows}, support={},
                                        votes={}, return_entries=True, budget_override=24, log=lambda m: None)
    bells = {e["src"] for e in entries if e["src"].endswith("8.wav")}
    assert bells and {e["src"] for e in entries if e.get("no_one_pitch")} == bells
    assert {e.get("retune") for e in entries if e["src"] in bells} == {None} and {e.get("retune") for e in entries} == {None, -2.0}


@pytest.mark.parametrize("name, value, says", [("CLASSIC_BREAK_TEMPOS", (130, 110), "slowest first"), ("CLASSIC_BREAK_TEMPOS", ("fast",), "tempos in BPM"),
                                               ("INSTRUMENT_NAMED_EXTRA", {"ZORBL"}, "no category ZORBL")])
def test_a_folder_rule_that_cant_work_stops_at_the_config(tmp_path, name, value, says):
    import subprocess
    import sys
    from fourier import settings
    settings.write_resolved(tmp_path / "r.json", {f"curate_config.{name}": value})
    r = subprocess.run([sys.executable, "-c", "import fourier.packs.curate_config"], capture_output=True, text=True,
                       env={**os.environ, settings.ENV: str(tmp_path / "r.json")})
    assert r.returncode and name in r.stderr and says in r.stderr
