"""One sound, one chance: names read the same way everywhere, the note a patch is taken at, and a sound a
library bars from one category offered to the next. Every pack and file here is invented."""
import re
from types import SimpleNamespace

import numpy as np
import pytest

from fourier.packs import identity, patches, rules
from fourier.packs.curate import copies, homes, listen

from .test_curate import _row  # noqa: F401  (the fixtures' module)
from .test_why import _row as why_row
from .test_why import route_one


def of(*names, folder="Acme/Qzv", **k):
    paths = [f"{folder}/{n}.wav" for n in names]
    t = patches.table(paths, **k)
    return [t[p] for p in paths]


@pytest.mark.parametrize("a, b", [
    ("Zorbl V30 C3", "Zorbl V115 F#2"), ("Zorbl C2 FFF", "Zorbl A3 P"), ("Zorbl G2 V02 RR01", "Zorbl C3 V11 RR02"),
    ("Zorbl_c37f0000", "Zorbl_d#24a0000"), ("Zorbl vel90 C3", "Zorbl Vel127 C4"),
])
def test_a_velocity_is_read_however_a_name_writes_it(a, b):
    (p, k), (q, _) = of(a, b)
    assert p == q == "Acme/Qzv :: zorbl" and k is not None


def test_the_hex_note_is_the_key():
    assert [k for _, k in of("Zorbl_c37f0000", "Zorbl_d#27f0000")] == [60, 51]


def test_a_version_number_with_no_note_is_part_of_the_name():
    assert len({p for p, _ in of("Zorbl V2 04", "Zorbl V3 04")}) == 2


def test_identity_and_patches_share_one_velocity():
    rx = re.compile(rf"(?:{patches.VELOCITY})")
    assert all(bool(identity._VEL.match(t)) == bool(rx.fullmatch(t)) for t in ("v30", "v2", "vel127", "ff", "mp", "layer3", "rr2", "c3", "30"))


def test_a_library_says_what_a_packs_numbers_are(monkeypatch):
    names = [f"Zorbl {i:02}" for i in range(1, 31)]
    assert len({p for p, _ in of(*names, runs=True)}) == 1                  # a long run: one source
    monkeypatch.setattr(patches, "_NAMING", [(re.compile(rx, re.I), k) for rx, k in (("Vqx/Each", "each"), ("Vqx/One", "one"), ("Vqx/Chords", "chords"))])
    assert len({p for p, _ in of(*names, folder="Vqx/Each", runs=True)}) == 30
    assert {p for p, _ in of("Zorbl 01", "Zorbl 16", "Zorbl V2 03", folder="Vqx/One")} == {"Vqx/One :: zorbl", "Vqx/One :: zorbl v2"}
    a, b, c, d = (p for p, _ in of("qzv_zorbl_Gmin_t1", "qzv_zorbl_Abdim17_t1", "qzv_zorbl_Bmin", "qzv_plim_Gmin", folder="Vqx/Chords"))
    assert a == c != b and d not in (a, b)                                  # another kind of chord; a resampled one is the same
    assert len({p for p, _ in of("qzv_zorbl_Gmin", "qzv_zorbl_Abdim17")}) == 1     # (other packs: one patch over its chords)


# --- the note -------------------------------------------------------------------------------------

def picked(names, category="SYNTH", **said):
    """The name _one_a_patch keeps; tune: {name: the note the file plays}."""
    tune, had, liked = said.get("tune", {}), said.get("had"), said.get("liked")
    rec = [dict(id=i, row=i, path=f"/l/Acme/Qzv/{n}.wav", ab=[], dur=1.0, tune=tune.get(n), incumbent=n in (had, *said.get("also", ())), lean=int(n == liked or n in said.get("also", ())), heard=n == liked or n in said.get("also", ())) for i, n in enumerate(names)]
    g = SimpleNamespace(category=category, rec=rec, drops=(), cfg={}, emb_n=np.eye(len(rec), 8, dtype=np.float32))
    sounds = {d["id"]: SimpleNamespace(rel=d["path"][3:], heard=lambda: None) for d in rec}
    out: dict = {}
    listen._PATCH_IS, keep = {}, listen._PATCH_IS
    try:
        listen._one_a_patch(g, sounds, set(), out)
    finally:
        listen._PATCH_IS = keep
    return [d["path"][12:-4] for d in rec if d["id"] not in out]


def test_a_numbered_patchs_notes_are_heard():
    names = [f"Zorbl {i:02}" for i in range(1, 31)]                         # thirty: one run
    tune = {n: 36.2 + i for i, n in enumerate(names)}
    # (a synth's run gives three files: the nearest to C3 is among them, and first)
    got = picked(names, tune=tune)
    assert names[24] in got and all(abs(tune[n] - 60) < 4 for n in got)
    few = {n: tune[n] for n in names[:8]}                                   # too few sure to say what the numbers are
    assert picked(names, tune=few) == picked(names)


def test_an_earlier_pick_far_from_the_key_gives_way_once_unless_you_like_it():
    names = [f"Zorbl {n}{o}" for o in (1, 2, 3, 4) for n in "CEGA"]
    assert picked(names) == ["Zorbl C3"]
    assert picked(names, had="Zorbl C1") == ["Zorbl C3"] and picked(names, had="Zorbl E3") == ["Zorbl E3"]
    assert picked(names, had="Zorbl C1", liked="Zorbl C1") == ["Zorbl C1"]
    assert picked(names, had="Zorbl C3", also=["Zorbl C1", "Zorbl G4"]) == ["Zorbl C1", "Zorbl G4"]     # (all you rated stay)
    assert picked(names[:4], had="Zorbl E1") == ["Zorbl E1"]                # nothing nearer than far: it stays


def test_a_chord_has_no_one_note():
    names = [f"Zorbl Chord {i:02}" for i in range(1, 31)]
    tune = {n: 36.0 + i for i, n in enumerate(names)}
    assert picked(names, tune=tune) == picked(names)


# --- barred from one category -----------------------------------------------------------------------

def test_a_sound_barred_from_a_category_goes_to_its_next_best(monkeypatch):
    marimba = why_row("/lib/SampleLibrary/Acme/Zorbl FM/Marimba 04.wav", tags='["Marimba", "Synth Keys"]', cats='["Tone Leads & MidHiKeys"]')
    assert route_one(marimba, monkeypatch)[:2] == ("acoustic", "ACOUSTIC")
    monkeypatch.setattr(rules, "NEVER_IN", {"ACOUSTIC": "Zorbl FM/"})
    assert route_one(marimba, monkeypatch)[1] == "SYNTH"
    lead = why_row("/lib/SampleLibrary/Acme/Zorbl FM/Qzv 04.wav", cats='["Tone Leads & MidHiKeys"]', tags='["Pad"]')
    monkeypatch.setattr(rules, "NEVER_IN", {"SYNTH": "Zorbl FM/"})
    got = route_one(lead, monkeypatch)
    assert got[1] == "PADS" and ["never_in", ["SYNTH"]] in got[5]
    alone = why_row("/lib/SampleLibrary/Acme/Zorbl FM/Qzv 05.wav", cats='["Tone Leads & MidHiKeys"]')
    assert route_one(alone, monkeypatch)[:2] == ("never_in", None)


def test_a_library_says_a_packs_versions_are_one_hit(monkeypatch):
    srcs = [f"/lib/SampleLibrary/Vqx/Zorbl {p}/Plim 87{s}.wav" for p in ("Pure", "Purist") for s in ("", " Dirty")]
    far = np.eye(4, dtype="float32")                                        # the processing moved each a long way
    assert copies._copies_within(srcs, far) == []
    monkeypatch.setattr(patches, "_NAMING", [(re.compile("^Vqx/Zorbl Purist/", re.I), "versions")])
    assert copies._copies_within(srcs, far) == [(2, 3)]
    assert patches._ruled("Vqx/Zorbl Purist/Plim 87.wav") is None           # (its numbers are read as ever)


@pytest.mark.parametrize("value, says", [([["zorbl(", "one"]], "bad regex"), ([["zorbl", "two"]], "one of one, each, chords, versions"), (["zorbl"], "expected [a regex")])
def test_a_patch_naming_that_cant_work_stops_at_the_config(value, says):
    from fourier import settings
    with pytest.raises(settings.ConfigError, match=re.escape(says)):
        settings._coerce("curate_config.PATCH_NAMING", value, [])
    assert settings._coerce("curate_config.PATCH_NAMING", [["zorbl", "one"]], []) == [["zorbl", "one"]]


def test_a_name_reserved_for_a_category_goes_there_whatever_the_votes_say(monkeypatch):
    r = why_row("/lib/SampleLibrary/Acme/Zorbl FM/Qzvword 04.wav", tags='["Pad"]')
    assert route_one(r, monkeypatch)[1] == "PADS"
    monkeypatch.setattr(rules, "NAME_RESERVED", [(("qzvword",), "SYNTH")])
    assert route_one(r, monkeypatch)[1] == "SYNTH"


# --- what a review of this found ----------------------------------------------------------------------

def test_a_rule_that_bars_a_file_from_a_category_counts_at_the_gate_too(monkeypatch):
    from fourier.packs.curate import gate
    r = why_row("/lib/SampleLibrary/Acme/Zorbl/Kick 04.wav", tags='["Conga"]', cats='["Perc Kicks"]')
    g = SimpleNamespace(misfiled=SimpleNamespace(categories=lambda *a, **k: set()))
    assert not gate._kept_out(g, r, "KICKS")
    monkeypatch.setattr(rules, "NEVER_IN", {"KICKS": "Acme"})
    assert gate._kept_out(g, r, "KICKS") and not gate._kept_out(g, r, "PERC")


def test_a_barred_file_doesnt_take_its_twin_along():
    got = {1: "PADS", 2: "SYNTH"}
    homes._unify_twin_homes(got, {1: "h", 2: "h"}, second_best={1})
    assert got == {1: "SYNTH", 2: "SYNTH"}


def test_a_reserved_name_needs_no_vote(monkeypatch):
    monkeypatch.setattr(rules, "NAME_RESERVED", [(("qzvword",), "SYNTH")])
    r = why_row("/lib/SampleLibrary/Acme/Zorbl FM/Qzvword 04.wav")
    assert route_one(r, monkeypatch)[:2] == ("reserved", "SYNTH")
    monkeypatch.setattr(rules, "NEVER_IN", {"SYNTH": "Zorbl FM/"})
    assert route_one(r, monkeypatch)[:2] == ("reserved", None)


def test_a_random_tag_is_no_note():
    assert [k for _, k in of("Zorbl_a1b2c3d4", "Zorbl_c4f3a2b1", "Qzv a1234567")] == [None] * 3


def test_a_dynamics_word_that_starts_a_name_is_the_names():
    assert len({p for p, _ in of("MP Lead C3", "Lead C3", "P Lead C3")}) == 3


def test_one_and_each_and_versions_hold_for_every_name(monkeypatch):
    monkeypatch.setattr(patches, "_NAMING", [(re.compile(rx, re.I), k) for rx, k in (("Vqx/One", "one"), ("Vqx/Each", "each"), ("Dirty", "versions"))])
    for names in (("Zorbl C3", "Zorbl C4", "Zorbl D3"), ("Zorbl C3 01", "Zorbl D3 02")):
        assert {p for p, _ in of(*names, folder="Vqx/One")} == {"Vqx/One :: zorbl"}
    assert patches.keyed("Vqx/One/Zorbl 01.wav", (None, None)) and not patches.keyed("Vqx/Plim/Zorbl 01.wav", (None, None))
    assert len({p for p, _ in of("Qzv-60-127", "Qzv-61-127", folder="Vqx/Each")}) == 2
    a, b = "/lib/SampleLibrary/Vqx/Zorbl/Plim 87.wav", "/lib/SampleLibrary/Vqx/Zorbl/Plim 87 Dirty.wav"
    far = np.eye(2, dtype="float32")
    assert copies._copies_within([a, b], far) == copies._copies_within([b, a], far) == []    # (a rule for one of them is no rule)


def test_the_copy_you_rated_stays_over_the_ones_its_rating_reaches():
    rec = [dict(id=1, path="/no/a.wav", lean=1), dict(id=2, path="/no/b.wav", lean=1, heard=True), dict(id=3, path="/no/c.wav", level="good")]
    assert copies._copy_keepers([0, 1], rec) == {1} and copies._copy_keepers([0, 1, 2], rec) == {2}


def test_a_harpsichord_is_no_chord_and_an_unknown_key_is_not_far():
    names = [f"Harpsichord {i:02}" for i in range(36, 66, 5)]
    tune = {n: 40.0 + 4 * i for i, n in enumerate(names)}
    assert picked(names, tune=tune) == [names[5]]
    assert picked(["Zorbl E3", "Zorbl"], had="Zorbl") == ["Zorbl"]


def test_a_better_note_takes_the_previous_picks_place():
    ds = [dict(path=f"/l/Zorbl {n}.wav", incumbent=n == "C1", prev_family="lead-dark" if n == "C1" else None) for n in ("C1", "C3", "E3")]
    listen._hand_over(ds, [ds[1]], lambda d: None)
    assert ds[1]["incumbent"] and ds[1]["in_for"] == "/l/Zorbl C1.wav" and ds[1]["prev_family"] == "lead-dark" and not ds[2]["incumbent"]
    listen._hand_over(ds[1:], [ds[1]], lambda d: None)                          # nothing left out was a pick: nothing moves
    assert not ds[2]["incumbent"]


def test_a_reserved_name_with_a_drums_word_in_it_passes_the_gates_name_checks(monkeypatch):
    from fourier.packs.curate import gate
    monkeypatch.setattr(rules, "NAME_RESERVED", [(("qzvword",), "PERC")])
    g = SimpleNamespace(misfiled=SimpleNamespace(categories=lambda *a, **k: set()))
    r = why_row("/lib/SampleLibrary/Acme/Zorbl/Qzvword Kick 04.wav")
    assert gate._kept_out(g, r, "KICKS") and not gate._kept_out(g, r, "PERC")


def test_a_place_isnt_handed_on_from_or_to_a_sound_you_dont_like():
    for was, new in ((dict(level="fine"), {}), (dict(lean=-1), {}), ({}, dict(lean=-1))):
        a, b = dict(path="/l/a.wav", incumbent=True, **was), dict(path="/l/b.wav", incumbent=False, **new)
        listen._hand_over([a, b], [b], lambda d: None)
        assert not b["incumbent"]


def test_a_barred_drums_twin_keeps_its_own_home(monkeypatch):
    monkeypatch.setattr(rules, "NEVER_IN", {"KICKS": "^Acme"})
    monkeypatch.setattr("fourier.packs.curate.prompts.embed_text", lambda t: np.ones(512, dtype="float32"))
    rows = [why_row(f"/lib/SampleLibrary/{p}/Zorbl/Kick 04.wav", cats='["Perc Kicks"]', tags='["Conga"]') for p in ("Acme", "Northwind")]
    for i, r in enumerate(rows):
        r.id, r.file_hash = i + 1, "same"
    got, *_ = homes.route_rows(rows, np.ones((2, 512), "float32") / np.sqrt(512), {1: 0, 2: 1}, log=lambda *a: None)
    assert got[2] == "KICKS"


def test_of_a_3_and_the_edition_it_reaches_the_3_stays():
    rec = [dict(id=1, path="/no/a.wav", level="good", heard=True), dict(id=2, path="/no/b.wav", level="good")]
    assert copies._copy_keepers([0, 1], rec) == {0} and copies._copy_keepers([0, 1], rec[::-1]) == {1}
