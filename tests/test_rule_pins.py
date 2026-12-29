"""Routing, naming and export rules `fourier verify` used to re-derive with the build's own
helpers (it checks outcomes now: packs/verify). Each was pinned only by a verify test; these
pin the rule where the build applies it, on the same invented files."""
import re

import numpy as np
import pytest

from fourier.packs.curate import families, gate
from fourier.packs import rules
from helpers import name_override
from fourier.packs.curate_config import CATEGORIES, KEYBOARD_NAME_RE, KEYS_EXCLUDE, NAME_SUPPORT_MIN, VOX_CHOIR_RE

LIB = "/lib/SampleLibrary"


def test_acoustic_percussion_and_named_instruments_are_acoustics():
    # SYNTH gives a drum or percussion folder's file to PERC, and a named plucked string,
    # tuned percussion or wind to ACOUSTIC
    assert rules.perc_sourced(f"{LIB}/Acme/Percussion/Shaker Zx.wav", "Shaker Zx.wav")
    assert not rules.perc_sourced(f"{LIB}/Acme/Drums/Synth Perc Zx.wav", "Synth Perc Zx.wav")
    assert not rules.perc_sourced(f"{LIB}/Acme/Leads/Lead 1.wav", "Lead 1.wav")
    for fn in ("Acoustic Guitar C3.wav", "Marimba C3.wav", "Sax_Growl_02.wav"):
        assert rules.acoustic_reserved(fn), fn
    assert not rules.acoustic_reserved("Fat Bass 01.wav")


def test_acoustic_tags_need_an_instrument_behind_a_catch_all():
    any_ = CATEGORIES["ACOUSTIC"]["ableton_any"]
    assert rules.acoustic_tagged(["Misc Plucked"], "Zither Hit C1.wav", "Acme", any_)
    assert not rules.acoustic_tagged(["Misc Plucked"], "Chord Chop 01.wav", "Acme", any_)
    # a voice Live calls a synth isn't an acoustic one
    assert rules.is_synth_tagged(["Synth Bass"]) and not rules.acoustic_tagged(["Synth Bass"], "Fat Bass 01.wav", "Acme")


def test_keys_names_and_vocal_choirs():
    assert {"SYNTH", "SUB", "FX"} <= KEYS_EXCLUDE
    assert KEYBOARD_NAME_RE.search("c4 grand piano note") and KEYBOARD_NAME_RE.search("Zorbl Rhodes Zx.wav")
    assert not KEYBOARD_NAME_RE.search("Qzv Saw Lead.wav")
    assert VOX_CHOIR_RE.search("Acme/Choir Pack/Aah 1.wav") and not VOX_CHOIR_RE.search("Acme/Vox/Zorbl 1.wav")


def test_name_overrides_and_filters():
    assert name_override("Cowbell 808.wav") == "PERC" and name_override("Vibraphone 02.wav") == "ACOUSTIC"
    assert re.search(CATEGORIES["FX"]["noise"], "Clap Verb.wav", re.I)          # no drum hits in FX
    assert not re.search(CATEGORIES["FX"]["noise"], "Qzv Riser 3.wav", re.I)


def test_instrument_words_in_names_need_backing_files():
    (rx,) = families._inst_backers("djembe hit")
    assert rx.search("Acme/Djembe Hits/Hit 1.wav") and not rx.search("Acme/Kicks/Kick 1.wav")
    assert families._inst_backers("punchy kick") == [] and 0 < NAME_SUPPORT_MIN < 1


@pytest.mark.parametrize("phrase, yes, no", [
    ("saxophone note", "Acme/Sax/Sus C3.wav", "Acme/Cello/Sus C3.wav"), ("tremolo strings", "Acme/Violins/trem_C3.wav", "Acme/Violins/sus_C3.wav"),
    ("spiccato strings", "Acme/Violas/spic_C3.wav", "Acme/Violas/sus_C3.wav"), ("pizzicato strings", "Acme/Cello/pizz_C3.wav", "Acme/Cello/sus_C3.wav")])
def test_a_folder_is_named_for_an_instrument_when_enough_of_it_is(phrase, yes, no):
    assert families._backed(phrase, [yes] * 3 + [no] * 7) and not families._backed(phrase, [yes] * 2 + [no] * 8)


def test_a_category_named_for_its_instruments_asks_for_half():
    from fourier.packs.curate import sticky
    texts = lambda n: ["Acme/Kalimba/K1.wav | Mallets"] * n + ["Acme/Marimba/M1.wav | Mallets"] * (10 - n)     # noqa: E731
    assert families._backed("kalimba note", texts(5), "ACOUSTIC") and not families._backed("kalimba note", texts(4), "ACOUSTIC")
    assert families._backed("kalimba note", texts(0), "SYNTH")       # (there it only says what a sound is like)
    assert not families._backed("vox stab", texts(0), "STABS")
    # the band leads a name whatever the folder holds, and an old name that isn't true goes
    still = lambda name, n: sticky._name_still_true(name, {"band": "string"}, texts(n), texts(n), "ACOUSTIC")     # noqa: E731
    assert still("string-c3-kalimba", 6) and not still("string-c3-kalimba", 4)


def test_an_acoustic_folder_goes_by_most_of_its_files():
    from fourier.packs.curate import category
    file = lambda tag: dict(ab=["One Shot", tag], path=f"/l/Acme/{tag}/N1.wav")     # noqa: E731
    cfg = CATEGORIES["ACOUSTIC"]
    assert category._top_instrument([file("Cello")] * 3 + [file("Violin")] * 2, cfg) == ("cello", 3)
    assert category._top_instrument([file("Harp")] * 2 + [dict(ab=[], path="/l/Acme/Zwonk harp qv.wav")] * 2, cfg)[0] == "harp"
    assert category._top_instrument([dict(ab=[], path="/l/Acme/N1.wav")], cfg) == (None, 0)


def test_a_folder_of_one_instrument_says_so_when_no_phrase_does():
    from fourier.packs import naming
    c = dict(band_type="acoustic", band="string", tune=None, mostly="strings", source=None)
    body = lambda cat, phrase: naming._body_and_lead(c, cat, CATEGORIES[cat], phrase, "stab")[0]     # noqa: E731
    assert body("ACOUSTIC", ["mellow", "chamber"]) == body("STABS", ["mellow", "chamber"]) == ["strings"]
    assert body("STABS", ["pizzicato", "stab"]) == ["pizzicato", "stab"]        # (a phrase that names one says more)
    files = [f"Acme/Violins/sus_{i}.wav | One Shot" for i in range(5)] + [f"Acme/Horns/sus_{i}.wav | One Shot" for i in range(5)]
    assert families._backed("strings", files, "ACOUSTIC") and not families._backed("strings", files[1:] + files[-1:], "ACOUSTIC")


def test_classic_breaks_split_by_tempo_with_the_range_in_the_name(monkeypatch):
    from fourier.packs import naming
    from fourier.packs.curate import sticky
    c = dict(band_type="loop", band="classic", bpm=118., bpm_range=[111, 128])
    lead = lambda: naming._body_and_lead(c, "DRUMLOOPS", dict(kind="loop"), None, "break")     # noqa: E731
    assert lead() == (["breaks"], ["classic"])
    monkeypatch.setattr(naming, "CLASSIC_BREAK_TEMPOS", (110, 130))
    assert lead() == ([], ["classic-breaks", "110-130bpm"])
    assert sticky._name_lead("classic-breaks-110-130bpm") != sticky._name_lead("classic-breaks-130-150bpm")
    assert sticky._name_lead("classic-breaks-clean") == "classic-breaks"


def _select(category, rows):
    from .test_curate import _row
    rows = [_row(**r) for r in rows]
    E = np.ones((len(rows), 512), dtype="float32") / np.sqrt(512)
    why: dict = {}
    gate._select_records(rows, CATEGORIES[category], E, {r.id: i for i, r in enumerate(rows)}, category=category,
                      why=why)
    return why


def _file(i, rel, seconds):
    return dict(id=i, rel_path=rel, path=f"{LIB}/{rel}", filename=rel.rsplit("/", 1)[1], classes=["OneShot"],
                categories=[], canonical=["class.oneshot"], ableton_tags=[], n_events=1, duration_s=seconds)


def test_a_long_file_from_a_loop_folder_is_no_tonal_one_shot():
    why = _select("PADS", [_file(1, "Acme/Music Loops/Qzv Loop 3.wav", 6.0)])
    assert 1 in why.get("loop_folder", {}), why


def test_a_pack_with_a_home_stays_out_of_other_categories(monkeypatch):
    rel = "Acme/Qzv Drums/Qzv Pad 1.wav"
    monkeypatch.setattr(gate, "PACK_HOME", {rules.pack_of(rel, f"{LIB}/{rel}"): "KICKS"})
    why = _select("PADS", [_file(1, rel, 2.0)])
    assert why.get("pack_homed") == {1: "KICKS"}, why


def test_a_synth_packs_instrument_named_patch_is_no_acoustic(monkeypatch):
    """ORCH_PACK_EXCLUDE (a library rule, empty by default): a synth or drum-machine pack's
    "Vibraphone" patch keeps out of the ACOUSTIC override and reservation."""
    from types import SimpleNamespace as NS
    row = NS(filename="Vibraphone 02.wav", classes=["OneShot"], ableton_tags=["One Shot"],
             rel_path="Acme/Qzv Synth Kit/Vibraphone 02.wav", path=f"{LIB}/Acme/Qzv Synth Kit/Vibraphone 02.wav")
    assert gate._row_override(row)[1] == "ACOUSTIC"
    pack = rules.pack_of(row.rel_path, row.path)
    monkeypatch.setattr(gate, "ORCH_PACK_EXCLUDE", re.compile(rf"^{re.escape(pack)}$", re.I))
    assert gate._row_override(row) == (None, None)
