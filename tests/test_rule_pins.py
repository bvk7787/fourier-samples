"""Routing, naming and export rules `fourier verify` used to re-derive with the build's own
helpers (it checks outcomes now: packs/verify). Each was pinned only by a verify test; these
pin the rule where the build applies it, on the same invented files."""
import re

import numpy as np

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
