"""A drum machine called TOM isn't a tom: its kicks, hats and claps are kicks, hats and claps, and a file a
category's noise words turn away says so. Every pack and file here is invented."""
import os
import re

import numpy as np
import pytest

from fourier.packs import rules, sets
from fourier.packs.curate import gate, homes, prompts
from fourier.packs.curate_config import CATEGORIES

from .test_curate import _row


@pytest.mark.parametrize("category, name", [("KICKS", "Kick Zorbl TOM 13.wav"), ("HATS", "OH Zorbl TOM 15.wav"), ("CLAPS", "Clap TOM 18.wav"), ("KICKS", "BD_TOM_04.wav"),
                                            ("KICKS", "BASS_DRUM_TOM_2.wav"), ("KICKS", "Zorbl TOM Kik 1.wav"), ("HATS", "HiHat TOM 2.wav")])
def test_the_machine_isnt_noise(category, name):
    assert not re.search(CATEGORIES[category]["noise"], name, re.I) and rules.drum_named(name) == category
    assert category in homes._name_filter_veto({category, "PERC"}, name)


@pytest.mark.parametrize("category, name", [("KICKS", "Low Tom 04.wav"), ("KICKS", "Toms_3.wav"), ("HATS", "tom hat 2.wav"), ("CLAPS", "Clap Tom 1.wav"), ("KICKS", "Floor toms.wav"),
                                            ("KICKS", "LOW TOM 3.wav"), ("KICKS", "MID_TOM_01.wav"), ("HATS", "TOM 2.wav"), ("CLAPS", "TOMS_4.wav"), ("KICKS", "Kick_Tom_01.wav"), ("KICKS", "TomLow 1.wav"),
                                            ("HATS", "LOW TOM OH 3.wav"), ("HATS", "RACK_TOM_CH_2.wav"), ("HATS", "THAT TOM 2.wav")])
def test_a_tom_still_is(category, name):
    assert re.search(CATEGORIES[category]["noise"], name, re.I)


def test_atoms_and_tomorrow_are_neither():
    assert not any(re.search(CATEGORIES["KICKS"]["noise"], n, re.I) for n in ("Kick Atom 1.wav", "Kick Tomorrow.wav", "Kick Tomato 2.wav"))


def test_a_kits_kick_may_come_from_the_machine():
    c = lambda n: (0, {"src": f"/l/Acme/Qzv/{n}"})
    got = sets._slot_candidates("kick", [c(n) for n in ("Kick Zorbl TOM 13.wav", "BD_TOM_04.wav", "LOW TOM 3.wav", "Kick Low Tom.wav")])
    assert [os.path.basename(e["src"]) for _, e in got] == ["Kick Zorbl TOM 13.wav", "BD_TOM_04.wav"]


def test_every_file_a_noise_word_turns_away_has_its_reason(monkeypatch):
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.ones(4, dtype="float32"))
    rows = [_row(id=i, filename=n, rel_path=f"Acme/Qzv/{n}", path=f"/l/Acme/Qzv/{n}", file_hash=f"h{i}", classes=["OneShot"], categories=[], canonical=["class.oneshot", "kick"],
                 ableton_tags=["Kick"], duration_s=0.4, n_events=1) for i, n in enumerate(["Zorbl Snare 1.wav", "Vqx Clap 2.wav", "Qzv Low Tom.wav"])]
    why: dict = {}
    gate._select_records(rows, CATEGORIES["KICKS"], np.eye(4, dtype="float32")[:3], {0: 0, 1: 1, 2: 2}, homes={0: "KICKS", 1: "SNARES", 2: "KICKS"},
                         support={}, category="KICKS", why=why)
    assert why["noise_named"] == {0: None, 2: None}             # the one homed elsewhere has its reason there
