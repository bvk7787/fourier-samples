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


@pytest.mark.parametrize("category, name", [("KICKS", "Kick Zorbl TOM Qzv 881.wav"), ("HATS", "OH Zorbl TOM Qzv 882.wav"), ("CLAPS", "Clap TOM Qzv 883.wav"), ("KICKS", "BD_TOM_Qzv_884.wav"),
                                            ("KICKS", "BASS_DRUM_TOM_Qzv_885.wav"), ("KICKS", "Zorbl TOM Kik Qzv 886.wav"), ("HATS", "HiHat TOM Qzv 887.wav")])
def test_the_machine_isnt_noise(category, name):
    assert not re.search(CATEGORIES[category]["noise"], name, re.I) and rules.drum_named(name) == category
    assert category in homes._name_filter_veto({category, "PERC"}, name)


@pytest.mark.parametrize("category, name", [("KICKS", "Low Tom Qzv 771.wav"), ("KICKS", "Toms_Qzv_772.wav"), ("HATS", "tom hat qzv 773.wav"), ("CLAPS", "Clap Tom Qzv 774.wav"), ("KICKS", "Floor toms qzv.wav"),
                                            ("KICKS", "LOW TOM QZV 775.wav"), ("KICKS", "MID_TOM_QZV_776.wav"), ("HATS", "TOM QZV 777.wav"), ("CLAPS", "TOMS_QZV_778.wav"), ("KICKS", "Kick_Tom_Qzv_779.wav"), ("KICKS", "TomQzv 780.wav"),
                                            ("HATS", "LOW TOM OH QZV 781.wav"), ("HATS", "RACK_TOM_CH_QZV_782.wav"), ("HATS", "THAT TOM QZV 783.wav")])
def test_a_tom_still_is(category, name):
    assert re.search(CATEGORIES[category]["noise"], name, re.I)


def test_atoms_and_tomorrow_are_neither():
    assert not any(re.search(CATEGORIES["KICKS"]["noise"], n, re.I) for n in ("Kick Atom Qzv 661.wav", "Kick Tomorrow Qzv.wav", "Kick Tomato Qzv 662.wav"))


def test_a_kits_kick_may_come_from_the_machine():
    c = lambda n: (0, {"src": f"/l/Acme/Qzv/{n}"})
    got = sets._slot_candidates("kick", [c(n) for n in ("Kick Zorbl TOM Qzv 881.wav", "BD_TOM_Qzv_884.wav", "LOW TOM QZV 775.wav", "Kick Low Tom Vqx 784.wav")])
    assert [os.path.basename(e["src"]) for _, e in got] == ["Kick Zorbl TOM Qzv 881.wav", "BD_TOM_Qzv_884.wav"]


def test_every_file_a_noise_word_turns_away_has_its_reason(monkeypatch):
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.ones(4, dtype="float32"))
    rows = [_row(id=i, filename=n, rel_path=f"Acme/Qzv/{n}", path=f"/l/Acme/Qzv/{n}", file_hash=f"h{i}", classes=["OneShot"], categories=[], canonical=["class.oneshot", "kick"],
                 ableton_tags=["Kick"], duration_s=0.4, n_events=1) for i, n in enumerate(["Qzv Snare Zorbl 663.wav", "Vqx Clap Zorbl 664.wav", "Qzv Low Tom Vqx 665.wav"])]
    why: dict = {}
    gate._select_records(rows, CATEGORIES["KICKS"], np.eye(4, dtype="float32")[:3], {0: 0, 1: 1, 2: 2}, homes={0: "KICKS", 1: "SNARES", 2: "KICKS"},
                         support={}, category="KICKS", why=why)
    assert why["noise_named"] == {0: None, 2: None}             # the one homed elsewhere has its reason there
