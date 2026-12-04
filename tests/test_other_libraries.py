"""How a library's names and layout are read: the path words and their tokenizer, vendor
detection, tempo folding on the default range, and tempos from names and WAV chunks. The
synthetic golden proves the defaults end to end."""
from collections import namedtuple

import numpy as np
import pytest
import soundfile as sf

from fourier import knobs, layers
from fourier.metadata import names as SH
from fourier.packs import vendors as V


@pytest.fixture(scope="module")
def known():
    return layers.defaults()


# --- the path words -------------------------------------------------------------------------
@pytest.mark.parametrize("rel, labels", [
    ("Drums/kick01.wav", {"kick"}),                  # letters split from digits
    ("Drums/HiHat58.wav", {"hat"}),                  # ...and camelCase
    ("x/BD01.wav", {"kick"}),
    ("x/CH_01.wav", {"hat"}),                         # closed / open hat abbreviations
    ("x/OH 47.wav", {"hat"}),
    ("x/CP_43.wav", {"clap"}),
    ("x/kck_3.wav", {"kick"}),
    ("Machines/808/CB.wav", set()),                  # a bare 808 is a machine
    ("Loops/Groove96.wav", {"class.loop"}),
])
def test_path_words_and_tokenizer(rel, labels):
    assert SH.path_labels(rel) == labels


# --- vendors -------------------------------------------------------------------------------
def test_layouts_are_detected():
    assert V.detect(["Acme/Pack A/Kick 01.wav", "Northwind/Loops/Groove.wav", "Vendor C/x/y.wav"])["layout"] == V.PACKS
    types = ["Drums/Kicks/Kick 01.wav", "Drums/Snares/SD 01.wav", "Loops/174/Groove 01.wav",
             "Bass/808s/808 01.wav", "One Shots/Hits/Hit.wav", "Pads/Pad 01.wav"]
    assert V.detect(types)["layout"] == V.TYPES
    umb = [f"Downloads/Pack {i}/Kicks/Kick {j}.wav" for i in range(5) for j in range(3)]
    got = V.detect(umb)
    assert got["layout"] == V.UMBRELLA and got["umbrellas"] == ["Downloads"]
    assert V.detect([f"{i:03d}.wav" for i in range(20)] + ["Kicks/Kick 01.wav"])["layout"] == V.FLAT


# --- tempo folding --------------------------------------------------------------------------
def test_the_tempo_range_folds_breaks_acid_as_before(known):
    assert knobs.apply({"tempo": "85-180"}, known) == []                          # the default: nothing set
    got = dict((k, v) for _, k, v in knobs.apply({"tempo": "70-180"}, known))
    assert set(got) == {"curate_config.TEMPO_BANDS"}                               # 70-180: its bands only
    assert knobs.fold_window(85, 180) == ((90.0, 180.0), None)
    assert knobs.fold_window(70, 180) == ((90.0, 180.0), None)                    # the same fold
    got = dict((k, v) for _, k, v in knobs.apply({"tempo": "118-140"}, known))
    assert got["curate_config.TEMPO_FOLD"] == (70.0, 140.0)
    assert got["curate_config.TEMPO_FOLD_RANGE"] == (118.0, 140.0)
    assert got["curate_config.TEMPO_BANDS"][:4] == (60, 75, 118, 120)              # 5-BPM inner edges


# --- tempo from names, folders and WAV chunks ---------------------------------------------------
def test_wav_chunks(tmp_path):
    from fourier.ingest.chunks import read_wav_chunks
    from helpers import acid_chunk, add_chunks, smpl_chunk
    p = tmp_path / "Beat.wav"
    sf.write(p, np.zeros(4410, dtype="float32"), 44100, subtype="PCM_16")
    assert read_wav_chunks(p) == {}
    add_chunks(p, acid_chunk(128.0, 16), smpl_chunk(57))
    assert read_wav_chunks(p) == {"acid_bpm": 128.0, "acid_beats": 16, "root_note": 57}
    q = tmp_path / "Hit.wav"
    sf.write(q, np.zeros(4410, dtype="float32"), 44100, subtype="PCM_16")
    add_chunks(q, acid_chunk(120.0, 4, root=48, one_shot=True))
    assert read_wav_chunks(q) == {"root_note": 48}                                # a one-shot: no tempo
    assert sf.info(str(q)).frames == 4410                                        # still a valid WAV
    (tmp_path / "x.wav").write_bytes(b"RIFF\x04\x00\x00\x00WAVEjunk")
    assert read_wav_chunks(tmp_path / "x.wav") == {}


Row = namedtuple("Row", "filename rel_path path duration_s acid_bpm acid_beats")


def test_the_name_still_wins():
    from fourier.packs import tempo
    row = Row("Beat 125bpm.wav", "Loops/174/Beat 125bpm.wav", "/l/x", 7.68, 128.0, 16)
    assert tempo._resolve_tempo(row.filename, row.duration_s, 128.0, None) == (125.0, "name")


# --- sets and the devices' caps ------------------------------------------------------------------
# --- reasons ----------------------------------------------------------------------------------
def test_why_names_off_style_and_quiet_files():
    from fourier.packs.why_log import describe
    doc = {"category": "DRUMLOOPS"}
    assert "off-style loop" in describe("style_excluded", "trap", doc) and "trap" in describe("style_excluded", "trap", doc)
    assert describe("too_quiet", -38.0, doc).startswith("too quiet")
    assert describe("soft_layers", -30.0, {"category": "KICKS"}).startswith("too quiet")
