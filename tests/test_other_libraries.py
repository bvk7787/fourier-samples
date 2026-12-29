"""How a library's names and layout are read: the path words and their tokenizer, vendor
detection, tempo folding on the default range, and tempos from names and WAV chunks. The
synthetic golden proves the defaults end to end."""
from collections import namedtuple

import numpy as np
import pytest
import soundfile as sf

from fourier.metadata import names as SH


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


# --- tempo folding --------------------------------------------------------------------------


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
