"""A drum loop is full, a top (no kick or low end) or a fill: by where you filed it, its sound, then its name. Invented names only."""
import numpy as np
import pytest
import soundfile as sf

from fourier.packs import loopread, ratings, rules, tempo
from test_answers import h  # noqa: F401  (a fixture)
from test_settle import loops

SR = 44100


def _hits(hz, every, level, decay=0.04, secs=4):
    """A hit of this pitch every so many seconds."""
    y, n = np.zeros(SR * secs), np.arange(SR // 5)
    for at in range(0, len(y) - len(n), int(SR * every)):
        y[at:at + len(n)] += level * np.exp(-n / (SR * decay)) * np.sin(2 * np.pi * hz * n / SR)
    return y


HATS = _hits(7000, 0.25, 0.3)


@pytest.mark.parametrize("name, y, is_", [
    ("Qzv 01.wav", HATS, "tops"),
    ("Qzv 01.wav", HATS + _hits(60, 0.5, 0.5, 0.1), "full"),
    ("Hat Loop 01.wav", HATS + _hits(60, 0.5, 0.5, 0.1), "full"),         # the sound wins over the name where it's clear
    ("Qzv Full Break.wav", HATS, "tops"),
    ("Qzv 01.wav", HATS + _hits(75, 1.0, 0.1), "full"),                   # a thin kick, as on an old break
    ("Qzv Top 01.wav", HATS + _hits(75, 1.0, 0.1), "tops"),               # ...and there the name decides
    ("Qzv 01.wav", HATS + 0.2 * np.sin(np.arange(SR * 4) * 2 * np.pi * 25 / SR), "tops"),      # rumble under it is no kick
])
def test_the_low_end_says_what_is_a_top(tmp_path, name, y, is_):
    sf.write(tmp_path / name, np.stack([y, y], axis=1), SR, subtype="PCM_24")
    low = tempo._low_share(str(tmp_path / name))
    assert rules.loop_band(name, [], f"Acme/Qzv/{name}", low) == is_, low


def test_a_sound_that_cant_be_read_goes_by_its_name(tmp_path):
    assert tempo._low_share(str(tmp_path / "gone.wav")) is None and loopread.low_share(np.zeros((SR, 2)), SR) is None
    for rel, is_ in (("Acme/Qzv/Tops/Zorbl 01.wav", "tops"), ("Acme/Qzv/Zorbl_NoKick.wav", "tops"), ("Acme/Qzv/Zorbl 01.wav", "full")):
        assert rules.loop_band(rel.split("/")[-1], [], rel) == is_, rel


@pytest.mark.parametrize("rel, is_", [
    ("Acme/Qzv/Zorbl_Fill2_2bar.wav", "fills"), ("Acme/Qzv/drumfill_120.wav", "fills"), ("Acme/Qzv/03. Drum Fills/Zorbl.wav", "fills"),
    ("Acme/Qzv/Hits & Fills/Zorbl.wav", "full"), ("Acme/Qzv/Zorbl Filler.wav", "full"), ("Acme/Qzv/Groove_Fill_Top.wav", "tops")])
def test_a_fill_is_one_that_says_so(rel, is_):
    for low in (None, 0.1):
        assert rules.loop_band(rel.split("/")[-1], [], rel, low) == is_
    if is_ == "fills":                      # ...whatever its low end
        assert rules.loop_band(rel.split("/")[-1], [], rel, 0.0) == rules.loop_band(rel.split("/")[-1], [], rel, 0.6) == "fills"


def test_loops_of_the_last_build_move_to_the_new_folders(monkeypatch):
    was = {"120-125bpm-tops-dry": [0], "tops-120-125bpm-wet": [1], "120-125bpm-dry": [2]}
    got = loops(monkeypatch, [121, 122, 123], was, {"tops-120-125bpm-new": [0, 1], "x": [2]}, bands={0: "tops", 1: "tops"},
                were={"120-125bpm-tops-dry": "tops", "tops-120-125bpm-wet": "tops"})
    assert got == {"tops-120-125bpm-wet": [1, 0], "120-125bpm-dry": [2]}


def test_where_you_file_it_wins(h):  # noqa: F811
    a, b = h.wav("a", 1), h.wav("b", 2)
    h.say("right", a, {"category": "DRUMLOOPS", "band": "tops"})
    h.say("right", b, {"category": "DRUMLOOPS"})
    h.store()
    assert ratings.filed_bands() == {a: "tops"}
    h.say("rate", a, {"stars": 2, "category": "DRUMLOOPS"})
    h.say("right", a, {"category": "DRUMLOOPS"})                # (saying it's right again says nothing new of the band)
    h.store()
    assert ratings.filed_bands() == {a: "tops"}
    h.say("right", a, {"category": "DRUMLOOPS", "band": "fills"})
    h.store()
    assert ratings.filed_bands() == {a: "fills"}
    h.say("misfiled", a, {"category": "DRUMLOOPS", "target": "PERC"})
    h.store()
    assert ratings.filed_bands() == {}
