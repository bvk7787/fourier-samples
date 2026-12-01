"""One note of a set on each C after the pitch checks re-root the picks (curate's
_one_note_per_c_checked, _retune_conflicts reading `renote`), and a tempo then a bare key in a
name marks a phrase (BPM_NAME_RE). Invented names only."""
from types import SimpleNamespace

import numpy as np
import pytest

from fourier.packs import curate as C
from fourier.packs.curate import category, homes, notes, parallel, prompts
from fourier.packs import tempo
from fourier.packs import why_log
from fourier.packs.curate_config import BPM_KEY_NAME_RE, BPM_NAME_RE

LIB = "/l/SampleLibrary"


# --- one note per C after the pitch checks --------------------------------------------------

@pytest.mark.acceptance("A23")
def test_retune_conflicts_reads_the_c_a_pitch_check_renamed_it_for():
    """A "C3" that plays an F2 (Sononym and pYIN agree on 41.8) is retuned -5.81 by pYIN and named
    C2 (renote 36). Its name plus its retune (42.19) isn't a C; the C it is named for is its
    set-mate A1's (+3, C2)."""
    a1 = dict(path=f"{LIB}/Acme/Zorbl Pad/Zorbl Pad A1.wav", retune=3.0, root_src="name", tune=None, id=1)
    c3 = dict(path=f"{LIB}/Acme/Zorbl Pad/Zorbl Pad C3.wav", retune=-5.81, root_src="pyin",
              root_midi=41.8, tune=41.8, id=2)
    assert notes._retune_conflicts([[0, 1]], [a1, c3]) == {}             # read as a C3: no clash
    c3["renote"] = 36
    assert notes._retune_conflicts([[0, 1]], [a1, c3]) == {1: 0}         # on C2: the larger shift leaves
    why: dict = {}
    notes._why_one_note({1: 0}, [a1, c3], why)
    assert why == {2: ["Zorbl Pad A1.wav", "C2"]}


def test_across_categories_a_pyin_rooted_note_plays_the_c_its_exported_name_states():
    sub = dict(family="x", out="x/Zorbl Pad C2.wav", src=f"{LIB}/Acme/Zorbl Pad/Zorbl Pad A1.wav",
               retune=3.0, root_src="name")
    syn = dict(family="x", out="x/Zorbl Pad C2.wav", src=f"{LIB}/Acme/Zorbl Pad/Zorbl Pad C3.wav",
               retune=-5.81, root_src="pyin", root_midi=41.8)
    got = parallel._cross_one_note([("SUB", {}, [sub]), ("SYNTH", {}, [syn])], roots=({}, {}), prev={})
    assert got == {"SYNTH": {syn["src"]: ("SUB", sub["src"], "C2")}}


def _pads(monkeypatch, tmp_path, pitches):
    """One PADS build (the selection stubbed) over two notes of one set and six other pads;
    `pitches`: {file name: (Sononym's root, pYIN's pitch)}."""
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("sklearn")
    monkeypatch.delenv("FOURIER_NO_PITCH_CHECK", raising=False)
    names = list(pitches) + [f"Qzv Pad {i}.wav" for i in range(1, 7)]
    n, dim = len(names), 16
    emb = np.random.default_rng(3).standard_normal((n, dim)).astype("float32")
    rec, heard = [], {}
    for i, name in enumerate(names):
        p = tmp_path / "SampleLibrary" / "Acme" / "Zorbl Pad" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p), np.full(64, 0.01 * (i + 1)), 44100, subtype="PCM_16")
        son, heard[str(p)] = pitches.get(name, (None, None))
        rt, src = notes._retune_shift("PADS", name, son)
        rec.append(dict(id=i, row=i, path=str(p), pack="Acme", clip=0, br=0.5, atk=10.0,
                        dec=300.0, sub=0.1, noi=0.3, har=0.7, cr=4.0, tune=son, bpm=None,
                        bpm_src=None, bpm_fold=None, sup=1, qual=1.0, fav=0, ab=[], vendor="Acme",
                        retune=rt, root_src=src, name_pc=notes._name_root_pc(name)))
    monkeypatch.setattr(notes, "_detect_pitch", lambda path: heard.get(str(path)))
    monkeypatch.setattr(category, "index_stale", lambda s: (False, n, n))
    monkeypatch.setattr(category, "load_index", lambda: (np.arange(n), emb))
    monkeypatch.setattr(category, "_fetch_rows", lambda *a, **k: [])
    monkeypatch.setattr(category, "_select_records", lambda *a, **k: (list(rec), set(), dict(twins=0)))
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.random.default_rng(abs(hash(t)) % 2**32)
                        .standard_normal(dim).astype("float32"))
    from .test_cloud_only import _cloud
    _cloud(monkeypatch, [])
    out, msgs = tmp_path / "master", []
    _summary, entries = C.build_taxonomy(None, "PADS", str(out), homes={}, support={}, votes={},
                                         loudness=False, return_entries=True, budget_override=50,
                                         log=msgs.append)
    return entries, why_log.read(out, "PADS"), rec, msgs


@pytest.mark.acceptance("A23")
def test_a_pitch_check_that_moves_a_pick_onto_a_set_mates_c_leaves_one(monkeypatch, tmp_path):
    """The named C3 plays an F2 (Sononym and pYIN agree): the pitch check retunes it -5.81 onto
    C2, which its set-mate A1 (+3) already plays. The larger shift leaves, unrefilled."""
    entries, doc, _rec, msgs = _pads(monkeypatch, tmp_path, {"Zorbl Pad A1.wav": (33.0, 33.0),
                                                            "Zorbl Pad C3.wav": (41.8, 41.8)})
    zorbl = [e for e in entries if e["src"].rsplit("/", 1)[1].startswith("Zorbl")]
    assert [(e["src"].rsplit("/", 1)[1], e["out"].rsplit("/", 1)[1]) for e in zorbl] == \
        [("Zorbl Pad A1.wav", "Zorbl_Pad_C2.wav")]                     # (no "Zorbl_Pad_C2_2")
    assert doc["out"]["one_note_per_c"] == {"1": ["Zorbl Pad A1.wav", "C2"]}
    assert any("left out after the pitch checks" in m for m in msgs)


def test_an_f_sharp_whose_fine_tuning_flips_it_down_lands_on_its_set_mates_c(monkeypatch, tmp_path):
    """pYIN reads both notes three octaves high, on their names' notes (Sononym isn't sure of
    either): A2 +3 plays C3, and F#3, first +6 (C4), takes -6 once pYIN's cents say it sits
    flat. Both then play C3 by name."""
    entries, doc, _rec, _m = _pads(monkeypatch, tmp_path, {"Zorbl Pad A2.wav": (None, 81.02),
                                                           "Zorbl Pad F#3.wav": (None, 89.9)})
    zorbl = [e for e in entries if e["src"].rsplit("/", 1)[1].startswith("Zorbl")]
    assert [e["src"].rsplit("/", 1)[1] for e in zorbl] == ["Zorbl Pad A2.wav"]
    assert doc["out"]["one_note_per_c"] == {"1": ["Zorbl Pad A2.wav", "C3"]}


# --- a tempo then a bare key ----------------------------------------------------------------

@pytest.mark.parametrize("name, marked", [
    ("Qzv_130_D#.wav", True),               # a tempo, then a bare key with its sharp
    ("Qzv_028_Zorbl_130_D#.wav", True),     # (an index before it is no tempo)
    ("Qzv 128 Am.wav", True),
    ("Qzv-140-Eb-Lead.wav", True),
    ("130_Bb_Qzv.wav", True),
    ("Qzv 03 C1.wav", False),               # an index, then a note
    ("Qzv 120 C.wav", False),               # a bare natural letter: as often a take as a key
    ("Qzv 130 D#2.wav", False),             # a note with its octave
    ("Qzv 90 Eb C3.wav", False),            # a multisample's note ends the name
    ("Qzv 50 D#.wav", False),               # under 60: no tempo
    ("Qzv 1300 D#.wav", False),
    ("Qzv 130 db.wav", False),              # decibels
    ("Qzv_130_D#x.wav", False),
    ("Qzv Keys 127 Eb.wav", False),         # 127: the top MIDI velocity
])
def test_a_tempo_then_a_bare_key_marks_a_phrase(name, marked):
    assert bool(BPM_NAME_RE.search(name) or BPM_KEY_NAME_RE.search(name)) is marked


@pytest.mark.parametrize("name, dur, named", [
    ("Qzv_028_Zorbl_130_D#.wav", 8 * 60 / 130, True),   # 2 bars at 130: a loop
    ("Qzv Pad 120 Eb.wav", 6.0, False),                 # a one-shot named like a loop
    ("Qzv Bass 101 F#.wav", 0.8, False),                # a model number, then the note
    ("Qzv Pluck 100 G#.wav", 0.8, False),
    ("Qzv Lead 128 Am.wav", 0.8, True),                 # a tempo then maj/min/m: always a tempo
])
def test_a_bare_key_after_a_tempo_marks_a_loop_only_at_whole_bars(name, dur, named):
    """Multisampled one-shots are named a number, then the note ("Keys 126 Eb"), so a bare key
    after a tempo keeps a file out of the one-shot folders only when it's whole bars long."""
    assert tempo._bpm_named(name, dur) is named


def test_a_tempo_and_key_named_bass_loop_is_a_phrase():
    """A 2-bar loop at 130 named "..._130_D#" is a phrase (PHRASES' bass band); SUB's bpm-named
    guard keeps it out of SUB too."""
    fn = "Qzv_028_Zorbl_130_D#.wav"
    r = SimpleNamespace(path=f"{LIB}/Acme/Bass/{fn}", rel_path=f"Acme/Bass/{fn}", filename=fn,
                        duration_s=8 * 60 / 130, ableton_tags="[]", classes="[]", categories='["Tone Bass"]',
                        bpm=None, tempo_bpm=None)
    assert homes._phrase_marked(r.rel_path, fn, False) == "name"
    assert homes._is_phrase(r)
    assert homes._phrase_role(fn, r.rel_path) == "bass"
