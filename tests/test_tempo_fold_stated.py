"""A tempo the file or its folder states is where a loop is filed: folding by octaves only
bounds a detected tempo's half or double misread (packs/curate/gate._mkrec)."""
from types import SimpleNamespace

from fourier.metadata.rows import CANDIDATE_FIELDS
from fourier.packs.curate import gate


def _row(name, rel, bars, tempo, **kw):
    base = {f: None for f in CANDIDATE_FIELDS}
    base.update(id=1, filename=name, rel_path=rel, path=None, classes=["Loop"],
                duration_s=bars * 240.0 / tempo)
    base.update(kw)
    return SimpleNamespace(**base)


def _rec(r):
    return gate._mkrec(r, "Acme/Qzv", r.rel_path, "DRUMLOOPS", None, {1: 0})


def test_a_slow_break_named_with_its_tempo_stays_at_it_on_a_jungle_path():
    # the regression: an "83bpm" break under a jungle or breaks folder was doubled to 166
    for rel in ("Acme/Jungle Breaks/Qzv_Break_83bpm.wav", "Acme/DnB/Qzv_Break_83bpm.wav",
                "Acme/Qzv/Qzv_Break_83bpm.wav"):
        rec = _rec(_row("Qzv_Break_83bpm.wav", rel, 2, 83.0, bpm=166.0))
        assert (rec["bpm"], rec["bpm_src"], rec["bpm_fold"]) == (83.0, "name", 83.0), rel


def test_a_tempo_its_folder_states_doesnt_fold_either():
    rel = "Acme/Breaks 73 BPM/Zorbl Groove 2.wav"
    rec = _rec(_row("Zorbl Groove 2.wav", rel, 2, 73.0, path="/l/" + rel))
    assert (rec["bpm"], rec["bpm_src"], rec["bpm_fold"]) == (73.0, "folder", 73.0)


def test_a_fast_named_tempo_isnt_halved():
    rec = _rec(_row("Qzv_Roll_182bpm.wav", "Acme/Qzv/Qzv_Roll_182bpm.wav", 4, 182.0))
    assert (rec["bpm"], rec["bpm_fold"]) == (182.0, 182.0)


def test_a_detected_slow_tempo_still_folds():
    # no tempo in the name or folder: Sononym's 83 is the kind of misread folding bounds
    rec = _rec(_row("Qzv Break 3.wav", "Acme/Jungle Breaks/Qzv Break 3.wav", 2, 83.0, bpm=83.0))
    assert rec["bpm_src"] == "sononym" and rec["bpm_fold"] == 166.0


def test_a_stated_tempo_doesnt_fold_on_a_breakbeat_path_whatever_the_name_says():
    # FOLD_ANYWAY_RE matches by the folder, not the file name
    rel = "Acme/Jungle/Qzv_Groove_83bpm.wav"
    assert _rec(_row("Qzv_Groove_83bpm.wav", rel, 2, 83.0))["bpm_fold"] == 83.0


def test_a_fast_folder_tempo_isnt_halved():
    rel = "Acme/Breaks 185 BPM/Zorbl Groove 4.wav"
    rec = _rec(_row("Zorbl Groove 4.wav", rel, 4, 185.0, path="/l/" + rel))
    assert (rec["bpm"], rec["bpm_src"], rec["bpm_fold"]) == (185.0, "folder", 185.0)


def test_a_bare_number_still_folds_on_a_breakbeat_path():
    # "_087" may be a take number: it isn't a statement, so the old rule holds (87 -> 174)
    rec = _rec(_row("Qzv_Break_087.wav", "Acme/Jungle/Qzv_Break_087.wav", 2, 174.0, bpm=174.0))
    assert rec["bpm"] == 87.0 and rec["bpm_src"] == "name" and rec["bpm_fold"] == 174.0


def test_a_detected_slow_tempo_on_a_hiphop_path_stays_slow_unless_it_says_break():
    rec = _rec(_row("Qzv Groove 3.wav", "Acme/Hip Hop/Qzv Groove 3.wav", 2, 83.0, bpm=83.0))
    assert rec["bpm_src"] == "sononym" and rec["bpm_fold"] == 83.0
    rec = _rec(_row("Qzv Groove 3.wav", "Acme/Hip Hop Breaks/Qzv Groove 3.wav", 2, 83.0, bpm=83.0))
    assert rec["bpm_fold"] == 166.0
