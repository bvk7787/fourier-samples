"""`fourier verify`'s outcome checks for the music (docs/acceptance.md A20-A27): each fails on a
master that breaks it, built here from invented names."""
import hashlib
import json

import numpy as np
import pytest
import soundfile as sf

from fourier.packs.curate import notes
from fourier.packs import why_log
from fourier.packs.verify import FAIL, PASS, WARN
from fourier.packs.verify.audio import check_audio
from fourier.packs.verify.master import Master, check_limits, check_records, check_why

SR = 44100
LIB = "/lib/SampleLibrary"


def _tone(seconds=0.5, hz=220.0):
    t = np.arange(int(SR * seconds)) / SR
    y = 0.8 * np.exp(-3 * t) * np.sin(2 * np.pi * hz * t)
    y[-200:] *= np.linspace(1, 0, 200)
    return y.astype("float32")


def _master(tmp_path, files, ratings=None):
    """files: [dict(cat, fam, fn, y, src, **entry fields)] -> Master."""
    root = tmp_path / "master"
    cats = {}
    for f in files:
        f = dict(f)
        cat, fam, fn, y, src = (f.pop(k) for k in ("cat", "fam", "fn", "y", "src"))
        d = root / cat / fam
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / fn, y, SR, subtype="PCM_24")
        md5 = hashlib.md5((d / fn).read_bytes()).hexdigest()
        cats.setdefault(cat, {"entries": []})["entries"].append(
            {"family": fam, "out": f"{fam}/{fn}", "src": f"{LIB}/{src}", "out_md5": md5, **f})
    (root / "manifest.json").write_text(json.dumps({"categories": cats}))
    store = tmp_path / "ratings.json"
    store.write_text(json.dumps({"version": 1, "ratings": ratings or {}}))
    return Master(str(root), store_path=str(store))


def _level(results, check):
    got = [r for r in results if r.check.startswith(check)]
    assert got, f"no check {check!r} in {[r.check for r in results]}"
    return got[0].level


# --- A20: a copy left out names its keeper, which stays ---------------------------------------------

@pytest.mark.acceptance("A20")
def test_a_copy_whose_keeper_left_too_fails(tmp_path):
    files = [dict(cat="SNARES", fam="tight", fn="Vqxw_Snare_Bzt_2.wav", y=_tone(), src="Acme/Kit/Vqxw Snare Bzt 2.wav")]
    m = _master(tmp_path, files)
    paths = {1: f"{LIB}/Acme/Kit/Vqxw Snare Bzt 1.wav", 2: f"{LIB}/Northwind/Kit/Vqxw Snare Bzt 1.wav",
             3: f"{LIB}/Acme/Kit/Vqxw Snare Bzt 3.wav", 4: f"{LIB}/Acme/Kit/Vqxw Snare Bzt 2.wav"}
    m.sample_paths = lambda ids: paths
    why_log.write(m.root, "SNARES", {"category": "SNARES", "out": {"copy": {"1": 2, "3": 4}}})
    got = next(r for r in check_why(m) if r.check.startswith("every copy left out"))
    assert got.level == FAIL and got.detail.startswith("1:")
    assert "Vqxw Snare Bzt 1.wav" in got.detail and "Vqxw Snare Bzt 3.wav" not in got.detail
    # without the database the ids can't be read: a warning, never a pass or a fail
    m.sample_paths = lambda ids: None
    assert [r.level for r in check_why(m) if r.check.startswith("every copy")] == [WARN]


# --- A23: a note left for its set mate on its C left for one the master holds -------------------------

@pytest.mark.acceptance("A23")
def test_a_note_left_for_its_set_mate_left_for_one_the_master_holds(tmp_path):
    files = [dict(cat="SYNTH", fam="pad", fn="Qzv_Pad_C3.wav", y=_tone(), src="Acme/Pads/Qzv Pad C3.wav")]
    m = _master(tmp_path, files)
    why_log.write(m.root, "SYNTH", {"category": "SYNTH", "out": {"one_note_per_c": {"7": ["Qzv Pad C3.wav", "C3"]}}})
    assert _level(list(check_why(m)), "a note left out for another note") == PASS
    why_log.write(m.root, "SYNTH", {"category": "SYNTH", "out": {"one_note_per_c": {"7": ["Qzv Pad A2.wav", "C3"]}}})
    got = next(r for r in check_why(m) if r.check.startswith("a note left out"))
    assert got.level == FAIL and "Qzv Pad A2.wav" in got.detail


# --- A26, A27: 120 files a folder, Keeps included; 12 folders a category, loops aside -----------------

@pytest.mark.acceptance("A26", "A27")
def test_a_folder_over_120_files_fails_keeps_and_all(tmp_path):
    files = [dict(cat="KICKS", fam="kick-punchy", fn=f"Qzv_Kick_{i:03d}.wav", y=_tone(0.05 + i / 1e4, 60),
                  src=f"Acme/Kicks/Qzv Kick {i:03d}.wav") for i in range(121)]
    keeps = {f"{LIB}/{f['src']}": {"category": "KICKS", "verdict": "keep"} for f in files}
    m = _master(tmp_path / "a", files, keeps)
    assert _level(list(check_limits(m)), "no folder over 120 files") == FAIL
    m = _master(tmp_path / "b", files[:120])
    assert _level(list(check_limits(m)), "no folder over 120 files") == PASS


@pytest.mark.acceptance("A26")
def test_thirteen_folders_fail_apart_from_the_loops(tmp_path):
    files = [dict(cat=c, fam=f"f{i:02d}", fn="x.wav", y=_tone(0.1 + i / 1000), src=f"Acme/{c}/{i}.wav")
             for c in ("CYMBALS", "DRUMLOOPS") for i in range(13)]
    res = list(check_limits(_master(tmp_path, files)))
    got = next(r for r in res if r.check.startswith("no category over 12 folders"))
    assert got.level == FAIL and got.detail == "1: CYMBALS (13)"


# --- A22: tuning within a tritone, 3 semitones for vocals, piano and acoustic --------------------------

@pytest.mark.acceptance("A22")
@pytest.mark.parametrize("cat, retune, level", [("VOX", 3.4, PASS), ("VOX", 4.0, FAIL), ("SYNTH", 5.9, PASS),
                                                ("SYNTH", 6.6, FAIL), ("PIANO", -3.6, FAIL)])
def test_a_retune_over_the_category_cap_fails(tmp_path, cat, retune, level):
    files = [dict(cat=cat, fam="bright", fn="Qzv_Ah_C3.wav", y=_tone(), src="Acme/Vox/Qzv Ah A2.wav",
                  retune=retune, root_src="name")]
    assert _level(list(check_records(_master(tmp_path, files))), "tuning moves a one-shot") == level


def test_a_detected_root_retuned_off_c_fails(tmp_path):
    files = [dict(cat="SYNTH", fam="lead", fn="Qzv_Chime_C.wav", y=_tone(), src="Acme/Bells/Qzv Chime.wav",
                  retune=2.0, root_src="detect", root_midi=r) for r in (58.0, 57.0)]
    files[1]["fn"] = "Qzv_Chime_C_2.wav"
    got = next(r for r in check_records(_master(tmp_path, files)) if r.check.startswith("a detected root"))
    assert got.level == FAIL and got.detail.startswith("1:") and "C_2" in got.detail


# --- A21: a tuned one-shot plays C, re-detected from its audio ----------------------------------------

def _c(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


@pytest.mark.acceptance("A21")
def test_a_tuned_one_shot_that_plays_another_note_fails(tmp_path):
    def run(d, midi, root_src):
        files = [dict(cat="SYNTH", fam="lead", fn="Qzv_Lead_C3.wav", y=_tone(1.0, _c(midi)),
                      src="Acme/Leads/Qzv Lead A2.wav", retune=3.0, root_src=root_src, root_midi=57.0)]
        res = list(check_audio(_master(tmp_path / d, files)))
        return (_level(res, "tuned one-shots tuned by their sound play C"),
                _level(res, "tuned one-shots tuned by their sound that read"), _level(res, "tuned one-shots tuned by name"))
    assert run("c", 48.04, "detect") == (PASS, PASS, PASS)           # C3, 4 cents sharp
    assert run("c2", 60.0, "pyin") == (PASS, PASS, PASS)             # an octave is the same note
    assert run("d", 50.0, "detect") == (FAIL, PASS, PASS)            # D: the sound it was tuned by says C
    assert run("n", 50.0, "name") == (PASS, PASS, WARN)              # ...a name or chunk says C: check by ear
    assert run("g", 55.0, "detect") == (PASS, WARN, PASS)            # G: maybe its 3rd harmonic


@pytest.mark.acceptance("A21")
@pytest.mark.parametrize("off, sound, level", [
    (0.3, True, None), (0.9, True, WARN), (-1.11, True, WARN),   # YIN and pYIN apart on a timbre: by ear
    (4.94, True, WARN), (-4.9, True, WARN),                     # a fifth or a fourth: a harmonic
    (2.0, True, FAIL), (-2.0, True, FAIL), (5.6, True, FAIL),   # far off C, on no harmonic
    (2.0, False, WARN)])                                        # a name or chunk said C: by ear
def test_how_far_off_c_a_tuned_one_shot_may_read(off, sound, level):
    from fourier.packs.verify.audio import pitch_level
    assert pitch_level(off, sound) == level


# --- A24: loops whole beats at their tempo and their folder's, inside its range --------------------------

def _loop(seconds, fam="120-125bpm-clean", bpm=120.0, fold=None, fn="Qzv_Groove.wav"):
    n = int(round(SR * seconds))
    y = np.zeros(n, dtype="float32")
    rng = np.random.default_rng(1)
    for k in range(0, n - 2000, int(SR * 60 / bpm / 2)):
        y[k:k + 2000] += (0.7 * rng.standard_normal(2000) * np.exp(-np.arange(2000) / 300.0)).astype("float32")
    y[-200:] *= np.linspace(1, 0, 200, dtype="float32")
    return dict(cat="DRUMLOOPS", fam=fam, fn=fn, y=y, src=f"Acme/Loops/{fn}", bpm=bpm, bpm_src="sononym",
                bpm_fold=fold or bpm, loop_row=True)


@pytest.mark.acceptance("A24")
def test_a_loop_20_ms_off_whole_beats_fails(tmp_path):
    check = "loops are whole beats"
    assert _level(list(check_audio(_master(tmp_path / "a", [_loop(2.0)]))), check) == PASS
    assert _level(list(check_audio(_master(tmp_path / "b", [_loop(2.02)]))), check) == FAIL
    # three beats at 180 aren't whole beats at the 90 its folder files it at
    assert _level(list(check_audio(_master(tmp_path / "c", [_loop(1.0, "090bpm", 180.0, 90.0)]))), check) == FAIL
    # an ACID chunk's tempo is as stated, and a Keep stays as it is
    assert _level(list(check_audio(_master(tmp_path / "d", [dict(_loop(2.02), bpm_src="acid")]))), check) == PASS
    keep = {f"{LIB}/Acme/Loops/Qzv_Groove.wav": {"category": "DRUMLOOPS", "verdict": "keep"}}
    assert _level(list(check_audio(_master(tmp_path / "e", [_loop(2.02)], keep))), check) == PASS


@pytest.mark.acceptance("A24")
def test_a_loop_outside_its_folders_tempo_fails(tmp_path):
    check = "loops inside their folder's tempo range"
    for d, fam, level in (("a", "120-125bpm-clean", PASS), ("b", "125-130bpm-clean", FAIL),
                          ("c", "124bpm-clean", FAIL), ("d", "122bpm-clean", PASS)):
        assert _level(list(check_records(_master(tmp_path / d, [_loop(2.0, fam)]))), check) == level, fam


@pytest.mark.acceptance("A24")
def test_a_drum_loop_without_a_tempo_fails_unless_kept(tmp_path):
    check = "every drum loop and phrase has a tempo"
    loop = dict(_loop(2.0, "freetempo-clean"), bpm=None, bpm_fold=None)
    assert _level(list(check_records(_master(tmp_path / "a", [loop]))), check) == FAIL
    keep = {f"{LIB}/Acme/Loops/Qzv_Groove.wav": {"category": "DRUMLOOPS", "verdict": "keep"}}
    assert _level(list(check_records(_master(tmp_path / "b", [loop], keep))), check) == PASS


# --- the build side of one note per C --------------------------------------------------------------

def test_a_pyin_fill_never_lands_on_a_c_its_numbered_set_plays(monkeypatch):
    """A file with no root, retuned by its pYIN pitch, keeps its pitch where another note of its
    set (numbers that track the roots) already plays that C."""
    lead = f"{LIB}/Acme/Leads/Qzv Lead"
    rec = [dict(path=f"{lead} {n:03d}.wav", retune=round(60 - r, 3), root_src="detect", tune=r)
           for n, r in ((59, 58.8), (61, 60.8), (62, 61.8))]
    rec += [dict(path=f"{lead} 060.wav", retune=None, tune=None), dict(path=f"{lead} 070.wav", retune=None, tune=None)]
    heard = {"Qzv Lead 060.wav": 59.9, "Qzv Lead 070.wav": 69.9}
    monkeypatch.setattr(notes, "_detect_pitch", lambda p: heard.get(p.rsplit("/", 1)[-1]))
    assert notes._fill_roots("SYNTH", list(range(len(rec))), rec) == 1
    assert rec[3]["retune"] is None                         # C4: Lead 059 / 061 / 062 play it
    assert rec[4]["retune"] == pytest.approx(2.1) and rec[4]["root_src"] == "pyin"   # C5: free


# --- pitch at the ends of the range, lengths, names, WAVES, SLICE, drum phase, added loops ---------

def test_a_c1_bass_reads_c_and_a_note_past_the_range_reads_nothing():
    from fourier.packs.verify.audio import pitch
    t = np.arange(SR) / SR
    hz = _c(24)                                                      # C1, 32.7 Hz: an 808-like sine
    y = sum(a * np.sin(2 * np.pi * hz * k * t) for k, a in ((1, 0.8), (2, 0.2), (3, 0.08))) * np.exp(-1.5 * t)
    got = pitch(y[:, None], SR)
    assert got is not None and abs(((got + 6) % 12) - 6) < 0.3, got
    assert pitch((0.5 * np.sin(2 * np.pi * _c(96) * t))[:, None], SR) is None      # C7: on the rail


def test_length_caps_hold_unless_kept(tmp_path):
    files = [dict(cat="KICKS", fam="k", fn="Qzv_Kick_Long.wav", y=_tone(4.2, 60), src="Acme/Kicks/Qzv Kick Long.wav")]
    check = "length caps hold"
    assert _level(list(check_audio(_master(tmp_path / "a", files))), check) == FAIL
    keep = {f"{LIB}/Acme/Kicks/Qzv Kick Long.wav": {"category": "KICKS", "verdict": "keep"}}
    assert _level(list(check_audio(_master(tmp_path / "b", files, keep))), check) == PASS


def test_names_within_the_limits_the_build_recorded(tmp_path):
    files = [dict(cat="PADS", fam="p" * 45, fn="Qzv_Pad.wav", y=_tone(), src="Acme/Pads/Qzv Pad.wav")]
    m = _master(tmp_path, files)
    assert not [r for r in check_limits(m) if r.check.startswith("names within")]      # none recorded
    m.man["name_limits"] = {"stem": 46, "family": 44}
    assert _level(list(check_limits(m)), "names within 46 characters, folders within 44") == FAIL
    m.man["name_limits"] = {"stem": 46, "family": 45}
    assert _level(list(check_limits(m)), "names within 46") == PASS


def test_a_single_cycle_under_256_samples_fails(tmp_path):
    cyc = (0.8 * np.sin(2 * np.pi * np.arange(200) / 200)).astype("float32")
    files = [dict(cat="WAVES", fam="cycle", fn="Qzv_Sine.wav", y=cyc, src="Acme/Waves/Qzv Sine.wav")]
    assert _level(list(check_audio(_master(tmp_path, files))), "WAVES as long as their sources") == FAIL


def test_slice_copies_are_one_two_or_four_bars(tmp_path):
    import shutil

    from fourier.packs.verify.audio import check_slices
    loops = [_loop(4.0, fn="Qzv_Eight.wav"), _loop(1.5, fn="Qzv_Three.wav"),           # 8 and 3 beats at 120
             # half time at 87, folded to 174: 2 beats at 87 are 4 (one bar) at the folder's tempo
             dict(_loop(60 / 87 * 2, fam="170-175bpm-rolling", bpm=87.0, fold=174.0, fn="Qzv_Half.wav"),
                  bpm_bars=174.0)]
    m = _master(tmp_path, loops)
    for e in m.man["categories"]["DRUMLOOPS"]["entries"]:
        (m.root / "SLICE").mkdir(exist_ok=True)
        shutil.copy(m.root / "DRUMLOOPS" / e["out"], m.root / "SLICE" / e["out"].split("/")[1])
        m.sets.append(("SLICE", {"out": e["out"].split("/")[1], "came_from": f"DRUMLOOPS/{e['out']}"}))
    got = next(r for r in check_slices(m))
    assert got.level == FAIL and got.detail.startswith("1:") and "Qzv_Three" in got.detail


def test_a_drum_held_to_the_drum_phase_limits(tmp_path):
    t = np.arange(int(SR * 0.3)) / SR
    s = 0.7 * np.exp(-12 * t) * np.sin(2 * np.pi * 300 * t)
    s[:22] *= np.linspace(0, 1, 22, endpoint=False)
    half = np.stack([s, -0.5 * s + 0.5 * np.roll(s, 40)], axis=1).astype("float32")     # partly flipped
    for cat, level, warn in (("CLAPS", FAIL, PASS), ("PADS", PASS, WARN)):
        files = [dict(cat=cat, fam="x", fn="Qzv_Flip.wav", y=half, src="Acme/X/Qzv Flip.wav")]
        res = list(check_audio(_master(tmp_path / cat, files)))
        assert _level(res, "no stereo file cancels") == level, cat
        assert _level(res, "stereo files partly out of phase") == warn, cat      # outside the drums: a warning


def test_an_overlays_added_loop_category_counts_as_loops(monkeypatch):
    from fourier import settings
    from fourier.packs.verify.master import loop_categories
    assert loop_categories() == {"DRUMLOOPS", "PHRASES"}
    added = {"GROOVES": {"after": "DRUMLOOPS", "kind": "loop", "noun": "groove", "labels": ["class.loop"]}}
    real = settings.overrides
    monkeypatch.setattr(settings, "overrides", lambda: {**real(), "curate_config.ADDED_CATEGORIES": added})
    assert loop_categories() == {"DRUMLOOPS", "PHRASES", "GROOVES"}
