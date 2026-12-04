"""Regressions for curate.py pure logic (synthetic data, no real DB).

Each test reproduces a defect the code must not bring back.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from fourier.packs import curate
from fourier.packs.curate import category as curate_category, gate, prompts
from fourier.packs import curate_config
from fourier.packs.tempo import _resolve_tempo, _fold_tempo
from fourier.packs.curate.families import _tempo_band_groups
from fourier.packs.curate.fetch import _name_override
from fourier.packs.curate.reach import _MisfiledIndex
from fourier.packs.curate_config import TEMPO_FOLD, TEMPO_BANDS


# ---------------------------------------------------------------------------
# Guards against: only the FIRST in-range filename number is ever tried
# ---------------------------------------------------------------------------
def test_resolve_tempo_tries_later_filename_numbers():
    # a 4-bar loop at 120 BPM is exactly 8.0 s. "78" (the CR-78 drum machine) is the
    # first in-range token; it fails the bar check, and the real tempo (120) that
    # follows is never considered -> with no analyzer BPM the loop goes "freetempo".
    assert _resolve_tempo("CR-78 Beat 120.wav", 8.0, None, None) == (120.0, "name")


# ---------------------------------------------------------------------------
# Guards against: _fold_tempo rounds AFTER folding, so it can return the excluded upper edge
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bpm", [179.996, 89.999])
def test_fold_tempo_stays_in_half_open_window(bpm):
    lo, hi = TEMPO_FOLD
    t = _fold_tempo(bpm, TEMPO_FOLD)
    assert lo <= t < hi, t


def test_folded_filename_tempo_is_not_banded_as_unknown():
    # "179.996bpm" is accepted verbatim by _filename_tempos (source "name" is not rounded),
    # folds to 180.0, and then falls outside every [lo, hi) band -> lands in the
    # unknown/freetempo group (whose folder then gets labeled "180bpm").
    bpm, src = _resolve_tempo("Loop 179.996bpm.wav", 4 * 4 * 60 / 179.996, None, None)
    assert src == "name"
    folds = [_fold_tempo(176.0, TEMPO_FOLD), _fold_tempo(bpm, TEMPO_FOLD)]
    # 179.996 ~ 180 == 90 an octave down: it must land in a real band, never "unknown"
    # (before the fix it folded to 180.0, outside every [lo, hi) band). Edges must cover the window.
    assert TEMPO_BANDS[0] <= TEMPO_FOLD[0] and TEMPO_BANDS[-1] >= TEMPO_FOLD[1]
    lo, hi = TEMPO_FOLD
    assert all(lo <= t < hi for t in folds)
    groups = _tempo_band_groups(folds, TEMPO_BANDS, 1)
    assert sorted(i for g in groups for i in g) == [0, 1] and len(groups) == 2


# ---------------------------------------------------------------------------
# Guards against: NAME_OVERRIDES substring "the clav" hijacks claves (percussion) into PIANO
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["The Clave 01.wav", "Hit The Clave.wav"])
def test_clave_is_not_forced_to_piano(name):
    assert _name_override(name) is None


# ---------------------------------------------------------------------------
# _select_records harness (ratings + misfiled index faked; no DB)
# ---------------------------------------------------------------------------
_ROW_DEFAULTS = dict(
    file_hash=None, file_format="wav", duration_s=2.0, ableton_tags=None,
    brightness=0.5, noisiness=0.3, harmonicity=0.7, crest_factor=4.0,
    base_note=None, base_note_confidence=None, bpm=None, classes='["OneShot"]',
    attack_time_ms=10.0, decay_time_ms=300.0, sub_weight=0.1, is_clipped=0,
    tempo_bpm=None, bpm_reliable=0, onset_rate_hz=0.5, chroma_concentration=1.0,
    spectral_flatness_mean=0.3, rms_mean=0.1, dc_offset_ratio=0.0,
)


def _row(i, vendor, fname):
    rel = f"{vendor}/{vendor} Pack/{fname}"
    return SimpleNamespace(id=i, rel_path=rel, path=f"/lib/SampleLibrary/{rel}",
                           filename=fname, **_ROW_DEFAULTS)


def _run_select(monkeypatch, rows, category, homes, keeps, misfiled, emb):
    import fourier.packs.ratings as ratings
    monkeypatch.setattr(ratings, "keep_pins", lambda *a, **k: dict(keeps))
    monkeypatch.setattr(ratings, "misfiled_map", lambda *a, **k: dict(misfiled))
    # the real _misfiled_index looks sample ids up in the DB; skip only that glue
    # (vec_of -> None means the name alone decides sibling-ness)
    monkeypatch.setattr(gate, "_misfiled_index",
                        lambda m, e, i, pid=None: _MisfiledIndex(m))
    id2row = {r.id: j for j, r in enumerate(rows)}
    rec, _, _ = gate._select_records(rows, curate_config.CATEGORIES[category], emb, id2row,
                                       homes=homes, support={}, category=category)
    return {d["path"] for d in rec}


def _pool(n_vendors=5, per=4, dim=16):
    rows, i = [], 0
    for v in range(n_vendors):
        for k in range(per):
            rows.append(_row(i, f"V{v}", f"Texture {v}-{k} Unique{i}.wav"))
            i += 1
    return rows


def _emb(n, dim=16, seed=0):
    e = np.random.default_rng(seed).standard_normal((n, dim)).astype("float32")
    return e / np.linalg.norm(e, axis=1, keepdims=True)


# Guards against: an explicit Keep is dropped because a multisample SIBLING was rated Misfiled
def test_sibling_misfile_does_not_drop_explicit_keep(monkeypatch):
    rows = _pool()
    a = _row(100, "V0", "Warm Pad C3.wav")      # rated Keep in PADS
    b = _row(101, "V0", "Warm Pad D3.wav")      # sibling rated Misfiled in PADS
    rows += [a, b]
    homes = {r.id: "PADS" for r in rows}
    got = _run_select(monkeypatch, rows, "PADS", homes,
                      keeps={a.path: "PADS"}, misfiled={b.path: "PADS"},
                      emb=_emb(len(rows)))
    assert b.path not in got          # the misfile itself is honored
    assert a.path in got              # ...but the human Keep must survive (it is lost now)


# Guards against: _MisfiledIndex keeps one category per file; a set flagged Misfiled in two
# categories is only excluded from one of them
def test_set_misfiled_in_two_categories_excluded_from_both(monkeypatch):
    rows = _pool()
    a = _row(100, "V0", "Bright Chord C3.wav")   # rated Misfiled in FX, re-homed to PADS
    b = _row(101, "V0", "Bright Chord D3.wav")   # sibling rated Misfiled in PADS
    rows += [a]
    homes = {r.id: "PADS" for r in rows}
    got = _run_select(monkeypatch, rows, "PADS", homes, keeps={},
                      misfiled={a.path: "FX", b.path: "PADS"}, emb=_emb(len(rows)))
    # the set was ruled not-a-pad (via b); a is its sibling -> must not land in PADS
    assert a.path not in got


# ---------------------------------------------------------------------------
# Guards against: export_one's collision handling only goes one deep ("_2"); a third file
# with the same basename in a family silently overwrites the second
# ---------------------------------------------------------------------------
def test_three_same_named_files_in_one_family_all_exported(monkeypatch, tmp_path):
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("sklearn")
    dim, n = 16, 10
    rng = np.random.default_rng(1)
    base = rng.standard_normal(dim)
    emb = rng.standard_normal((n, dim)).astype("float32")
    emb[:3] = base          # the three same-named kicks are acoustically identical
    ids = np.arange(n)

    src_root = tmp_path / "SampleLibrary"
    rec = []
    for i in range(n):
        vendor = f"V{i}"
        name = "Kick 01.wav" if i < 3 else f"Kick {i:02d} x.wav"
        p = src_root / vendor / "Pack" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p), 0.1 * rng.standard_normal(64), 44100, subtype="PCM_16")   # three recordings
        rec.append(dict(id=i, row=i, path=str(p), pack=vendor, clip=0, br=0.5, atk=10.0,
                        dec=300.0, sub=0.1, noi=0.3, har=0.7, cr=4.0, tune=None,
                        bpm=None, bpm_src=None, bpm_fold=None, sup=1, qual=1.0, fav=0,
                        ab=[], vendor=vendor))

    monkeypatch.setattr(curate_category, "index_stale", lambda s: (False, n, n))
    monkeypatch.setattr(curate_category, "load_index", lambda: (ids, emb))
    monkeypatch.setattr(curate_category, "_fetch_rows", lambda *a, **k: [])
    monkeypatch.setattr(curate_category, "_select_records",
                        lambda *a, **k: (list(rec), set(), dict(twins=0)))
    monkeypatch.setattr(prompts, "embed_text",
                        lambda t: np.random.default_rng(abs(hash(t)) % 2**32)
                        .standard_normal(dim).astype("float32"))

    out = tmp_path / "master"
    summary, entries = curate.build_taxonomy(
        None, "KICKS", str(out), homes={}, support={}, votes={},
        loudness=False, return_entries=True, log=lambda m: None)

    kick01 = [e for e in entries if e["src"].endswith("Kick 01.wav")]
    assert len(kick01) == 3                               # all three were selected
    outs = [e["out"] for e in entries]
    assert len(set(outs)) == len(outs), "two manifest entries point at one file"
    on_disk = [p for p in (out / "KICKS").rglob("*.wav")]
    assert len(on_disk) == summary["files"]


@pytest.mark.parametrize("name,cat", [("SoftKalimba.wav", "ACOUSTIC"), ("kalimba_C#.wav", "ACOUSTIC"),
                                      ("Clavinette Soft.wav", "PIANO"),
                                      ("The Clav 01.wav", "PIANO")])
def test_override_keeps_compound_name_hits(name, cat):
    """The clave veto must not cost real hits: word-boundary matching would lose compound
    names, so matching stays substring-based."""
    assert _name_override(name) == cat


# "one-shots" that are velocity/note ladders (many snare hits in one file).
def test_chain_guard_drops_sample_chains_but_not_keeps(monkeypatch):
    rows = _pool()
    ladder = _row(100, "V0", "Snare-Ladder-Hits.wav")
    ladder.n_events, ladder.event_regularity, ladder.event_echo = 48, 0.1, 0
    kept = _row(101, "V1", "Tom-Stick-Hits.wav")
    kept.n_events, kept.event_regularity, kept.event_echo = 32, 0.01, 0
    echo = _row(102, "V2", "Snare Echo 2.wav")
    echo.n_events, echo.event_regularity, echo.event_echo = 4, 0.0, 1
    rows += [ladder, kept, echo]
    homes = {r.id: "SNARES" for r in rows}
    got = _run_select(monkeypatch, rows, "SNARES", homes, keeps={kept.path: "SNARES"},
                      misfiled={}, emb=_emb(len(rows)))
    assert ladder.path not in got
    assert kept.path in got          # a human Keep wins over the detector
    assert echo.path in got          # a decaying echo is one sound


# Keys routing: chords routed into STABS from other buckets are capped at
# ROUTED_MAX_SHARE of the pool (so one large chord pack can't take over STABS).
def test_routed_rows_are_capped(monkeypatch):
    import fourier.packs.ratings as ratings
    monkeypatch.setattr(ratings, "keep_pins", lambda *a, **k: {})
    monkeypatch.setattr(ratings, "misfiled_map", lambda *a, **k: {})
    monkeypatch.setattr(gate, "_misfiled_index", lambda m, e, i, pid=None: _MisfiledIndex(m))
    rows = _pool(n_vendors=5, per=4)                              # 20 native
    routed = [_row(200 + i, f"K{i % 5}", f"Piano Chord {i}.wav") for i in range(30)]
    rows += routed
    homes = {r.id: "STABS" for r in rows}
    id2row = {r.id: j for j, r in enumerate(rows)}
    # (the routed-share mechanism; STABS' own named-stabs gate is tested in test_taxonomy)
    cfg = dict(curate_config.CATEGORIES["STABS"], stab_names=False)
    rec, _, stats = gate._select_records(rows, cfg, _emb(len(rows)),
                                           id2row, homes=homes, support={}, category="STABS",
                                           routed_ids={r.id for r in routed})
    got = {d["id"] for d in rec}
    n_routed = len(got & {r.id for r in routed})
    pool = len(rec) + stats["routed_capped"]
    assert n_routed == int(np.ceil(curate_config.ROUTED_MAX_SHARE * pool))
    assert n_routed < 30 and len(got - {r.id for r in routed}) == 20


# Waves live only in WAVES; length caps; bpm-named phrases; a Keep wins.
def test_waves_caps_and_bpm_guards(monkeypatch):
    rows = _pool()
    wave = _row(100, "Vendor B", "Table_31.wav"); wave.duration_s = 0.046
    wave.rel_path = "Vendor B/Wavetable Pack 1/General/Table_31.wav"
    long_ = _row(101, "V1", "Bass 7 C.wav"); long_.duration_s = 26.0
    phrase = _row(102, "V2", "Bass Riff A 95bpm.wav")
    kept = _row(103, "V3", "Low Sub Drone.wav"); kept.duration_s = 30.0
    rows += [wave, long_, phrase, kept]
    homes = {r.id: "SUB" for r in rows}
    got = _run_select(monkeypatch, rows, "SUB", homes, keeps={kept.path: "SUB"}, misfiled={},
                      emb=_emb(len(rows)))
    assert wave.path not in got and long_.path not in got and phrase.path not in got
    assert kept.path in got


# ---------------------------------------------------------------------------
# Guards against: a name override skipping the category's length cap. It holds,
# judged on the exported length (a cowbell's quiet tail trims away)
# ---------------------------------------------------------------------------
def test_a_name_override_holds_the_length_cap_on_the_exported_length(monkeypatch, tmp_path):
    import soundfile as sf
    sr = 44100
    rng = np.random.default_rng(0)
    long_take = 0.3 * rng.standard_normal(int(15.1 * sr))             # 15 s of cowbells ringing
    t = np.arange(int(6.0 * sr)) / sr
    short_hit = np.sin(2 * np.pi * 800 * t) * np.exp(-t / 0.05)        # a hit, then 5.5 s of nothing
    rows = _pool()
    for i, (name, y) in enumerate((("Cowbells Ringing.wav", long_take), ("Cowbell Hit 1.wav", short_hit))):
        p = tmp_path / name
        sf.write(str(p), y, sr)
        r = _row(100 + i, "V9", name)
        r.path, r.duration_s = str(p), len(y) / sr
        rows.append(r)
    assert gate._row_override(rows[-1])[1] == "PERC" and gate._row_override(rows[-2])[1] == "PERC"
    got = _run_select(monkeypatch, rows, "PERC", {r.id: "PERC" for r in rows}, keeps={},
                      misfiled={}, emb=_emb(len(rows)))
    assert rows[-2].path not in got                    # 15.1 s exported: over PERC's 4 s cap
    assert rows[-1].path in got                        # 6 s source, well under 4 s exported


# ---------------------------------------------------------------------------
# Guards against: pYIN readings an older version kept one JSON file a source, not yet in the
# readings table, read again by pYIN on the next build (thousands of one-shots in a real home)
# ---------------------------------------------------------------------------
def test_json_pitch_readings_go_into_the_table_once_and_pyin_never_runs(tmp_path, monkeypatch):
    import json
    import sqlite3

    import librosa
    import soundfile as sf
    from fourier.packs.curate import notes
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(notes, "_PITCH_DB", {})
    cache = tmp_path / "home" / "cache" / "pitch"
    srcs = []
    for i in range(4):
        p = tmp_path / f"Acme Tone {i}.wav"
        sf.write(p, np.zeros(2205, dtype="float32"), 22050)
        srcs.append(str(p))
    # an older home: three readings in their own files, one (a different value) in the table
    keys = [notes._pitch_key(p) for p in srcs]
    for key, midi in zip(keys[:3], (60.0, None, 62.5)):
        (cache / key[:2]).mkdir(parents=True, exist_ok=True)
        (cache / key[:2] / f"{key}.json").write_text(json.dumps({"midi": midi}))
    con = sqlite3.connect(cache / "readings.sqlite")
    con.execute("CREATE TABLE pitch (key TEXT PRIMARY KEY, midi REAL)")
    con.execute("INSERT INTO pitch VALUES (?, 64.0)", (keys[2],))
    con.commit()
    con.close()
    monkeypatch.setattr(librosa, "pyin", lambda *a, **k: pytest.fail("pYIN ran"))
    assert [notes._detect_pitch(p) for p in srcs[:3]] == [60.0, None, 64.0]   # the table's wins
    files = sorted(f.name for f in cache.rglob("*.json"))
    assert len(files) == 3                                                    # left in place
    con = sqlite3.connect(cache / "readings.sqlite")
    assert con.execute("SELECT value FROM meta WHERE name = 'json_imported'").fetchone() == ("3",)
    con.close()
    # once: a file written after the import isn't read
    (cache / keys[3][:2]).mkdir(parents=True, exist_ok=True)
    (cache / keys[3][:2] / f"{keys[3]}.json").write_text(json.dumps({"midi": 70.0}))
    monkeypatch.setattr(notes, "_PITCH_DB", {})
    assert notes._pitch_read(srcs[3]) == (False, None)


# ---------------------------------------------------------------------------
# Guards against: a librosa that can't import a module of its own (0.10.0 and 0.10.1 need
# pkg_resources) cached "no clear pitch" for every source, and later builds kept reading it
# ---------------------------------------------------------------------------
def _pitch_home(tmp_path, monkeypatch):
    import soundfile as sf
    from fourier.packs.curate import notes
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(notes, "_PITCH_DB", {})
    p = tmp_path / "Zorbl Tone A3.wav"
    t = np.arange(int(22050 * 0.6)) / 22050
    sf.write(p, 0.5 * np.sin(2 * np.pi * 220.0 * t), 22050)
    return notes, str(p)


def test_a_librosa_that_cant_import_caches_no_pitch(tmp_path, monkeypatch):
    import librosa
    notes, p = _pitch_home(tmp_path, monkeypatch)
    real = librosa.pyin

    def broken(*a, **k):
        raise ModuleNotFoundError("No module named 'pkg_resources'")
    monkeypatch.setattr(librosa, "pyin", broken)
    with pytest.raises(ImportError, match="pkg_resources"):
        notes._detect_pitch(p)
    assert notes._pitch_read(p) == (False, None)                # nothing cached
    monkeypatch.setattr(librosa, "pyin", real)
    assert abs(notes._detect_pitch(p) - 57.0) < 0.2             # A3, once librosa works


def _pyin1_key(p):
    import hashlib
    import os
    st = os.stat(p)
    return hashlib.md5(f"{p}|{st.st_size}|{st.st_mtime_ns}|pyin1".encode()).hexdigest()


def test_no_pitch_cached_under_the_old_key_is_read_again(tmp_path, monkeypatch):
    notes, p = _pitch_home(tmp_path, monkeypatch)
    old = _pyin1_key(p)
    notes._pitch_write(old, None)            # what a broken librosa left under pyin1
    assert notes._pitch_key(p) != old
    assert notes._pitch_read(p) == (False, None)
    assert abs(notes._detect_pitch(p) - 57.0) < 0.2


def test_a_pitch_cached_under_the_old_key_is_kept_without_pyin(tmp_path, monkeypatch):
    import librosa
    notes, p = _pitch_home(tmp_path, monkeypatch)
    notes._pitch_write(_pyin1_key(p), 61.5)  # a real reading: no need to run pYIN for it again
    monkeypatch.setattr(librosa, "pyin", lambda *a, **k: pytest.fail("pYIN ran"))
    assert notes._detect_pitch(p) == 61.5
    con = notes._pitch_db()
    assert con.execute("SELECT midi FROM pitch WHERE key = ?", (notes._pitch_key(p),)).fetchone() == (61.5,)


def test_a_groove_envelope_isnt_none_for_a_librosa_that_cant_import(tmp_path, monkeypatch):
    import librosa
    import soundfile as sf
    from fourier.packs.curate import copies
    p = tmp_path / "Qzv Loop 120.wav"
    sf.write(p, np.random.default_rng(0).standard_normal(22050).astype("float32") * 0.1, 22050)

    def broken(*a, **k):
        raise ModuleNotFoundError("No module named 'pkg_resources'")
    monkeypatch.setattr(librosa.onset, "onset_strength", broken)
    copies._onset_env_of.cache_clear()
    try:
        with pytest.raises(ImportError):
            copies._onset_env(p)
    finally:
        copies._onset_env_of.cache_clear()
