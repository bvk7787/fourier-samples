"""Unit tests for the taxonomy curation logic (fourier.packs.curate)."""
import re
from types import SimpleNamespace

import numpy as np
import pytest

from fourier.metadata import names as SH
from fourier.packs import curate as C
from fourier.packs.curate import audio, category as curate_category, copies, families, gate as curate_gate, homes, notes, prompts
from fourier.packs import curate_config
from fourier.packs import naming
from fourier.packs import rules
from fourier.packs.curate_config import CATEGORIES
from fourier.packs import manifests


@pytest.mark.usefixtures("umbrella_vendor")
def test_pack_of_umbrella_and_plain():
    # an umbrella vendor's packs are nested one level deeper; the pack, minus the vendor's
    # suffix, is the pack name
    assert rules.pack_of("Acme/Kit Pack 1 Acme/Kicks/Kick.wav", "x") == "Kit Pack 1"
    assert rules.pack_of("Vendor B/kick.wav", "x") == "Vendor B"
    assert rules.pack_of(None, "/lib/SampleLibrary/Acme/MPC60 Kit/Kick.wav") == "MPC60 Kit"
    assert rules.is_nameable_vendor("Acme/909 Kit/Kick.wav", "x") is True
    assert rules.is_nameable_vendor("Vendor B/Kick.wav", "x") is False


def test_pack_of_without_umbrella_vendors():
    # the code's defaults: no umbrella folder (no folder name is special), no vendor is nameable
    assert rules.pack_of("Acme/909 Kit/Kicks/Kick.wav", "x") == "Acme"
    assert rules.pack_of("Ableton/Kit Pack 1/Samples/Kick.wav", "x") == "Ableton"
    assert rules.is_nameable_vendor("Acme/909 Kit/Kick.wav", "x") is False


def test_instrument_roots_are_umbrellas_and_instrument_pools(monkeypatch):
    """INSTRUMENT_ROOTS (a library overlay's): their packs sit one level down, and their files
    are in the instrument categories' pools; empty, no folder is (the SQL is false)."""
    import fourier.packs.curate_config as CC
    from fourier.packs.curate import fetch
    assert fetch._roots_sql() == "(1 = 0)" and fetch._roots_params() == {}
    monkeypatch.setattr(CC, "INSTRUMENT_ROOTS", ("Collections",))
    monkeypatch.setattr(fetch, "INSTRUMENT_ROOTS", ("Collections",))
    assert rules.pack_of("Collections/Grand Piano/Samples/C3.wav", "x") == "Grand Piano"
    assert fetch._roots_sql() == "(samples.rel_path LIKE :iroot0)"
    assert fetch._roots_params() == {"iroot0": "Collections/%"}


def test_content_key_collapses_format_twins():
    # same pack + stem + duration => same key regardless of extension
    a = copies._content_key("909", "BD_808.wav", 0.5031)
    b = copies._content_key("909", "BD_808.aif", 0.5029)   # rounds to same 0.50
    assert a == b
    # trailing separators in the stem are stripped
    assert copies._content_key("p", "kick_ .wav", 1.0)[1] == "kick"
    # different duration => different key
    assert copies._content_key("909", "BD_808.wav", 1.5) != a


def test_cluster_partitions_all_and_respects_cap():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(120, 6))
    groups, k0 = families._cluster(P, kmax=5, kmin=5, kdiv=1_000_000)  # forces k0 == 5
    assert k0 == 5
    flat = sorted(i for g in groups for i in g)
    assert flat == list(range(120))          # every sample lands in exactly one family
    assert 1 <= len(groups) <= 5             # merge can only reduce the count


def test_rank_traits_picks_the_extreme_dimension():
    clusters = [
        dict(tune=None, br=0.9, noi=0.3, har=0.7, atk=20, dec=350, sub=0.0, cr=4.3),  # brightest
        dict(tune=None, br=0.5, noi=0.3, har=0.7, atk=20, dec=350, sub=0.0, cr=4.3),
        dict(tune=None, br=0.1, noi=0.3, har=0.7, atk=20, dec=350, sub=0.0, cr=4.3),  # darkest
    ]
    naming.rank_traits(clusters, naming.ONESHOT_DIMS, "oneshot")
    assert clusters[0]["traits"][0] == "bright"
    assert clusters[2]["traits"][0] == "dark"


def _row(**kw):
    base = dict(id=1, rel_path="Pack/x.wav", path="/lib/Pack/x.wav", filename="x.wav",
                file_hash=None, file_format="wav", duration_s=0.5, brightness=0.5,
                noisiness=0.3, harmonicity=0.7, crest_factor=4.3, base_note=None,
                base_note_confidence=None, attack_time_ms=20.0, decay_time_ms=350.0,
                sub_weight=0.0, is_clipped=0, tempo_bpm=None, bpm_reliable=0,
                onset_rate_hz=None, chroma_concentration=None,
                spectral_flatness_mean=0.5, rms_mean=0.2, dc_offset_ratio=0.0,
                ableton_tags=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_select_records_dedup_and_noise_filter():
    cfg = CATEGORIES["KICKS"]
    rows = [
        _row(id=1, filename="BD_808.wav", rel_path="P/BD_808.wav", path="/l/P/BD_808.wav", duration_s=0.50),
        _row(id=2, filename="BD_808.aif", rel_path="P/BD_808.aif", path="/l/P/BD_808.aif", duration_s=0.50),
        _row(id=3, filename="snare_01.wav", rel_path="P/snare_01.wav", path="/l/P/snare_01.wav"),
    ]
    emb_n = np.eye(4, dtype="float32")
    id2row = {1: 0, 2: 1, 3: 2}
    why = {}
    rec, fm, stats = curate_gate._select_records(rows, cfg, emb_n, id2row, category="KICKS", why=why)
    paths = [r["path"] for r in rec]
    assert len(rec) == 1                       # aif twin collapsed, snare out by KICKS' noise words
    assert paths[0].endswith("BD_808.wav")     # the real wav is the one kept
    assert stats["twins"] == 1
    # the aif collapsed into its twin, and the snare has its reason too
    assert why == {"twins": {2: None}, "noise_named": {3: None}}


def test_unknown_category_raises():
    with pytest.raises(Exception):
        C.build_taxonomy(session=None, category="NOPE", out_dir="/tmp/x")


def test_manifest_merge_keeps_other_categories(tmp_path):
    summ = dict(families=2, files=5, source_samples=40)
    curate_category.update_build_manifest(tmp_path, "KICKS", summ, [{"family": "a", "out": "a/k.wav", "src": "/l/k.wav"}])
    curate_category.merge_manifest(tmp_path, [("SNARES", dict(summ, chain_gated=3), [{"family": "b"}]),
                                ("HATS", None, None)])                    # a failed build: skipped
    doc = manifests.read(tmp_path / "manifest.json")
    assert set(doc["categories"]) == {"KICKS", "SNARES"} and doc["fourier_manifest"] == manifests.FORMAT == 3
    assert doc["categories"]["KICKS"]["entries"][0]["out"] == "a/k.wav"
    assert doc["categories"]["SNARES"]["chain_gated"] == 3 and "built" in doc["categories"]["SNARES"]
    assert doc.get("generated") and doc.get("code_hash")


def test_stereo_that_is_only_dc_comes_out_mono():
    """The mono call follows the DC pass: a DC difference between channels isn't width."""
    import numpy as np
    sr = 44100
    t = np.arange(sr // 4) / sr
    tone = 0.5 * np.sin(2 * np.pi * 220 * t) * np.exp(-t * 8)
    y = np.stack([tone + 0.08, tone - 0.08], axis=1)          # same sound, opposite DC
    out = audio._process_audio(y, sr, "oneshot", True, True, "peak")
    assert out.ndim == 1
    wide = np.stack([tone, np.roll(tone, 300)], axis=1)       # real width stays stereo
    assert audio._process_audio(wide, sr, "oneshot", True, True, "peak").ndim == 2


def _kicks(n, vendors, sims=None):
    """n KICKS-named rows from these vendors (cycled), and CLAP vectors: near-identical
    (cosine > NEAR_DUP_COS) unless sims gives each one's distance from the first."""
    rows = [_row(id=i + 1, filename=f"Kick {i + 1:02d}.wav", rel_path=f"{vendors[i % len(vendors)]}/Kicks/Kick {i + 1:02d}.wav",
                 path=f"/l/{vendors[i % len(vendors)]}/Kicks/Kick {i + 1:02d}.wav", duration_s=0.4,
                 file_hash=f"h{i}") for i in range(n)]
    E = np.zeros((n, 8), dtype="float32")
    E[:, 0] = 1.0
    for i in range(n):
        E[i, 1 + i % 7] = (sims or {}).get(i, 0.01 * (i + 1))
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    return rows, E, {i + 1: i for i in range(n)}


def test_a_small_pool_keeps_its_minimum():
    """One vendor's six near-identical kicks: no vendor cap (one vendor is the whole pool) and
    the near-duplicate prune stops at the minimum, so KICKS fills; without the minimum the
    prune leaves one (what used to empty a small library's categories)."""
    rows, E, id2row = _kicks(6, ["Acme"])
    rec, _fm, st = curate_gate._select_records(rows, CATEGORIES["KICKS"], E, id2row, category="KICKS", floor=6)
    assert len(rec) == 6 and st["vendor_capped"] == 0 and st["near_dup"] == 0
    rec, _fm, st = curate_gate._select_records(rows, CATEGORIES["KICKS"], E, id2row, category="KICKS")
    assert len(rec) == 1 and st["near_dup"] == 5


def test_the_minimum_brings_back_the_least_similar_first():
    rec = [dict(id=i, row=i, qual=1.0 - 0.01 * i) for i in range(4)]
    E = np.array([[1, 0, 0], [1, .02, 0], [1, 0, .15], [1, .05, 0]], dtype="float32")
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    partners = {}
    out, pruned = copies._prune_near_dups(rec, E, 0.95, keep=2, partners=partners)
    # every one is a near-duplicate of id 0; id 2 is the least like it, so it comes back
    assert [r["id"] for r in out] == [0, 2] and pruned == 2 and partners == {1: 0, 3: 0}
    out0, pruned0 = copies._prune_near_dups(rec, E, 0.95)
    assert [r["id"] for r in out0] == [0] and pruned0 == 3


def test_the_minimum_changes_nothing_in_a_pool_that_stays_above_it():
    """The gate: with three or more vendors and a pool still at or above the minimum after the
    caps (every category of a build that fills), floor changes nothing."""
    rng = np.random.default_rng(3)
    for n, vendors in ((40, ["A", "B", "C"]), (60, ["A", "A", "A", "B", "C", "D"]), (25, list("ABCDE"))):
        rows, _E, id2row = _kicks(n, vendors)
        E = rng.standard_normal((n, 16)).astype("float32")
        E[: n // 3] = E[0] + 0.01 * rng.standard_normal((n // 3, 16)).astype("float32")   # a dup cluster
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        why = {}
        a = curate_gate._select_records(rows, CATEGORIES["KICKS"], E, id2row, category="KICKS", why=why)
        b = curate_gate._select_records(rows, CATEGORIES["KICKS"], E, id2row, category="KICKS", floor=6)
        assert len(a[0]) >= 6 and [r["id"] for r in a[0]] == [r["id"] for r in b[0]] and a[2] == b[2]
        # and what each step left out is recorded by id, for fourier why
        assert set(why.get("near_dup", {})) | set(why.get("vendor_capped", {})) == \
            {r.id for r in rows} - {r["id"] for r in a[0]}


def test_too_few_names_the_filters():
    doc = curate_category.left_out_doc("KICKS", "too_few", 1, 6, dict(total=6, near_dup=5, vendor_capped=0, twins=0), {})
    assert curate_category.too_few_line(doc) == "6 found; 5 near-duplicates, 0 over the per-vendor share; need 6"
    doc = curate_category.left_out_doc("TOMS", "too_few", 0, 6, dict(total=0), {})
    assert curate_category.too_few_line(doc) == "none found; need 6"


def _loops(names, monkeypatch, scores=None, **kw):
    """DRUMLOOPS candidates (drum-tagged, 124 BPM by name, percussive) with stand-in CLAP
    vectors: a name with a break word passes the gate; the others sit far from the prompts
    (their `scores` order them)."""
    from fourier.demo import fake_embed_text, unit
    monkeypatch.setattr(prompts, "embed_text", fake_embed_text)
    rows, vecs = [], []
    for i, name in enumerate(names):
        rel = f"{'AB'[i % 2]}/Loops/{name} 124bpm.wav"
        fields = dict(id=i + 1, filename=f"{name} 124bpm.wav", rel_path=rel, path=f"/l/{rel}",
                      duration_s=7.74, harmonicity=0.3, ableton_tags=["Drum Loop"], n_events=1,
                      onset_rate_hz=4.1, bpm=None, file_hash=f"h{i}")
        rows.append(_row(**{**fields, **kw.get(name, {})}))
        v = fake_embed_text(rel) if "Break" in name else unit("file", rel)
        if scores and name in scores:      # a little of the prompts: a better score
            v = v + scores[name] * fake_embed_text("funk drum break")
        vecs.append(v / np.linalg.norm(v))
    return rows, np.array(vecs, dtype="float32"), {i + 1: i for i in range(len(names))}


def test_the_clap_gate_floor_readmits_the_best_scoring_loops(monkeypatch):
    """A category the CLAP gate alone would leave below its minimum takes back its best-
    scoring gated loops, up to the minimum and no more; each one's scores are recorded."""
    names = ["Break 1", "Break 2", "Floor 1", "Floor 2", "Floor 3", "Floor 4", "Floor 5"]
    rows, E, id2row = _loops(names, monkeypatch, scores={"Floor 2": 0.3, "Floor 4": 0.2,
                                                          "Floor 5": 0.1, "Floor 3": 0.05})
    cfg = CATEGORIES["DRUMLOOPS"]
    why, gate = {}, {}
    rec, _fm, st = curate_gate._select_records(rows, cfg, E, id2row, category="DRUMLOOPS", floor=6,
                                     why=why, gate=gate)
    got = {r["path"].rsplit("/", 1)[-1].split(" 124")[0] for r in rec}
    assert got == {"Break 1", "Break 2", "Floor 2", "Floor 4", "Floor 5", "Floor 3"}, got
    assert st["clap_readmitted"] == 4 and st["gated_out"] == 1
    assert set(why["gated_out"]) == {3}                         # Floor 1: still out, with its scores
    assert all(len(gate[i]) == 2 for i in (1, 2, 3)) and all(gate[i][2] == 1 for i in (4, 5, 6, 7))
    assert gate[1][0] >= 0.30 > gate[3][0]


def test_the_clap_gate_floor_changes_nothing_above_the_minimum(monkeypatch):
    """The gate: a category with enough loops past the CLAP gate (every category of a build
    that fills), and a loop out for another reason (too tonal) as well."""
    cfg = CATEGORIES["DRUMLOOPS"]
    names = [f"Break {i}" for i in range(7)] + ["Floor 1", "Floor 2"]
    rows, E, id2row = _loops(names, monkeypatch)
    a = curate_gate._select_records(rows, cfg, E, id2row, category="DRUMLOOPS", floor=6)
    b = curate_gate._select_records(rows, cfg, E, id2row, category="DRUMLOOPS")
    assert [r["id"] for r in a[0]] == [r["id"] for r in b[0]] and len(a[0]) == 7
    assert a[2] == b[2] and "clap_readmitted" not in a[2]
    rows, E, id2row = _loops(["Break 1", "Floor 1", "Floor 2"], monkeypatch,
                             scores={"Floor 1": 0.2, "Floor 2": 0.2}, **{"Floor 2": dict(harmonicity=0.9)})
    rec, _fm, st = curate_gate._select_records(rows, cfg, E, id2row, category="DRUMLOOPS", floor=6)
    assert len(rec) == 2 and st["clap_readmitted"] == 1        # the tonal one stays out (two gates)


def test_a_loop_you_agreed_to_keep_needs_no_clap_score(monkeypatch):
    """CLAP's score can't refuse one at its home; another rule, another home or a 2 still does."""
    from fourier.packs import ratings, why_log
    rows, E, id2row = _loops(["Break 1", "Zorbl 1", "Zorbl 2", "Zorbl 3", "Zorbl 4", "Zorbl 5"], monkeypatch,
                             scores={"Zorbl 2": 0.1}, **{"Zorbl 2": dict(harmonicity=0.9)})
    paths = [r.path for r in rows]
    monkeypatch.setattr(ratings, "agreed", lambda s=None: set(paths[1:5]))
    monkeypatch.setattr(ratings, "leans", lambda s=None: {paths[3]: -1})
    why, gate = {}, {}
    homes = {i: "DRUMLOOPS" for i in range(1, 7)}

    def got(homes, floor=0):
        return {r["path"].rsplit("/", 1)[-1].split(" 124")[0] for r in curate_gate._select_records(
            rows, CATEGORIES["DRUMLOOPS"], E, id2row, homes=homes, support={}, category="DRUMLOOPS", why=why, gate=gate, floor=floor)[0]}
    assert got(homes) == {"Break 1", "Zorbl 1", "Zorbl 4"}
    assert set(why["gated_out"]) == {4, 6} and set(why["too_harmonic"]) == {3}
    assert why_log.gate_result({"gate": {str(i): g for i, g in gate.items()}, "gate_min": 0.3}, 2).endswith("but you agreed to keep it or said it's filed right)")
    assert "Zorbl 3" not in got(homes, floor=6)                      # (nor does the floor bring in a new one rated 2)
    assert "Zorbl 2" not in got(homes, floor=6)                      # (two checks refused it: the floor takes back one's)
    assert got({**homes, 2: "HATS"}) == {"Break 1", "Zorbl 4"}


def test_the_floor_never_readmits_what_sounds_like_the_anti_prompts(monkeypatch):
    """A gated loop scoring below 0, or no more for the category's prompts than for its
    anti-prompts, never comes back, whatever the minimum (a drum loop's score for PHRASES)."""
    from fourier.demo import fake_embed_text
    cfg = CATEGORIES["DRUMLOOPS"]
    rows, E, id2row = _loops(["Break 1", "Floor 1", "Floor 2", "Floor 3"], monkeypatch,
                             scores={"Floor 3": 0.2})
    anti = np.mean([fake_embed_text(p) for p in cfg["anti"]], axis=0)
    E[1] = anti / np.linalg.norm(anti)                         # Floor 1: like the anti-prompts
    E[2] = -E[0]                                               # Floor 2: a score below 0
    why, gate = {}, {}
    rec, _fm, st = curate_gate._select_records(rows, cfg, E, id2row, category="DRUMLOOPS", floor=6,
                                     why=why, gate=gate)
    assert {r["id"] for r in rec} == {1, 4} and st["clap_readmitted"] == 1
    assert gate[2][0] <= gate[2][1] and gate[3][0] < 0 and set(why["gated_out"]) == {2, 3}
    assert not curate_gate._clap_sane(-0.09, -0.2) and not curate_gate._clap_sane(0.25, 0.3) and curate_gate._clap_sane(0.25, 0.1)


def test_the_floor_readmits_loops_only_their_harmonicity_keeps_out(monkeypatch):
    """A category its harmonicity gate would leave below its minimum takes back the loops that
    passed the CLAP gate and fail only that one, best CLAP margin first, up to the minimum;
    the build records the gate, each file's value and the threshold, and what came back."""
    from fourier.packs import why_log
    cfg = CATEGORIES["DRUMLOOPS"]
    names = [f"Break {i}" for i in range(1, 9)]
    tonal = {f"Break {i}": dict(harmonicity=0.7 + 0.01 * i) for i in range(2, 9)}
    rows, E, id2row = _loops(names, monkeypatch, **tonal)
    why, gate = {}, {}
    rec, _fm, st = curate_gate._select_records(rows, cfg, E, id2row, category="DRUMLOOPS", floor=6,
                                     why=why, gate=gate)
    assert len(rec) == 6 and st["too_harmonic"] == 2 and st["too_harmonic_readmitted"] == 5
    assert st["gated_out"] == 0 and "clap_readmitted" not in st
    out = why["too_harmonic"]
    assert len(out) == 2 and all(v[1] == cfg["har_max"] and v[0] > cfg["har_max"] for v in out.values())
    back = why[why_log.READMITTED]
    assert len(back) == 5 and all(v[0] == "too_harmonic" for v in back.values())
    doc = curate_category.left_out_doc("DRUMLOOPS", "built", len(rec), 6, st, why)
    assert set(doc["readmitted"]) == {str(i) for i in back} and why_log.READMITTED not in doc["out"]
    sid = next(iter(back))
    assert why_log.readmitted_result(doc, sid).startswith(
        "readmitted past DRUMLOOPS's harmonicity gate (harmonicity 0.7")
    left = next(iter(out))
    assert why_log.describe("too_harmonic", out[left], doc) == (
        f"failed DRUMLOOPS's harmonicity gate (harmonicity {out[left][0]:.2f} > 0.68: too tonal)")
    # above the minimum: as before
    a = curate_gate._select_records(rows, cfg, E, id2row, category="DRUMLOOPS", floor=1)
    b = curate_gate._select_records(rows, cfg, E, id2row, category="DRUMLOOPS")
    assert [r["id"] for r in a[0]] == [r["id"] for r in b[0]] == [1] and a[2] == b[2]


def test_too_few_counts_each_gate_apart():
    """A category left empty says how many each gate took: the CLAP gate and the harmonicity
    gate are counted apart."""
    doc = dict(category="DRUMLOOPS", found=5, need=6,
               counts=dict(total=5, gated_out=2, too_harmonic=3))
    line = curate_category.too_few_line(doc)
    assert "2 failed the category's CLAP gate" in line and "3 too harmonic for DRUMLOOPS" in line


def _phrase_row(rel, **kw):
    fields = dict(rel_path=rel, path=f"/l/{rel}", filename=rel.rsplit("/", 1)[-1], duration_s=8.0,
                  classes=["Loop"], categories=[], ableton_tags=[], bpm=None, tempo_bpm=None,
                  harmonicity=0.8, onset_rate_hz=4.0)
    fields.update(kw)
    return _row(**fields)


def test_the_phrase_rule_reads_the_producers_marks():
    """A producer-marked loop at whole bars is a phrase, whatever its pack's name or its audio
    (Sononym's categories and Live's tags speak for drums). A riff whose tempo only its pack's
    folder states isn't marked; a "Lines" folder marks its loops."""
    for rel, kw in (("Vendor C/Drum Hits/Loops/WAV/House 120 Loop 01.wav", {}),
                    ("Vendor C/Grooves/Loops/Shuffle 120 01.wav", dict(harmonicity=0.3)),
                    ("Vendor C/Synth Loops/Loops/Lead 120 01.wav", {}),
                    ("Vendor C/Bass Loops/Bassline 01 120bpm.wav", dict(harmonicity=0.3))):
        assert homes._is_phrase(_phrase_row(rel, **kw)), rel
    assert not homes._is_phrase(_phrase_row("Acme Qzv 130bpm/Synth Q1/Qzv Riff C-02.wav", duration_s=16 * 60 / 130))
    line = _phrase_row("Acme Qzv 125bpm/Bass/Bass Lines/Qzv Line A-04.wav", duration_s=4 * 240 / 125)
    assert homes._is_phrase(line)


def test_a_note_cut_to_whole_bars_keeps_its_tuning(monkeypatch):
    """A single note bounced at exactly 8 beats of its pack's tempo is no grid-cut riff to the
    path rules under a one-shot folder ("Pack 124bpm/One Shots/Synths"), its audio label
    stays a one-shot, and it is retuned by its pYIN pitch like any note."""
    monkeypatch.setattr(notes, "_detect_pitch", lambda q: 64.0)
    dur = 8 * 60 / 124
    for rel in ("Acme House 124bpm/One Shots/Synths/Qzv Synth 03.wav",
                "Acme House 124bpm/Oneshots/Qzv Synth 03.wav",
                "Acme House 124bpm/Hits/Synth/Qzv Synth 03.wav",
                "Acme House 124bpm/Synth Shots/Qzv Synth 03.wav"):
        assert not SH.on_path_grid(rel, dur), rel
    # the audio guessed a loop: the sound its folder names holds, as off the grid
    assert SH.audio_label("Acme House 124bpm/One Shots/Synths/Qzv Synth 03.wav", dur, 1, 5.3) == "class.oneshot"
    held = "Acme House 124bpm/Synths/Qzv Synth 01.wav"                              # no one-shot folder
    assert SH.on_path_grid(held, dur)
    rec = [dict(path=f"/l/{held}", tune=None, retune=None, root_src=None, name_pc=None)]
    assert notes._fill_roots("SYNTH", [0], rec) == 1 and rec[0]["retune"] == -4.0
    # a "Line" folder isn't a loop folder; "Lines" and "Bass Line" are
    assert not curate_config.PHRASE_LOOP_DIR_RE.search("Qzv Line 9") and not curate_config.PHRASE_LOOP_DIR_RE.search("Thin Line Qzv")
    assert curate_config.PHRASE_LOOP_DIR_RE.search("Lines") and curate_config.PHRASE_LOOP_DIR_RE.search("Bass Line")


def test_drum_loops_need_a_drum_tag(monkeypatch):
    """DRUMLOOPS' drum-tag requirement: a loop whose pack's name says drums but that carries
    no drum tag (Live's, or the words standing in for it) is no drum loop."""
    from fourier.demo import fake_embed_text
    monkeypatch.setattr(prompts, "embed_text", fake_embed_text)
    cfg = CATEGORIES["DRUMLOOPS"]
    rel = "Vendor C/Drum Hits/Loops/WAV/House 120 Loop 01.wav"
    r = _phrase_row(rel, id=1, duration_s=8.0, harmonicity=0.3, file_hash="h1",
                    categories=["Drum Loops"])           # (a classifier label: no phrase)
    E = (fake_embed_text("funk drum break amen break")[None, :]).astype("float32")
    E /= np.linalg.norm(E)
    rec, _fm, st = curate_gate._select_records([r], cfg, E, {1: 0}, category="DRUMLOOPS")
    assert not rec and st["nondrum_gated"] == 1


def test_near_duplicate_partner_is_the_kept_file_it_repeats():
    """The prune names, for each file it drops, the kept file it repeats (the most similar
    one kept before it), never itself or another dropped file; the floor's readmissions have
    none."""
    E = np.array([[1, 0, 0], [0.999, 0.045, 0], [0, 1, 0], [0.02, 0.9998, 0], [0, 0, 1]], dtype="float32")
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    rec = [dict(id=i + 1, row=i, qual=q, incumbent=False) for i, q in enumerate((0.9, 0.5, 0.4, 0.8, 0.7))]
    partners = {}
    kept, pruned = copies._prune_near_dups(rec, E, 0.985, partners=partners)
    assert [d["id"] for d in kept] == [1, 4, 5] and pruned == 2
    assert partners == {2: 1, 3: 4}
    partners = {}
    kept, _ = copies._prune_near_dups(rec, E, 0.985, keep=4, partners=partners)
    assert len(kept) == 4 and set(partners) | {d["id"] for d in kept} == {1, 2, 3, 4, 5}
    assert all(p in {d["id"] for d in kept} and p != s for s, p in partners.items())


def test_instrument_categories_drop_only_copies():
    """PIANO and ACOUSTIC skip the near-duplicate prune (a multisample's notes sit above
    NEAR_DUP_COS) but drop one recording shipped under two names: CLAP over INSTRUMENT_COPY_COS
    passes the notes too, and the audio (here a stand-in: 3 is 0's recording) decides. A copy
    never comes back to fill a minimum."""
    rec = [dict(id=i, row=i, qual=1.0) for i in range(4)]
    E = np.array([[1, 0, 0], [1, .12, 0], [1, 0, .12], [1, .001, 0]], dtype="float32")
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    assert float(E[0] @ E[1]) > curate_gate.NEAR_DUP_COS > float(E[0] @ E[1]) - 0.02    # notes: ~0.993
    assert float(E[0] @ E[1]) > curate_gate.INSTRUMENT_COPY_COS                          # the prefilter passes them
    partners = {}
    out, pruned = copies._prune_near_dups(rec, E, curate_gate.INSTRUMENT_COPY_COS, keep=0, partners=partners,
                                     apart=lambda a, b: {a["id"], b["id"]} != {0, 3})
    assert [r["id"] for r in out] == [0, 1, 2] and pruned == 1 and partners == {3: 0}


@pytest.mark.parametrize("category", ["PIANO", "ACOUSTIC"])
def test_the_instrument_path_runs_the_copy_prune(category, monkeypatch):
    calls = []
    real = copies._prune_near_dups

    def spy(rec, emb_n, thr, keep=0, partners=None, apart=None):
        calls.append((thr, keep))
        return real(rec, emb_n, thr, keep=keep, partners=partners, apart=apart)
    monkeypatch.setattr(curate_gate, "_prune_near_dups", spy)
    rows, E, id2row = _kicks(3, ["Acme"])
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.ones(E.shape[1], dtype="float32"))   # no CLAP model
    curate_gate._select_records(rows, CATEGORIES[category], E, id2row, category=category, floor=6)
    assert (curate_gate.INSTRUMENT_COPY_COS, 0) in calls
    assert all(thr != curate_gate.NEAR_DUP_COS for thr, _ in calls)


def test_a_long_sustained_note_is_cut_to_the_instrument_cap(monkeypatch):
    """A single piano note ringing past PIANO's length cap (30 s) stays a candidate and the
    export cuts it to the cap with a fade; a long file of many onsets (a run of notes) is left
    out, as before. Onsets count over the seconds the analysis read."""
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.ones(4, dtype="float32"))     # no CLAP model
    note = dict(classes=["OneShot"], categories=[], canonical=["class.oneshot", "keys"],
                ableton_tags=["Piano"], chroma_concentration=3.0, harmonicity=0.9)
    rows = [_row(id=1, filename="Qzv Piano C2.wav", rel_path="Acme/Qzv Piano C2.wav",
                 path="/l/Acme/Qzv Piano C2.wav", duration_s=48.0, n_events=1, onset_rate_hz=1 / 30, **note),
            _row(id=2, filename="Qzv Piano Run.wav", rel_path="Acme/Qzv Piano Run.wav",
                 path="/l/Acme/Qzv Piano Run.wav", duration_s=48.0, n_events=1, onset_rate_hz=0.5, **note)]
    why = {}
    E = np.eye(4, dtype="float32")
    curate_gate._select_records(rows, CATEGORIES["PIANO"], E, {1: 0, 2: 1}, category="PIANO", why=why)
    assert 1 not in why.get("too_long", {}) and 1 not in why.get("many_onsets", {}), why
    assert 2 in {**why.get("too_long", {}), **why.get("many_onsets", {})}, why
    sr = 8000
    y = np.sin(np.arange(sr * 40) * 0.05) * 0.5
    out = audio._process_audio(y, sr, "instrument", False, False, "peak", dur_cap=30.0)
    assert len(out) <= 30 * sr and abs(out[-1]) < 1e-3


def _groove(path, hits, gain=0.5, bpm=130, sr=22050, lead=0.0):
    """One bar of the same noise bursts (one kit) on the given 16th notes, after `lead`
    seconds of silence."""
    import soundfile as sf
    six = 15.0 / bpm
    n = int(round(16 * six * sr))
    rng = np.random.default_rng(0)
    burst = rng.standard_normal(int(0.06 * sr)) * np.exp(-np.arange(int(0.06 * sr)) / (0.01 * sr))
    y = np.zeros(n)
    for k in hits:
        i = int(round((k * six + lead) * sr))
        if i >= n:
            continue
        m = min(len(burst), n - i)
        y[i:i + m] += burst[:m]
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), (gain * y / np.abs(y).max()).astype("float32"), sr, subtype="PCM_16")
    return str(path)


def test_near_duplicate_loops_must_play_the_same_groove(tmp_path):
    """Two loops of one kit that CLAP hears as near-identical but whose onsets follow other
    patterns are both kept; the same pattern at another level is still a duplicate."""
    a = _groove(tmp_path / "Acme" / "Qzv Break 01.wav", [0, 4, 6, 10, 12])
    b = _groove(tmp_path / "Acme" / "Qzv Break 02.wav", [0, 3, 8, 9, 14])
    c = _groove(tmp_path / "Acme" / "Qzv Break 01 Quiet.wav", [0, 4, 6, 10, 12], gain=0.2)
    rec = [dict(id=i, row=0, qual=1.0 - i / 10, path=p, bpm=130.0) for i, p in enumerate((a, b, c))]
    E = np.ones((1, 4), dtype="float32") / 2.0                       # one embedding for all three
    assert copies._grooves_apart(rec[0], rec[1]) and not copies._grooves_apart(rec[0], rec[2])
    # the same pattern cut at another start (lead silence) is the same groove; one pushed a
    # 16th later is another
    for lead in (0.012, 0.023, 0.05):
        d = _groove(tmp_path / "Acme" / f"Qzv Break 01 Wet {lead}.wav", [0, 4, 6, 10, 12], gain=0.3, lead=lead)
        assert not copies._grooves_apart(rec[0], dict(path=d)), lead
    pushed = _groove(tmp_path / "Acme" / "Qzv Break 01 Pushed.wav", [1, 5, 7, 11, 13])
    assert copies._grooves_apart(rec[0], dict(path=pushed))
    kept, pruned = copies._prune_near_dups(rec, E, 0.99, apart=copies._grooves_apart)
    assert [r["id"] for r in kept] == [0, 1] and pruned == 1


def test_near_duplicate_loops_at_different_tempos_both_stay():
    import numpy as np
    emb = np.array([[1.0, 0.0], [1.0, 0.001]])
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    rec = [dict(id=1, row=0, qual=1.0, bpm=120.0), dict(id=2, row=1, qual=0.5, bpm=124.0)]
    assert copies._prune_near_dups(rec, emb, 0.99)[1] == 1                       # as before
    assert copies._prune_near_dups(rec, emb, 0.99, apart=copies._tempo_apart)[1] == 0
    rec[1]["bpm"] = 121.0                                                   # one tempo folder
    assert copies._prune_near_dups(rec, emb, 0.99, apart=copies._tempo_apart)[1] == 1


def test_a_favored_pack_is_favored_in_the_melodic_categories_only(monkeypatch):
    from fourier.packs.curate import gate
    monkeypatch.setattr(gate, "FAVORED_SOURCES", re.compile("acme", re.I))
    r = _row(id=1, filename="Qzv 881.wav", rel_path="Acme/Qzv/Qzv 881.wav", path="/l/Acme/Qzv/Qzv 881.wav")
    fav = {c: gate._mkrec(r, "Qzv", r.rel_path, c, None, {1: 0})["fav"] for c in ("SYNTH", "PADS", "PHRASES", "PIANO", "KICKS", "PERC", "DRUMLOOPS", "FX")}
    assert fav == dict(SYNTH=1, PADS=1, PHRASES=1, PIANO=1, KICKS=0, PERC=0, DRUMLOOPS=0, FX=0)
