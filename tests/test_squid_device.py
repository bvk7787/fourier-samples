"""The squid_salmple device: its profile, the Pool render, the template banks, and a sync that
touches only Fourier's folders on the stick."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner

from fourier.devices import squid_facts as SF
from fourier.devices import squid_meta as SM
from fourier.devices.loader import DeviceLoader
from fourier.packs import render as R
from fourier.packs import squid as Q

SR = 44100


def _dev(curated: bool = False):
    """The package's squid_salmple profile; its Pool holds every category, every file, unless
    curated (the profile's paths.pool_categories and pool_family_max), so these tests see each category's Pool files."""
    d = DeviceLoader(user_dirs=[]).load("squid_salmple")
    if not curated:
        d.pool_categories = d.pool_family_max = None
    return d


def _write(path: Path, seconds: float, bpm: float | None = None, stereo=False, note=220.0):
    """A tone, with a click on every beat when bpm is given."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(seconds * SR))
    t = np.arange(n) / SR
    y = 0.3 * np.sin(2 * np.pi * note * t) * np.exp(-3 * (t % 1.0))
    if bpm:
        beat = 60.0 / bpm
        for k in range(int(seconds / beat) + 1):
            i = int(round(k * beat * SR))
            y[i:i + 200] += 0.5
    y = np.clip(y, -0.95, 0.95).astype("float32")
    sf.write(str(path), np.stack([y, -y if stereo == "inverted" else y], 1) if stereo else y,
             SR, subtype="PCM_24")
    return hashlib.md5(path.read_bytes()).hexdigest()


def _master(root: Path) -> Path:
    """A small master with the fields a build writes: breaks at two tempos in one folder (one
    over 11 s, one a little long for its beats) and a pair at 174 (one filed at twice its
    detected tempo), a long phrase and pad, an FX and two VOX files, two kits whose kicks and
    hats have siblings, untuned STABS (a build retunes only those whose root it knows), SYNTH
    and PIANO one-shots with the retune, root_src and root_midi a build records."""
    cats: dict = {}

    def add(cat, fam, name, seconds, **e):
        rel = f"{fam}/{name}.wav"
        md5 = _write(root / cat / rel, seconds, e.get("bpm"), e.pop("stereo", False))
        cats.setdefault(cat, {"entries": []})["entries"].append(
            dict(family=fam, out=rel, src=f"Acme/{cat}/{name}.wav", out_md5=md5,
                 labels=["class.loop" if e.get("loop_row") else "class.oneshot"], **e))

    loop = dict(bpm_src="name", loop_row=True)
    for i in range(1, 6):                       # 120 BPM, 2 bars (4 s); Break_05 is 16 bars
        add("DRUMLOOPS", "120-125bpm", f"Break_{i:02d}", 32.0 if i == 5 else 4.0, bpm=120.0,
            bpm_fold=120.0, bpm_bars=120.0, bars=16.0 if i == 5 else 2.0, **loop)
    add("DRUMLOOPS", "120-125bpm", "Break_06", 60 / 124 * 8, bpm=124.0, bpm_fold=124.0,
        bpm_bars=124.0, bars=2.0, **loop)
    add("DRUMLOOPS", "120-125bpm", "Break_07", 8.1, bpm=120.0, bpm_fold=120.0, bpm_bars=120.0,
        bars=4.0, **loop)                       # as long as Break_05's Pool file: they pair
    add("DRUMLOOPS", "170-175bpm", "Amen_Zorbl", 60 / 87 * 4 * 6, bpm=87.0, bpm_fold=174.0,
        bpm_bars=174.0, bars=12.0, **loop)       # read at half time, filed at 174: 24 s
    add("DRUMLOOPS", "170-175bpm", "Amen_Qzv", 60 / 174 * 16, bpm=174.0, bpm_fold=174.0,
        bpm_bars=174.0, bars=4.0, **loop)       # as long as Amen_Zorbl's Pool file
    add("PHRASES", "bass-170", "Qzv_Line_C", 60 / 174 * 4 * 9, bpm=174.0, bpm_fold=174.0,
        bpm_src="name", loop_row=True)
    add("PADS", "air", "Long_Pad", 14.0, stereo=True)
    add("PADS", "air", "Wide_Pad", 2.0, stereo="inverted")
    add("FX", "risers", "Riser_Qzv", 1.0)
    for n in ("Shout_A", "Shout_B"):
        add("VOX", "shouts", n, 0.4)
    for cat, fam, names in (("KICKS", "kicks", ("Kick_A", "Kick_B", "Kick_C", "Kick_D")),
                            ("SNARES", "snares", ("Snare_A",)), ("CLAPS", "claps", ("Clap_B",)),
                            ("HATS", "hats", ("Hat_A", "Hat_B", "Hat_C"))):
        for n in names:
            add(cat, fam, n, 0.3, **({"band": "open"} if n == "Hat_B" else {}))
    for n in ("Stab_Dark_1", "Stab_Dark_2"):
        add("STABS", "stab", n, 0.5)
    for i, n in enumerate(("Lead_1", "Lead_2", "Lead_3", "Lead_4")):
        add("SYNTH", "lead", n, 0.5, retune=float(i - 1), root_src="detect", root_midi=61.0 - i)
    add("PIANO", "keys", "Keys_Chord_1", 0.5, retune=0.0, root_src="detect", root_midi=60.0)
    kits = []
    for kit, parts in (("kit-acme-a", (("KICKS", "kicks/Kick_A.wav"), ("SNARES", "snares/Snare_A.wav"),
                                       ("HATS", "hats/Hat_A.wav"))),
                       ("kit-acme-b", (("KICKS", "kicks/Kick_B.wav"), ("CLAPS", "claps/Clap_B.wav"),
                                       ("HATS", "hats/Hat_B.wav")))):
        for cat, out in parts:
            name = out.split("/")[1]
            p = root / "KITS" / kit / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes((root / cat / out).read_bytes())
            kits.append(dict(family=kit, out=f"{kit}/{name}", src=f"Acme/{cat}/{name}",
                             out_md5=hashlib.md5(p.read_bytes()).hexdigest(), came_from=f"{cat}/{out}"))
    p = root / "SLICE" / "120-125bpm" / "Break_01.wav"
    p.parent.mkdir(parents=True)
    p.write_bytes((root / "DRUMLOOPS" / "120-125bpm" / "Break_01.wav").read_bytes())
    slices = [dict(family="120-125bpm", out="120-125bpm/Break_01.wav", src="Acme/DRUMLOOPS/Break_01.wav",
                   out_md5=hashlib.md5(p.read_bytes()).hexdigest(), came_from="DRUMLOOPS/120-125bpm/Break_01.wav")]
    for c in cats.values():
        c["files"] = len(c["entries"])
    (root / "manifest.json").write_text(json.dumps(dict(
        fourier_manifest=2, generated="2026-12-01T00:00:00Z", categories=cats,
        sets={"KITS": {"entries": kits}, "SLICE": {"entries": slices}})))
    return root


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    """The master and its squid_salmple render (no lock: a master render)."""
    tmp = tmp_path_factory.mktemp("squid")
    master = _master(tmp / "master")
    lines: list[str] = []
    r = R.render_master_to_device(master, _dev(), tmp / "out", log=lines.append)
    return master, tmp / "out", r, lines


# --- the profile ------------------------------------------------------------------------------

def test_the_profile_loads():
    d = _dev()
    assert (d.load, d.sample_refs, d.locks) == ("card-sync", "copies", False)
    assert (d.sample_rate, d.bit_depth, d.mono, d.max_duration_s, d.cue_sets) == (44100, 16, True, 11, 64)
    assert d.card_dir == "/ALM022" and d.roots == ["Pool/Fourier"] and d.bank_sets
    assert d.max_slices is None and d.max_name_length is None and d.max_path_length is None


def test_the_squid_sizes_nothing_in_the_master():
    """Its 64 cue sets don't reach the SLICE grid and it sets no name or path limit, so a
    config with it in `devices` builds the picks it builds without it."""
    from fourier import knobs, layers
    known = layers.defaults()
    assert knobs.devices(["squid_salmple"], known) == {}
    assert knobs.devices(["m8_tracker", "squid_salmple"], known) == knobs.devices(["m8_tracker"], known)


# --- the Pool ---------------------------------------------------------------------------------

def _pool(out, rel):
    return out / "Pool" / "Fourier" / rel


def test_the_pool_is_mono_16_bit_44k_and_never_over_11_s(rendered):
    _m, out, r, _lines = rendered
    pool = sorted((out / "Pool" / "Fourier").rglob("*.wav"))
    assert r["failed"] == 0 and len(pool) == r["files"] == 38
    for p in pool:
        i = sf.info(str(p))
        assert (i.samplerate, i.channels, i.subtype) == (44100, 1, "PCM_16"), p
        assert i.frames <= 11 * SR, p
    assert {p.relative_to(out).parts[2] for p in pool} >= {"08_DRUMLOOPS", "00_KITS", "00_SLICE"}


def test_a_long_loop_keeps_its_most_whole_bars(rendered):
    _m, out, _r, _lines = rendered
    brk = sf.read(str(_pool(out, "08_DRUMLOOPS/120-125bpm/break_05.wav")))[0]
    assert len(brk) == 4 * 2 * SR                     # 5 bars of 2 s fit in 11 s: it keeps 4
    assert np.max(np.abs(brk[-3:])) < 0.01            # faded, no click
    line = sf.read(str(next(out.rglob("qzv_line_c.wav"))))[0]
    assert len(line) == int(4 * 4 * 60 / 174 * SR)   # 7 bars at 174 fit, of 9: it keeps 4
    pad = sf.info(str(next(out.rglob("long_pad.wav"))))
    assert pad.frames == 11 * SR                      # a one-shot: cut at 11 s


def test_a_half_time_loop_is_cut_in_whole_bars_at_both_tempos(rendered):
    """Read at 87 and filed at 174: 31 beats at 174 fit in 11 s, 24 (6 bars at 174, 3 at 87)
    is the most that's whole bars at both, and a power of two of those keeps 16 (4 bars at
    174, 2 at 87)."""
    _m, out, _r, _lines = rendered
    y = sf.read(str(_pool(out, "08_DRUMLOOPS/170-175bpm/amen_zorbl.wav")))[0]
    assert len(y) == int(16 * 60 / 174 * SR)


def test_breaks_carry_cue_markers_on_their_true_8th_note_grid(rendered):
    """An 8th is 30 / tempo seconds from the loop's start, whatever the file's length: Break_07
    runs 0.1 s past its 16 beats. The first marker is at sample 0, which the Squid makes a cue
    set (manual p.14), so no audio comes before the first set. (A marker a beat was too coarse
    for jungle edits.)"""
    _m, out, _r, _lines = rendered
    for rel, bpm, beats in (("08_DRUMLOOPS/120-125bpm/break_01.wav", 120, 8),
                            ("08_DRUMLOOPS/120-125bpm/break_07.wav", 120, 16),
                            ("08_DRUMLOOPS/120-125bpm/break_05.wav", 120, 16),
                            ("08_DRUMLOOPS/170-175bpm/amen_zorbl.wav", 174, 16),
                            ("08_DRUMLOOPS/170-175bpm/amen_qzv.wav", 174, 16),
                            ("00_SLICE/120-125bpm/break_01.wav", 120, 8)):
        marks = SM.wav_markers(_pool(out, rel))
        assert list(marks) == [round(k * 30 / bpm * SR) for k in range(0, 2 * beats)], rel
    assert SM.wav_markers(next(out.rglob("qzv_line_c.wav"))) == ()     # a phrase isn't a break
    assert SM.wav_markers(next(out.rglob("kick_a.wav"))) == ()


def test_past_the_cue_set_limit_every_second_8th(tmp_path):
    p = tmp_path / "b.wav"
    _write(p, 8.0, 120.0)
    d = _dev()
    d.cue_sets = 9                    # 32 8ths: 8 two-beat sets and a bank's whole-loop set
    plan = R.loop_plan(d, "DRUMLOOPS", {"bpm": 120.0}, p)
    assert "cut_frames" not in plan and plan["markers"] == [k * SR for k in range(0, 8)]
    d.cue_sets = 8                    # every 5th 8th
    assert R.loop_plan(d, "DRUMLOOPS", {"bpm": 120.0}, p)["markers"] == [
        round(k * 1.25 * SR) for k in range(0, 7)]
    d.cue_sets = 64
    assert len(R.loop_plan(d, "DRUMLOOPS", {"bpm": 120.0}, p)["markers"]) == 32
    assert R.loop_plan(d, "KICKS", {"bpm": 120.0}, p) == {}


def test_a_phase_inverted_pad_keeps_a_channel(rendered):
    _m, out, _r, _lines = rendered
    y = sf.read(str(next(out.rglob("wide_pad.wav"))))[0]
    assert np.max(np.abs(y)) > 0.2                    # the fold kept a channel, L+R cancels


def test_names_alike_in_8_characters_are_warned_for_files_and_folders(rendered):
    _m, _out, _r, lines = rendered
    said = [x.strip() for x in lines if "look alike in the 8 characters" in x]
    assert said[0] == ("WARN 2 folders hold names that look alike in the 8 characters the device "
                       "shows (e.g. Pool/Fourier/00_KITS: kit-acme-a, kit-acme-b)")
    assert len(said) == 1 and Q.alike(["Break_100.wav", "Break_101.wav", "Kick.wav"], 8) == [
        ["Break_100.wav", "Break_101.wav"]]
    assert Q.alike_note(["a/punchy/x.wav", "a/punchy-2/y.wav"], 8, "folder") is None
    assert "(e.g. a: punchy-folder, punchy-folder-2)" in Q.alike_note(
        ["a/punchy-folder/x.wav", "a/punchy-folder-2/y.wav"], 8, "folder")


# --- the banks --------------------------------------------------------------------------------

def _bank(out, folder, n):
    b = out / folder / f"Bank {n}"
    return {int(c.name): next(c.iterdir()) for c in b.iterdir() if c.is_dir()}, (b / "info.txt").read_bytes()


def _names(out, folder, n):
    return {c: p.name for c, p in _bank(out, folder, n)[0].items()}


def test_each_set_fills_the_layouts_channels(rendered):
    """One layout for every set: breaks on 1-2, a kit on 3-5 (its kick on 5), vox on 6,
    texture on 7, a tonal one-shot on 8. Scenes fill all eight; each parts bin fills its own
    channels."""
    _m, out, r, lines = rendered
    sets = sorted(p.name for p in out.iterdir() if p.is_dir() and p.name.startswith("Set "))
    assert sets == ["Set F-Brk", "Set F-Chop", "Set F-DnB", "Set F-Drum", "Set F-Keys", "Set F-Rec",
                    "Set F-Rise", "Set F-Scene", "Set F-Tone"]      # no WAVES: no F-Wave
    # Brk: two breaks of one tempo and length a bank, in tempo order, the lone 124 alone,
    # nothing dropped; the 174s are in DnB, the set whose band holds them
    assert sorted(p.name for p in (out / "Set F-Brk").iterdir()) == [f"Bank {n}" for n in range(1, 5)]
    assert [_bank(out, "Set F-Brk", n)[1] for n in range(1, 5)] == [
        b"B120 01", b"B120 02", b"B120 03", b"B124 04"]
    assert _names(out, "Set F-Brk", 1) == {1: "B1break_01.wav", 2: "B2break_02.wav"}
    assert _names(out, "Set F-Brk", 3) == {1: "B1break_05.wav", 2: "B2break_07.wav"}
    assert _names(out, "Set F-Brk", 4) == {1: "B1break_06.wav"}
    assert _bank(out, "Set F-DnB", 1)[1] == b"D174 01"
    # Drum: one drum a channel (a kit without a snare of its own has no bank here: its clap
    # has a channel of its own); the closed hat on 4 chokes the open hat on 6
    assert [_bank(out, "Set F-Drum", n)[1] for n in (1,)] == [b"acmea 01"]   # its kit's name
    assert not (out / "Set F-Drum" / "Bank 2").exists()
    assert _names(out, "Set F-Drum", 1) == {3: "S3snare_a.wav", 4: "H4hat_a.wav", 5: "K5kick_a.wav"}
    assert _names(out, "Set F-DnB", 1) == {1: "B1amen_zorbl.wav", 2: "B2amen_qzv.wav"}
    # Keys: a PIANO one-shot on 6, a SYNTH one on 8, each tuned (no tuned pad here for 7)
    assert [_names(out, "Set F-Keys", n) for n in (1, 2)] == [
        {6: "N6keys_chord_1.wav", 8: "U8lead_1.wav"}, {8: "U8lead_2.wav"}]
    # Tone: vox on 6 and texture on 7 while they last, a tuned one-shot on 8; texture takes
    # two PADS to each FX, and tonal goes round its categories and families (SYNTH, PIANO...)
    assert [_names(out, "Set F-Tone", n) for n in (1, 2, 3, 5)] == [
        {6: "V6shout_a.wav", 7: "X7long_pad.wav", 8: "T8lead_1.wav"},
        {6: "V6shout_b.wav", 7: "X7wide_pad.wav", 8: "T8keys_chord_1.wav"},
        {7: "X7riser_qzv.wav", 8: "T8lead_2.wav"}, {8: "T8lead_4.wav"}]
    # Scenes: every channel, two breaks of one tempo, the 120s first (in the 125-140 band)
    assert [_bank(out, "Set F-Scene", n)[1] for n in range(1, 5)] == [
        b"S120 01", b"S120 02", b"S120 03", b"S174 04"]
    for n in range(1, 5):
        assert sorted(_bank(out, "Set F-Scene", n)[0]) == list(range(1, 9)), n
    assert _names(out, "Set F-Scene", 4) == {
        1: "B1amen_zorbl.wav", 2: "B2amen_qzv.wav", 3: "S3clap_b.wav",
        4: "H4hat_b.wav", 5: "K5kick_b.wav", 6: "V6shout_b.wav", 7: "X7long_pad.wav",
        8: "T8lead_3.wav"}
    assert r["banks"]["sets"] == 9 and r["banks"]["banks"] == 22
    assert "  Set F-Brk: channel 2 (break) left empty in 1 of 4 banks: the master has nothing for it" in lines
    assert not [x for x in lines if "didn't fit" in x]


def test_kit_channels_hold_the_kits_hit_and_its_recorded_takes(rendered):
    """A snare or hat channel holds the kit's hit and its recorded takes (KITS entries whose
    take_of is the hit), end to end, one cue set each, a random one on each trigger: never
    another drum, nor a file named or filed like a take; a hit without takes plays alone. A
    kick channel holds the kit's kick, then kicks of its family, picked on the module."""
    master, out, _r, _lines = rendered
    hat, h, _b = SM.read_wav(_bank(out, "Set F-Drum", 1)[0][4], 3)
    alone = sf.read(str(_pool(out, "00_KITS/kit-acme-a/hat_a.wav")), dtype="int16")[0]
    assert np.array_equal(hat, alone)               # Hat_C, of its folder and band: no take
    assert h.cue_sets == [SM.CueSet(0, 0, 2 * len(alone))]
    assert h.channel_flags == SM.CUE_RANDOM
    man = json.loads((master / "manifest.json").read_text())
    have = {f"{c}/{e['out']}" for g in ("categories", "sets") for c, cd in man[g].items()
            for e in cd["entries"]}
    kit = Q.kits(man)[0]
    assert Q.kit_hits(man, kit, "kick", have) == [
        "KITS/kit-acme-a/Kick_A.wav", "KICKS/kicks/Kick_B.wav", "KICKS/kicks/Kick_C.wav",
        "KICKS/kicks/Kick_D.wav"]
    kit.hits.setdefault("tom", []).append(("KITS/kit-acme-a/Kick_A.wav", "KICKS/kicks/Kick_A.wav"))
    man["categories"]["SNARES"]["entries"].append(dict(
        family="snares", out="snares/Snare_A RR2.wav", src="Acme/SNARES/Snare_A RR2.wav"))
    have.add("SNARES/snares/Snare_A RR2.wav")
    for i in range(1, 6):
        man["sets"]["KITS"]["entries"].append(dict(
            family="kit-acme-a", out=f"kit-acme-a/Snare_A Wuzzle mf{i}.wav", src=f"Acme/SNARES/Snare_A Wuzzle mf{i}.wav",
            came_from=f"SNARES/snares/Snare_A Wuzzle mf{i}.wav", take_of="KITS/kit-acme-a/Snare_A.wav"))
        have.add(f"KITS/kit-acme-a/Snare_A Wuzzle mf{i}.wav")
    have.discard("KITS/kit-acme-a/Snare_A Wuzzle mf2.wav")          # not in this render
    assert Q.kit_hits(man, kit, "snare", have) == [
        "KITS/kit-acme-a/Snare_A.wav", "KITS/kit-acme-a/Snare_A Wuzzle mf1.wav",
        "KITS/kit-acme-a/Snare_A Wuzzle mf3.wav", "KITS/kit-acme-a/Snare_A Wuzzle mf4.wav"]
    assert Q.kit_hits(man, kit, "hat", have) == ["KITS/kit-acme-a/Hat_A.wav"]
    assert Q.KIT_HITS == 8 and Q.KIT_TAKES == 4 and Q.max_frames(_dev()) == 11 * SR


def test_the_real_masters_fields_fill_every_channel_in_time(tmp_path):
    """The synthetic golden's manifest, as a build writes it: every scene fills all 8
    channels, its breaks share one tempo, its kick is a kick; the scenes spread over
    the three bands; every break is in a Brk bank; and kits get their families' hits."""
    man = json.loads((Path(__file__).parent / "golden" / "synthetic-linux.json").read_text())["manifest"]
    have = {f"{c}/{e['out']}" for g in ("categories", "sets") for c, cd in man[g].items()
            for e in cd["entries"]}
    t = {x.name: x for x in Q.load_templates()}
    tempo = {f"DRUMLOOPS/{e['out']}": e["bpm_bars"] for e in man["categories"]["DRUMLOOPS"]["entries"]}
    from fourier.packs import squid_scenes as S
    scenes = S.fill(t["Scenes"], man, have, [], set(), log=lambda m: None)
    assert len(scenes) == 12 and [s.tempo for s in scenes] == [90.0] * 4 + [128.0] * 4 + [174.0] * 4
    fam = {f"{c}/{e['out']}": e["family"] for c in Q.TONAL for e in man["categories"][c]["entries"]}
    for s in scenes:
        assert set(s.chans) == set(range(1, 9)), s
        assert tempo[s.chans[1][0]] == tempo[s.chans[2][0]] == s.tempo
        assert s.chans[8][0] in fam and s.chans[5][0].startswith(("KITS/", "KICKS/"))
        # (its library has no MPC program files: a snare or hat channel holds its one hit)
        assert len(s.chans[3]) == len(s.chans[4]) == 1 and len(s.chans[5]) > 1
        assert s.chans[3][0].split("/")[-1].startswith(("Snare", "Clap"))
        assert s.chans[4][0].split("/")[-1].startswith("Closed_Hat")
    brk = Q.fill(t["Breaks"], man, have) + Q.fill(t["DnB"], man, have)
    assert sorted(p for b in brk for ps in b.chans.values() for p in ps) == sorted(tempo)
    assert {b.tempo for b in Q.fill(t["DnB"], man, have)} == {174.0}
    kits = Q.fill(_kit_bin(), man, have)
    assert kits and all(set(b.chans) <= {3, 4, 5} and len(b.chans[3]) == 1 for b in kits)
    assert any(5 in b.chans for b in kits)
    drums = Q.fill(t["Drums"], man, have)          # one drum a channel, its kit's own
    assert len(drums) == len(kits) and all(3 in b.chans for b in drums)
    assert all(len(ps) == 1 for b in drums for ch, ps in b.chans.items() if ch != 5)
    assert max(len(b.chans) for b in drums) == 8
    tone = Q.fill(t["Tones"], man, have)
    assert {ch for b in tone for ch in b.chans} == {6, 7, 8}


def test_bank_files_carry_the_layout_and_the_pool_audio(rendered):
    """A bank channel's settings are the layout's and the one CV map's, the same in every set:
    CV 1 cue set select on break channels, CV 4 (an Axon's first input) the fill macro (bits,
    rate, decay on break channels; decay on the kit's 3 and 4, the kick left as it is), CV 2
    and 3 free."""
    _m, out, _r, _lines = rendered
    t = {x.name: x for x in Q.load_templates()}
    chans, _ = _bank(out, "Set F-Brk", 1)
    pool = _pool(out, "08_DRUMLOOPS/120-125bpm/break_01.wav")
    samples, ch, _busy = SM.read_wav(chans[1], 0)
    assert np.array_equal(samples, sf.read(str(pool), dtype="int16")[0])
    marks = SM.wav_markers(pool)
    # cue set 0 is the whole loop (a loaded bank plays the whole break at 0 V), then one an 8th
    assert ch.cue_sets[0] == SM.CueSet(0, 0, 2 * len(samples)) and ch.cur_cue_set == 0
    # then one per marker, the first at 0, each playing through to the loop's end (cue sets
    # may overlap, manual p.13): a trigger plays on from its slice until the next trigger, the
    # way a start-point retrigger does, so one channel is the loop and its chops
    assert marks[0] == 0 and len(ch.cue_sets) == 1 + len(marks) == 17
    assert ch.cue_sets[1:] == [SM.CueSet(2 * a, 2 * a, 2 * len(samples)) for a in marks]
    assert SM.break_cue_sets(100, [0, 50])[1:] == [SM.CueSet(0, 0, 100), SM.CueSet(100, 100, 200)]
    assert ch.end_cue == 2 * len(samples) and ch.choke == 1
    assert ch.speed == Q.SPEED == 32750                             # what the module saves
    assert ch.cv == {(0, 11): SM.CvAssign(True, 0, 99), (3, 0): SM.CvAssign(True, 0, 30),
                     (3, 1): SM.CvAssign(True, 0, 30), (3, 3): SM.CvAssign(True, 0, 40)}
    assert ch == Q.channel(t["Breaks"], 1, len(samples), Q.break_cues(len(samples), marks))
    scene = SM.read_wav(_bank(out, "Set F-Scene", 1)[0][1], 0)[1]
    assert (scene.cv, scene.choke) == (ch.cv, ch.choke)              # the same in a scene
    _s, k, _b = SM.read_wav(_bank(out, "Set F-Scene", 1)[0][3], 2)
    assert k.channel_flags == SM.CUE_RANDOM and k.cv == {(3, 3): SM.CvAssign(True, 0, 40)}
    _s, kick, _b = SM.read_wav(_bank(out, "Set F-Scene", 1)[0][5], 4)
    assert kick.channel_flags == 0 and kick.cv == {} and kick.cur_cue_set == 0
    assert len(kick.cue_sets) == 4 and kick.choke == 4              # the kit's kick plays first
    _s, v, _b = SM.read_wav(_bank(out, "Set F-Tone", 1)[0][6], 5)
    assert v.cv == {} and v.quant == 0 and len(v.cue_sets) == 1
    _s, m, _b = SM.read_wav(_bank(out, "Set F-Tone", 1)[0][8], 7)
    assert (m.quant, m.filter_type, m.filter_frequency) == (1, 1, Q.filter_raw(60)) == (1, 1, 1575)
    assert m.cv == {} and m.speed == SM.SPEED_LOCKED and len(m.cue_sets) == 1
    assert {inp for c in (ch, k, kick, v, m) for inp, _p in c.cv} == {0, 3}      # CV 2, 3 free


def test_an_empty_channel_is_said(tmp_path):
    t = Q.Template("X", "F-X", "X", {1: {"role": "break"}, 2: {"role": "break"},
                                     6: {"role": "stab"}}, {})
    master = _master(tmp_path / "m")
    out = tmp_path / "o"
    lines: list[str] = []
    R.render_master_to_device(master, _dev(), out, log=lambda m: None)
    man = json.loads((master / "manifest.json").read_text())
    man["categories"].pop("SYNTH")
    man["categories"].pop("PIANO")
    (master / "manifest.json").write_text(json.dumps(man))
    stage = tmp_path / "stage"
    import shutil
    shutil.copytree(out, stage)
    pool = {f"DRUMLOOPS/120-125bpm/Break_0{i}.wav": f"Pool/Fourier/08_DRUMLOOPS/120-125bpm/break_0{i}.wav"
            for i in (1, 2)}
    Q.write_banks(master, stage, pool, _dev(), lines.append, templates=[t])
    assert "  Set F-X: channel 6 (stab) left empty in 1 of 1 banks: the master has nothing for it" in lines
    assert (stage / "Set F-X" / "Bank 1" / "chan-006.wav").is_file()     # and written empty


def test_pool_breaks_keep_their_markers_before_the_audio_and_no_busy_chunk(rendered):
    """Every real file with markers has its `cue ` chunk before `data`. No Pool file has a
    busy chunk: SquidManager's reader takes a busy chunk's channel source, choke and record
    channel into whatever channel loads it, and a Pool file goes into any channel."""
    import struct
    _m, out, _r, _lines = rendered
    breaks = [p for p in (out / "Pool" / "Fourier").rglob("*.wav") if SM.wav_markers(p)]
    assert len(breaks) == 10
    for p in breaks:
        blob, ids, at = p.read_bytes(), [], 12
        while at + 8 <= len(blob):
            size = struct.unpack_from("<I", blob, at + 4)[0]
            ids.append(blob[at:at + 4])
            at += 8 + size + (size & 1)
        assert ids.index(b"cue ") == ids.index(b"data") - 1, (p, ids)
        assert at == len(blob) == 8 + struct.unpack_from("<I", blob, 4)[0]
    assert all(SM.find_busy(p.read_bytes()) is None for p in (out / "Pool").rglob("*.wav"))


def test_every_bank_fills_8_channels_the_unused_ones_empty_and_flat(rendered):
    """A channel Fourier leaves unused is Bank N/chan-00N.wav, with no numbered folder (the
    Squid loads it when folder N doesn't exist, p.22): no audio and a new channel's busy chunk,
    as the module's own saves hold one, so loading the bank clears that channel. A module save
    in either layout never sits behind a folder of Fourier's. Every channel, empty or not, is
    at speed 32750."""
    _m, out, _r, _lines = rendered
    banks = sorted(b for s in out.glob("Set F-*") for b in s.iterdir())
    assert len(banks) == 22
    for b in banks:
        filled = sorted(int(p.name) for p in b.iterdir() if p.is_dir())
        unused = [c for c in range(1, 9) if c not in filled]
        assert sorted(p.name for p in b.iterdir() if p.is_file()) == sorted(
            ["info.txt", *(SF.CHANNEL_FILE.format(c) for c in unused)]), b
        for ch in range(1, 9):
            f = next((b / str(ch)).iterdir()) if ch in filled else b / SF.CHANNEL_FILE.format(ch)
            samples, meta, _busy = SM.read_wav(f, ch - 1)
            assert meta is not None and meta.speed == Q.SPEED == 32750, f
            if ch in unused and b.parent.name == "Set F-Rec":    # a buffer with its settings
                t = {x.set: x for x in Q.load_templates()}["F-Rec"]
                assert len(samples) == 0 and meta == (
                    Q.channel(t, ch, 0) if ch in t.channels else Q.empty_channel(ch))
            elif ch in unused:
                assert len(samples) == 0 and meta == Q.empty_channel(ch)
                assert (meta.channel_source, meta.choke, meta.cue_sets) == (ch - 1, ch - 1, [(0, 0, 0)])
    assert sorted(p.name for p in (out / "Set F-Drum" / "Bank 1").iterdir()) == [
        "3", "4", "5", "chan-001.wav", "chan-002.wav", "chan-006.wav", "chan-007.wav",
        "chan-008.wav", "info.txt"]


def test_bank_channel_names_tell_the_channels_apart_in_8_characters(rendered):
    """squid-check on a real render found banks whose channels all read "fm2_drm1": a channel's
    file name starts with its role and channel, then gives the rest of the 8 to what it holds
    (a break's tempo is in its bank's name)."""
    _m, out, _r, lines = rendered
    for b in out.glob("Set F-*/Bank *"):
        shown = [p.name[:8] for p in b.glob("*/*.wav")]
        assert len(set(n.casefold() for n in shown)) == len(shown), b
    assert not [x for x in lines if "banks hold names that look alike" in x]
    assert Q.channel_name("break", 2, "fm2_drm1.wav") == "B2fm2_drm1.wav"
    assert Q.channel_name("tonal", 7, "Lead.wav") == "T7Lead.wav"


def test_names_are_plain_ascii(tmp_path):
    """The Squid's screen shows ASCII (info.txt, p.22), and a Mac lists an accented FAT name
    decomposed, so the render writes plain ASCII names: Café_Kiß becomes Cafe_Kiss."""
    root = tmp_path / "m"
    p = root / "KICKS" / "kicks" / "Café_Kiß.wav"
    p.parent.mkdir(parents=True)
    sf.write(str(p), np.full(64, 0.1, dtype="float32"), SR, subtype="PCM_16")
    (root / "manifest.json").write_text(json.dumps(dict(
        fourier_manifest=2, generated="2026-12-01T00:00:00Z", categories={"KICKS": {"files": 1,
            "entries": [dict(family="kicks", out=f"kicks/{p.name}", src="Acme/k.wav",
                             out_md5=hashlib.md5(p.read_bytes()).hexdigest())]}})))
    assert _dev().ascii_names is True
    assert R.card_paths(root, _dev()) == ["/ALM022/Pool/Fourier/01_KICKS/kicks/cafe_kiss.wav"]


def test_a_family_past_the_pool_folder_cap_splits(tmp_path):
    """A Pool folder lists 256 entries (manual p.21, v186): the profile's files_per_folder
    (120) sends a family past it on into numbered siblings, and no folder the render writes
    in the Pool holds more than 256."""
    root = tmp_path / "m"
    entries = []
    for i in range(300):
        p = root / "KICKS" / "kicks" / f"Qzv_{i:03d}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p), np.full(64, 0.1 + i / 1000, dtype="float32"), SR, subtype="PCM_16")
        entries.append(dict(family="kicks", out=f"kicks/{p.name}", src=f"Acme/{p.name}",
                            out_md5=hashlib.md5(p.read_bytes()).hexdigest()))
    (root / "manifest.json").write_text(json.dumps(dict(
        fourier_manifest=2, generated="2026-12-01T00:00:00Z",
        categories={"KICKS": {"entries": entries, "files": 300}})))
    held: dict[str, set[str]] = {}
    for path in R.card_paths(root, _dev()):
        parts = path.split("/")
        for i in range(3, len(parts)):          # every folder under /ALM022/Pool
            held.setdefault("/".join(parts[:i]), set()).add(parts[i])
    counts = {k: len(v) for k, v in held.items()}
    kicks = {k.rsplit("/", 1)[1]: n for k, n in counts.items() if "/01_KICKS/" in k}
    assert kicks == {"kicks": 120, "kicks-2": 120, "kicks-3": 60}
    assert max(counts.values()) <= 256 and _dev().files_per_folder <= 256


def test_the_same_master_gives_the_same_banks(rendered, tmp_path):
    master, out, _r, _lines = rendered
    R.render_master_to_device(master, _dev(), tmp_path / "again", log=lambda m: None)
    a = R.read_render_marker(out)["files"]
    assert R.read_render_marker(tmp_path / "again")["files"] == a


def test_a_bank_set_stops_at_99_and_says_what_didnt_fit(tmp_path):
    t = Q.Template("Brk", "F-Brk", "B{tempo}", {1: {"role": "break"}, 2: {"role": "break"}}, {})
    man = {"categories": {"DRUMLOOPS": {"entries": [
        {"family": "f", "out": f"f/b{i}.wav", "bpm_bars": 170.0} for i in range(250)]}}}
    said: list[str] = []
    banks = Q.fill(t, man, {f"DRUMLOOPS/f/b{i}.wav" for i in range(250)}, said.append)
    assert len(banks) == 99 and banks[-1].chans == {1: ["DRUMLOOPS/f/b196.wav"], 2: ["DRUMLOOPS/f/b197.wav"]}
    assert said == ["  Set F-Brk: 52 breaks didn't fit in its 99 banks"]


def test_break_banks_go_to_tempos_in_proportion_to_their_loops():
    """A set gave every tempo a bank before any got two, so a library with a loop or two at
    many tempos spent most of the 99 banks on them and few on the tempos it is full of (on a
    real library, a quarter of the banks at 160 to 176, where most of its loops are). Each
    tempo now keeps banks in proportion to its units, rounded as the running total goes; the
    banks are in tempo order, and a lone break shares a bank with a near tempo of its length,
    or goes alone."""
    t = Q.Template("Brk", "F-Brk", "B{tempo}", {1: {"role": "break"}, 2: {"role": "break"}}, {})
    entries = [{"family": "f", "out": f"f/a{i}.wav", "bpm_bars": 125.0} for i in range(300)]
    entries += [{"family": "f", "out": f"f/s{i}.wav", "bpm_bars": 174.0} for i in range(3)]
    entries += [{"family": "f", "out": "f/j.wav", "bpm_bars": 172.0},     # near 174's odd one
                {"family": "f", "out": "f/h.wav", "bpm_bars": 87.0}]      # alone
    man = {"categories": {"DRUMLOOPS": {"entries": entries}}}
    have = {f"DRUMLOOPS/{e['out']}" for e in entries}
    said: list[str] = []
    banks = Q.fill(t, man, have, said.append)
    assert len(banks) == 99 and [b.tempo for b in banks] == sorted(b.tempo for b in banks)
    tempos = [b.tempo for b in banks]
    assert (tempos.count(87.0), tempos.count(125.0), tempos.count(172.0), tempos.count(174.0)) == (1, 97, 0, 1)
    assert banks[0].chans == {1: ["DRUMLOOPS/f/h.wav"]}
    assert banks[-1].chans == {1: ["DRUMLOOPS/f/s0.wav"], 2: ["DRUMLOOPS/f/s1.wav"]}
    assert said == ["  Set F-Brk: 108 breaks didn't fit in its 99 banks"]
    every = Q.fill(Q.Template("B", "F-B", "B", t.channels, {}, banks=99), {"categories": {
        "DRUMLOOPS": {"entries": entries[295:]}}}, have)
    assert sorted(p for b in every for ps in b.chans.values() for p in ps) == sorted(
        f"DRUMLOOPS/{e['out']}" for e in entries[295:])
    assert {1: ["DRUMLOOPS/f/j.wav"], 2: ["DRUMLOOPS/f/s2.wav"]} in [b.chans for b in every]
    assert Q.break_units([("a", 120.0), ("b", 124.0)], 2) == [(120.0, ["a"]), (124.0, ["b"])]
    assert Q.spread([(float(t), [str(t)]) for t in range(200)], 3) == [
        (33.0, ["33"]), (99.0, ["99"]), (166.0, ["166"])]
    # many tempos with a unit each against one tempo full of them: the full one fills the set
    units = [(float(60 + i), [f"x{i}"]) for i in range(100)] + [(170.0, [f"y{i}", f"z{i}"]) for i in range(300)]
    kept = Q.spread(units, 99)
    assert len(kept) == 99 and sum(1 for u in kept if u[0] == 170.0) == 74
    # a tempo's full units go before its partial one
    assert Q.spread([(120.0, ["a"]), (120.0, ["b", "c"]), (130.0, ["d", "e"])], 1) == [(120.0, ["b", "c"])]


def test_a_choked_pair_is_two_breaks_of_one_length_and_no_tops():
    """52 of 97 real break banks paired loops of different lengths, so one CV's cue set hit
    beat 3 of one and beat 9 of the other (each channel spreads 0 to 5 V over its own cue
    sets), and tops loops took break slots a choke cuts against the break. A bank's breaks now
    share a tempo and a length in bars (the bars a long one's Pool file keeps), and tops loops
    stay out."""
    t = Q.Template("Brk", "F-Brk", "B{tempo}", {1: {"role": "break"}, 2: {"role": "break"}}, {})
    es = [{"family": "f", "out": "f/a1.wav", "bpm_bars": 170.0, "bars": 1.0},
          {"family": "f", "out": "f/a4.wav", "bpm_bars": 170.0, "bars": 4.0},
          {"family": "f", "out": "f/b1.wav", "bpm_bars": 170.0, "bars": 1.0},
          {"family": "f", "out": "f/b8.wav", "bpm_bars": 170.0, "bars": 8.0},     # keeps 4 in 11 s
          {"family": "f", "out": "f/c2.wav", "bpm_bars": 171.0, "bars": 2.0},
          {"family": "f", "out": "f/t4.wav", "bpm_bars": 170.0, "bars": 4.0, "band": "tops"}]
    man = {"categories": {"DRUMLOOPS": {"entries": es}}}
    have = {f"DRUMLOOPS/{e['out']}" for e in es}
    got = [b.chans for b in Q.fill(t, man, have, max_s=11)]
    assert got == [{1: ["DRUMLOOPS/f/a1.wav"], 2: ["DRUMLOOPS/f/b1.wav"]},
                   {1: ["DRUMLOOPS/f/a4.wav"], 2: ["DRUMLOOPS/f/b8.wav"]},
                   {1: ["DRUMLOOPS/f/c2.wav"]}]
    assert Q.break_bars(man, have, 11)["DRUMLOOPS/f/b8.wav"] == 4.0
    assert Q.break_bars(man, have)["DRUMLOOPS/f/b8.wav"] == 8.0
    assert "DRUMLOOPS/f/t4.wav" not in dict(Q.breaks(man, have))


def test_a_parts_bin_takes_only_breaks_within_its_bands(tmp_path):
    """F-Brk and F-DnB split break loops by tempo band, so the jungle tempos get a set of
    their own; a break outside every band is in neither (it stays in the Pool)."""
    t = {x.name: x for x in Q.load_templates()}
    assert t["Breaks"].bands == [(80.0, 152.0)] and t["DnB"].bands == [(153.0, 185.0)]
    es = [{"family": "f", "out": f"f/{n}.wav", "bpm_bars": bpm, "bars": 2.0}
          for n, bpm in (("h1", 90.0), ("h2", 90.0), ("j1", 170.0), ("j2", 170.0), ("s", 60.0))]
    man = {"categories": {"DRUMLOOPS": {"entries": es}}}
    have = {f"DRUMLOOPS/{e['out']}" for e in es}
    assert [b.tempo for b in Q.fill(t["Breaks"], man, have)] == [90.0]
    assert [b.tempo for b in Q.fill(t["DnB"], man, have)] == [170.0]
    f = tmp_path / "t.yaml"
    f.write_text("X: {set: F-X, bank: X, bands: [[80, 100]], channels: {6: {role: vox}}}")
    with pytest.raises(Q.TemplateError, match="bands"):
        Q.load_templates(f)


def test_max_mb_counts_the_bank_sets(rendered, tmp_path):
    """--max-mb caps the whole image: the banks get what the Pool's files leave, and the bank
    that would pass the cap is left out with every one after it, and a line says so."""
    master, out, r, _lines = rendered
    size = lambda d, glob: sum(p.stat().st_size for p in _dev().render_folder(d).glob(glob))
    pool, full = size(out, "Pool/**/*.wav"), size(out, "**/*.wav")
    cap = (pool + (full - pool) / 2) / 2**20
    lines: list[str] = []
    got = R.render_master_to_device(master, _dev(), tmp_path / "cap", max_mb=cap, log=lines.append)
    assert size(tmp_path / "cap", "**/*.wav") <= cap * 2**20
    assert size(tmp_path / "cap", "Pool/**/*.wav") == pool
    assert 0 < got["banks"]["banks"] < r["banks"]["banks"]
    assert any("--max-mb is spent" in m for m in lines), lines
    for s in _dev().render_folder(tmp_path / "cap").glob("Set *"):     # no bank missing between
        ns = sorted(int(b.name.split()[1]) for b in s.glob("Bank *"))
        assert ns == list(range(1, len(ns) + 1)), (s, ns)


def test_the_bank_writer_and_the_checker_follow_a_profile_of_your_own(tmp_path, monkeypatch):
    """A squid_salmple profile of your own with a shorter channel time and name length: the
    bank writer still filled a kit channel to 11 s, and squid-check still held files to 11 s
    and 8 characters. Both now read the profile, so they agree."""
    from fourier.devices import squid_check as C
    mine = tmp_path / "devices"
    mine.mkdir()
    (mine / "squid_salmple.yaml").write_text(
        "id: squid_salmple\noverride: true\nextends: squid_salmple\n"
        "paths:\n  shown_name_length: {value: 4, status: convention}\n"
        "audio:\n  max_duration_s: {value: 1.0, status: convention}\n")
    (mine / "squid_templates.yaml").write_text(
        "Kick: {set: F-Kick, bank: KICK, channels: {3: {role: kick}}}\n")
    monkeypatch.setenv("FOURIER_DEVICES", str(mine))
    dev = DeviceLoader().load("squid_salmple")
    assert (dev.origin, dev.max_duration_s, dev.shown_name_length) == ("user", 1.0, 4)
    master = _master(tmp_path / "master")
    out = tmp_path / "out"
    R.render_master_to_device(master, dev, out, log=lambda m: None)
    kick = SM.read_wav(_bank(out, "Set F-Kick", 1)[0][3], 2)[0]
    assert len(kick) == 3 * int(0.3 * SR)              # three 0.3 s hits fit in 1 s, not four
    r = C.check(out)                                   # the checker loads the same profile
    assert not [f.where for f in r.findings if f.rule in ("near-11-s", "too-long")]
    pool = next(f for f in r.pool if f.path == "Pool/Fourier/01_KICKS/kicks")
    assert pool.shown[0] == "kick" and r.count("ERROR") == 0
    stock = tmp_path / "stock"                         # rendered with the package 11 s
    R.render_master_to_device(master, _dev(), stock, log=lambda m: None)
    long = {f.where for f in C.check(stock).findings if f.rule == "near-11-s"}
    assert "Pool/Fourier/08_DRUMLOOPS/120-125bpm/break_01.wav" in long     # 4 s, past your 1 s


def test_the_templates_file_is_checked(tmp_path):
    f = tmp_path / "t.yaml"
    for bad, why in (("X: {set: F-TooLongName, bank: X, channels: {1: {role: break}}}", "set"),
                     ("X: {set: F-X, bank: X, channels: {1: {role: drum}}}", "role"),
                     ("X: {set: F-X, bank: X, channels: {6: {role: tonal}}, cv: {1: {to: [6], speed: 10}}}",
                      "channels 1 to 5"),
                     ("X: {set: F-X, bank: X, channels: {1: {role: break, quant: chromatic}}}", "quant")):
        f.write_text(bad)
        with pytest.raises(Q.TemplateError, match=why):
            Q.load_templates(f)
    assert len(Q.load_templates()) == 10


_ONE = "X: {set: F-X, bank: XB, channels: {1: {role: break}}}\n"


@pytest.mark.parametrize("bad, why", [
    (":\n  - [", "line 1: expected <block end>, but found ':'"),        # not YAML: its line
    ("- a list\n", "a mapping of templates"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break}}, extra: 1}", "give set, bank, channels and cv"),
    ("X: {set: '', bank: XB, channels: {1: {role: break}}}", "set '': 1 to 8 ASCII characters"),
    ("X: {set: F-Café, bank: XB, channels: {1: {role: break}}}", "set 'F-Café': 1 to 8"),
    (_ONE + "Y: {set: f-x, bank: YB, channels: {1: {role: break}}}", "set 'f-x' is another template's"),
    ("X: {set: F-X, bank: TOOLONG, channels: {1: {role: break}}}", "bank 'TOOLONG': 1 to 5 ASCII"),
    ("X: {set: F-X, bank: XB, channels: {}}", "channels: at least one, 1 to 8"),
    ("X: {set: F-X, bank: XB, channels: {9: {role: break}}}", "channel 9: 1 to 8, with its role"),
    ("X: {set: F-X, bank: XB, channels: {1: break}}", "channel 1: 1 to 8, with its role"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break, pan: 3}}}", "unknown ['pan']"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break, choke: 1}}}", "choke another channel"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break, choke: 9}}}", "choke another channel"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break, flags: [loud]}}}", "flags from cue_random"),
    ("X: {set: F-X, bank: XB, channels: {6: {role: tonal, quant: blues}}}", "quant one of off"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break, filter: comb}}}", "filter one of off"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break, filter: lp, filter_frequency: 100}}}",
     "filter_frequency 0 to 99"),
    *[(f"X: {{set: '{n}', bank: XB, channels: {{1: {{role: break}}}}}}",
       "a FAT32 stick can't hold that name")
      for n in ("F:Kit", "F*K?", "Kit.", "Kit ", "A\\B", 'F"K', "F<K>", "F|K", "F\tK")],
    ("X: {set: F-X, bank: XB, channels: {true: {role: break}}}",
     "channel True: 1 to 8"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break}, 2: {role: break, choke: true}}}",
     "choke another channel"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break, filter: lp, filter_frequency: true}}}",
     "filter_frequency 0 to 99"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break}}, cv: {true: {to: [1], decay: 9}}}",
     "cv True: CV inputs 1 to 7"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break}}, cv: {1: {to: [true], decay: 9}}}",
     "cv 1: to: channels of this template"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break}}, cv: [1]}", "cv: CV inputs 1 to 7"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break}}, cv: {8: {to: [1]}}}", "cv 8: CV inputs 1 to 7"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break}}, cv: {1: {to: [2]}}}",
     "cv 1: to: channels of this template"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break}}, cv: {1: {to: [1], wobble: 3}}}",
     "unknown parameter 'wobble'"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break}}, cv: {1: {to: [1], decay: 0}}}",
     "decay: a depth from -99 to 99 other than 0"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break}}, cv: {1: {to: [1], decay: true}}}",
     "decay: a depth from -99 to 99"),
    ("".join(f"T{i}: {{set: F-{i}, bank: B, channels: {{1: {{role: break}}}}}}\n" for i in range(16)),
     "16 templates; a stick takes 16 bank sets with the default one"),
])
def test_every_template_check_says_what_and_where(tmp_path, bad, why):
    """Each of the template file's checks stops with one line naming the file in full."""
    f = tmp_path / "squid_templates.yaml"
    f.write_text(bad)
    with pytest.raises(Q.TemplateError) as e:
        Q.load_templates(f)
    assert why in str(e.value) and str(e.value).startswith(str(f)), str(e.value)


def test_a_set_named_like_a_device_name_is_fine_behind_its_prefix(tmp_path):
    """The folder is "Set CON", which a FAT stick holds; only a bare CON is Windows' own."""
    f = tmp_path / "squid_templates.yaml"
    f.write_text("X: {set: CON, bank: XB, channels: {1: {role: break}}}")
    assert [t.folder for t in Q.load_templates(f)] == ["Set CON"]


def _mine(tmp_path, monkeypatch, text: str) -> Path:
    """Your own templates file, under a home of the test's own (FOURIER_DEVICES unset, so it's
    read)."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FOURIER_DEVICES")
    mine = Path(str(Q.USER_TEMPLATES).replace("~", str(tmp_path / "home"), 1))
    mine.parent.mkdir(parents=True)
    mine.write_text(text)
    return mine


def test_your_own_templates_come_first_and_the_render_names_the_file(tmp_path, monkeypatch):
    """The render read only the package's templates, and messages said to edit that copy
    inside the installed package. Yours in ~/.config/fourier come first; the render and
    `fourier devices show squid_salmple` name the file in use."""
    from fourier.cli import main
    said = " ".join(CliRunner().invoke(main, ["devices", "show", "squid_salmple"]).output.split())
    assert f"bank set templates: {Q.TEMPLATES} (the package's; to change them, put yours in" in said
    mine = _mine(tmp_path, monkeypatch, "Mine: {set: F-Mine, bank: MINE, channels: "
                                        "{1: {role: break, choke: 2}, 2: {role: break, choke: 1}}}\n")
    assert Q.templates_path() == mine and [t.name for t in Q.load_templates()] == ["Mine"]
    lines: list[str] = []
    R.render_master_to_device(_master(tmp_path / "master"), _dev(), tmp_path / "out", log=lines.append)
    assert f"  bank set templates: {mine}" in lines
    assert sorted(p.name for p in (tmp_path / "out").iterdir() if p.name.startswith("Set ")) == ["Set F-Mine"]
    said = " ".join(CliRunner().invoke(main, ["devices", "show", "squid_salmple"]).output.split())
    assert f"bank set templates: {mine} (yours)" in said


def test_your_templates_are_found_as_device_profiles_are(tmp_path, monkeypatch):
    """squid_templates.yaml in a $FOURIER_DEVICES folder comes before ~/.config/fourier's, and
    FOURIER_DEVICES=none reads none of yours, as for device profiles."""
    home = _mine(tmp_path, monkeypatch, _ONE)
    first = tmp_path / "mine" / "squid_templates.yaml"
    first.parent.mkdir()
    first.write_text(_ONE.replace("F-X", "F-Y"))
    monkeypatch.setenv("FOURIER_DEVICES", str(first.parent))
    assert Q.user_templates() == [first, home] and Q.templates_path() == first
    assert Q.load_templates()[0].set == "F-Y" and Q.where_to_edit() == str(first)
    monkeypatch.setenv("FOURIER_DEVICES", "none")
    assert Q.user_templates() == [] and Q.templates_path() == Q.TEMPLATES
    assert "it's read once FOURIER_DEVICES isn't none" in Q.where_to_edit()


def test_a_yaml_mistake_in_your_templates_says_its_line(tmp_path, monkeypatch):
    from fourier.cli import main
    mine = _mine(tmp_path, monkeypatch, "Jungle:\n  set: F-J\n  bank: [x\n")
    got = CliRunner().invoke(main, ["--db", str(tmp_path / "lib.db"), "render", "squid_salmple", "--from",
                                    str(_master(tmp_path / "master")), "--out", str(tmp_path / "out")])
    out = " ".join(got.output.split())
    assert got.exit_code == 1, got.output
    assert f"{mine}: line 4: expected ',' or ']', but got '<stream end>'" in out
    assert "bug report" not in out and "Traceback" not in out


def test_a_channel_never_passes_squidmanagers_limit(tmp_path, monkeypatch):
    """A profile of your own past about 11.9 s: a kit channel was filled past SquidManager's
    524,287 frames, and a Pool file that long stopped the render with a raw ValueError. Both
    stop at the limit, and squid-check holds files to it."""
    from fourier.devices import squid_check as C
    mine = tmp_path / "devices"
    mine.mkdir()
    (mine / "squid_salmple.yaml").write_text(
        "id: squid_salmple\noverride: true\nextends: squid_salmple\n"
        "audio:\n  max_duration_s: {value: 14.0, status: convention}\n")
    monkeypatch.setenv("FOURIER_DEVICES", str(mine))
    dev = DeviceLoader().load("squid_salmple")
    dev.pool_categories = None                    # every category in the Pool, the pad too
    assert Q.max_frames(dev) == SM.MAX_FRAMES < int(14.0 * SR)
    master = _master(tmp_path / "master")         # Long_Pad is 14 s: its Pool file keeps it all
    R.render_master_to_device(master, dev, tmp_path / "out", log=lambda m: None)
    lengths = [len(SM.read_wav(p)[0]) for p in (tmp_path / "out").glob("Set */Bank */*/*.wav")]
    assert lengths and max(lengths) == SM.MAX_FRAMES
    r = C.check(tmp_path / "out")                 # the Pool keeps your 14 s, which the check flags
    assert r.max_frames == C.SURE_FRAMES
    assert not [f for f in r.findings if f.severity == "ERROR" and f.where.startswith("Set ")]
    assert {f.rule for f in r.findings if f.severity == "ERROR"} == {"too-long"}   # the pad's 14 s
    t = Q.Template("Kit", "F-K", "KIT", {3: {"role": "kick"}}, {})   # a kit channel of 6 s hits
    stage = tmp_path / "stage"
    stage.mkdir()
    pool = {f"KICKS/k/k{i}.wav": f"k{i}.wav" for i in range(3)}
    for name in pool.values():
        sf.write(str(stage / name), np.full(int(6.0 * SR), 0.1, "float32"), SR, subtype="PCM_16")
    samples, cues, _name = Q._slot(t, 3, list(pool), stage, pool, lambda p: [], Q.max_frames(dev))
    assert len(samples) == int(6.0 * SR) and len(cues) == 1      # 6 s + 6 s would pass it


@pytest.mark.parametrize("command, code", [(["render", "squid_salmple", "--out", "{out}"], 1),
                                           (["verify", "--quick", "--render", "squid_salmple"], 2)])
def test_a_bad_templates_file_of_yours_stops_with_one_line(tmp_path, monkeypatch, command, code):
    """`verify --render squid_salmple` reported a bad templates file as a bug, with a bug report
    to send."""
    from fourier.cli import main
    mine = _mine(tmp_path, monkeypatch, "Jungle: {set: WAYTOOLONGNAME, bank: J, channels: "
                                        "{1: {role: break}}}\n")
    master = _master(tmp_path / "master")
    args = [a.format(out=tmp_path / "out") for a in command]
    got = CliRunner().invoke(main, ["--db", str(tmp_path / "lib.db"), *args[:1], "--from", str(master),
                                    *args[1:]])
    out = " ".join(got.output.split())
    assert got.exit_code == code, got.output
    assert f"{mine}: Jungle: set 'WAYTOOLONGNAME': 1 to 8 ASCII characters" in out
    assert "bug report" not in out and "Traceback" not in out


def test_a_cv_input_has_one_job_in_every_set():
    """CV 1 is the only input that picks a cue set, in every set that picks one, and the fill
    macro is only ever on CV 4, an Axon expander's first input."""
    ts = Q.load_templates()
    cues = {inp for t in ts for inp, al in t.cv.items() for a in al if "cue_set" in a}
    fills = {inp for t in ts for inp, al in t.cv.items() for a in al if {"bits", "rate", "decay"} & set(a)}
    assert cues == {1} and fills == {4}
    assert {t.set for t in ts if 1 in t.cv} == {"F-Scene", "F-Brk", "F-DnB", "F-Wave", "F-Chop", "F-Rise", "F-Rec"}


def test_a_template_can_use_every_axon_input(tmp_path):
    """CV 4 to 7 in a template land in the file's slots 3 to 6."""
    f = tmp_path / "t.yaml"
    f.write_text("X: {set: F-X, bank: XB, channels: {1: {role: break}}, cv: {4: {to: [1], bits: 1}, "
                 "5: {to: [1], rate: 2}, 6: {to: [1], decay: 3}, 7: {to: [1], level: 4}}}")
    SM.write_wav(tmp_path / "x.wav", np.zeros(100, dtype=np.int16), Q.channel(Q.load_templates(f)[0], 1, 100))
    cv = SM.read_wav(tmp_path / "x.wav", 0)[1].cv
    assert {k: a.attenuation for k, a in cv.items() if a.enabled} == {(3, 0): 1, (4, 1): 2, (5, 3): 3, (6, 2): 4}


def test_the_layout_and_the_cv_map_are_documented():
    text = Q.TEMPLATES.read_text()
    assert "out 1+2   1 break A   2 break B" in text and "# CV 2 and 3: free" in text
    usage = (Path(__file__).parents[1] / "docs" / "usage.md").read_text()
    assert "| 1+2 | 1 break A, 2 break B |" in usage and "squid_salmple.scenes.json" in usage


def test_verify_checks_a_squid_render_its_banks_and_their_names(rendered, tmp_path):
    """verify --render squid_salmple stopped on every render: it read each bank's info.txt as
    audio, and counted the categories by the render's top folder (Pool) instead of
    Pool/Fourier. The bank WAVs are checked as audio, info.txt as the bank's name, and any
    other file is a FAIL, never a crash."""
    import shutil
    from fourier.packs.verify import FAIL, verify_render
    master, out, _r, _lines = rendered
    ok, res = verify_render(master, out, _dev(), log=lambda m: None)
    fails = [(r.check, r.detail) for r in res if r.level == FAIL]
    assert ok and not fails, fails
    checks = {r.check for r in res}
    assert "squid_salmple: every master file rendered" in checks
    assert "squid_salmple: bank names (info.txt) of 8 ASCII characters" in checks
    bad = tmp_path / "out"
    shutil.copytree(out, bad)
    (bad / "Set F-Drum" / "Bank 1" / "info.txt").write_bytes("KITé 01 and more".encode())
    (bad / "Pool" / "Fourier" / "notes.txt").write_text("mine")
    ok, res = verify_render(master, bad, _dev(), log=lambda m: None)
    fails = {r.check: r.detail for r in res if r.level == FAIL}
    assert not ok and set(fails) == {"squid_salmple: bank names (info.txt) of 8 ASCII characters",
                                     "squid_salmple: only files the device reads"}, fails
    assert "Set F-Drum/Bank 1/info.txt" in fails["squid_salmple: bank names (info.txt) of 8 ASCII characters"]
    assert "Pool/Fourier/notes.txt" in fails["squid_salmple: only files the device reads"]


# --- releases: nothing locked -----------------------------------------------------------------

def test_a_release_render_locks_no_paths_and_new_only_refuses(rendered, tmp_path, monkeypatch):
    """No path lock: only the scenes lock (tests/test_squid_scenes.py) is saved."""
    master, _out, _r, _lines = rendered
    monkeypatch.setenv("FOURIER_LOCK_DIR", str(tmp_path / "locks"))
    r = R.render_master_to_device(master, _dev(), tmp_path / "rel", log=lambda m: None, release="v1",
                                  lock_dir=tmp_path / "locks")
    assert r["replaced"] and sorted(p.name for p in (tmp_path / "locks").iterdir()) == [
        "squid_salmple.scenes.json"]
    assert not (tmp_path / "rel" / R.RENDER_LOCK).exists()
    assert "lock_before" not in R.read_render_marker(tmp_path / "rel")
    said: list[str] = []
    assert R.device_plan(master, _dev(), None, log=said.append)["safe"]
    assert "no render locks its paths" in said[0]
    from fourier.cli import main
    got = CliRunner().invoke(main, ["--db", str(tmp_path / "lib.db"), "render", "squid_salmple",
                                    "--release", "v1", "--new-only"])
    assert got.exit_code == 2
    assert "squid_salmple copies its samples in and keeps none" in " ".join(got.output.split())


# --- sync -------------------------------------------------------------------------------------

def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def stick(tmp_path, monkeypatch, rendered):
    """A stick with stock banks, a user's bank sets (one named like Fourier's) and Pool files,
    and the render to sync."""
    import shutil
    import fourier.platforms as plat
    monkeypatch.setattr(plat, "mount_points", lambda: [tmp_path / "STICK"])
    alm = tmp_path / "STICK" / "ALM022"
    for n in (1, 2):
        (alm / f"Bank {n}" / "1").mkdir(parents=True)
        (alm / f"Bank {n}" / "1" / "Chan-001.wav").write_bytes(b"RIFF stock")
        (alm / f"Bank {n}" / "info.txt").write_text("606 DRM")
    (alm / "Set Mine" / "Bank 1" / "1").mkdir(parents=True)
    (alm / "Set Mine" / "Bank 1" / "1" / "mine.wav").write_bytes(b"RIFF mine")
    (alm / "Set F-Mine" / "Bank 1" / "1").mkdir(parents=True)
    (alm / "Set F-Mine" / "Bank 1" / "1" / "mine.wav").write_bytes(b"RIFF mine too")
    (alm / "Set F-Mine" / "Bank 1" / "1" / "._mine.wav").write_bytes(b"my mac's")
    (alm / "Pool" / "Breaks").mkdir(parents=True)
    (alm / "Pool" / "Kick.wav").write_bytes(b"RIFF kick")
    (alm / "Pool" / "Breaks" / "._junk.wav").write_bytes(b"not ours to sweep")
    render = tmp_path / "renders" / "squid_salmple"
    shutil.copytree(rendered[1], render)
    return alm, render


def _sync(tmp_path, alm, render, *extra):
    from fourier.cli import main
    return CliRunner().invoke(main, ["--db", str(tmp_path / "lib.db"), "sync", "squid_salmple",
                                     str(alm.parent), "--from", str(render), *extra])


def _flat(r) -> str:
    return " ".join(r.output.split())


def _users(alm: Path) -> dict[str, bytes]:
    return {k: v for k, v in _tree(alm).items()
            if not k.startswith(("Pool/Fourier/", "Set F-Brk/", "Set F-Chop/", "Set F-DnB/",
                                 "Set F-Drum/", "Set F-Keys/", "Set F-Rec/", "Set F-Rise/",
                                 "Set F-Scene/", "Set F-Tone/", "Set F-Wave/"))}


def _drop(render: Path, *dirs: str) -> None:
    """The render without these folders (a release with fewer banks)."""
    import shutil
    for d in dirs:
        shutil.rmtree(render / d)
    R.write_render_marker(render, "squid_salmple")


def test_sync_writes_only_fouriers_folders(tmp_path, stick):
    alm, render = stick
    before = _users(alm)
    r = _sync(tmp_path, alm, render)
    assert r.exit_code == 0, r.output
    assert _users(alm) == before                                # stock, user sets, user Pool
    ours = {k: v for k, v in _tree(alm).items() if k not in before}
    want = {k: v for k, v in _tree(render).items() if not k.startswith(".")}
    assert {k: v for k, v in ours.items() if not k.endswith(".fourier-card")} == want
    assert set(ours) - set(want) == {"Pool/Fourier/.fourier-card"}
    assert (alm / "Pool" / "Breaks" / "._junk.wav").exists()   # the sweep stays in our folders
    assert (alm / "Set F-Mine" / "Bank 1" / "1" / "._mine.wav").exists()
    assert f"{sum(1 for k in want if k.endswith('.wav'))} audio files on the card" in _flat(r)
    from fourier import safety
    sets, banks = safety.synced_units("squid_salmple", alm, alm.parent, ("Pool/Fourier",))
    assert sets == {"Set F-Brk", "Set F-Chop", "Set F-DnB", "Set F-Drum", "Set F-Keys",
                    "Set F-Rec", "Set F-Rise", "Set F-Scene", "Set F-Tone"}   # what it made
    assert "Set F-Brk/Bank 3" in banks and not any("Mine" in b for b in banks)


def test_a_set_fourier_didnt_make_is_left_alone_with_its_templates_banks(tmp_path, stick, monkeypatch):
    alm, render = stick
    monkeypatch.delenv("FOURIER_DEVICES")          # your own templates are read: the hint names them
    (alm / "Set F-Keys" / "Bank 1" / "3").mkdir(parents=True)
    (alm / "Set F-Keys" / "Bank 1" / "3" / "kick.wav").write_bytes(b"RIFF my kick")
    (alm / "Set F-Keys" / "Bank 1" / "info.txt").write_text("MY KIT")
    before = {k: v for k, v in _tree(alm).items() if k.startswith("Set F-Keys/")}
    for extra in ((), ("--overwrite-changed",), ("--delete",)):
        r = _sync(tmp_path, alm, render, *extra)
        assert r.exit_code == 0, r.output
        assert {k: v for k, v in _tree(alm).items() if k.startswith("Set F-Keys/")} == before
        assert ("Set F-Keys: on the stick, and this card's sync record doesn't list it, so Fourier "
                "can't tell who made it: left as it is") in _flat(r)
        assert (f"give the template another set in {Q.USER_TEMPLATES} (start it as a copy of the "
                "package's, the file `fourier devices show squid_salmple` names) and render "
                "again") in _flat(r)
    assert (alm / "Set F-Brk" / "Bank 1" / "info.txt").exists()


def test_a_bank_saved_on_the_module_is_kept_whole_even_with_overwrite_changed(tmp_path, stick):
    alm, render = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    bank = alm / "Set F-Brk" / "Bank 1"
    saved = bank / "1" / "B1break_01.wav"
    time.sleep(1.1)
    saved.write_bytes(saved.read_bytes()[:-4] + b"edit")        # the module saved the bank
    before = _tree(bank)
    for extra in ((), ("--overwrite-changed",)):
        r = _sync(tmp_path, alm, render, *extra)
        assert r.exit_code == 0, r.output
        assert _tree(bank) == before
        assert "Set F-Brk/Bank 1: saved on the module; kept as it is" in _flat(r)
        assert "move the bank folder out of its set" in _flat(r)


@pytest.mark.parametrize("how", ["renamed", "fallback"])
def test_a_bank_the_module_saved_under_other_names_is_not_put_back(tmp_path, stick, how):
    alm, render = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    bank = alm / "Set F-Brk" / "Bank 1"
    import shutil
    if how == "renamed":
        (bank / "1" / "B1break_01.wav").rename(bank / "1" / "SAVED001.wav")
    else:                                    # no numbered folder: the Chan-00x.wav fallback
        shutil.rmtree(bank / "1")
        (bank / "Chan-001.wav").write_bytes(b"RIFF saved")
    before = _tree(bank)
    for extra in ((), ("--overwrite-changed",)):
        r = _sync(tmp_path, alm, render, *extra)
        assert r.exit_code == 0, r.output
        assert _tree(bank) == before, extra
        assert "Set F-Brk/Bank 1: saved on the module" in _flat(r)


def test_a_bank_made_on_the_module_where_a_release_adds_one_is_kept(tmp_path, stick):
    alm, render = stick
    import shutil
    full = tmp_path / "full"
    shutil.copytree(render, full)
    _drop(render, "Set F-Brk/Bank 4")                           # release 1: three Brk banks
    assert _sync(tmp_path, alm, render).exit_code == 0
    mine = alm / "Set F-Brk" / "Bank 4"
    (mine / "1").mkdir(parents=True)
    (mine / "1" / "Chan-001.wav").write_bytes(b"RIFF my own")
    r = _sync(tmp_path, alm, full)                              # release 2 adds Bank 4
    assert r.exit_code == 0, r.output
    assert _tree(mine) == {"1/Chan-001.wav": b"RIFF my own"}
    assert "Set F-Brk/Bank 4: made on the module; kept as it is" in _flat(r)


def test_a_bank_the_render_still_has_is_replaced_whole(tmp_path, stick):
    alm, render = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    (render / "Set F-Brk" / "Bank 1" / "1" / "B1break_01.wav").rename(
        render / "Set F-Brk" / "Bank 1" / "1" / "B1break_09.wav")
    R.write_render_marker(render, "squid_salmple")
    r = _sync(tmp_path, alm, render)                            # no --delete
    assert r.exit_code == 0, r.output
    assert sorted(p.name for p in (alm / "Set F-Brk" / "Bank 1" / "1").iterdir()) == ["B1break_09.wav"]


def test_delete_removes_banks_the_render_dropped_and_keeps_saved_ones_whole(tmp_path, stick):
    alm, render = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    before = _users(alm)
    time.sleep(1.1)
    saved = alm / "Set F-Scene" / "Bank 2" / "3" / "S3clap_b.wav"
    saved.write_bytes(saved.read_bytes()[:-4] + b"edit")
    kept = _tree(alm / "Set F-Scene" / "Bank 2")
    # a new render with fewer banks: Brk keeps none, Scene loses its second bank
    _drop(render, "Set F-Brk", "Set F-Scene/Bank 2")
    r = _sync(tmp_path, alm, render, "--delete")
    assert r.exit_code == 0, r.output
    assert _users(alm) == before
    assert not (alm / "Set F-Brk").exists()                  # its banks went, then the set
    assert _tree(alm / "Set F-Scene" / "Bank 2") == kept        # saved: every channel stays
    assert "Set F-Scene/Bank 2: saved on the module; kept as it is" in _flat(r)
    assert (alm / "Set F-Scene" / "Bank 1" / "info.txt").exists()


def test_delete_is_refused_for_a_file_of_someone_elses_in_fouriers_pool_folder(tmp_path, stick):
    alm, render = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    (alm / "Pool" / "Fourier" / "mine.wav").write_bytes(b"RIFF mine")
    before = _tree(alm)
    r = _sync(tmp_path, alm, render, "--delete")
    assert r.exit_code == 1 and "Pool/Fourier/mine.wav" in r.output
    assert _tree(alm) == before


def test_a_sync_past_16_bank_sets_stops_before_writing(tmp_path, stick):
    alm, render = stick
    for i in range(5):                      # 7 sets of the user's and the default: 8
        (alm / f"Set U{i}").mkdir()
    before = _tree(alm)
    r = _sync(tmp_path, alm, render)
    assert r.exit_code == 1 and "the stick would end with 17 bank sets" in _flat(r)
    assert "the Squid takes 16. Fourier's on the stick: none." in _flat(r)
    assert _tree(alm) == before and not (alm / "Pool" / "Fourier").exists()


@pytest.mark.needs_case_sensitive_tmp
def test_a_sets_case_changed_on_a_stick_that_ignores_case_is_one_folder(tmp_path, stick, monkeypatch):
    """The template's set goes from F-Brk to F-brk on a FAT stick: one folder under two
    spellings (a link stands in for FAT here). It stays one set: nothing in it is deleted as
    an extra of itself, and the record keeps one spelling."""
    import os
    from fourier import safety
    alm, render = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    wavs = {k: v for k, v in _tree(alm / "Set F-Brk").items() if k.endswith(".wav")}
    (render / "Set F-Brk").rename(render / "Set F-brk")
    R.write_render_marker(render, "squid_salmple")
    os.symlink("Set F-Brk", alm / "Set F-brk")
    from .squid_module_sim import fat_card
    fat_card(monkeypatch)
    for extra in (("--dry-run",), (), ()):
        r = _sync(tmp_path, alm, render, "--delete", *extra)
        assert r.exit_code == 0 and r.exception is None, (extra, r.output)
        assert "*deleting Set F-Brk" not in r.output
        assert extra or "deleted 0" in _flat(r)
        assert {k: v for k, v in _tree(alm / "Set F-Brk").items() if k.endswith(".wav")} == wavs
    sets, banks = safety.synced_units("squid_salmple", alm, alm.parent, ("Pool/Fourier",))
    assert len([x for x in sets if x.casefold() == "set f-brk"]) == 1
    assert len([x for x in banks if x.casefold() == "set f-brk/bank 1"]) == 1


def test_a_link_named_like_a_set_is_never_written_through(tmp_path, stick):
    import os
    alm, render = stick
    (tmp_path / "elsewhere").mkdir()
    os.symlink(tmp_path / "elsewhere", alm / "Set F-Keys")
    r = _sync(tmp_path, alm, render)
    assert r.exit_code == 0 and not list((tmp_path / "elsewhere").iterdir())
    assert "Set F-Keys: on the stick" in _flat(r)


def test_finder_files_dont_keep_a_set_the_render_dropped(tmp_path, stick):
    from fourier import safety
    alm, render = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    (alm / "Set F-Brk" / ".DS_Store").write_bytes(b"finder")
    (alm / "Set F-Brk" / "._Bank 1").write_bytes(b"\x00\x05\x16\x07finder")
    _drop(render, "Set F-Brk")
    r = _sync(tmp_path, alm, render, "--delete")
    assert r.exit_code == 0, r.output
    assert not (alm / "Set F-Brk").exists()
    assert "Set F-Brk" not in safety.synced_units("squid_salmple", alm, alm.parent, ("Pool/Fourier",))[0]


def test_the_16_set_limit_counts_the_sets_a_delete_removes(tmp_path, stick):
    import shutil
    alm, render = stick
    shutil.rmtree(alm / "Set Mine")
    shutil.rmtree(alm / "Set F-Mine")
    for i in range(6):                       # 6 of the user's, 9 of Fourier's, the default: 16
        (alm / f"Set U{i}").mkdir()
    assert _sync(tmp_path, alm, render).exit_code == 0
    (render / "Set F-Tone").rename(render / "Set F-T2")    # a template's set renamed
    R.write_render_marker(render, "squid_salmple")
    before = _tree(alm)
    r = _sync(tmp_path, alm, render)                           # F-Tone stays: 17
    assert r.exit_code == 1 and "the stick would end with 17 bank sets" in _flat(r)
    assert ("Fourier's on the stick: Set F-Brk, Set F-Chop, Set F-DnB, Set F-Drum, Set F-Keys, "
            "Set F-Rec, Set F-Rise, Set F-Scene, Set F-Tone") in _flat(r)
    assert _tree(alm) == before
    r = _sync(tmp_path, alm, render, "--delete")               # F-Tone goes: 16
    assert r.exit_code == 0, r.output
    assert (alm / "Set F-T2").is_dir() and not (alm / "Set F-Tone").exists()


def test_a_delete_dry_run_lists_the_folders_the_run_removes(tmp_path, stick):
    alm, render = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    (alm / "Set F-Brk" / ".DS_Store").write_bytes(b"finder")
    _drop(render, "Set F-Brk", "Set F-Scene/Bank 2")
    d = _sync(tmp_path, alm, render, "--delete", "--dry-run")
    said = {x[len("*deleting "):-1] for x in d.output.splitlines()
            if x.startswith("*deleting ") and x.endswith("/")}
    before = {p.relative_to(alm).as_posix() for p in alm.rglob("*") if p.is_dir()}
    assert _sync(tmp_path, alm, render, "--delete").exit_code == 0
    after = {p.relative_to(alm).as_posix() for p in alm.rglob("*") if p.is_dir()}
    assert said == before - after and "Set F-Brk" in said and "Set F-Scene/Bank 2" in said


def test_the_16_set_limit_counts_only_sets_that_really_go(tmp_path, stick):
    """An empty folder left in a dropped bank keeps its set on the stick, so the set counts."""
    import shutil
    alm, render = stick
    shutil.rmtree(alm / "Set Mine")
    shutil.rmtree(alm / "Set F-Mine")
    for i in range(6):
        (alm / f"Set U{i}").mkdir()
    assert _sync(tmp_path, alm, render).exit_code == 0
    (alm / "Set F-Tone" / "Bank 1" / "9").mkdir()           # an empty slot folder
    (render / "Set F-Tone").rename(render / "Set F-T2")
    R.write_render_marker(render, "squid_salmple")
    before = _tree(alm)
    r = _sync(tmp_path, alm, render, "--delete")
    assert r.exit_code == 1 and "the stick would end with 17 bank sets" in _flat(r)
    assert _tree(alm) == before and not (alm / "Set F-T2").exists()


@pytest.mark.needs_case_sensitive_tmp
def test_a_set_renamed_in_case_copies_nothing_once_in_place(tmp_path, stick, monkeypatch):
    import os
    alm, render = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    (render / "Set F-Brk").rename(render / "Set F-brk")
    R.write_render_marker(render, "squid_salmple")
    os.symlink("Set F-Brk", alm / "Set F-brk")
    from .squid_module_sim import fat_card
    fat_card(monkeypatch)
    for _ in range(2):
        r = _sync(tmp_path, alm, render, "--delete")
        assert r.exit_code == 0, r.output
        assert "Copied 0, replaced 0, deleted 0" in _flat(r)


def _kit_bin() -> Q.Template:
    """A parts bin of the scenes' kit channels, 3 to 5 (the retired F-Kit's)."""
    return Q.Template("Kits", "F-Kit", "KIT", {3: {"role": "snare", "flags": ["cue_random"]},
                                              4: {"role": "hat", "flags": ["cue_random"]},
                                              5: {"role": "kick"}}, {})


def test_a_parts_bin_kit_without_a_kick_still_gets_a_bank(tmp_path):
    """A kit bin's lowest channel is the snare: a kit with no kick fills 3 and 4 and leaves the
    kick channel empty; a kit with no snare or clap is the one skipped."""
    man = json.loads((_master(tmp_path / "m") / "manifest.json").read_text())
    have = {f"{c}/{e['out']}" for g in ("categories", "sets") for c, cd in man[g].items()
            for e in cd["entries"]}
    es = man["sets"]["KITS"]["entries"]
    es[:] = [e for e in es if e["out"] != "kit-acme-b/Kick_B.wav"]
    kits = Q.fill(_kit_bin(), man, have)
    assert [sorted(b.chans) for b in kits] == [[3, 4, 5], [3, 4]]
    es[:] = [e for e in es if e["out"] != "kit-acme-b/Clap_B.wav"]
    assert len(Q.fill(_kit_bin(), man, have)) == 1


def _parts_bin(tmp_path, channels) -> tuple:
    """A parts bin with these channels of a layout with breaks on 1 and 2, a kit on 3 to 5 and
    stabs on 6 and 7, the test master's manifest and the master paths it holds."""
    f = tmp_path / "t.yaml"
    f.write_text("layout:\n  1: {role: break, choke: 2}\n  2: {role: break, choke: 1}\n"
                 "  3: {role: snare}\n  4: {role: hat}\n  5: {role: kick}\n  6: {role: stab}\n"
                 "  7: {role: stab}\n  8: {role: tonal}\n"
                 f"Mix: {{set: F-Mix, bank: M, channels: {channels}}}\n")
    t, = Q.load_templates(f)
    man = json.loads((_master(tmp_path / "m") / "manifest.json").read_text())
    have = {f"{c}/{e['out']}" for g in ("categories", "sets") for c, cd in man[g].items()
            for e in cd["entries"]}
    return t, man, have


def test_a_parts_bin_with_breaks_and_a_kit_fills_both(tmp_path):
    """The banks follow the break channels, and kits fill channels 3 to 5 in turn, one a bank,
    while there are kits."""
    t, man, have = _parts_bin(tmp_path, [1, 2, 3, 4, 5])
    banks = Q.fill(t, man, have)
    kits = [k for k in Q.kits(man) if Q.kit_hits(man, k, "snare", have)]
    assert len(banks) > len(kits) == 2
    for b, k in zip(banks, kits, strict=False):
        assert sorted(b.chans) == [1, 2, 3, 4, 5]
        assert b.chans[3] == Q.kit_hits(man, k, "snare", have)
        assert b.chans[5] == Q.kit_hits(man, k, "kick", have)
    assert not [b for b in banks[len(kits):] if set(b.chans) - {1, 2}]


def test_a_parts_bin_of_stabs_alone_has_banks(tmp_path):
    """Stabs size the banks when nothing else does: as many as their channels take, the last
    going round again."""
    t, man, have = _parts_bin(tmp_path, [6, 7])
    st = Q.stabs(man, have)
    banks = Q.fill(t, man, have)
    assert len(st) == 5 and [b.chans for b in banks] == [
        {6: [st[0]], 7: [st[1]]}, {6: [st[2]], 7: [st[3]]}, {6: [st[4]], 7: [st[0]]}]


# --- what the parts bins cover (the library review, 2026-12-12) --------------------------------

def test_a_cut_loop_keeps_a_power_of_two_bars(tmp_path):
    """The 11 s cap cut 116 real loops to 7, 6, 5 or 3 bars, which drift against a 16-step
    pattern when they loop. A cut loop now keeps the largest power of two of the bars that
    fit: an 8-bar loop at 170 (11.3 s) keeps 4, a 6-bar one at 120 keeps 4 of the 5 that fit."""
    d = _dev()
    for bpm, bars, keep in ((170.0, 8, 4), (120.0, 6, 4), (100.0, 5, 4), (174.0, 3, 3)):
        p = tmp_path / f"l{bpm}-{bars}.wav"
        _write(p, bars * 4 * 60 / bpm, bpm)
        plan = R.loop_plan(d, "DRUMLOOPS", {"bpm": bpm, "bpm_bars": bpm}, p)
        got = plan.get("cut_frames")
        assert (got is None) == (keep == bars), (bpm, bars, plan)
        if got is not None:
            assert got == int(keep * 4 * 60 / bpm * SR), (bpm, bars)
            assert len(plan["markers"]) == keep * 8          # an 8th each
    assert [R._pow2(n) for n in (0, 1, 2, 3, 5, 7, 8, 9)] == [0, 1, 2, 2, 4, 4, 8, 8]


def _tones_master() -> dict:
    """VOX, PADS, FX, SYNTH, STABS and PIANO with several families each, in the master's order
    the way a build lists them: a family's files together."""
    cats: dict = {}

    def add(cat, fam, n, **e):
        cats.setdefault(cat, {"entries": []})["entries"] += [
            dict(family=fam, out=f"{fam}/{fam}{i}.wav", **e) for i in range(n)]
    for f in ("sung", "shout", "chop"):
        add("VOX", f, 5)
    for f in ("air", "warm"):
        add("PADS", f, 5)
    for f in ("riser", "impact"):
        add("FX", f, 5)
    add("SYNTH", "lead", 4, retune=0.0, root_midi=96.0)          # C7: past the register
    add("SYNTH", "lead", 0)
    cats["SYNTH"]["entries"] += [dict(family="lead", out="lead/mid.wav", retune=-0.4, root_midi=48.4)]
    add("SYNTH", "bass", 3, retune=0.0, root_midi=36.0)
    add("STABS", "stab", 3, retune=1.0, root_midi=59.0)
    add("PIANO", "keys", 3, retune=0.0, root_midi=60.0)
    return {"categories": cats}


def test_tone_channels_go_round_the_families_and_categories():
    """F-Tone took each channel's first 99 files in the master's order: on a real library, 2 of
    7 vox families, 2 of 8 pad families and none of 654 FX files, and 4 of 12 synth families
    and no stabs or keys. Each channel now takes its families (and categories) in turn, and a
    tonal channel the one-shots playing within C2 to C5 first."""
    man = _tones_master()
    have = {f"{c}/{e['out']}" for c, cd in man["categories"].items() for e in cd["entries"]}
    vox = Q.singles(man, have, "vox")
    assert [p.split("/")[1] for p in vox[:6]] == ["sung", "shout", "chop"] * 2 and len(vox) == 15
    tex = Q.singles(man, have, "texture")      # two pads to each FX file
    assert [p.split("/")[1] for p in tex[:6]] == ["air", "warm", "riser", "air", "warm", "impact"]
    assert sorted(tex) == sorted(p for p in have if p.startswith(("PADS/", "FX/")))
    tonal = [u[0] for u in Q.tonal_units(man, have, 1)]
    assert tonal[:4] == ["SYNTH/lead/mid.wav", "STABS/stab/stab0.wav", "PIANO/keys/keys0.wav",
                         "SYNTH/bass/bass0.wav"]
    assert tonal.index("SYNTH/lead/lead0.wav") > tonal.index("SYNTH/lead/mid.wav")
    assert sorted(tonal) == sorted(p for p in have if p.split("/")[0] in Q.TONAL)
    t = {x.name: x for x in Q.load_templates()}["Tones"]
    said: list[str] = []
    banks = Q.fill(Q.Template("T", "F-T", "T", t.channels, {}, banks=4), man, have, said.append)
    assert [b.chans[7][0].split("/")[1] for b in banks] == ["air", "warm", "riser", "air"]
    assert said == ["  Set F-T: 10 tonal files didn't fit in its 4 banks",     # 14 of them
                    "  Set F-T: 11 vox files didn't fit in its 4 banks",
                    "  Set F-T: 16 texture files didn't fit in its 4 banks"]


def test_a_kit_channel_holds_one_drum_and_only_its_takes(tmp_path):
    """#223 gave a snare channel without takes the kit's claps, toms and perc as cue sets
    picked by knob or CV (and a hat channel its open hats and cymbals), with no random cue.
    Picking a snare or a tom by CV on one channel isn't a friendly way to play: a cue set now
    only ever holds a take of the channel's one drum, a hit without takes plays alone, and
    every channel keeps the template's random cue. Another drum gets its own gate (F-Drum)."""
    kit = Q.Kit("k", {"snare": [("KITS/k/sn.wav", "SNARES/s/sn.wav")],
                      "clap": [("KITS/k/cl.wav", "CLAPS/c/cl.wav")],
                      "tom": [("KITS/k/tom.wav", "TOMS/t/tom.wav")],
                      "hat": [("KITS/k/ch.wav", "HATS/h/ch.wav")],
                      "hat_open": [("KITS/k/oh.wav", "HATS/h/oh.wav")],
                      "cymbal": [("KITS/k/ride.wav", "CYMBALS/c/ride.wav")]})
    man = {"sets": {"KITS": {"entries": [dict(family="k", out="ch2.wav", take_of="KITS/k/ch.wav")]}}}
    have = {p for hs in kit.hits.values() for p, _ in hs} | {"KITS/ch2.wav"}
    assert Q.kit_hits(man, kit, "snare", have) == ["KITS/k/sn.wav"]
    assert Q.kit_hits(man, kit, "hat", have) == ["KITS/k/ch.wav", "KITS/ch2.wav"]
    assert [Q.kit_hits(man, kit, r, have) for r in ("clap", "tom", "hat_open", "cymbal", "perc")] == [
        ["KITS/k/cl.wav"], ["KITS/k/tom.wav"], ["KITS/k/oh.wav"], ["KITS/k/ride.wav"], []]
    clapless = Q.Kit("c", {"clap": kit.hits["clap"]})
    assert Q.kit_hits(man, clapless, "snare", have) == ["KITS/k/cl.wav"]   # its clap stands in
    assert Q.kit_hits(man, clapless, "snare", have, exact=True) == []     # beside a clap channel
    t = {x.name: x for x in Q.load_templates()}
    for tpl in (t["Scenes"], t["Drums"]):
        for ch, c in tpl.channels.items():
            if "cue_random" in (c.get("flags") or ()):
                assert Q.channel(tpl, ch, 100, Q.hit_cues([50, 50])).channel_flags == SM.CUE_RANDOM


def test_f_drum_puts_one_drum_on_each_gate():
    """F-Drum is a whole kit, one drum per gate: clap, tom, snare, closed hat, kick, open hat,
    cymbal and perc. Snare, closed hat and kick sit where the scenes have them (3, 4, 5), the
    closed hat chokes the open hat, and its own CV map leaves the break CV (cue set) off."""
    t = {x.name: x for x in Q.load_templates()}["Drums"]
    assert {ch: c["role"] for ch, c in t.channels.items()} == {
        1: "clap", 2: "tom", 3: "snare", 4: "hat", 5: "kick", 6: "hat_open", 7: "cymbal", 8: "perc"}
    assert t.channels[4]["choke"] == 6 and (t.set, t.bank) == ("F-Drum", "{kit}")
    assert not any("cue_set" in a for alist in t.cv.values() for a in alist)
    assert set(t.cv) == {2, 4} and t.cv[4] == [{"to": [1, 2, 3, 4, 6], "decay": 40}]
    hits = {"kick": "KICKS", "snare": "SNARES", "clap": "CLAPS", "hat": "HATS", "hat_open": "HATS",
            "tom": "TOMS", "perc": "PERC", "cymbal": "CYMBALS"}
    kit = Q.Kit("k", {r: [(f"{c}/k/{r}.wav", f"{c}/k/{r}.wav")] for r, c in hits.items()})
    have = {p for hs in kit.hits.values() for p, _ in hs}
    (bank,) = Q.fill(t, {"categories": {}}, have, kit_list=[kit])
    assert {ch: ps[0].rsplit("/", 1)[1] for ch, ps in bank.chans.items()} == {
        1: "clap.wav", 2: "tom.wav", 3: "snare.wav", 4: "hat.wav", 5: "kick.wav",
        6: "hat_open.wav", 7: "cymbal.wav", 8: "perc.wav"}
    own = [r for r in Q.ROLES if r != "atmos"]           # it shares texture's: 26 letters
    assert len({Q.ROLE_LETTER[r] for r in own}) == len(own)


# --- more kits for the Squid, and scene kits by tempo ------------------------------------------

def _kit_packs_manifest() -> dict:
    """00_KITS with one kit, and three packs whose one-shots the build kept but 00_KITS didn't
    take (past its KIT_COUNT, or short of a tom): Fast (with 10 loops at 170), Slow (with 10 at
    125) and Plain (no loops); Thin has no closed hat and Shut no open hat."""
    cats: dict = {}

    def add(cat, pack, name, **e):
        cats.setdefault(cat, {"entries": []})["entries"].append(dict(
            family=pack.lower(), out=f"{pack.lower()}/{name}.wav", src=f"Acme/{pack}/{name}.wav", **e))
    for pack in ("Fast", "Slow", "Plain", "Thin", "Shut"):
        add("KICKS", pack, f"{pack}_Kick_1")
        add("SNARES", pack, f"{pack}_Snare_1")
        add("CLAPS", pack, f"{pack}_Clap_1")
        if pack != "Thin":
            add("HATS", pack, f"{pack}_Closed_Hat_1")
        if pack != "Shut":
            add("HATS", pack, f"{pack}_Open_Hat_1", band="open")
    for pack, bpm in (("Fast", 170.0), ("Slow", 125.0)):
        for i in range(10):
            add("DRUMLOOPS", pack, f"{pack}_Loop_{i}", bpm=bpm, bpm_bars=bpm, bars=2.0)
    kit = [dict(family="kit-own", out="kit-own/Own_Kick.wav", src="Acme/Own/Own_Kick.wav",
                came_from="KICKS/own/Own_Kick.wav"),
           dict(family="kit-own", out="kit-own/Own_Snare.wav", src="Acme/Own/Own_Snare.wav",
                came_from="SNARES/own/Own_Snare.wav"),
           dict(family="kit-own", out="kit-own/Own_Hat.wav", src="Acme/Own/Own_Hat.wav",
                came_from="HATS/own/Own_Hat.wav")]
    for e in kit:
        c, rel = e["came_from"].split("/", 1)
        cats.setdefault(c, {"entries": []})["entries"].append(dict(family="own", out=rel, src=e["src"]))
    return {"categories": cats, "sets": {"KITS": {"entries": kit}}}


def test_the_squid_gets_kits_past_00_kits():
    """The kit channels stopped at 00_KITS' 26 kits, though a real library has many more packs
    with a kick, a snare and hats. The Squid's kit channels take 00_KITS first, then the kits
    the build's kit plan makes past its count from packs with a kick, a snare and a closed and
    an open hat (their hits the master's category files), up to a set's 99 banks; a pack
    without either hat makes none, so F-Drum's choked hat pair is never half empty."""
    man = _kit_packs_manifest()
    have = {f"{c}/{e['out']}" for g in ("categories", "sets") for c, cd in man[g].items()
            for e in cd["entries"]}
    got = Q.squid_kits(man, have)
    assert [k.name for k in got] == ["kit-own", "kit-fast", "kit-plain", "kit-slow"]
    fast = got[1]
    assert fast.first("kick") == ("KICKS/fast/Fast_Kick_1.wav", "KICKS/fast/Fast_Kick_1.wav")
    assert Q.kit_hits(man, fast, "snare", have) == ["SNARES/fast/Fast_Snare_1.wav"]
    assert Q.kit_hits(man, fast, "clap", have) == ["CLAPS/fast/Fast_Clap_1.wav"]
    t = {x.name: x for x in Q.load_templates()}["Drums"]
    banks = Q.fill(t, man, have)            # the kits filling the most gates first
    assert [b.kit for b in banks] == ["kit-fast", "kit-plain", "kit-slow", "kit-own"]
    assert banks[0].chans[5][0] == "KICKS/fast/Fast_Kick_1.wav"
    assert banks[0].chans[6] == ["HATS/fast/Fast_Open_Hat_1.wav"]
    assert [t.bank_name(n, None, b.kit) for n, b in enumerate(banks, 1)] == [
        "fast 01", "plain 02", "slow 03", "own 04"]
    assert Q.kit_tempos(man, got) == {"kit-own": None, "kit-fast": 170.0,
                                      "kit-plain": None, "kit-slow": 125.0}


def test_a_scene_takes_a_kit_made_for_its_tempo_first():
    """Scenes took kits in turn, so a jungle scene could get a kit from a house pack. A new
    scene takes the kit the fewest new scenes have, and among those one whose packs' loops sit
    in the scene's band first, then one with no such tempo, then the rest."""
    from fourier.packs import squid_scenes as S
    man = _kit_packs_manifest()
    have = {f"{c}/{e['out']}" for g in ("categories", "sets") for c, cd in man[g].items()
            for e in cd["entries"]}
    t = {x.name: x for x in Q.load_templates()}["Scenes"]
    got = S.fill(t, man, have, [], set(), log=lambda m: None, max_s=11)
    kick: dict = {}
    for s in got:                                        # each band's first scene
        kick.setdefault(s.tempo, s.chans[5][0].split("/")[1])
    assert kick[125.0] == "slow" and kick[170.0] == "fast"


# --- the sampler bins: wavetables, vocal chops, riser snap, recording ---------------------------

def test_sampler_channel_keys_set_the_busy_chunk_and_are_checked(tmp_path):
    """A template channel can set its loop mode, crossfade, reverse, level, attack, decay and
    e_trig (a channel, self or the trigger jack), stored the way SquidManager stores them."""
    t = Q.Template("X", "F-X", "X", {
        5: {"role": "crash", "reverse": True, "e_trig": 6},
        6: {"role": "wavetable", "loop": "gate", "level": 20, "attack": 1, "decay": 50, "xfade": 5},
        7: {"role": "riser", "e_trig": "out"}, 8: {"role": "wavetable", "e_trig": "self"}}, {})
    c5, c6, c7, c8 = (Q.channel(t, ch, 100) for ch in (5, 6, 7, 8))
    assert (c5.reverse, c5.e_trig) == (1, 6) and (c7.e_trig, c8.e_trig) == (9, 8)
    assert (c6.loop_mode, c6.level, c6.attack, c6.decay, c6.xfade) == (3, 13107, 655, 32768, 5)
    assert Q.panel_raw(30) == SM.SquidChannel.new(0, 0).level         # the module's own 30
    f = tmp_path / "t.yaml"
    for bad, why in (("X: {set: F-X, bank: X, channels: {7: {role: riser, e_trig: 8, loop: loop}}}",
                      "never stops"),
                     ("X: {set: F-X, bank: X, channels: {7: {role: riser, e_trig: 9}}}", "e_trig"),
                     ("X: {set: F-X, bank: X, channels: {7: {role: riser, loop: forever}}}", "loop one of"),
                     ("X: {set: F-X, bank: X, channels: {7: {role: riser, level: 120}}}", "level 0 to 99"),
                     ("X: {set: F-X, bank: X, scenes: true, channels: {1: {role: break}, "
                      "8: {role: wavetable}}}", "a scene holds no wavetable")):
        f.write_text(bad)
        with pytest.raises(Q.TemplateError, match=why):
            Q.load_templates(f)


def _sine(n, harmonics=1):
    t = np.arange(n) / n
    return sum(np.sin(2 * np.pi * h * t) / h for h in range(1, harmonics + 1))


def test_a_wavetable_is_64_cycles_of_337_samples_in_tune_at_c3():
    """ALM's own wavetable banks: 64 single cycles end to end, a cue set each (CV on the cue set
    scans the table). Their cycles are 256 samples, which plays F3 23 cents flat on a quantized
    channel; Fourier's are 337 (130.86 Hz, C3), resampled keeping the harmonics, DC removed."""
    ys = [_sine(2048, h) + 0.2 for h in (1, 3, 9)]          # three single cycles, an offset
    y, cues = Q.wavetable_audio(ys, [(0, False)] * 3)
    assert len(y) == 64 * 337 and y.dtype == np.int16 and len(cues) == 64
    assert cues[0] == SM.CueSet(0, 0, 2 * 337) and cues[-1] == SM.CueSet(2 * 63 * 337, 2 * 63 * 337, 2 * 64 * 337)
    first = y[:337].astype(float)
    spec = np.abs(np.fft.rfft(first))
    assert int(np.argmax(spec)) == 1 and abs(first.mean()) < 50     # one cycle a frame, no DC
    assert abs(44100 / 337 - 130.81) < 0.1                        # C3 within a cent
    assert np.max(np.abs(y)) == round(Q.WT_PEAK * 32767)
    # loose single cycles go dark to bright; a smooth table is interpolated between them
    bright = [Q._centroid(y[i * 337:(i + 1) * 337].astype(float)) for i in (0, 32, 63)]
    assert bright[0] < bright[1] < bright[2]
    # a stepped (gritty) table repeats its cycles instead
    ys2 = [_sine(256), _sine(256, 5)]
    st, _c = Q.wavetable_audio(ys2, [(0, True)] * 2)
    assert np.array_equal(st[:337], st[31 * 337:32 * 337]) and not np.array_equal(st[:337], st[32 * 337:33 * 337])


def test_a_wavetable_takes_its_frame_size_from_the_name_and_keeps_an_authored_order():
    """A file named "(128x10)" holds 10 frames of 128 even when it's a sample short (1279); a
    folder whose name gives a frame size keeps its files' order; a file of 2048-sample frames
    splits into them; a file that's none of these and too long for one cycle gives nothing."""
    five = np.concatenate([_sine(128, h) for h in (9, 1, 5, 3, 7, 2, 4, 6, 8, 1)])[:1279]
    assert [len(f) for f in Q._frames(five, 128)] == [128] * 10
    assert [len(f) for f in Q._frames(np.zeros(4096), 0)] == [4096]
    assert [len(f) for f in Q._frames(np.zeros(10000), 0)] == []
    assert [len(f) for f in Q._frames(np.zeros(5 * 2048), 0)] == [2048] * 5
    y, _c = Q.wavetable_audio([five], [(128, False)])
    harm = [int(np.argmax(np.abs(np.fft.rfft(y[i * 337:(i + 1) * 337].astype(float)))[1:])) + 1
            for i in (0, 63)]
    assert harm == [1, 1]          # each frame's loudest harmonic is its fundamental
    # frames cut two periods long (some FM tables) play at one cycle a frame, not an octave up
    twice = [np.tile(_sine(512, h), 2) for h in (1, 3)]
    assert Q._repeats(twice) == 2 and Q._repeats([_sine(1024, 3)]) == 1
    y2, _c = Q.wavetable_audio(twice, [(0, False)] * 2)
    assert int(np.argmax(np.abs(np.fft.rfft(y2[:337].astype(float)))[1:])) + 1 == 1
    man = {"categories": {"WAVES": {"entries": [
        dict(family="cycle-a", out=f"cycle-a/w_{n}.wav", src=f"Acme/Tables/Glass (4096x3)/w_{n}.wav")
        for n in (10, 2, 1)] + [
        dict(family="cycle-b", out="cycle-b/lone.wav", src="Acme/Lone/lone.wav"),
        dict(family="table-grit", out="table-grit/g.wav", src="Acme/Grit/g_1024.wav")]}}}
    have = {f"WAVES/{e['out']}" for e in man["categories"]["WAVES"]["entries"]}
    assert Q.wave_tables(man, have) == [
        ["WAVES/cycle-a/w_1.wav", "WAVES/cycle-a/w_2.wav", "WAVES/cycle-a/w_10.wav"],
        ["WAVES/table-grit/g.wav"], ["WAVES/cycle-b/lone.wav"]]
    hints = Q.wave_hints(man)
    assert hints["WAVES/cycle-a/w_1.wav"] == (4096, False)
    assert hints["WAVES/table-grit/g.wav"] == (1024, True) and hints["WAVES/cycle-b/lone.wav"] == (0, False)


def test_the_sampler_pools_pick_chops_impacts_crashes_risers_and_phrases():
    man = {"categories": {
        "VOX": {"entries": [dict(family="shouts", out=f"shouts/s{i}.wav") for i in range(15)]
                + [dict(family="phr", out="phr/p.wav", loop_row=True),
                   dict(family="sing", out="sing/c.wav", retune=0.0, root_midi=60.0)]},
        "FX": {"entries": [dict(family="riser-build", out="riser-build/up.wav"),
                           dict(family="downlifter-fall", out="downlifter-fall/riser_down.wav"),
                           dict(family="noise", out="noise/Uplift_3.wav"),
                           dict(family="boom", out="boom/b1.wav", labels=["fx.impact"]),
                           dict(family="boom", out="boom/tom.wav", labels=["tom"])]},
        "CYMBALS": {"entries": [dict(family="crash-bright", out="crash-bright/c.wav"),
                                dict(family="ride-x", out="ride-x/r.wav", labels=["cymbal.crash"])]}}}
    have = {f"{c}/{e['out']}" for c, cd in man["categories"].items() for e in cd["entries"]}
    chops = Q.sampler_pool(man, have, "chops", 1)
    assert [len(u[0]) for u in chops] == [12, 1, 3]       # one family's, 12 a channel, in turn
    assert Q.sampler_pool(man, have, "phrase", 1) == [[["VOX/phr/p.wav"]]]
    assert Q.sampler_pool(man, have, "sung", 1) == [[["VOX/sing/c.wav"]]]
    assert Q.sampler_pool(man, have, "riser", 1) == [[["FX/riser-build/up.wav"]], [["FX/noise/Uplift_3.wav"]]]
    assert Q.sampler_pool(man, have, "impact", 1) == [[["FX/boom/b1.wav"]]]
    assert Q.sampler_pool(man, have, "crash", 2) == [[["CYMBALS/crash-bright/c.wav"]] * 2]
    t = {x.name: x for x in Q.load_templates()}["Rise"]
    banks = Q.fill(t, man, have)
    assert len(banks) == 2 and banks[0].chans[5] == banks[0].chans[6] == ["CYMBALS/crash-bright/c.wav"]
    assert banks[0].chans[7] == ["FX/riser-build/up.wav"] and banks[1].chans[7] == ["FX/noise/Uplift_3.wav"]
    assert banks[1].chans[5] == banks[1].chans[6] == banks[0].chans[5]      # round again
    assert banks[1].chans[8] == banks[0].chans[8] == ["FX/boom/b1.wav"]


def test_a_phrase_is_cut_at_its_onsets_and_a_riser_lands_every_length_on_its_end():
    sr = SM.SAMPLE_RATE
    y = np.zeros(sr * 2, dtype=np.float64)
    for at in (0.0, 0.5, 1.2):
        n = int(at * sr)
        y[n:n + 4000] = np.sin(np.arange(4000) / 4000 * 2 * np.pi * 40) * np.exp(-np.arange(4000) / 800)
    cues = Q.onset_cues(np.round(y * 20000).astype(np.int16))
    starts = [c.start // 2 for c in cues]
    assert len(cues) == 3 and all(abs(s - t * sr) < 0.01 * sr for s, t in zip(starts, (0.0, 0.5, 1.2), strict=True))
    assert [c.end for c in cues] == [cues[1].start, cues[2].start, 2 * len(y)]
    assert Q.riser_cues(800) == [SM.CueSet(0, 0, 1600), SM.CueSet(800, 800, 1600),
                                 SM.CueSet(1200, 1200, 1600), SM.CueSet(1400, 1400, 1600)]


def test_the_sampler_bins_render(rendered):
    """F-Chop packs the shouts on 6, a random one a trigger; F-Rise's riser on 7 carries its
    four landing cue sets and E-Triggers 8; F-Rec is one bank of empty buffers with their
    settings (a looper on 7, a chromatic takes channel on 8, CV 1 picking takes)."""
    _m, out, _r, lines = rendered
    chop = _bank(out, "Set F-Chop", 1)[0][6]
    y, h, _b = SM.read_wav(chop, 5)
    assert chop.name.startswith("A6shout") and len(h.cue_sets) == 2 and h.channel_flags == SM.CUE_RANDOM
    riser = _bank(out, "Set F-Rise", 1)[0][7]
    y, h, _b = SM.read_wav(riser, 6)
    assert riser.name == "R7riser_qzv.wav" and h.e_trig == 8 and len(h.cue_sets) == 4
    assert {c.end for c in h.cue_sets} == {2 * len(y)} and (h.cv[(0, 11)].enabled is True)
    rec = out / "Set F-Rec" / "Bank 1"
    assert sorted(p.name for p in rec.iterdir()) == ["chan-00%d.wav" % c for c in range(1, 9)] + ["info.txt"]
    y7, h7, _b = SM.read_wav(rec / "chan-007.wav", 6)
    y8, h8, _b = SM.read_wav(rec / "chan-008.wav", 7)
    assert len(y7) == len(y8) == 0 and (h7.loop_mode, h7.xfade, h7.attack) == (3, 5, 655)
    assert h8.quant == 1 and (0, 11) in h8.cv
    assert not [x for x in lines if "F-Rec" in x and "left empty" in x]


def test_f_wave_renders_tables_from_the_pool(tmp_path):
    """WAVES files in the master make F-Wave banks: 6 and 7 gate-looped notes, 8 running free
    (it E-Triggers itself), 64 cue sets of 337 samples each, chromatic, level 20, CV 1 on the
    cue set."""
    master = _master(tmp_path / "master")
    man = json.loads((master / "manifest.json").read_text())
    es = []
    for k, (fam, folder) in enumerate((("cycle-a", "A"), ("cycle-a", "A"), ("table-b", "B (256x4)"))):
        rel = f"{fam}/w{k}.wav"
        p = master / "WAVES" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p), (_sine(1024, k + 1) * 0.5).astype("float32"), SR, subtype="PCM_16")
        es.append(dict(family=fam, out=rel, src=f"Acme/{folder}/w{k}.wav",
                       out_md5=hashlib.md5(p.read_bytes()).hexdigest()))
    man["categories"]["WAVES"] = {"entries": es, "files": len(es)}
    (master / "manifest.json").write_text(json.dumps(man))
    R.render_master_to_device(master, _dev(), tmp_path / "out", log=lambda m: None)
    chans, info = _bank(tmp_path / "out", "Set F-Wave", 1)
    assert info == b"WAVE 01" and sorted(chans) == [6, 7]
    for ch, f in chans.items():
        y, h, _b = SM.read_wav(f, ch - 1)
        assert len(y) == 64 * 337 and len(h.cue_sets) == 64 and h.quant == 1 and h.level == 13107
        assert (h.loop_mode, h.e_trig) == (3, 0) and (0, 11) in h.cv
    assert Q.channel({x.name: x for x in Q.load_templates()}["Waves"], 8, 10).e_trig == 8


def test_the_curated_pool_keeps_the_banks_whole(tmp_path, monkeypatch):
    """The Squid's Pool is curated for a 4 GB stick: paths.pool_categories keep the drums,
    breaks, tonal one-shots, vox and FX a channel takes on the fly (the SLICE set and the
    phrases aren't rendered at all, wavetables only feed F-Wave), and paths.pool_family_max
    keeps 24 files a family folder, breaks aside. What the cap leaves out is still rendered
    for the bank sets, which keep their own copies. verify --render expects what the Pool
    keeps."""
    d = _dev(curated=True)
    assert d.pool_categories and "WAVES" not in d.pool_categories
    assert {"PADS", "SYNTH", "PIANO", "DRUMLOOPS"} <= set(d.pool_categories)
    assert d.pool_family_max == {"default": 24, "DRUMLOOPS": None}
    assert (R.family_max(d, "KICKS"), R.family_max(d, "DRUMLOOPS"), R.family_max(_dev(), "KICKS")) == (
        24, None, None)
    master = _master(tmp_path / "master")
    d.pool_family_max = {"default": 1, "DRUMLOOPS": None}       # the test master's families are small
    keep = json.loads((master / "manifest.json").read_text())["categories"]["SYNTH"]["entries"][-1]
    monkeypatch.setattr(R, "_keep_sources", lambda: {keep["src"]})     # rated Keep: the last one
    lines: list[str] = []
    r = R.render_master_to_device(master, d, tmp_path / "out", log=lines.append)
    out = tmp_path / "out"
    pool = out / "Pool" / "Fourier"
    cats = sorted(p.name for p in pool.iterdir())
    assert "08_DRUMLOOPS" in cats and not [c for c in cats if "SLICE" in c or "PHRASES" in c]
    for fam in (p for c in pool.iterdir() for p in c.iterdir() if p.is_dir()):
        n = len(list(fam.glob("*.wav")))
        assert n >= 1 and (n == 1 or fam.parent.name == "08_DRUMLOOPS"), fam
    assert len(list((pool / "08_DRUMLOOPS").rglob("*.wav"))) > 2     # breaks keep every loop
    assert [p.name for p in pool.glob("*_SYNTH/*/*.wav")] == [Path(keep["out"]).name.lower()]
    assert any("past paths.pool_family_max" in x for x in lines), lines
    tone = _bank(out, "Set F-Tone", 1)[0]
    assert tone[7].name == "X7long_pad.wav" and tone[8].name == "T8lead_1.wav"   # banks keep them
    assert not list(out.rglob("qzv_line_c.wav"))           # PHRASES: not on the Squid at all
    assert r["banks"]["banks"] == 22
    from fourier.packs.verify import FAIL
    from fourier.packs.verify.device import check_render
    assert not [x for x in check_render(master, out, d) if x.level == FAIL]
    full = _dev()
    assert R.pool_category(full, "WAVES") and not R.pool_category(d, "WAVES")


def test_a_capped_pool_folder_keeps_locked_then_keep_rated_then_each_pack_in_turn():
    """pool_capped: a family past its cap keeps its locked files, then the ones rated Keep,
    then its packs' files in turn in the master's order, so a short folder reaches every pack;
    breaks with no cap keep all."""
    from fourier.packs.device_lock import MasterFile
    d = _dev(curated=True)
    d.pool_family_max = {"default": 3, "DRUMLOOPS": None}

    def mf(cat, pack, name):
        return MasterFile(key=f"{cat}|V/{pack}/{name}.wav", master=f"{cat}/fam/{name}.wav", md5=None,
                          category=cat, family="fam", stem=name)
    files = [mf("KICKS", "A", f"a{i}") for i in range(4)] + [mf("KICKS", "B", f"b{i}") for i in range(2)]
    files += [mf("DRUMLOOPS", "A", f"l{i}") for i in range(9)]
    keep = lambda fs: sorted(f.stem for f in fs if f.key not in R.pool_capped("/nowhere", files, d,
                                                                             rated, locked))
    rated, locked = set(), set()
    assert keep(files[:6]) == ["a0", "a1", "b0"]                       # A, B, A in turn
    rated = {"V/A/a3.wav"}
    assert keep(files[:6]) == ["a0", "a3", "b0"]
    locked = {"KICKS|V/B/b1.wav"}
    assert keep(files[:6]) == ["a0", "a3", "b1"]
    assert not R.pool_capped("/nowhere", files[6:], d)                # breaks: no cap
    assert not R.pool_capped("/nowhere", files, _dev())                # no cap set: none


# --- the pre-cut review: kits named and whole, breaks varied, keys ---------------------------

def test_a_plan_kit_that_is_an_earlier_kit_again_is_left_out(monkeypatch):
    """The kit plan can name a kit 00_KITS already holds another way (a real render had the
    same rytm kit in banks 23 and 29): a plan kit whose files are mostly an earlier kit's is
    left out."""
    man = _kit_packs_manifest()
    for cat, name in (("CLAPS", "Own_Clap"), ("HATS", "Own_Open_Hat")):    # Own as a pack, whole
        man["categories"].setdefault(cat, {"entries": []})["entries"].append(dict(
            family="own", out=f"own/{name}.wav", src=f"Acme/Own/{name}.wav",
            **({"band": "open"} if "Open" in name else {})))
    for e in man["sets"]["KITS"]["entries"]:                  # 00_KITS calls it another name
        e["family"], e["out"] = "kit-house", e["out"].replace("kit-own", "kit-house")
    have = {f"{c}/{e['out']}" for g in ("categories", "sets") for c, cd in man[g].items()
            for e in cd["entries"]}
    names = [k.name for k in Q.squid_kits(man, have)]
    assert names == ["kit-house", "kit-fast", "kit-plain", "kit-slow"], names
    monkeypatch.setattr(Q, "SAME_KIT", 1.01)                   # never the same: Own comes back
    assert "kit-own" in [k.name for k in Q.squid_kits(man, have)]


def test_bank_names_name_the_kit_and_a_template_checks_it(tmp_path):
    assert Q.kit_short("kit-acme-tape", 5) == "acmet" and Q.kit_short("kit-909", 5) == "909"
    assert Q.kit_short(None, 5) == "kit"
    t = Q.Template("D", "F-D", "{kit}", {3: {"role": "snare"}}, {})
    assert t.bank_name(7, None, "kit-808-qzv") == "808qz 07"
    t2 = Q.Template("D", "F-D", "D{kit}", {3: {"role": "snare"}}, {})
    assert t2.bank_name(12, None, "kit-909") == "D909 12" and len(t2.bank_name(1, None, "kit-abcdefg")) == 8
    f = tmp_path / "t.yaml"
    f.write_text("V: {set: F-V, bank: '{kit}', channels: {6: {role: vox}}}\n")
    with pytest.raises(Q.TemplateError, match="with kit channels"):
        Q.load_templates(f)


def test_break_banks_take_keep_rated_breaks_first_then_each_family_in_turn():
    """A real render spent a tempo's banks on its first family or two (master order); within
    a tempo, units with a break rated Keep come first, then the families in turn."""
    units = [(170.0, ["DRUMLOOPS/a/1.wav", "DRUMLOOPS/a/2.wav"]),
             (170.0, ["DRUMLOOPS/a/3.wav", "DRUMLOOPS/a/4.wav"]),
             (170.0, ["DRUMLOOPS/b/1.wav", "DRUMLOOPS/b/2.wav"]),
             (170.0, ["DRUMLOOPS/c/1.wav", "DRUMLOOPS/c/2.wav"]),
             (120.0, ["DRUMLOOPS/d/1.wav", "DRUMLOOPS/d/2.wav"])]
    src = {p: f"V/{p}" for _t, ps in units for p in ps}
    got = Q.varied(units, src)
    assert [u[1][0] for u in got] == ["DRUMLOOPS/d/1.wav", "DRUMLOOPS/a/1.wav", "DRUMLOOPS/b/1.wav",
                                      "DRUMLOOPS/c/1.wav", "DRUMLOOPS/a/3.wav"]
    got = Q.varied(units, src, {"V/DRUMLOOPS/c/2.wav"})
    assert [u[1][0] for u in got][1:3] == ["DRUMLOOPS/c/1.wav", "DRUMLOOPS/a/1.wav"]
    assert [u[1][0] for u in Q.spread(got, 3)] == ["DRUMLOOPS/d/1.wav", "DRUMLOOPS/c/1.wav",
                                                   "DRUMLOOPS/a/1.wav"]


def test_f_keys_holds_keys_a_pad_and_a_synth_each_tuned_and_chromatic():
    """F-Keys: a PIANO one-shot on 6, a PADS one that loops while its gate is high on 7 and a
    SYNTH one on 8, each one whose pitch the build knows (tuned to C), chromatic, so V/Oct
    plays them in key. A pad of unknown pitch stays out."""
    t = {x.name: x for x in Q.load_templates()}["Keys"]
    assert (t.set, {ch: c["role"] for ch, c in t.channels.items()}) == (
        "F-Keys", {6: "keys", 7: "pad", 8: "synth"})
    assert all(c["quant"] == "chromatic" for c in t.channels.values()) and t.channels[7]["loop"] == "gate"

    def e(fam, name, retune=0.0):
        return dict(family=fam, out=f"{fam}/{name}.wav", src=f"V/{name}.wav", retune=retune, root_midi=60)
    man = {"categories": {"PIANO": {"entries": [e("rhodes", "Rh_1")]},
                          "PADS": {"entries": [e("warm", "Pad_1"), e("warm", "Pad_2", None)]},
                          "SYNTH": {"entries": [e("lead", "Ld_1"), e("lead", "Ld_2")]}}}
    have = {f"{c}/{x['out']}" for c, cd in man["categories"].items() for x in cd["entries"]}
    banks = Q.fill(t, man, have)
    assert [b.chans for b in banks] == [
        {6: ["PIANO/rhodes/Rh_1.wav"], 7: ["PADS/warm/Pad_1.wav"], 8: ["SYNTH/lead/Ld_1.wav"]},
        {8: ["SYNTH/lead/Ld_2.wav"]}]
    ch = Q.channel(t, 7, 100)
    assert (ch.quant, ch.loop_mode) == (1, 3)


# --- the second pre-cut review ------------------------------------------------------------------

def test_a_hit_named_for_another_drum_takes_no_gate():
    """F-Drum showed a "perc_zorbl" on the tom gate and a "tom_qzv" on perc: the master filed
    them there, but a gate holds one drum, so a hit whose name says another drum stays off
    (an unnamed one is taken as filed; a shaker or tambourine is perc, and a hat isn't)."""
    assert Q.named_otherwise("tom", "TOMS/t/perc_zorbl_08.wav")
    assert Q.named_otherwise("perc", "PERC/p/tom_qzv_low_12.wav")
    assert not Q.named_otherwise("perc", "PERC/p/tambourine_01.wav") and Q.named_otherwise("perc", "PERC/p/closed_hat_01.wav")
    assert not Q.named_otherwise("tom", "TOMS/t/noise.wav") and not Q.named_otherwise("tom", "TOMS/t/tom_zorbl.wav")
    man = _kit_packs_manifest()
    man["categories"]["TOMS"] = {"entries": [dict(family="fast", out="fast/Fast_Perc_Trap.wav",
                                                  src="Acme/Fast/Fast_Perc_Trap.wav")]}
    have = {f"{c}/{e['out']}" for g in ("categories", "sets") for c, cd in man[g].items()
            for e in cd["entries"]}
    fast = next(k for k in Q.squid_kits(man, have) if k.name == "kit-fast")
    assert "tom" not in fast.hits


def test_two_kits_never_read_alike_in_a_bank_set():
    """A real F-Drum had two kits reading alike: a set's kit names stay apart."""
    taken: set[str] = set()
    t = Q.Template("D", "F-D", "{kit}", {3: {"role": "snare"}}, {})
    names = [t.bank_name(n, None, k, taken) for n, k in enumerate(
        ("kit-acmework-mixtape", "kit-acmework-dusty", "kit-acmew", "kit-acmework-mixtape"), 1)]
    # the joined name, else the last word, else a digit
    assert names == ["acmew 01", "dusty 02", "acme2 03", "mixta 04"], names
    assert Q.kit_short("kit-acme-tape", 5, {"acmet"}) == "tape"
    taken = set()
    for _ in range(12):                 # one character of room: a digit never takes it all
        taken.add(Q.kit_short("kit-a", 1, taken))
    assert max(map(len, taken)) == 1


def test_template_and_profile_checks_from_the_second_review(tmp_path):
    f = tmp_path / "t.yaml"
    f.write_text("D: {set: F-D, bank: '{kit}{kit}', channels: {3: {role: snare}}}\n")
    with pytest.raises(Q.TemplateError, match="once"):
        Q.load_templates(f)
    f.write_text("S: {set: F-S, bank: S, scenes: true, channels: {1: {role: break}, 6: {role: keys}}}\n")
    with pytest.raises(Q.TemplateError, match="keys"):
        Q.load_templates(f)
    import yaml

    from fourier.devices.loader import DeviceProfile, DeviceProfileError
    from fourier.paths import config_dir
    doc = yaml.safe_load((config_dir() / "devices" / "squid_salmple.yaml").read_text())
    doc["paths"]["pool_family_max"]["value"] = {"default": 24, "DRUMLOOP": None}   # a typo
    with pytest.raises(DeviceProfileError, match="DRUMLOOP"):
        DeviceProfile.from_dict(doc)


def test_a_source_twice_in_a_category_is_capped_as_the_render_writes_it():
    """pool_capped keeps a key's first family, the one the render writes it into."""
    from fourier.packs.device_lock import MasterFile
    d = _dev(curated=True)
    d.pool_family_max = {"default": 2}

    def mf(fam, name, src):
        return MasterFile(key=f"KICKS|V/{src}.wav", master=f"KICKS/{fam}/{name}.wav", md5=None,
                          category="KICKS", family=fam, stem=name)
    files = [mf("a", "x0", "x0"), mf("b", "b0", "b0"), mf("b", "b1", "b1"), mf("b", "dup", "x0")]
    assert "KICKS|V/x0.wav" not in R.pool_capped("/nowhere", files, d)
