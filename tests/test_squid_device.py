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

from fourier.devices import squid_meta as SM
from fourier.devices.loader import DeviceLoader
from fourier.packs import render as R
from fourier.packs import squid as Q

from .squid_sets import write_sets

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
    """The master and its squid_salmple render (no lock: a master render), with bank sets in it."""
    tmp = tmp_path_factory.mktemp("squid")
    master = _master(tmp / "master")
    lines: list[str] = []
    r = R.render_master_to_device(master, _dev(), tmp / "out", log=lines.append)
    write_sets(tmp / "out")
    R.write_render_marker(tmp / "out", "squid_salmple")
    return master, tmp / "out", r, lines


# --- the profile ------------------------------------------------------------------------------

def test_the_profile_loads():
    d = _dev()
    assert (d.load, d.sample_refs, d.locks) == ("card-sync", "copies", False)
    assert (d.sample_rate, d.bit_depth, d.mono, d.max_duration_s, d.cue_sets) == (44100, 16, True, 11, 64)
    assert d.card_dir == "/ALM022" and d.roots == ["Pool/Fourier"] and d.bank_sets
    assert d.max_name_length is None and d.max_path_length is None


def test_the_squid_sizes_nothing_in_the_master():
    """It sets no name or path limit, so a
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
    assert r["failed"] == 0 and len(pool) == r["files"] == 37
    for p in pool:
        i = sf.info(str(p))
        assert (i.samplerate, i.channels, i.subtype) == (44100, 1, "PCM_16"), p
        assert i.frames <= 11 * SR, p
    tops = {p.relative_to(out).parts[2] for p in pool}
    assert tops >= {"08_DRUMLOOPS", "00_KITS"} and "00_SLICE" not in tops       # (the master is an older one)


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
                            ("08_DRUMLOOPS/170-175bpm/amen_qzv.wav", 174, 16)):
        marks = SM.wav_markers(_pool(out, rel))
        assert list(marks) == [round(k * 30 / bpm * SR) for k in range(0, 2 * beats)], rel
    assert SM.wav_markers(next(out.rglob("qzv_line_c.wav"))) == ()     # a phrase isn't a break
    assert SM.wav_markers(next(out.rglob("kick_a.wav"))) == ()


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


def test_pool_breaks_keep_their_markers_before_the_audio_and_no_busy_chunk(rendered):
    """Every real file with markers has its `cue ` chunk before `data`. No Pool file has a
    busy chunk: SquidManager's reader takes a busy chunk's channel source, choke and record
    channel into whatever channel loads it, and a Pool file goes into any channel."""
    import struct
    _m, out, _r, _lines = rendered
    breaks = [p for p in (out / "Pool" / "Fourier").rglob("*.wav") if SM.wav_markers(p)]
    assert len(breaks) == 9
    for p in breaks:
        blob, ids, at = p.read_bytes(), [], 12
        while at + 8 <= len(blob):
            size = struct.unpack_from("<I", blob, at + 4)[0]
            ids.append(blob[at:at + 4])
            at += 8 + size + (size & 1)
        assert ids.index(b"cue ") == ids.index(b"data") - 1, (p, ids)
        assert at == len(blob) == 8 + struct.unpack_from("<I", blob, 4)[0]
    assert all(SM.find_busy(p.read_bytes()) is None for p in (out / "Pool").rglob("*.wav"))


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


def test_the_checker_follows_a_profile_of_your_own(tmp_path, monkeypatch):
    """A squid_salmple profile of your own with a shorter channel time and name length:
    squid-check held files to 11 s and 8 characters. It reads the profile."""
    from fourier.devices import squid_check as C
    mine = tmp_path / "devices"
    mine.mkdir()
    (mine / "squid_salmple.yaml").write_text(
        "id: squid_salmple\noverride: true\nextends: squid_salmple\n"
        "paths:\n  shown_name_length: {value: 4, status: convention}\n"
        "audio:\n  max_duration_s: {value: 1.0, status: convention}\n")
    monkeypatch.setenv("FOURIER_DEVICES", str(mine))
    dev = DeviceLoader().load("squid_salmple")
    assert (dev.origin, dev.max_duration_s, dev.shown_name_length) == ("user", 1.0, 4)
    assert Q.max_frames(dev) == SR
    master = _master(tmp_path / "master")
    out = tmp_path / "out"
    R.render_master_to_device(master, dev, out, log=lambda m: None)
    r = C.check(out)                                   # the checker loads the same profile
    assert not [f.where for f in r.findings if f.rule in ("near-11-s", "too-long")]
    pool = next(f for f in r.pool if f.path == "Pool/Fourier/01_KICKS/kicks")
    assert pool.shown[0] == "kick" and r.count("ERROR") == 0
    stock = tmp_path / "stock"                         # rendered with the package 11 s
    R.render_master_to_device(master, _dev(), stock, log=lambda m: None)
    long = {f.where for f in C.check(stock).findings if f.rule == "near-11-s"}
    assert "Pool/Fourier/08_DRUMLOOPS/120-125bpm/break_01.wav" in long     # 4 s, past your 1 s


SCENES = """
release: v5
scenes:
  - {name: ZORBL, bpm: 174, breaks: [{file: DRUMLOOPS/a/roll.wav, bars: 4}], voices: []}
"""
_ONE = "X: {set: F-X, list: s.yaml, channels: {1: {role: break}}}\n"


@pytest.mark.parametrize("bad, why", [
    (":\n  - [", "line 1: expected <block end>, but found ':'"),        # not YAML: its line
    ("- a list\n", "a mapping of templates"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break}}, extra: 1}", "give set, channels, list and cv"),
    ("X: {set: '', list: s.yaml, channels: {1: {role: break}}}", "set '': 1 to 8 ASCII characters"),
    ("X: {set: F-Café, list: s.yaml, channels: {1: {role: break}}}", "set 'F-Café': 1 to 8"),
    (_ONE + "Y: {set: f-x, list: s.yaml, channels: {1: {role: break}}}", "set 'f-x' is another template's"),
    ("X: {set: F-X, bank: XB, channels: {1: {role: break}}}", "give set, channels, list and cv"),
    ("X: {set: F-X, channels: {1: {role: break}}}", "list: the name of a file of scenes beside this one"),
    ("X: {set: F-X, list: ../s.yaml, channels: {1: {role: break}}}", "list: the name of a file"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: kick}}}", "role one of break, shadow, shots, atmos, tonal"),
    ("X: {set: F-X, list: s.yaml, channels: {6: {role: tonal}}}", "a scene needs a break channel"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break}}, cv: {1: {to: [1], speed: 10}}}\nlayout: {6: {role: tonal}}\n"
     "cv: {1: {to: [6], speed: 10}}", "acts on channels 1 to 5 only"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break, quant: chromatic}}}", "quant one of"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break, e_trig: 8, loop: loop}}}", "never stops"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break, e_trig: 9}}}", "e_trig"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break, loop: forever}}}", "loop one of"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break, level: 120}}}", "level 0 to 99"),
    ("X: {set: F-X, list: s.yaml, channels: {}}", "channels: at least one, 1 to 8"),
    ("X: {set: F-X, list: s.yaml, channels: {9: {role: break}}}", "channel 9: 1 to 8, with its role"),
    ("X: {set: F-X, list: s.yaml, channels: {1: break}}", "channel 1: 1 to 8, with its role"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break, pan: 3}}}", "unknown ['pan']"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break, choke: 1}}}", "choke another channel"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break, choke: 9}}}", "choke another channel"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break, flags: [loud]}}}", "flags from cue_random"),
    ("X: {set: F-X, list: s.yaml, channels: {6: {role: tonal, quant: blues}}}", "quant one of off"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break, filter: comb}}}", "filter one of off"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break, filter: lp, filter_frequency: 100}}}",
     "filter_frequency 0 to 99"),
    *[(f"X: {{set: '{n}', list: s.yaml, channels: {{1: {{role: break}}}}}}",
       "a FAT32 stick can't hold that name")
      for n in ("F:Kit", "F*K?", "Kit.", "Kit ", "A\\B", 'F"K', "F<K>", "F|K", "F\tK")],
    ("X: {set: F-X, list: s.yaml, channels: {true: {role: break}}}",
     "channel True: 1 to 8"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break}, 2: {role: break, choke: true}}}",
     "choke another channel"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break, filter: lp, filter_frequency: true}}}",
     "filter_frequency 0 to 99"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break}}, cv: {true: {to: [1], decay: 9}}}",
     "cv True: CV inputs 1 to 7"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break}}, cv: {1: {to: [true], decay: 9}}}",
     "cv 1: to: channels of this template"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break}}, cv: [1]}", "cv: CV inputs 1 to 7"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break}}, cv: {8: {to: [1]}}}", "cv 8: CV inputs 1 to 7"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break}}, cv: {1: {to: [2]}}}",
     "cv 1: to: channels of this template"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break}}, cv: {1: {to: [1], wobble: 3}}}",
     "unknown parameter 'wobble'"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break}}, cv: {1: {to: [1], decay: 0}}}",
     "decay: a depth from -99 to 99 other than 0"),
    ("X: {set: F-X, list: s.yaml, channels: {1: {role: break}}, cv: {1: {to: [1], decay: true}}}",
     "decay: a depth from -99 to 99"),
    ("".join(f"T{i}: {{set: F-{i}, list: s.yaml, channels: {{1: {{role: break}}}}}}\n" for i in range(16)),
     "16 templates; a stick takes 16 bank sets with the default one"),
])
def test_every_template_check_says_what_and_where(tmp_path, bad, why):
    """Each of the template file's checks stops with one line naming the file in full."""
    f = tmp_path / "squid_templates.yaml"
    f.write_text(bad)
    (tmp_path / "s.yaml").write_text(SCENES)
    with pytest.raises(Q.TemplateError) as e:
        Q.load_templates(f)
    assert why in str(e.value) and str(e.value).startswith(str(f)), str(e.value)


def test_a_set_named_like_a_device_name_is_fine_behind_its_prefix(tmp_path):
    """The folder is "Set CON", which a FAT stick holds; only a bare CON is Windows' own."""
    f = tmp_path / "squid_templates.yaml"
    (tmp_path / "s.yaml").write_text(SCENES)
    f.write_text("X: {set: CON, list: s.yaml, channels: {1: {role: break}}}")
    assert [t.folder for t in Q.load_templates(f)] == ["Set CON"]


def _mine(tmp_path, monkeypatch, text: str) -> Path:
    """Your own templates file, under a home of the test's own (FOURIER_DEVICES unset, so it's
    read)."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FOURIER_DEVICES")
    mine = Path(str(Q.USER_TEMPLATES).replace("~", str(tmp_path / "home"), 1))
    mine.parent.mkdir(parents=True)
    mine.write_text(text)
    (mine.parent / "s.yaml").write_text(SCENES)
    return mine


def test_without_templates_of_yours_a_render_writes_the_pool_alone(tmp_path, monkeypatch):
    """`fourier devices show squid_salmple` and the render say which file is in use, or where
    to put one. The package's file is one to copy: it loads once a list is beside it."""
    from fourier.cli import main
    show = lambda: " ".join(CliRunner().invoke(main, ["devices", "show", "squid_salmple"]).output.split())
    assert "bank set templates: none, so no bank sets; put yours in" in show()
    lines: list[str] = []
    got = R.render_master_to_device(_master(tmp_path / "master"), _dev(), tmp_path / "out", log=lines.append)
    assert got["banks"]["sets"] == 0 and not list((tmp_path / "out").glob("Set *"))
    assert any(f"start it as a copy of {Q.TEMPLATES}" in x for x in lines), lines
    mine = _mine(tmp_path, monkeypatch, _ONE)
    assert Q.templates_path() == mine and [t.name for t in Q.load_templates()] == ["X"]
    assert f"bank set templates: {mine}" in show()
    copy = tmp_path / "copy" / "squid_templates.yaml"
    copy.parent.mkdir()
    copy.write_text(Q.TEMPLATES.read_text())
    (copy.parent / "squid_scenes.yaml").write_text("""
release: v5
scenes:
  - name: ZORBL
    bpm: 174
    breaks: [{file: a.wav, bars: 4}, {file: b.wav, bars: 2}]
    shots: [c.wav]
    atmos: d.wav
    voices: [{file: e.wav, as: voice}, {file: f.wav, as: key}, {file: g.wav, as: bass}]
""")
    assert [t.folder for t in Q.load_templates(copy)] == ["Set Scenes"]


def test_your_templates_are_found_as_device_profiles_are(tmp_path, monkeypatch):
    """squid_templates.yaml in a $FOURIER_DEVICES folder comes before ~/.config/fourier's, and
    FOURIER_DEVICES=none reads none of yours, as for device profiles."""
    home = _mine(tmp_path, monkeypatch, _ONE)
    first = tmp_path / "mine" / "squid_templates.yaml"
    first.parent.mkdir()
    first.write_text(_ONE.replace("F-X", "F-Y"))
    (first.parent / "s.yaml").write_text(SCENES)
    monkeypatch.setenv("FOURIER_DEVICES", str(first.parent))
    assert Q.user_templates() == [first, home] and Q.templates_path() == first
    assert Q.load_templates()[0].set == "F-Y" and Q.where_to_edit() == str(first)
    monkeypatch.setenv("FOURIER_DEVICES", "none")
    assert Q.user_templates() == [] and Q.templates_path() is None and Q.load_templates() == []
    assert "it's read once FOURIER_DEVICES isn't none" in Q.where_to_edit()


def test_a_yaml_mistake_in_your_templates_says_its_line(tmp_path, monkeypatch):
    from fourier.cli import main
    mine = _mine(tmp_path, monkeypatch, "Jungle:\n  set: F-J\n  list: [x\n")
    got = CliRunner().invoke(main, ["--db", str(tmp_path / "lib.db"), "render", "squid_salmple", "--from",
                                    str(_master(tmp_path / "master")), "--out", str(tmp_path / "out")])
    out = " ".join(got.output.split())
    assert got.exit_code == 1, got.output
    assert f"{mine}: line 4: expected ',' or ']', but got '<stream end>'" in out
    assert "bug report" not in out and "Traceback" not in out


def test_a_channel_never_passes_squidmanagers_limit(tmp_path, monkeypatch):
    """A profile of your own past about 11.9 s: a bank channel stops at SquidManager's 524,287
    frames, and squid-check holds files to them."""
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
    r = C.check(tmp_path / "out")                 # the Pool keeps your 14 s, which the check flags
    assert r.max_frames == C.SURE_FRAMES
    assert not [f for f in r.findings if f.severity == "ERROR" and f.where.startswith("Set ")]
    assert {f.rule for f in r.findings if f.severity == "ERROR"} == {"too-long"}   # the pad's 14 s


@pytest.mark.parametrize("command, code", [(["render", "squid_salmple", "--out", "{out}"], 1),
                                           (["verify", "--quick", "--render", "squid_salmple"], 2)])
def test_a_bad_templates_file_of_yours_stops_with_one_line(tmp_path, monkeypatch, command, code):
    """`verify --render squid_salmple` reported a bad templates file as a bug, with a bug report
    to send."""
    from fourier.cli import main
    mine = _mine(tmp_path, monkeypatch, "Jungle: {set: WAYTOOLONGNAME, list: s.yaml, channels: "
                                        "{1: {role: break}}}\n")
    master = _master(tmp_path / "master")
    args = [a.format(out=tmp_path / "out") for a in command]
    got = CliRunner().invoke(main, ["--db", str(tmp_path / "lib.db"), *args[:1], "--from", str(master),
                                    *args[1:]])
    out = " ".join(got.output.split())
    assert got.exit_code == code, got.output
    assert f"{mine}: Jungle: set 'WAYTOOLONGNAME': 1 to 8 ASCII characters" in out
    assert "bug report" not in out and "Traceback" not in out


def test_a_template_can_use_every_axon_input(tmp_path):
    """CV 4 to 7 in a template land in the file's slots 3 to 6."""
    f = tmp_path / "t.yaml"
    (tmp_path / "s.yaml").write_text(SCENES)
    f.write_text("X: {set: F-X, list: s.yaml, channels: {1: {role: break}}, cv: {4: {to: [1], bits: 1}, "
                 "5: {to: [1], rate: 2}, 6: {to: [1], decay: 3}, 7: {to: [1], level: 4}}}")
    SM.write_wav(tmp_path / "x.wav", np.zeros(100, dtype=np.int16), Q.channel(Q.load_templates(f)[0], 1, 100))
    cv = SM.read_wav(tmp_path / "x.wav", 0)[1].cv
    assert {k: a.attenuation for k, a in cv.items() if a.enabled} == {(3, 0): 1, (4, 1): 2, (5, 3): 3, (6, 2): 4}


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
    """No lock of any kind is saved."""
    master, _out, _r, _lines = rendered
    monkeypatch.setenv("FOURIER_LOCK_DIR", str(tmp_path / "locks"))
    r = R.render_master_to_device(master, _dev(), tmp_path / "rel", log=lambda m: None, release="v1",
                                  lock_dir=tmp_path / "locks")
    assert r["replaced"] and not (tmp_path / "locks").exists()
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
        assert (f"give the template another set in {Q.USER_TEMPLATES} (start it as a copy of "
                f"{Q.TEMPLATES}) and render again") in _flat(r)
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
    saved = alm / "Set F-Scene" / "Bank 2" / "3" / "S3snare_a.wav"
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


# --- what the parts bins cover (the library review, 2026-12-12) --------------------------------


# --- more kits for the Squid, and scene kits by tempo ------------------------------------------


# --- the sampler bins: wavetables, vocal chops, riser snap, recording ---------------------------

def test_a_layouts_channel_settings_reach_the_busy_chunk():
    """A template channel can set its loop mode, crossfade, reverse, level, attack, decay and
    e_trig (a channel, self or the trigger jack), stored the way SquidManager stores them."""
    t = Q.Template("X", "F-X", {
        5: {"role": "atmos", "reverse": True, "e_trig": 6},
        6: {"role": "tonal", "loop": "gate", "level": 20, "attack": 1, "decay": 50, "xfade": 5},
        7: {"role": "tonal", "e_trig": "out", "filter": "lp", "filter_frequency": 60, "quant": "chromatic"},
        8: {"role": "tonal", "e_trig": "self"}}, {}, {})
    c5, c6, c7, c8 = (Q.channel(t, ch, 100) for ch in (5, 6, 7, 8))
    assert (c5.reverse, c5.e_trig) == (1, 6) and (c7.e_trig, c8.e_trig) == (9, 8)
    assert (c6.loop_mode, c6.level, c6.attack, c6.decay, c6.xfade) == (3, 13107, 655, 32768, 5)
    assert (c7.quant, c7.filter_type, c7.filter_frequency) == (1, 1, Q.filter_raw(60)) == (1, 1, 1575)
    assert Q.panel_raw(30) == SM.SquidChannel.new(0, 0).level         # the module's own 30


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


def test_the_pool_is_curated(tmp_path, monkeypatch):
    """The Squid's Pool is curated for a 4 GB stick: paths.pool_categories keep the drums,
    breaks, tonal one-shots, vox and FX a channel takes on the fly, and
    paths.pool_family_max keeps 24 files a family folder, breaks aside. verify --render expects what the Pool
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
    R.render_master_to_device(master, d, tmp_path / "out", log=lines.append)
    out = tmp_path / "out"
    pool = out / "Pool" / "Fourier"
    cats = sorted(p.name for p in pool.iterdir())
    assert "08_DRUMLOOPS" in cats and not [c for c in cats if "SLICE" in c or "PHRASES" in c]
    for fam in (p for c in pool.iterdir() for p in c.iterdir() if p.is_dir()):
        n = len(list(fam.glob("*.wav")))
        assert n >= 1 and (n == 1 or fam.parent.name == "08_DRUMLOOPS"), fam
    assert len(list((pool / "08_DRUMLOOPS").rglob("*.wav"))) > 2     # breaks keep every loop
    assert [p.name for p in pool.glob("*_SYNTH/*/*.wav")] == [Path(keep["out"]).name.lower()]
    said = lambda: [x for x in lines if "past paths.pool_family_max" in x or "no sounds rated Keep" in x]
    assert len(said()) == 1, lines
    lines.clear()
    monkeypatch.setattr(R, "_keep_sources", set)            # another home, say: the cap says it had no ratings
    R.render_master_to_device(master, d, tmp_path / "out2", log=lines.append)
    assert len(said()) == 2 and "no sounds rated Keep" in said()[1], lines
    assert not list(out.rglob("qzv_line_c.wav"))           # PHRASES: not on the Squid at all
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


# --- the second pre-cut review ------------------------------------------------------------------


def test_a_family_cap_for_a_category_the_pool_leaves_out_is_a_mistake():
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
