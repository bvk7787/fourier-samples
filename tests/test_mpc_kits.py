"""MPC program kits (packs/mpc.py): a program's pads and layers, a hit's recorded takes, the
pack's kit; the pins curation gives them, the 00_KITS copies, the renders that take them and
the Squid kit channels that play them."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from fourier.devices import squid_meta as SM
from fourier.devices.loader import DeviceLoader, DeviceProfile, DeviceProfileError
from fourier.packs import manifests, mpc
from fourier.packs import render as R
from fourier.packs import sets as S
from fourier.packs import squid as Q
from fourier.packs.curate import gate
from fourier.packs.curate_config import CATEGORIES

from .test_squid_device import _master, _write

SR = 44100


def _xpm(pads: dict, zone: int = 2, head: str = "") -> str:
    """A drum program: {pad number: [sample names]} (None: an empty layer)."""
    inst = "".join(
        f'<Instrument number="{n}"><ZonePlay>{zone}</ZonePlay><Layers>'
        + "".join(f'<Layer number="{i + 1}"><Active>True</Active><SampleName>{s or ""}</SampleName>'
                  f'</Layer>' for i, s in enumerate(names))
        + "</Layers></Instrument>" for n, names in pads.items())
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n{head}<MPCVObject><Version>2.1</Version>'
            f'<Program type="Drum"><ProgramName>Qzv</ProgramName><Instruments>{inst}'
            f'</Instruments></Program></MPCVObject>\n')


def _touch(folder: Path, *names: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        (folder / n).write_bytes(b"RIFF")


KIT = {1: ["Qzv Kick mf"],
       2: ["Qzv Snare Center mf", "Qzv Snare Center mf1", "Qzv Snare Center mf2",
           "Qzv Snare Center mf3"],
       3: ["Qzv Hat Clsd pp", "Qzv Hat Clsd mf", "Qzv Hat Clsd mf1"],
       4: ["Qzv Hat Open mf"],
       5: ["Qzv Snare Rim pp", "Qzv Snare Rim mp", "Qzv Snare Rim mf", "Qzv Snare Rim ff"],
       6: ["Qzv Tom T94", "Qzv Tom T89", "Qzv Tom T86"]}


def _pack(root: Path, programs: dict[str, dict]) -> Path:
    """A pack folder under SampleLibrary/Acme: its programs at the top, their samples below."""
    pack = root / "SampleLibrary" / "Acme" / "Zorbl Kit"
    names = {n for pads in programs.values() for ns in pads.values() for n in ns if n}
    _touch(pack / "Samples", *(f"{n}.wav" for n in names))
    for name, pads in programs.items():
        (pack / name).write_text(_xpm(pads))
    return pack


# --- reading a program --------------------------------------------------------------------------

def test_a_program_reads_its_pads_layers_and_zone_play(tmp_path):
    """Each pad: its layers in order, found by name (case aside) in the program's folder or
    below it, the shallowest; a layer not found, empty, inactive or named by two files at one
    depth is skipped, and a pad left with none too."""
    d = tmp_path / "p"
    _touch(d / "Samples", "Qzv Kick mf.wav", "qzv snare mf.WAV", "Qzv Snare mf1.aif",
           "Qzv Hat mf.wav", "Qzv Twice.wav", "Qzv Inactive.wav")
    _touch(d / "Samples" / "Deeper", "Qzv Hat mf.wav")
    _touch(d / "Other", "Qzv Twice.wav")
    _touch(d, "._Qzv Kick mf.wav")
    text = _xpm({1: ["Qzv Kick mf", "Qzv Kick Gone"], 2: ["QZV SNARE MF", "Qzv Snare mf1", None],
                 3: ["Qzv Hat mf"], 4: ["Qzv Twice"], 5: [None]}, zone=1)
    text = text.replace('<Instrument number="5">', '<Instrument number="6"><Layers><Layer number="1">'
                        '<Active>False</Active><SampleName>Qzv Inactive</SampleName></Layer>'
                        '</Layers></Instrument><Instrument number="5">')
    (d / "Kit.xpm").write_text(text)
    pads = mpc.read_pads(str(d / "Kit.xpm"))
    s = str(d / "Samples")
    assert [(p.number, p.layers, p.zone_play) for p in pads] == [
        (1, [f"{s}/Qzv Kick mf.wav"], 1),
        (2, [f"{s}/qzv snare mf.WAV", f"{s}/Qzv Snare mf1.aif"], 1),
        (3, [f"{s}/Qzv Hat mf.wav"], 1)]
    assert (pads[1].hit, pads[1].takes) == (f"{s}/qzv snare mf.WAV", [f"{s}/Qzv Snare mf1.aif"])


def test_odd_or_hostile_xml_is_read_where_it_can_be_and_never_expands_an_entity(tmp_path):
    _touch(tmp_path, "Qzv Kick.wav", "Qzv Clap & Snap.wav", "secret.wav")
    doctype = '<!DOCTYPE x [<!ENTITY xxe SYSTEM "file:///etc/passwd"><!ENTITY s "secret">]>'
    (tmp_path / "a.xpm").write_text(_xpm({1: ["&s;"], 2: ["Qzv Clap &amp; Snap"], 3: ["&#81;zv Kick"]},
                                         head=doctype))
    assert [p.layers for p in mpc.read_pads(str(tmp_path / "a.xpm"))] == [
        [str(tmp_path / "Qzv Clap & Snap.wav")], [str(tmp_path / "Qzv Kick.wav")]]
    cut = _xpm({1: ["Qzv Kick"], 2: ["Qzv Clap &amp; Snap"]})
    (tmp_path / "b.xpm").write_text(cut[:cut.index('<Instrument number="2">') + 40])  # cut short
    assert [p.number for p in mpc.read_pads(str(tmp_path / "b.xpm"))] == [1]
    (tmp_path / "c.xpm").write_bytes(os.urandom(2048))
    (tmp_path / "d.xpm").write_text('<Instrument><Layer><SampleName>Qzv Kick</SampleName></Layer></Instrument>')
    (tmp_path / "e.xpm").write_text(_xpm({1: ["Qzv Kick"]}), encoding="utf-16")
    assert mpc.read_pads(str(tmp_path / "c.xpm")) == mpc.read_pads(str(tmp_path / "d.xpm")) == []
    assert mpc.read_pads(str(tmp_path / "gone.xpm")) == []
    assert [p.number for p in mpc.read_pads(str(tmp_path / "e.xpm"))] == [1]
    (tmp_path / "g.xpm").write_text('<Instrument number="1"><Layer><SampleName>Qzv Kick' * 40000)
    assert mpc.read_pads(str(tmp_path / "g.xpm")) == []                    # (read in one pass)
    big = tmp_path / "f.xpm"
    big.write_text(_xpm({1: ["Qzv Kick"]}) + " " * mpc.PROGRAM_MAX_BYTES)
    assert mpc.read_pads(str(big)) == []


# --- a hit's takes --------------------------------------------------------------------------------

def test_a_hits_takes_are_its_pads_layers_of_one_dynamic():
    h = mpc.hit_and_takes
    assert h(["x mf", "x mf1", "x mf2", "x mf3"]) == ("x mf", ["x mf1", "x mf2", "x mf3"])
    assert h(["x pp", "x mp", "x mf", "x ff"]) == ("x mf", [])           # dynamics only
    assert h(["04VM T94", "04VM T89", "04VM T86"]) == ("04VM T94", ["04VM T89", "04VM T86"])
    assert h(["x ff", "x pp", "x pp2", "x mf"]) == ("x pp", ["x pp2"])    # the largest group
    assert h(["x ff", "x ff2", "x mf", "x mf2"]) == ("x mf", ["x mf2"])   # a tie: mf
    assert h(["x pp", "x pp2", "x hard", "x hard2"]) == ("x hard", ["x hard2"])  # ...the loudest
    assert h([f"x mf{i}" for i in range(6)]) == ("x mf0", ["x mf1", "x mf2", "x mf3"])
    assert h(["x mf", "x mf"]) == ("x mf", []) and h([]) == (None, [])
    assert mpc.dynamic("a/Qzv-Hat-SF Clsd Hat Edge mf1.wav") == "mf"
    assert mpc.dynamic("Qzv-Snare-PS Snare") is None and mpc.dynamic("Qzv Soft2") == "soft"


# --- the pack's kit --------------------------------------------------------------------------------

def test_a_pack_takes_the_kit_with_the_most_snare_and_hat_takes(tmp_path):
    """Of the programs that make a kit (a pad for every KIT_REQUIRED role), the one with the
    most takes on its snare and closed hat; ties go by path. A role takes its pad with the
    most takes; only the snare's and closed hat's takes come with it."""
    few = {1: ["Qzv Kick mf"], 2: ["Qzv Snare Low mf", "Qzv Snare Low mf1"], 3: ["Qzv Hat Clsd mf"],
           4: ["Qzv Hat Open mf"]}
    no_open = {1: ["Qzv Kick mf"], 2: ["Qzv Snare Top mf", "Qzv Snare Top mf1", "Qzv Snare Top mf2",
                                       "Qzv Snare Top mf3", "Qzv Snare Top mf4"],
               3: ["Qzv Hat Clsd mf", "Qzv Hat Clsd mf1", "Qzv Hat Clsd mf2", "Qzv Hat Clsd mf3"]}
    pack = _pack(tmp_path, {"A Few.xpm": few, "B Most.xpm": KIT, "C No Open.xpm": no_open,
                            "D Most Too.xpm": KIT})
    (pack / "._E.xpm").write_bytes(b"\x00\x05\x16\x07garbage")
    (pack / "F.xpm").write_bytes(b"\xff\xfe\x00garbage")
    kit = mpc.pack_kit(str(pack))
    assert kit is not None and kit.rel == "B Most.xpm" and kit.score() == 4
    s = str(pack / "Samples")
    assert kit.hits == {"kick": [f"{s}/Qzv Kick mf.wav"], "snare": [f"{s}/Qzv Snare Center mf.wav"],
                        "hat_closed": [f"{s}/Qzv Hat Clsd mf.wav"], "hat_open": [f"{s}/Qzv Hat Open mf.wav"],
                        "perc": [f"{s}/Qzv Snare Rim mf.wav"], "tom": [f"{s}/Qzv Tom T94.wav"]}
    assert kit.takes == {f"{s}/Qzv Snare Center mf.wav": [f"{s}/Qzv Snare Center mf{i}.wav" for i in (1, 2, 3)],
                         f"{s}/Qzv Hat Clsd mf.wav": [f"{s}/Qzv Hat Clsd mf1.wav"]}
    assert mpc.pack_kit(str(tmp_path / "SampleLibrary")) is not None        # (any folder)
    assert mpc.pack_kit(str(pack / "Samples")) is None                      # no program
    assert mpc.pack_folder(f"{s}/Qzv Kick mf.wav") == str(pack)
    assert mpc.pack_folder("/elsewhere/Qzv Kick mf.wav") is None


# --- curation's pins -------------------------------------------------------------------------------

def _rows(paths):
    from .test_curate import _row
    rows = [_row(id=i + 1, filename=os.path.basename(p), path=p, file_hash=f"h{i}", duration_s=0.4,
                 rel_path=p.split("/SampleLibrary/")[1]) for i, p in enumerate(paths)]
    E = np.zeros((len(rows), 8), dtype="float32")
    E[:, 0] = 1.0
    E[:, 1] = np.arange(len(rows)) * 0.001                  # all near-identical
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    return rows, E, {r.id: i for i, r in enumerate(rows)}


@pytest.fixture
def acoustic(monkeypatch):
    monkeypatch.setattr(S, "KIT_ACOUSTIC_PACKS", re.compile(r"^Acme/(?:Zorbl|Plain) Kit"))


@pytest.mark.usefixtures("acoustic")
def test_a_programs_hits_and_takes_are_pinned_and_a_pack_without_one_keeps_its_pin(tmp_path):
    pack = _pack(tmp_path, {"Kit.xpm": KIT})
    s = f"{pack}/Samples"
    plain = tmp_path / "SampleLibrary" / "Acme" / "Plain Kit"
    _touch(plain, *(f"Qzv Snare {i}.wav" for i in range(1, 6)))
    rec = [dict(path=f"{s}/Qzv Snare Center mf{t}.wav") for t in ("", "1", "2", "3")]
    rec += [dict(path=f"{s}/Qzv Hat Clsd pp.wav")]            # a layer of no hit's dynamic
    rec += [dict(path=f"{plain}/Qzv Snare {i}.wav") for i in range(1, 6)]
    rec[2]["pin"] = True                                      # a Keep stays a Keep
    assert gate._kit_source_pins(rec, "SNARES") == 5
    hit = f"{s}/Qzv Snare Center mf.wav"
    assert [(d.get("pin"), d.get("program"), d.get("take_of")) for d in rec[:5]] == [
        ("kit", "Kit.xpm", None), ("take", None, hit), (True, None, hit), ("take", None, hit),
        (None, None, None)]
    assert [os.path.basename(d["path"]) for d in rec[5:] if d.get("pin")] == ["Qzv Snare 3.wav"]


@pytest.mark.usefixtures("acoustic")
def test_a_programs_takes_survive_the_near_dup_prune_and_the_set_cap(tmp_path):
    """Four near-identical layers of one snare: the near-duplicate prune keeps one of them
    and the set cap three, but the program's hit and takes all stay, each with its take_of,
    and the manifest entry of a take carries it."""
    from fourier.packs.curate import families
    pack = _pack(tmp_path, {"Kit.xpm": KIT})
    s = f"{pack}/Samples"
    paths = [f"{s}/Qzv Snare Center mf{t}.wav" for t in ("", "1", "2", "3")]
    rows, E, id2row = _rows(paths)
    rec, _fm, st = gate._select_records(rows, CATEGORIES["SNARES"], E, id2row, category="SNARES")
    assert sorted(d["path"] for d in rec) == sorted(paths) and st["near_dup"] == 3
    assert {d["path"]: d.get("take_of") for d in rec} == {paths[0]: None, **{p: paths[0] for p in paths[1:]}}
    kept = families._cap_siblings(list(range(len(rec))), rec, cap=3, key=lambda p: "one set")
    assert len(kept) == 4
    from fourier.packs.curate.category import _file_entry
    out = tmp_path / "M" / "SNARES" / "f" / "t.wav"
    _write(out, 0.1)
    b = SimpleNamespace(category="SNARES", cfg=CATEGORIES["SNARES"], kroot=tmp_path / "M" / "SNARES",
                        loudness=False, votes={}, dsp_fallback=set())
    take = next(d for d in rec if d.get("take_of"))
    hit = next(d for d in rec if d.get("program"))
    assert _file_entry(b, {"name": "f"}, take, take["path"], out)["take_of"] == paths[0]
    e = _file_entry(b, {"name": "f"}, hit, hit["path"], out)
    assert e["program"] == "Kit.xpm" and "take_of" not in e


# --- 00_KITS -------------------------------------------------------------------------------------------

def _kit_master(tmp_path) -> Path:
    """A master with a program pack (its hits marked `program`, a snare and a hat with takes,
    a loud snare) and another acoustic pack beside it."""
    root = tmp_path / "M"
    cats: dict = {}
    lib = "/x/SampleLibrary/Acme/"

    def add(cat, name, pack="Zorbl Kit", band=None, loud=False, **kw):
        d = root / cat / "f"
        d.mkdir(parents=True, exist_ok=True)
        y = np.random.default_rng(len(name)).normal(0, .1, 4000)
        if loud:
            y = 0.89 * np.sin(np.arange(8000) * 0.05) * np.exp(-np.arange(8000) / 4000.0)
        sf.write(str(d / f"{name}.wav"), y, SR, subtype="PCM_16")
        cats.setdefault(cat, {"entries": []})["entries"].append(dict(
            family="f", out=f"f/{name}.wav", src=f"{lib}{pack}/{name}.wav", band=band,
            out_md5=hashlib.md5((d / f"{name}.wav").read_bytes()).hexdigest(), **kw))
    prog = dict(program="Kit.xpm")
    snare = f"{lib}Zorbl Kit/Qzv Snare Center mf.wav"
    hat = f"{lib}Zorbl Kit/Qzv Hat Clsd mf.wav"
    add("KICKS", "Qzv Kick mf", **prog)
    add("KICKS", "Qzv Kick Zed")                            # a file of the pack, no hit
    add("SNARES", "Qzv Snare Center mf", loud=True, **prog)
    for i in (1, 2, 3, 4):
        add("SNARES", f"Qzv Snare Center mf{i}", loud=True, take_of=snare)
    add("HATS", "Qzv Hat Clsd mf", band="closed", **prog)
    add("HATS", "Qzv Hat Clsd mf1", band="closed", take_of=hat)
    add("HATS", "Qzv Hat Open mf", band="open", **prog)
    for cat, name in (("CLAPS", "Qzv Clap"), ("CYMBALS", "Qzv Crash"), ("TOMS", "Qzv Tom"),
                      ("PERC", "Qzv Conga")):
        add(cat, name, **prog)
    for cat, name, band in (("KICKS", "Kick", None), ("SNARES", "Snare", None), ("CLAPS", "Clap", None),
                            ("HATS", "Hat Closed", "closed"), ("HATS", "Hat Open", "open"),
                            ("CYMBALS", "Crash", None), ("TOMS", "Tom", None)):
        add(cat, name, pack="Plain Kit", band=band)
    (root / "manifest.json").write_text(json.dumps({"categories": cats}))
    return root


@pytest.mark.usefixtures("acoustic")
def test_a_program_kit_takes_its_packs_place_with_its_takes_at_its_hits_level(tmp_path):
    from fourier.packs.verify import PASS
    from fourier.packs.verify.master import Master, check_sets
    root = _kit_master(tmp_path)
    s = S.build_sets(root, log=lambda *a: None)
    ks = s["KITS"]["entries"]
    assert sorted({e["family"] for e in ks}) == ["kit-plain", "kit-zorbl"]      # names as today
    zorbl = {os.path.basename(e["out"]): e for e in ks if e["family"] == "kit-zorbl"}
    assert sorted(zorbl) == sorted(["Qzv Kick mf.wav", "Qzv Snare Center mf.wav", "Qzv Hat Clsd mf.wav",
                                   "Qzv Hat Open mf.wav", "Qzv Clap.wav", "Qzv Crash.wav", "Qzv Tom.wav",
                                   "Qzv Conga.wav", "Qzv Snare Center mf1.wav", "Qzv Snare Center mf2.wav",
                                   "Qzv Snare Center mf3.wav", "Qzv Hat Clsd mf1.wav"])
    hit = zorbl["Qzv Snare Center mf.wav"]
    assert hit["gain_db"] < -1 and "take_of" not in hit
    for i in (1, 2, 3):
        t = zorbl[f"Qzv Snare Center mf{i}.wav"]
        assert t["take_of"] == "KITS/kit-zorbl/Qzv Snare Center mf.wav" and t["gain_db"] == hit["gain_db"]
        y, _ = sf.read(str(root / "KITS" / t["out"]))
        x, _ = sf.read(str(root / "SNARES" / t["came_from"].split("/", 1)[1]))
        assert np.allclose(y, x * 10 ** (hit["gain_db"] / 20), atol=2 / 32768)
    assert zorbl["Qzv Hat Clsd mf1.wav"]["take_of"] == "KITS/kit-zorbl/Qzv Hat Clsd mf.wav"
    assert all("take_of" not in e for e in ks if e["family"] == "kit-plain")
    assert [r.level for r in check_sets(Master(root, store_path=str(tmp_path / "none.json")))] == [PASS, PASS]
    # the program's kick didn't reach the master (an export gate): its pack's kit is built
    # as today, from the pack's files there
    man = manifests.read(root / "manifest.json")
    man["categories"]["KICKS"]["entries"] = [e for e in man["categories"]["KICKS"]["entries"]
                                             if e["out"] != "f/Qzv Kick mf.wav"]
    names = {os.path.basename(e["out"]) for _c, e in dict(S._kits(man))["kit-zorbl"]}
    assert {"Qzv Kick Zed.wav", "Qzv Snare Center mf.wav"} <= names      # a take fills no slot
    assert not [n for n in names if re.search(r"mf\d", n)]


@pytest.mark.usefixtures("acoustic")
def test_a_take_gives_its_kit_no_role_in_verify(tmp_path):
    """verify's "every kit has a kick, a snare, a closed and an open hat" counts a kit's hits:
    a closed hat's take that reads open doesn't stand in for the open hat the kit lost."""
    from fourier.packs.verify import FAIL
    from fourier.packs.verify.master import Master, check_sets
    root = _kit_master(tmp_path)
    S.build_sets(root, log=lambda *a: None)
    man = manifests.read(root / "manifest.json")
    for e in man["categories"]["HATS"]["entries"]:
        if e.get("take_of"):
            e["band"] = "open"
    man["sets"]["KITS"]["entries"] = [e for e in man["sets"]["KITS"]["entries"]
                                      if e["out"] != "kit-zorbl/Qzv Hat Open mf.wav"]
    (root / "manifest.json").write_text(json.dumps(man))
    roles = list(check_sets(Master(root, store_path=str(tmp_path / "none.json"))))[1]
    assert roles.level == FAIL and "kit-zorbl" in str(roles.detail)


# --- renders -----------------------------------------------------------------------------------------

def _with_takes(root: Path, decoy=True) -> Path:
    """The Squid tests' master, with three recorded takes of kit A's snare in SNARES and in
    KITS, and (decoy) a snare of its folder that is no take."""
    master = _master(root)
    man = json.loads((master / "manifest.json").read_text())
    for name, take in (("Snare_A_mf1", True), ("Snare_A_mf2", True), ("Snare_A_mf3", True),
                       ("Crack_1", False))[:None if decoy else 3]:
        md5 = _write(master / "SNARES" / "snares" / f"{name}.wav", 0.3, note=330.0)
        man["categories"]["SNARES"]["entries"].append(dict(
            family="snares", out=f"snares/{name}.wav", src=f"Acme/SNARES/{name}.wav", out_md5=md5,
            **({"take_of": "Acme/SNARES/Snare_A.wav"} if take else {})))
        if take:
            p = master / "KITS" / "kit-acme-a" / f"{name}.wav"
            p.write_bytes((master / "SNARES" / "snares" / f"{name}.wav").read_bytes())
            man["sets"]["KITS"]["entries"].append(dict(
                family="kit-acme-a", out=f"kit-acme-a/{name}.wav", src=f"Acme/SNARES/{name}.wav",
                out_md5=md5, came_from=f"SNARES/snares/{name}.wav",
                take_of="KITS/kit-acme-a/Snare_A.wav"))
    (master / "manifest.json").write_text(json.dumps(man))
    return master


def _files(base: Path) -> dict[str, bytes]:
    return {p.relative_to(base).as_posix(): p.read_bytes() for p in sorted(base.rglob("*.wav"))}


@pytest.mark.parametrize("did", ["digitakt_2", "m8_tracker"])
def test_a_device_without_takes_renders_as_it_did_and_locks_no_take(tmp_path, did):
    """digitakt_2 and m8_tracker set no paths.takes: a master with takes renders, file for
    file and byte for byte, what it renders without them, and their path locks are the same."""
    from fourier.packs.device_lock import load_lock
    from fourier.packs.verify import PASS
    from fourier.packs.verify.device import check_render
    dev = DeviceLoader(user_dirs=[]).load(did)
    assert dev.takes is False
    plain = _master(tmp_path / "a")
    takes = _with_takes(tmp_path / "b", decoy=False)
    got = []
    for name, master in (("a", plain), ("b", takes)):
        locks = tmp_path / f"locks-{name}"
        R.render_master_to_device(master, dev, tmp_path / f"out-{name}", release="v1", lock_dir=locks,
                                  log=lambda m: None)
        lock = load_lock(did, locks)
        got.append((_files(tmp_path / f"out-{name}"), {k: v["path"] for k, v in lock.files.items()}))
    assert got[0] == got[1]
    assert not [k for k in got[1][1] if "mf" in k]
    res = {r.check: r.level for r in check_render(takes, tmp_path / "out-b", dev)}
    assert res[f"{did}: every master file rendered"] == PASS


def test_the_squid_renders_takes_and_a_snare_channel_plays_the_hit_and_its_recorded_takes(tmp_path):
    dev = DeviceLoader(user_dirs=[]).load("squid_salmple")
    assert dev.takes is True
    master = _with_takes(tmp_path / "m")
    out = tmp_path / "out"
    R.render_master_to_device(master, dev, out, log=lambda m: None)
    pool = out / "Pool" / "Fourier"
    assert (pool / "00_KITS" / "kit-acme-a" / "Snare_A_mf1.wav").is_file()
    assert len(list(pool.glob("*_SNARES/snares/Snare_A_mf*.wav"))) == 3
    b = out / "Set F-Kit" / "Bank 1" / "3"
    y, h, _b = SM.read_wav(next(b.iterdir()), 3)
    parts = [sf.read(str(pool / "00_KITS" / "kit-acme-a" / f"{n}.wav"), dtype="int16")[0]
             for n in ("Snare_A", "Snare_A_mf1", "Snare_A_mf2", "Snare_A_mf3")]
    assert np.array_equal(y, np.concatenate(parts)) and h.channel_flags == SM.CUE_RANDOM
    assert len(h.cue_sets) == 4
    man = json.loads((master / "manifest.json").read_text())
    have = {f"{c}/{e['out']}" for g in ("categories", "sets") for c, cd in man[g].items() for e in cd["entries"]}
    kit = Q.kits(man)[0]
    assert [p for p, _c in kit.kind("snare")] == ["KITS/kit-acme-a/Snare_A.wav"]   # takes are no hits
    have.discard("KITS/kit-acme-a/Snare_A_mf2.wav")
    assert Q.kit_hits(man, kit, "snare", have) == [
        "KITS/kit-acme-a/Snare_A.wav", "KITS/kit-acme-a/Snare_A_mf1.wav", "KITS/kit-acme-a/Snare_A_mf3.wav"]


# --- the profile field ----------------------------------------------------------------------------

def test_paths_takes_is_true_or_false_and_only_the_squid_sets_it():
    raw = dict(id="zz", paths={"takes": {"value": "yes", "status": "convention"}})
    with pytest.raises(DeviceProfileError, match="paths.takes"):
        DeviceProfile.from_dict(raw)
    assert DeviceProfile.from_dict(dict(id="zz")).takes is False
    loader = DeviceLoader(user_dirs=[])
    assert {d: loader.load(d).takes for d in ("digitakt_2", "m8_tracker", "generic_folder",
                                              "generic_sd_card", "squid_salmple")} == {
        "digitakt_2": False, "m8_tracker": False, "generic_folder": False, "generic_sd_card": False,
        "squid_salmple": True}
