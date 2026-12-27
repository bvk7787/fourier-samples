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
    _touch(d / "Samples", "Qzv Kick mf.wav", "zorblax snare qvert mf.WAV", "Zorblax Snare Qvert mf1.aif",
           "Qzv Hat mf.wav", "Qzv Twice.wav", "Qzv Inactive.wav")
    _touch(d / "Samples" / "Deeper", "Qzv Hat mf.wav")
    _touch(d / "Other", "Qzv Twice.wav")
    _touch(d, "._Qzv Kick mf.wav")
    text = _xpm({1: ["Qzv Kick mf", "Qzv Kick Gone"], 2: ["ZORBLAX SNARE QVERT MF", "Zorblax Snare Qvert mf1", None],
                 3: ["Qzv Hat mf"], 4: ["Qzv Twice"], 5: [None]}, zone=1)
    text = text.replace('<Instrument number="5">', '<Instrument number="6"><Layers><Layer number="1">'
                        '<Active>False</Active><SampleName>Qzv Inactive</SampleName></Layer>'
                        '</Layers></Instrument><Instrument number="5">')
    (d / "Kit.xpm").write_text(text)
    pads = mpc.read_pads(str(d / "Kit.xpm"))
    s = str(d / "Samples")
    assert [(p.number, p.layers, p.zone_play) for p in pads] == [
        (1, [f"{s}/Qzv Kick mf.wav"], 1),
        (2, [f"{s}/zorblax snare qvert mf.WAV", f"{s}/Zorblax Snare Qvert mf1.aif"], 1),
        (3, [f"{s}/Qzv Hat mf.wav"], 1)]
    assert (pads[1].hit, pads[1].takes) == (f"{s}/zorblax snare qvert mf.WAV", [f"{s}/Zorblax Snare Qvert mf1.aif"])


def test_odd_or_hostile_xml_is_read_where_it_can_be_and_never_expands_an_entity(tmp_path):
    _touch(tmp_path, "Qzv Kick.wav", "Zorblax Clap & Qvert.wav", "secret.wav")
    doctype = '<!DOCTYPE x [<!ENTITY xxe SYSTEM "file:///etc/passwd"><!ENTITY s "secret">]>'
    (tmp_path / "a.xpm").write_text(_xpm({1: ["&s;"], 2: ["Zorblax Clap &amp; Qvert"], 3: ["&#81;zv Kick"]},
                                         head=doctype))
    assert [p.layers for p in mpc.read_pads(str(tmp_path / "a.xpm"))] == [
        [str(tmp_path / "Zorblax Clap & Qvert.wav")], [str(tmp_path / "Qzv Kick.wav")]]
    cut = _xpm({1: ["Qzv Kick"], 2: ["Zorblax Clap &amp; Qvert"]})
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
    assert h(["x pp", "x pp 2", "x Wuzzle hard", "x Wuzzle hard 2"]) == ("x Wuzzle hard", ["x Wuzzle hard 2"])  # ...the loudest
    assert h([f"x mf{i}" for i in range(6)]) == ("x mf0", ["x mf1", "x mf2", "x mf3"])
    assert h(["x mf", "x mf"]) == ("x mf", []) and h([]) == (None, [])
    assert mpc.dynamic("a/Qzv-Hat-SF Clsd Hat Edge mf1.wav") == "mf"
    assert mpc.dynamic("Qzv-Snare-PS Snare") is None and mpc.dynamic("Qzv Wuzzle soft 2") == "soft"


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
def test_a_programs_files_are_marked_and_the_name_pins_are_as_without_it(tmp_path):
    """The kit-source pins are the ones a pack gets with no program, every pack; a program's
    hit is marked with its program, role and takes, and a take of a hit in the pool with its
    hit, none of them pinned for it; a Keep stays a Keep."""
    pack = _pack(tmp_path, {"Kit.xpm": KIT})
    s = f"{pack}/Samples"
    plain = tmp_path / "SampleLibrary" / "Acme" / "Plain Kit"
    _touch(plain, *(f"Zorblax Snare Qvert {i}.wav" for i in range(1, 6)))

    def pool():
        rec = [dict(path=f"{s}/Qzv Snare Center mf{t}.wav") for t in ("", "1", "2", "3")]
        rec += [dict(path=f"{s}/Qzv Hat Clsd pp.wav")]        # a layer of no hit's dynamic
        rec += [dict(path=f"{plain}/Zorblax Snare Qvert {i}.wav") for i in range(1, 6)]
        rec[2]["pin"] = True                                  # a Keep
        return rec
    rec, bare = pool(), pool()
    assert gate._kit_source_pins(rec, "SNARES") == 1
    marked = gate._program_kit_files(rec, "SNARES")
    (pack / "Kit.xpm").unlink()
    assert gate._kit_source_pins(bare, "SNARES") == 1 and gate._program_kit_files(bare, "SNARES") == []
    assert [d.get("pin") for d in rec] == [d.get("pin") for d in bare]
    hit = f"{s}/Qzv Snare Center mf.wav"
    assert [(d.get("program"), d.get("program_role"), d.get("kit_takes"), d.get("kit_take"))
            for d in rec[:5]] == [
        ("Acme/Zorbl Kit/Kit.xpm", "snare", [f"{s}/Qzv Snare Center mf{i}.wav" for i in (1, 2, 3)], None),
        (None, None, None, hit), (None, None, None, hit), (None, None, None, hit),
        (None, None, None, None)]
    assert marked == rec[:4] and rec[2]["pin"] is True


@pytest.mark.usefixtures("acoustic")
def test_the_pool_is_what_it_is_without_the_program_and_its_left_out_files_ride(tmp_path):
    """A program changes nothing the pool's caps and near-duplicate prune decide (here they
    keep one of five alike snares, and the pack's name pin); the program files they left out
    come back last, marked riders, with their marks, which their manifest entries carry."""
    pack = _pack(tmp_path, {"Kit.xpm": KIT})
    s = f"{pack}/Samples"
    other = tmp_path / "SampleLibrary" / "Acme" / "Other"
    _touch(other, "Qzv Snare Other.wav")
    paths = [f"{other}/Qzv Snare Other.wav"] + [f"{s}/Qzv Snare Center mf{t}.wav" for t in ("", "1", "2", "3")]
    rows, E, id2row = _rows(paths)
    rec, _fm, st = gate._select_records(rows, CATEGORIES["SNARES"], E, id2row, category="SNARES")
    (pack / "Kit.xpm").unlink()
    bare, _fm, st0 = gate._select_records(rows, CATEGORIES["SNARES"], E, id2row, category="SNARES")
    assert [d["path"] for d in rec if not d.get("rider")] == [d["path"] for d in bare] == [paths[0], paths[3]]
    assert st == st0
    riders = [d for d in rec if d.get("rider")]
    assert [d["path"] for d in riders] == [paths[1], paths[2], paths[4]]
    assert riders[0]["program_role"] == "snare" and all(d["kit_take"] == paths[1] for d in riders[1:])
    assert rec[1]["kit_take"] == paths[1] and "rider" not in rec[1]       # the name pin
    from fourier.packs.curate.category import _file_entry
    out = tmp_path / "M" / "SNARES" / "f" / "t.wav"
    _write(out, 0.1)
    b = SimpleNamespace(category="SNARES", cfg=CATEGORIES["SNARES"], kroot=tmp_path / "M" / "SNARES",
                        loudness=False, votes={}, dsp_fallback=set())
    e = _file_entry(b, {"name": "f"}, riders[0], riders[0]["path"], out)
    assert (e["program"], e["program_role"], e["kit_takes"], e["rider"]) == ("Acme/Zorbl Kit/Kit.xpm", "snare", paths[2:], True)
    assert e["rider_id"] == riders[0]["id"]
    riders[1]["take_of"] = riders[1]["kit_take"]
    assert _file_entry(b, {"name": "f"}, riders[1], riders[1]["path"], out)["take_of"] == paths[1]


@pytest.mark.usefixtures("acoustic")
def test_a_programs_file_is_found_by_its_audio_when_a_copy_took_its_place(tmp_path):
    """The library holds a byte copy of the program's open hat in another folder, and the
    copy took the pool's place (the program's own file left as its twin): the copy is the
    program's hit, its role the program's, and the pool is as it is without the program. A
    copy with the same hash that the rows don't list is found by hashing the program's file."""
    pack = _pack(tmp_path, {"Kit.xpm": KIT})
    own = f"{pack}/Samples/Qzv Hat Open mf.wav"
    elsewhere = tmp_path / "SampleLibrary" / "Elsewhere" / "Zorbl Copy"
    elsewhere.mkdir(parents=True)
    copy = f"{elsewhere}/Qzv Hat Open mf.wav"
    Path(own).write_bytes(b"RIFF open hat")
    Path(copy).write_bytes(Path(own).read_bytes())
    rows, E, id2row = _rows([copy, own, f"{pack}/Samples/Qzv Hat Clsd mf.wav"])
    rows[1].file_hash = rows[0].file_hash
    rec, _fm, st = gate._select_records(rows, CATEGORIES["HATS"], E, id2row, category="HATS")
    assert st["twins"] == 1 and own not in {d["path"] for d in rec}
    hit = next(d for d in rec if d["path"] == copy)
    assert (hit["program"], hit["program_role"]) == ("Acme/Zorbl Kit/Kit.xpm", "hat_open")
    (pack / "Kit.xpm").unlink()
    bare, _fm, st0 = gate._select_records(rows, CATEGORIES["HATS"], E, id2row, category="HATS")
    assert [d["path"] for d in rec if not d.get("rider")] == [d["path"] for d in bare] and st == st0
    (pack / "Kit.xpm").write_text(_xpm(KIT))
    from fourier.ingest.importer import _hashes
    one = [dict(id=1, path=copy)]
    listed = [SimpleNamespace(id=1, path=copy, file_hash=_hashes(copy)[1]),
              SimpleNamespace(id=2, path=f"{pack}/Samples/Qzv Hat Clsd mf.wav", file_hash="h2")]
    assert gate._program_kit_files(one, "HATS", listed) == one
    assert one[0]["program_role"] == "hat_open"


@pytest.mark.usefixtures("acoustic")
def test_a_program_hit_too_long_for_its_category_rides_cut_to_the_cap(tmp_path, monkeypatch):
    """The program's open hat runs past HATS' length cap: it rides, cut to the cap with a fade,
    and the why log says it was cut; a non-program file as long is still left out, and every
    other file is as without the program."""
    from fourier.packs import curate, why_log
    from fourier.packs.curate import category, prompts as curate_prompts
    from fourier.packs.limits import DUR_CAP, DUR_CAP_SLACK_S
    cap = DUR_CAP["HATS"]
    pack = _pack(tmp_path, {"Kit.xpm": KIT})
    lib = tmp_path / "SampleLibrary" / "Acme"
    own = f"{pack}/Samples/Qzv Hat Open mf.wav"
    long_other = f"{lib}/Other9/Zorblax Hat Open Qvert.wav"
    paths = [f"{lib}/Other{i % 4}/Zorblax Hat {o}Qvert {i}.wav" for o in ("", "Open ") for i in range(16)] + [own, long_other]
    rng = np.random.default_rng(7)
    for p in paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        n = int((cap + 2.0) * SR) if p in (own, long_other) else 4000
        sf.write(p, rng.normal(0, 0.1, n) * np.exp(-np.arange(n) / (2.0 * SR)), SR, subtype="PCM_16")
    rows, _E, _id2row = _rows(paths)
    for r in rows:
        r.duration_s = sf.info(r.path).duration
    emb = rng.standard_normal((len(rows), 16)).astype("float32")
    monkeypatch.setattr(category, "index_stale", lambda s: (False, len(rows), len(rows)))
    monkeypatch.setattr(category, "load_index", lambda: (np.array([r.id for r in rows]), emb))
    monkeypatch.setattr(category, "_fetch_rows", lambda *a, **k: list(rows))
    monkeypatch.setattr(curate_prompts, "embed_text",
                        lambda t: np.random.default_rng(abs(hash(t)) % 2**32).standard_normal(16)
                        .astype("float32"))

    def build(out):
        _s, entries = curate.build_taxonomy(None, "HATS", str(out), homes={r.id: "HATS" for r in rows},
                                            support={}, votes={}, loudness=True, return_entries=True,
                                            budget_override=10, log=lambda m: None)
        return {e["src"]: e for e in entries}
    got = build(tmp_path / "with")
    (pack / "Kit.xpm").unlink()
    bare = build(tmp_path / "bare")
    same = lambda e: (e["family"], e["out"], e["out_md5"])   # noqa: E731
    assert {k: same(e) for k, e in got.items() if not e.get("rider")} == {k: same(e) for k, e in bare.items()}
    assert own not in bare and long_other not in got and long_other not in bare
    hit = got[own]
    assert (hit["program_role"], hit["rider"]) == ("hat_open", True)
    y, sr = sf.read(str(tmp_path / "with" / "HATS" / hit["out"]))
    assert len(y) / sr <= cap + DUR_CAP_SLACK_S and abs(y[-1]) < 1e-3
    doc = why_log.read(tmp_path / "with", "HATS")
    sid = next(r.id for r in rows if r.path == own)
    assert doc["cut"] == {str(sid): cap} and why_log.reason_for(doc, sid) is None
    assert why_log.reason_for(doc, next(r.id for r in rows if r.path == long_other)) == ("too_long", cap)


@pytest.mark.usefixtures("acoustic")
@pytest.mark.parametrize("seconds", [0.4, 5.0])
def test_a_too_long_program_file_rides_only_past_the_other_checks(tmp_path, seconds):
    """A program hit named as a tempo-named loop: the bpm guard leaves it out at any length,
    so past HATS' length cap it doesn't ride either."""
    kit = dict(KIT)
    kit[4] = ["Qzv Hat Open 120bpm mf"]
    pack = _pack(tmp_path, {"Kit.xpm": kit})
    s = f"{pack}/Samples"
    hat = f"{s}/Qzv Hat Open 120bpm mf.wav"
    rows, E, id2row = _rows([f"{s}/Qzv Hat Clsd mf.wav", hat])
    rows[1].duration_s = seconds
    rec, _fm, _st = gate._select_records(rows, CATEGORIES["HATS"], E, id2row, category="HATS")
    assert hat not in {d["path"] for d in rec}


@pytest.mark.usefixtures("acoustic")
def test_a_too_long_program_file_a_name_rule_homes_rides_too(tmp_path, monkeypatch):
    """A name override homes the program's open hat here, and the override's own length check
    leaves it out (past HATS' cap even once exported): it rides cut, as at the category's own
    cap; a non-program file it homes as long stays out."""
    from fourier.packs.limits import DUR_CAP
    pack = _pack(tmp_path, {"Kit.xpm": KIT})
    s = f"{pack}/Samples"
    hat, other = f"{s}/Qzv Hat Open mf.wav", f"{tmp_path}/SampleLibrary/Acme/Other/Zorblax Hat Qvert.wav"
    n = int((DUR_CAP["HATS"] + 2.0) * SR)
    for i, p in enumerate((hat, other)):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, np.random.default_rng(i).normal(0, 0.3, n), SR, subtype="PCM_16")
    rows, E, id2row = _rows([f"{s}/Qzv Hat Clsd mf.wav", hat, other])
    rows[1].duration_s = rows[2].duration_s = n / SR
    monkeypatch.setattr(gate, "_row_override", lambda r: (0, "HATS") if r.path in (hat, other) else (None, None))
    rec, _fm, st = gate._select_records(rows, CATEGORIES["HATS"], E, id2row, category="HATS")
    riders = {d["path"]: d for d in rec if d.get("rider")}
    assert riders[hat]["dur_cap"] == DUR_CAP["HATS"] and other not in {d["path"] for d in rec}
    assert st["too_long"] == 2


@pytest.mark.usefixtures("acoustic")
def test_a_programs_own_file_is_its_own_before_a_copy_is_anyones(tmp_path):
    """Two programs hold a byte-identical open hat, and the pool has the second pack's own
    file: it's that program's by its path, though the first pack's program matches it by
    its audio."""
    from fourier.ingest.importer import _hashes
    z = _pack(tmp_path, {"Kit.xpm": KIT})                      # Acme/Zorbl Kit
    plain = tmp_path / "SampleLibrary" / "Acme" / "Plain Kit"  # sorts first
    _touch(plain / "Samples", *(f"{n}.wav" for ns in KIT.values() for n in ns))
    (plain / "Kit.xpm").write_text(_xpm(KIT))
    z_hat, p_hat = f"{z}/Samples/Qzv Hat Open mf.wav", f"{plain}/Samples/Qzv Hat Open mf.wav"
    for p in (z_hat, p_hat):
        Path(p).write_bytes(b"RIFF one open hat")
    rec = [dict(id=1, path=z_hat)]
    rows = [SimpleNamespace(id=1, path=z_hat, file_hash=_hashes(z_hat)[1]),
            SimpleNamespace(id=2, path=p_hat, file_hash=_hashes(p_hat)[1])]
    gate._program_kit_files(rec, "HATS", rows)
    assert rec[0]["program"] == "Acme/Zorbl Kit/Kit.xpm"


def test_kit_files_ride_on_top_of_their_folder(monkeypatch):
    """_seat_kit_files: a hit the folders didn't pick rides in the folder its pool file was in,
    else the one whose picks sound most like it; a take rides with its hit (and only then
    gets take_of); picked files and every other folder's picks stay as they were; a file with
    no folder, or a full one, is left out (why: kit_unseated), and a seated rider's reasons
    are dropped."""
    from fourier.packs.curate import category as C
    E = np.eye(4, dtype="float32")
    rec = [dict(id=1, row=0, path="/l/a/Kick.wav"), dict(id=2, row=1, path="/l/a/Clap.wav"),
           dict(id=3, row=2, path="/l/z/Hit.wav", program="K.xpm", kit_takes=["/l/z/Hit 2.wav"]),
           dict(id=4, row=0, path="/l/z/Picked.wav", program="K.xpm", kit_takes=[])]
    riders = [dict(id=5, row=1, path="/l/z/Other.wav", program="K.xpm", kit_takes=[], rider=True),
              dict(id=6, row=2, path="/l/z/Hit 2.wav", kit_take="/l/z/Hit.wav", rider=True),
              dict(id=7, row=3, path="/l/z/Zorbquist Qvert 2.wav", kit_take="/l/z/Zorbquist Qvert.wav", rider=True)]
    clusters = [{"idxs": [0, 3], "_pick": [0, 3]}, {"idxs": [1, 2], "_pick": [1]}]
    b = SimpleNamespace(rec=list(rec), riders=riders, clusters=clusters, emb_n=E,
                        why={"near_dup": {3: 1, 6: 3}, "over_budget": {5: None}})
    C._seat_kit_files(b)
    assert [c["_pick"] for c in clusters] == [[0, 3], [1, 2, 4, 5]]
    assert [d["id"] for d in b.rec] == [1, 2, 3, 4, 5, 6]
    assert b.rec[5]["take_of"] == "/l/z/Hit.wav" and "take_of" not in b.rec[3] and "rider" not in b.rec[3]
    assert b.why == {"near_dup": {}, "over_budget": {}, "kit_unseated": {7: None}}
    monkeypatch.setattr(C, "MAX_PER_FAMILY", 2)
    clusters = [{"idxs": [0, 2], "_pick": [0, 1]}]
    b = SimpleNamespace(rec=list(rec[:3]), riders=[], clusters=clusters, emb_n=E, why={})
    C._seat_kit_files(b)
    assert clusters[0]["_pick"] == [0, 1] and b.why == {"kit_unseated": {3: None}}


def test_riders_are_named_last_and_move_no_folder_level(tmp_path):
    """A rider's name never moves another file's (_export_order puts riders last), and a drum
    folder's level is its own files' median: its riders follow it and move none of them."""
    from fourier.packs.curate import category as C
    from fourier.packs.curate.audio import _level_folder
    rec = [dict(path="/l/b/Snare.wav"), dict(path="/l/a/Snare.wav", rider=True)]
    assert C._export_order([0, 1], rec, {}) == [0, 1] and C._naming_order([0, 1], rec, {}) == [1, 0]
    entries = []
    for i, (amp, rider) in enumerate([(0.05, False), (0.06, False), (0.3, False)] + [(0.01, True)] * 4):
        p = tmp_path / "f" / f"{i}.wav"
        p.parent.mkdir(exist_ok=True)
        sf.write(str(p), amp * np.sin(np.arange(8000) * 0.05), SR, subtype="PCM_16")
        entries.append(dict(out=f"f/{i}.wav", **({"rider": True} if rider else {})))
    _level_folder(tmp_path, entries, tol_db=3.0, up=False)
    assert [bool(e.get("level_db")) for e in entries] == [False, False, True] + [False] * 4


@pytest.mark.usefixtures("acoustic")
@pytest.mark.parametrize("loudness", [False, True])
def test_a_category_built_with_a_program_is_the_one_without_plus_its_kit_files(tmp_path, monkeypatch, loudness):
    """SNARES built through the gate and the folders twice, with the program file and without:
    every other file is picked into the same folder under the same name with the same audio,
    and the program's hit and its takes are there on top (a take the folders left out as a
    take of its hit), named last."""
    from fourier.packs import curate
    from fourier.packs.curate import category, prompts as curate_prompts
    pack = _pack(tmp_path, {"Kit.xpm": KIT})
    lib = tmp_path / "SampleLibrary" / "Acme"
    paths = [f"{lib}/Other{i % 4}/Zorblax Snare Qvert {i}.wav" for i in range(24)]
    prog = [f"{pack}/Samples/Qzv Snare Center mf{t}.wav" for t in ("", "1", "2", "3")]
    paths += prog
    rng = np.random.default_rng(5)
    for i, p in enumerate(paths):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, rng.normal(0, 0.05 + 0.01 * (i % 7), 2000), SR, subtype="PCM_16")
    rows, _E, _id2row = _rows(paths)
    emb = rng.standard_normal((len(rows), 16)).astype("float32")
    emb[-3:] = emb[-4] + 0.001 * rng.standard_normal((3, 16)).astype("float32")   # the takes: alike
    monkeypatch.setattr(category, "index_stale", lambda s: (False, len(rows), len(rows)))
    monkeypatch.setattr(category, "load_index", lambda: (np.array([r.id for r in rows]), emb))
    monkeypatch.setattr(category, "_fetch_rows", lambda *a, **k: list(rows))
    monkeypatch.setattr(curate_prompts, "embed_text",
                        lambda t: np.random.default_rng(abs(hash(t)) % 2**32).standard_normal(16)
                        .astype("float32"))

    def build(out):
        _s, entries = curate.build_taxonomy(None, "SNARES", str(out), homes={r.id: "SNARES" for r in rows}, support={}, votes={},
                                            loudness=loudness, return_entries=True, budget_override=12,
                                            log=lambda m: None)
        return {e["src"]: e for e in entries}
    got = build(tmp_path / "with")
    (pack / "Kit.xpm").unlink()
    bare = build(tmp_path / "bare")
    same = lambda e: (e["family"], e["out"], e["out_md5"])   # noqa: E731
    assert {k: same(e) for k, e in got.items() if not e.get("rider")} == {k: same(e) for k, e in bare.items()}
    assert {k for k, e in got.items() if e.get("rider")} == set(prog) - set(bare) != set()
    hit = got[prog[0]]
    assert hit["program_role"] == "snare" and hit["kit_takes"] == prog[1:]
    for p in prog[1:]:
        assert got[p]["family"] == hit["family"]
        assert got[p].get("take_of") == (prog[0] if got[p].get("rider") else None)


# --- 00_KITS -------------------------------------------------------------------------------------------

def _kit_master(tmp_path) -> Path:
    """A master with a program pack (its hits marked `program`, a snare and a hat with takes:
    the snare's first one a pick of the folders, the rest riders; a loud snare) and another
    acoustic pack beside it."""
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
    prog = dict(program="Acme/Zorbl Kit/Kit.xpm")
    role = lambda r: dict(prog, program_role=r)   # noqa: E731
    snare = f"{lib}Zorbl Kit/Qzv Snare Center mf.wav"
    hat = f"{lib}Zorbl Kit/Qzv Hat Clsd mf.wav"
    add("KICKS", "Qzv Kick mf", **role("kick"), kit_takes=[])
    add("KICKS", "Qzv Kick Zed")                            # a file of the pack, no hit
    add("SNARES", "Qzv Snare Center mf", loud=True, **role("snare"),
        kit_takes=[f"{lib}Zorbl Kit/Qzv Snare Center mf{i}.wav" for i in (1, 2, 3, 4)])
    add("SNARES", "Qzv Snare Center mf1", loud=True)
    for i in (2, 3, 4):
        add("SNARES", f"Qzv Snare Center mf{i}", loud=True, take_of=snare, rider=True, rider_id=100 + i)
    add("HATS", "Qzv Hat Clsd mf", band="closed", **role("hat_closed"), kit_takes=[f"{lib}Zorbl Kit/Qzv Hat Clsd mf1.wav"])
    add("HATS", "Qzv Hat Clsd mf1", band="closed", take_of=hat, rider=True, rider_id=200)
    add("HATS", "Qzv Hat Open mf", band="open", **role("hat_open"), kit_takes=[])
    add("HATS", "Qzv Hat Open Room", band="open")           # a file of the pack, no hit
    for cat, name, r in (("CLAPS", "Qzv Clap", "clap"), ("CYMBALS", "Qzv Crash", "cymbal"),
                         ("TOMS", "Qzv Tom", "tom"), ("PERC", "Qzv Conga", "perc")):
        add(cat, name, **role(r), kit_takes=[])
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


@pytest.mark.usefixtures("acoustic")
def test_a_program_kit_fills_each_slot_by_the_programs_role(tmp_path):
    """The program's rim, homed in SNARES, sorts before its snare but isn't the snare: slots
    go by the role the program gave each hit, so the snare and its takes stay in the kit. A
    required role whose program hit isn't in the master is picked from the pack's files, and
    the program's other hits keep their slots."""
    root = _kit_master(tmp_path)
    man = manifests.read(root / "manifest.json")
    d = root / "SNARES" / "f"
    sf.write(str(d / "Qzv Rim mf.wav"), np.random.default_rng(1).normal(0, .1, 4000), SR, subtype="PCM_16")
    man["categories"]["SNARES"]["entries"].append(dict(
        family="f", out="f/Qzv Rim mf.wav", src="/x/SampleLibrary/Acme/Zorbl Kit/Qzv Rim mf.wav",
        out_md5=hashlib.md5((d / "Qzv Rim mf.wav").read_bytes()).hexdigest(), program="Acme/Zorbl Kit/Kit.xpm",
        program_role="perc"))
    man["categories"]["HATS"]["entries"] = [e for e in man["categories"]["HATS"]["entries"]
                                            if e["out"] != "f/Qzv Hat Open mf.wav"]
    (root / "manifest.json").write_text(json.dumps(man))
    (root / "HATS" / "f" / "Qzv Hat Open mf.wav").unlink()
    s = S.build_sets(root, log=lambda *a: None)
    got = {os.path.basename(e["out"]): e for e in s["KITS"]["entries"] if e["family"] == "kit-zorbl"}
    assert {"Qzv Snare Center mf.wav", "Qzv Kick mf.wav", "Qzv Hat Open Room.wav"} <= set(got)
    assert "Qzv Rim mf.wav" not in got and "Qzv Kick Zed.wav" not in got
    assert got["Qzv Snare Center mf1.wav"]["take_of"] == "KITS/kit-zorbl/Qzv Snare Center mf.wav"


@pytest.mark.usefixtures("acoustic")
def test_a_role_the_programs_hit_misses_here_gets_a_pin_by_name(tmp_path):
    """HATS holds the program's closed hat but not its open one (gated out before): the
    closed hat's pin stands for its role, and the pack's open hat is pinned by name, as a
    pack without a program gets."""
    pack = _pack(tmp_path, {"Kit.xpm": KIT})
    _touch(pack / "Other", "Qzv Hat Open A.wav", "Qzv Hat Open B.wav", "Qzv Hat Closed C.wav")
    s = f"{pack}/Samples"
    rec = [dict(path=f"{s}/Qzv Hat Clsd mf.wav", band="closed"),
           dict(path=f"{pack}/Other/Qzv Hat Open A.wav", band="open"),
           dict(path=f"{pack}/Other/Qzv Hat Open B.wav", band="open"),
           dict(path=f"{pack}/Other/Qzv Hat Closed C.wav", band="closed")]
    assert gate._kit_source_pins(rec, "HATS") == 2
    assert [d.get("pin") for d in rec] == ["kit", None, "kit", None]


@pytest.mark.usefixtures("acoustic")
def test_a_take_is_one_only_in_its_hits_category(tmp_path):
    """A closed hat's take that CYMBALS homed (its hit isn't in that pool) is no take there;
    and 00_KITS copies a hit's takes only from its own category."""
    pack = _pack(tmp_path, {"Kit.xpm": KIT})
    rec = [dict(path=f"{pack}/Samples/Qzv Hat Clsd mf1.wav")]
    assert gate._program_kit_files(rec, "CYMBALS") == [] and "kit_take" not in rec[0]
    root = _kit_master(tmp_path / "m")
    man = manifests.read(root / "manifest.json")
    d = root / "CLAPS" / "f"
    sf.write(str(d / "Qzv Snare Center mf9.wav"), np.zeros(100), SR, subtype="PCM_16")
    man["categories"]["CLAPS"]["entries"].insert(0, dict(
        family="f", out="f/Qzv Snare Center mf9.wav", out_md5=hashlib.md5((d / "Qzv Snare Center mf9.wav").read_bytes()).hexdigest(),
        src="/x/SampleLibrary/Acme/Zorbl Kit/Qzv Snare Center mf9.wav"))
    _first_take(man, "/x/SampleLibrary/Acme/Zorbl Kit/Qzv Snare Center mf9.wav")
    (root / "manifest.json").write_text(json.dumps(man))
    s = S.build_sets(root, log=lambda *a: None)
    assert "kit-zorbl/Qzv Snare Center mf9.wav" not in {e["out"] for e in s["KITS"]["entries"]}


def _first_take(man, src):
    """src first among the program snare's takes (`kit_takes`)."""
    hit = next(e for e in man["categories"]["SNARES"]["entries"] if e.get("program_role") == "snare")
    hit["kit_takes"].insert(0, src)


@pytest.mark.usefixtures("acoustic")
def test_a_take_never_takes_a_hits_name_in_its_kit(tmp_path):
    """A snare take named as the kit's tom (another folder) doesn't keep the tom out: every
    hit is copied before any take."""
    root = _kit_master(tmp_path)
    man = manifests.read(root / "manifest.json")
    d = root / "SNARES" / "g"
    d.mkdir()
    sf.write(str(d / "Qzv Tom.wav"), np.zeros(100), SR, subtype="PCM_16")
    man["categories"]["SNARES"]["entries"].insert(0, dict(
        family="g", out="g/Qzv Tom.wav", out_md5=hashlib.md5((d / "Qzv Tom.wav").read_bytes()).hexdigest(),
        src="/x/SampleLibrary/Acme/Zorbl Kit/Rooms/Qzv Tom.wav"))
    _first_take(man, "/x/SampleLibrary/Acme/Zorbl Kit/Rooms/Qzv Tom.wav")
    (root / "manifest.json").write_text(json.dumps(man))
    s = S.build_sets(root, log=lambda *a: None)
    tom = next(e for e in s["KITS"]["entries"] if e["out"] == "kit-zorbl/Qzv Tom.wav")
    assert tom["came_from"] == "TOMS/f/Qzv Tom.wav" and "take_of" not in tom


def test_a_file_two_pads_list_is_the_take_of_the_lower_pad(tmp_path):
    pads = {1: ["Qzv Kick mf"], 2: ["Zorblax Snare Qvert mf", "Zorblax Snare Qvert mf1", "Qzv Both mf2"],
            3: ["Qzv Hat Clsd mf", "Qzv Both mf2"], 4: ["Qzv Hat Open mf"]}
    pack = _pack(tmp_path, {"Kit.xpm": pads})
    kit = mpc.pack_kit(str(pack))
    s = f"{pack}/Samples"
    assert kit is not None and kit.take_of()[mpc.path_key(f"{s}/Qzv Both mf2.wav")] == f"{s}/Zorblax Snare Qvert mf.wav"
    assert f"{s}/Qzv Hat Clsd mf.wav" not in kit.takes


def test_a_program_that_isnt_a_regular_file_is_skipped(tmp_path):
    import threading
    fifo = tmp_path / "pipe.xpm"
    os.mkfifo(fifo)
    (tmp_path / "zero.xpm").symlink_to("/dev/zero")
    got: list = []
    t = threading.Thread(target=lambda: got.extend(
        [mpc.read_text(str(fifo)), mpc.read_text(str(tmp_path / "zero.xpm"))]), daemon=True)
    t.start()
    t.join(10)
    assert got == [None, None]


def test_a_packs_programs_are_read_once_while_they_dont_change(tmp_path, monkeypatch):
    pack = _pack(tmp_path, {"Kit.xpm": KIT})
    reads: list = []
    real = mpc.read_pads
    monkeypatch.setattr(mpc, "read_pads", lambda *a: reads.append(a[0]) or real(*a))
    a, b = mpc.pack_kit(str(pack)), mpc.pack_kit(str(pack))
    assert a is b and len(reads) == 1
    os.utime(pack / "Kit.xpm", ns=(1, 1))
    assert mpc.pack_kit(str(pack)) is not None and len(reads) == 2


@pytest.mark.usefixtures("acoustic")
def test_other_kits_are_the_ones_a_master_without_programs_gets(tmp_path):
    """A program kit takes its pack's kit's place; every other kit, a drum machine's too, is
    the one the master without the program's riders and marks gets, in the same order, though
    a riding hit's name says the machine."""
    root = _kit_master(tmp_path)
    man = manifests.read(root / "manifest.json")
    lib = "/x/SampleLibrary/Acme/"
    es = man["categories"]
    for cat, name, band in (("KICKS", "909 Kick A", None), ("SNARES", "909 Snare", None),
                            ("CLAPS", "909 Clap", None), ("HATS", "909 Hat Closed", "closed"),
                            ("HATS", "909 Hat Open", "open"), ("TOMS", "909 Tom", None)):
        es[cat]["entries"].append(dict(family="f", out=f"f/{name}.wav", src=f"{lib}Nine/{name}.wav", band=band))
    es["KICKS"]["entries"].append(dict(family="f", out="f/Qzv 909 Kick Zap.wav", band=None,
                                       src=f"{lib}Zorbl Kit/Qzv 909 Kick Zap.wav", program="Acme/Zorbl Kit/Kit.xpm",
                                       program_role="tom", kit_takes=[], rider=True))
    bare = json.loads(json.dumps(man))
    for cd in bare["categories"].values():
        cd["entries"] = [e for e in cd["entries"] if not e.get("rider")]
        for e in cd["entries"]:
            for k in ("program", "program_role", "kit_takes"):
                e.pop(k, None)
    got, was = S._kits(man), S._kits(bare)
    assert [n for n, _p in got] == [n for n, _p in was] and "kit-909" in dict(got)
    assert [(n, p) for n, p in got if n != "kit-zorbl"] == [(n, p) for n, p in was if n != "kit-zorbl"]
    assert "Qzv Kick mf.wav" in {os.path.basename(e["out"]) for _c, e in dict(got)["kit-zorbl"]}


@pytest.mark.usefixtures("acoustic")
def test_a_program_hit_from_a_copy_in_another_folder_is_its_programs_kits(tmp_path):
    """The program's open hat came into the master as a byte copy from another folder: it
    still fills the program kit's slot, since a hit's kit is its program's pack."""
    root = _kit_master(tmp_path)
    man = manifests.read(root / "manifest.json")
    for e in man["categories"]["HATS"]["entries"]:
        if e["out"] == "f/Qzv Hat Open mf.wav":
            e["src"] = "/x/SampleLibrary/Elsewhere/Zorbl Copy/Qzv Hat Open mf.wav"
    kit = dict(S._kits(man))["kit-zorbl"]
    assert "/x/SampleLibrary/Elsewhere/Zorbl Copy/Qzv Hat Open mf.wav" in {e["src"] for _c, e in kit}


@pytest.mark.usefixtures("acoustic")
def test_a_program_kit_counts_toward_no_kit_cap(tmp_path, monkeypatch):
    """With KIT_COUNT kits already made, a program pack whose files make no kit without the
    program (its open hat rides) still gets its program kit, after the others; the others are
    as they were."""
    root = _kit_master(tmp_path)
    man = manifests.read(root / "manifest.json")
    hats = man["categories"]["HATS"]["entries"]
    man["categories"]["HATS"]["entries"] = [e for e in hats if e["out"] != "f/Qzv Hat Open Room.wav"]
    for e in man["categories"]["HATS"]["entries"]:
        if e["out"] == "f/Qzv Hat Open mf.wav":
            e.update(rider=True, rider_id=300)
    monkeypatch.setattr(S, "KIT_COUNT", 1)
    bare = json.loads(json.dumps(man))
    for cd in bare["categories"].values():
        cd["entries"] = [e for e in cd["entries"] if not e.get("program")]
    assert [n for n, _p in S._kits(bare)] == ["kit-plain"]
    got, made = S._kit_plan(man)
    assert [n for n, _p in got] == ["kit-plain", "kit-zorbl"] and made == {"kit-zorbl"}
    assert got[0] == S._kits(bare)[0]
    monkeypatch.setattr(S, "KIT_ACOUSTIC_MAX", 0)                # past the program kits' cap
    assert S._kit_plan(man) == (S._kits(bare), set())


@pytest.mark.usefixtures("acoustic")
def test_a_packs_riders_leave_when_it_gets_no_program_kit(tmp_path, monkeypatch):
    """A program kit that isn't made (here past KIT_ACOUSTIC_MAX) takes its riders out of the
    master: their files and entries, the folder counts taken anew from the files left, each
    in the why log as kit_unused; its other files, and every other kit, stay."""
    from fourier.packs import why_log
    root = _kit_master(tmp_path)
    man = manifests.read(root / "manifest.json")
    man["categories"]["SNARES"]["files"] = len(man["categories"]["SNARES"]["entries"])
    (root / "manifest.json").write_text(json.dumps(man))
    (root / "SNARES" / "_manifest.json").write_text(json.dumps([{"family": "f", "copied": 7}]))
    why_log.write(root, "SNARES", {"category": "SNARES", "out": {}, "counts": {}, "files": 7,
                                   "cut": {"1": 4.0, "103": 3.0}})
    monkeypatch.setattr(S, "KIT_ACOUSTIC_MAX", 0)
    s = S.build_sets(root, log=lambda *a: None)
    man = manifests.read(root / "manifest.json")
    left = {e["out"] for e in man["categories"]["SNARES"]["entries"]}
    assert "f/Qzv Snare Center mf1.wav" in left and "f/Qzv Snare Center mf.wav" in left
    assert not [o for o in left if o.endswith(("mf2.wav", "mf3.wav", "mf4.wav"))]
    assert not (root / "SNARES" / "f" / "Qzv Snare Center mf2.wav").exists()
    assert "f/Qzv Hat Clsd mf1.wav" not in {e["out"] for e in man["categories"]["HATS"]["entries"]}
    assert man["categories"]["SNARES"]["files"] == len(left)
    assert json.loads((root / "SNARES" / "_manifest.json").read_text()) == [{"family": "f", "copied": len(left)}]
    doc = why_log.read(root, "SNARES")
    assert doc["out"]["kit_unused"] == {"102": None, "103": None, "104": None} and doc["files"] == len(left)
    assert doc["cut"] == {"1": 4.0}                        # a dropped rider's cut is gone
    zorbl = {os.path.basename(e["out"]) for e in s["KITS"]["entries"] if e["family"] == "kit-zorbl"}
    assert "Qzv Kick Zed.wav" in zorbl                       # the pack's kit as without the program
    assert not [e for e in s["KITS"]["entries"] if e.get("take_of")]


@pytest.mark.usefixtures("acoustic")
def test_dropping_riders_counts_nothing_twice(tmp_path, monkeypatch):
    """A build_sets that stops partway (here at a kit file it can't write) has dropped nothing,
    and dropping again on a manifest that still lists dropped riders takes the counts from
    the files left, so a rerun ends where one clean run does."""
    from fourier.packs import why_log
    root = _kit_master(tmp_path)
    man = manifests.read(root / "manifest.json")
    man["categories"]["SNARES"]["files"] = len(man["categories"]["SNARES"]["entries"])
    (root / "manifest.json").write_text(json.dumps(man))
    (root / "SNARES" / "_manifest.json").write_text(json.dumps([{"family": "f", "copied": 7}]))
    why_log.write(root, "SNARES", {"category": "SNARES", "out": {}, "counts": {}, "files": 7})
    monkeypatch.setattr(S, "KIT_ACOUSTIC_MAX", 0)
    real = S._write_kit_file

    def full(*a, **k):
        raise OSError("No space left on device")
    monkeypatch.setattr(S, "_write_kit_file", full)
    with pytest.raises(OSError):
        S.build_sets(root, log=lambda *a: None)
    assert (root / "SNARES" / "f" / "Qzv Snare Center mf2.wav").exists()
    monkeypatch.setattr(S, "_write_kit_file", real)
    stale = manifests.read(root / "manifest.json")
    S.build_sets(root, log=lambda *a: None)
    assert S._drop_unused_riders(root, stale, set(), log=lambda *a: None) > 0     # a rerun on the old list
    left = [e for e in manifests.read(root / "manifest.json")["categories"]["SNARES"]["entries"]]
    assert json.loads((root / "SNARES" / "_manifest.json").read_text())[0]["copied"] == len(left)
    assert why_log.read(root, "SNARES")["files"] == len(left)


@pytest.mark.usefixtures("acoustic")
def test_a_rider_no_kit_copies_leaves_though_its_kit_is_made(tmp_path):
    """The program's kit is made, but a rider it has no slot for (a rim SNARES gives the snare
    role, its program the perc one; a take past KIT_TAKES - 1) leaves the master; every rider
    left is in a kit."""
    root = _kit_master(tmp_path)
    man = manifests.read(root / "manifest.json")
    d = root / "SNARES" / "f"
    sf.write(str(d / "Qzv Rim mf.wav"), np.random.default_rng(1).normal(0, .1, 4000), SR, subtype="PCM_16")
    man["categories"]["SNARES"]["entries"].append(dict(
        family="f", out="f/Qzv Rim mf.wav", src="/x/SampleLibrary/Acme/Zorbl Kit/Qzv Rim mf.wav",
        out_md5=hashlib.md5((d / "Qzv Rim mf.wav").read_bytes()).hexdigest(), program="Acme/Zorbl Kit/Kit.xpm",
        program_role="perc", kit_takes=[], rider=True, rider_id=999))
    (root / "manifest.json").write_text(json.dumps(man))
    s = S.build_sets(root, log=lambda *a: None)
    used = {e["came_from"] for e in s["KITS"]["entries"]}
    man = manifests.read(root / "manifest.json")
    riders = {f"{c}/{e['out']}" for c, cd in man["categories"].items() for e in cd["entries"] if e.get("rider")}
    assert riders and riders <= used
    snares = {e["out"] for e in man["categories"]["SNARES"]["entries"]}
    assert not {"f/Qzv Rim mf.wav", "f/Qzv Snare Center mf4.wav"} & snares
    assert not (d / "Qzv Rim mf.wav").exists() and "kit-zorbl" in {e["family"] for e in s["KITS"]["entries"]}


def test_a_name_the_last_build_gave_a_rider_stays_its_own():
    """Riders are named after the other new files, but a rider the last build named keeps its
    name: a new pick of the same stem gets the next one."""
    from fourier.packs.curate.category import _export_order
    from fourier.packs.curate.sticky import _choose_outname
    rec = [dict(path="/lib/P/Rooms/Zwonkqvert.wav"), dict(path="/lib/P/Samples/Zwonkqvert.wav", rider=True),
           dict(path="/lib/P/Aaa/Zwonkqvert.wav", rider=True)]
    prev = {"/lib/P/Samples/Zwonkqvert.wav": "Zwonkqvert.wav"}
    taken, got = set(), {}
    for i in _export_order([0, 1, 2], rec, prev):
        n = _choose_outname("Zwonkqvert", taken, prev.get(rec[i]["path"]))
        taken.add(n.lower())
        got[rec[i]["path"]] = n
    assert got == {"/lib/P/Samples/Zwonkqvert.wav": "Zwonkqvert.wav", "/lib/P/Rooms/Zwonkqvert.wav": "Zwonkqvert_2.wav",
                   "/lib/P/Aaa/Zwonkqvert.wav": "Zwonkqvert_3.wav"}


# --- renders -----------------------------------------------------------------------------------------

def _with_takes(root: Path, decoy=True, rider=False) -> Path:
    """The Squid tests' master, with three recorded takes of kit A's snare in SNARES and in
    KITS, (decoy) a snare of its folder that is no take, and (rider) a program hit riding in
    SNARES."""
    master = _master(root)
    man = json.loads((master / "manifest.json").read_text())
    if rider:
        md5 = _write(master / "SNARES" / "snares" / "Rim_Wuzzle.wav", 0.3, note=440.0)
        man["categories"]["SNARES"]["entries"].append(dict(
            family="snares", out="snares/Rim_Wuzzle.wav", src="Acme/SNARES/Rim_Wuzzle.wav", out_md5=md5,
            program="Acme/Zorbl Kit/Kit.xpm", program_role="perc", kit_takes=[], rider=True))
    for name, take in (("Snare_A_Wuzzle_mf1", True), ("Snare_A_Wuzzle_mf2", True), ("Snare_A_Wuzzle_mf3", True),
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
    file and byte for byte, what it renders without them, and their path locks are the same;
    a program hit riding in a category is a real hit: it's rendered and locked too."""
    from fourier.packs.device_lock import load_lock
    from fourier.packs.verify import PASS
    from fourier.packs.verify.device import check_render
    dev = DeviceLoader(user_dirs=[]).load(did)
    assert dev.takes is False
    plain = _master(tmp_path / "a")
    takes = _with_takes(tmp_path / "b", decoy=False, rider=True)
    got = []
    for name, master in (("a", plain), ("b", takes)):
        locks = tmp_path / f"locks-{name}"
        R.render_master_to_device(master, dev, tmp_path / f"out-{name}", release="v1", lock_dir=locks,
                                  log=lambda m: None)
        lock = load_lock(did, locks)
        got.append((_files(tmp_path / f"out-{name}"), {k: v["path"] for k, v in lock.files.items()}))
    hit = [k for k in got[1][0] if "Rim_Wuzzle" in k]
    assert len(hit) == 1 and {k: v for k, v in got[1][0].items() if k not in hit} == got[0][0]
    assert {k: v for k, v in got[1][1].items() if "Rim_Wuzzle" not in k} == got[0][1]
    assert "SNARES|Acme/SNARES/Rim_Wuzzle.wav" in got[1][1] and not [k for k in got[1][1] if "mf" in k]
    res = {r.check: r.level for r in check_render(takes, tmp_path / "out-b", dev)}
    assert res[f"{did}: every master file rendered"] == PASS


def test_the_squid_renders_takes_and_a_snare_channel_plays_the_hit_and_its_recorded_takes(tmp_path):
    dev = DeviceLoader(user_dirs=[]).load("squid_salmple")
    assert dev.takes is True
    master = _with_takes(tmp_path / "m")
    out = tmp_path / "out"
    R.render_master_to_device(master, dev, out, log=lambda m: None)
    pool = out / "Pool" / "Fourier"
    assert (pool / "00_KITS" / "kit-acme-a" / "snare_a_wuzzle_mf1.wav").is_file()
    assert len(list(pool.glob("*_SNARES/snares/snare_a_wuzzle_mf*.wav"))) == 3
    b = out / "Set F-Drum" / "Bank 1" / "3"
    y, h, _b = SM.read_wav(next(b.iterdir()), 3)
    parts = [sf.read(str(pool / "00_KITS" / "kit-acme-a" / f"{n}.wav"), dtype="int16")[0]
             for n in ("snare_a", "snare_a_wuzzle_mf1", "snare_a_wuzzle_mf2", "snare_a_wuzzle_mf3")]
    assert np.array_equal(y, np.concatenate(parts)) and h.channel_flags == SM.CUE_RANDOM
    assert len(h.cue_sets) == 4
    man = json.loads((master / "manifest.json").read_text())
    have = {f"{c}/{e['out']}" for g in ("categories", "sets") for c, cd in man[g].items() for e in cd["entries"]}
    kit = Q.kits(man)[0]
    assert [p for p, _c in kit.hits["snare"]] == ["KITS/kit-acme-a/Snare_A.wav"]   # takes are no hits
    have.discard("KITS/kit-acme-a/Snare_A_Wuzzle_mf2.wav")
    assert Q.kit_hits(man, kit, "snare", have) == [
        "KITS/kit-acme-a/Snare_A.wav", "KITS/kit-acme-a/Snare_A_Wuzzle_mf1.wav", "KITS/kit-acme-a/Snare_A_Wuzzle_mf3.wav"]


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
