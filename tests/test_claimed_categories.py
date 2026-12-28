"""What an added category can do beyond its labels: claim files by path, tag and length, cut long ones to
their steadiest part, and take one file a patch. Every pack and file here is invented."""
import json
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from childproc import run_child

from fourier import taxonomy
from fourier.packs import curate_config, library_ratings, patches, rules
from fourier.packs.curate import audio, copies, gate, homes, listen, prompts
from fourier.packs.curate_config import CATEGORIES

from .test_curate import _row
from .test_why import _row as why_row
from .test_why import route_one

HUMS = dict(kind="oneshot", labels=None, phrases=["a steady hum"], noise=r"(?!x)x", dims=[("br", ("dark", "bright"))],
            cut_to=30.0, patch_key=60, claims=dict(match=r"(?<![a-z])hum|\[[^]]*Pad", unless=r"loop", min_s=20, max_s=500))


@pytest.fixture
def hums(monkeypatch):
    monkeypatch.setitem(CATEGORIES, "HUMS", HUMS)
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.ones(512, dtype="float32"))


def _hum(name="Zorbl Hum.wav", dur=90.0, tags='["Pad"]', folder="Acme/Qzv", **k):
    return why_row(f"/lib/SampleLibrary/{folder}/{name}", tags=tags, dur=dur, **k)


def test_a_category_claims_by_path_tags_and_length(hums, monkeypatch):
    assert rules.claimed_by("Acme/Qzv/Hum 1.wav", (), 30) == "HUMS" == rules.claimed_by("Acme/Qzv/04.wav", ["One Shot", "Pad"], 30)
    assert not any(rules.claimed_by(*a) for a in (("Acme/Hum 1.wav", (), 19), ("Acme/Hum 1.wav", (), 501), ("Acme/Hum Loop.wav", (), 30)))
    assert route_one(_hum(), monkeypatch)[:2] == ("claimed", "HUMS")
    assert route_one(_hum(dur=12.0), monkeypatch)[1] != "HUMS"
    assert route_one(_hum(folder="Acme/Impulse Responses"), monkeypatch)[1] is None
    # an instrument pack's file goes to who claims it, a phrase and a file rated Misfiled there don't
    with monkeypatch.context() as m:
        m.setattr(homes, "INST_ROUTED_PACKS", re.compile("."))
        assert route_one(_hum(), monkeypatch)[1] == "HUMS" and route_one(_hum(dur=12.0), monkeypatch)[1] is None
    monkeypatch.setattr(homes, "_is_phrase", lambda r: True)
    assert route_one(_hum(), monkeypatch)[1] == "PHRASES"
    monkeypatch.setattr(homes, "_is_phrase", lambda r: False)
    monkeypatch.setattr(homes._Route, "misfiled_in", lambda self, r: {"HUMS"})
    assert route_one(_hum(), monkeypatch)[1] != "HUMS"


def test_a_reservation_beats_a_claim_and_an_off_category_claims_nothing(hums, monkeypatch):
    monkeypatch.setattr(rules, "NAME_RESERVED", [(("zorbl",), "SYNTH")])
    assert route_one(_hum(), monkeypatch)[1] != "HUMS"
    monkeypatch.setattr(rules, "NAME_RESERVED", [])
    monkeypatch.setitem(homes.PACK_HOME, "Acme", "PIANO")
    assert route_one(_hum(), monkeypatch)[1] != "HUMS"
    monkeypatch.delitem(homes.PACK_HOME, "Acme")
    assert route_one(_hum(), monkeypatch)[1] == "HUMS"
    monkeypatch.setattr(curate_config, "CATEGORIES_OFF", {"HUMS"})
    monkeypatch.setattr(homes, "CATEGORIES_OFF", {"HUMS"})
    assert rules.claimed_by("Acme/Hum 1.wav", (), 30) is None and route_one(_hum(), monkeypatch)[1] != "HUMS"


def test_copies_follow_the_one_that_is_claimed(hums):
    got = {1: "SYNTH", 2: "HUMS", 4: "SUB"}
    homes._unify_twin_homes(got, {1: "a", 2: "a", 3: "a", 4: "b", 5: "b"})
    assert got == {1: "HUMS", 2: "HUMS", 3: "HUMS", 4: "SUB"}
    got = {1: "PHRASES", 2: "HUMS"}
    homes._unify_twin_homes(got, dict.fromkeys((1, 2, 3), "a"))
    assert got == {1: "PHRASES", 2: "PHRASES"}                              # a phrase's copies stay together
    assert copies._copy_winner([("PIANO", "/l/Acme/Piano.wav"), ("HUMS", "/l/Acme/Hum.wav")]) == ("HUMS", "/l/Acme/Hum.wav")


KEY = dict(classes=["OneShot"], categories=[], canonical=["class.oneshot", "keys"], ableton_tags=["Piano"], chroma_concentration=3.0, harmonicity=0.9, n_events=1)


def _file(name, dur, **k):
    return _row(id=1, filename=name, rel_path=f"Acme/Qzv/{name}", path=f"/l/Acme/Qzv/{name}", duration_s=dur, **{**KEY, **k})


def _pool(category, row, home):
    why: dict = {}
    rec, _fm, _stats = gate._select_records([row], CATEGORIES[category], np.eye(512, dtype="float32")[:1], {1: 0}, homes={1: home}, support={},
                                            category=category, why=why)
    return [d["id"] for d in rec], why


def test_a_claimed_file_of_any_length_joins_and_no_instrument_takes_it(hums):
    assert _pool("HUMS", _file("Hum C3.wav", 400.0), "HUMS")[0] == [1]
    assert _pool("SYNTH", _file("Hum C3.wav", 400.0), "SYNTH")[1]["hygiene"] == {1: "over 60 s"}       # others still refuse one that long
    piano = _file("Hum Piano C3.wav", 4.0)
    assert _pool("PIANO", piano, None)[0] == [1] and _pool("PIANO", piano, "HUMS")[0] == []
    # a name that another category's override takes stays with the claim
    assert _pool("HUMS", _file("Hum Kalimba C3.wav", 30.0), "HUMS")[0] == [1] and _pool("ACOUSTIC", _file("Hum Kalimba C3.wav", 30.0), "HUMS")[0] == []


def test_a_keep_can_name_a_long_file_only_where_it_is_cut(hums, tmp_path):
    t = dict(src="/l/Acme/Hum.wav", short="Acme/Hum.wav", duration_s=300.0)
    assert library_ratings.never_in(t, "HUMS") is None and "300 s long" in library_ratings.never_in(t, "PADS")
    sf.write(tmp_path / "long.wav", np.zeros(8000 * 61), 8000)
    sf.write(tmp_path / "short.wav", np.zeros(8000 * 21), 8000)
    long, short = (dict(src=str(tmp_path / f"{n}.wav"), category="HUMS") for n in ("long", "short"))
    with pytest.raises(ValueError, match="61 s long"):
        library_ratings.aim(long, "misfiled", "PADS")
    assert library_ratings.aim(short, "misfiled", "PADS") == (short, "PADS") and library_ratings.aim(long, "keep", None) == (long, None)


def test_a_move_tag_no_build_could_follow_only_takes_the_file_out(hums, tmp_path, monkeypatch):
    from fourier.packs import ratings
    sf.write(tmp_path / "long.wav", np.zeros(8000 * 61), 8000)
    sf.write(tmp_path / "short.wav", np.zeros(8000 * 21), 8000)
    m = tmp_path / "m"
    m.mkdir()
    es = [dict(src=str(tmp_path / f"{n}.wav"), out=f"dark/{n}.wav", family="dark") for n in ("long", "short")]
    (m / "manifest.json").write_text(json.dumps(dict(generated="2026-01-01", categories=dict(HUMS=dict(entries=es)))))
    items = {f"HUMS/dark/{n}.wav": dict(keywords=["Fourier|Move-PADS"], colors=[]) for n in ("long", "short")}
    monkeypatch.setattr(ratings, "read_folder_items", lambda *a, **k: items)
    said: list = []
    for _ in range(2):
        ratings.harvest(str(m), str(tmp_path / "r.json"), log=said.append)
        R = ratings.load_store(str(tmp_path / "r.json"))["ratings"]
        assert {p.rsplit("/", 1)[1]: (r["verdict"], r.get("target")) for p, r in R.items()} == {
            "long.wav": ("misfiled", None), "short.wav": ("misfiled", "PADS")}
    assert any("long.wav" in x and "61 s long" in x for x in said) and not any("short.wav" in x for x in said)


def test_the_packs_it_named_are_not_cut_down(hums, monkeypatch):
    monkeypatch.setattr(gate, "INSTRUMENT_PACKS", re.compile("Qzv"))
    monkeypatch.setattr(gate, "INST_ROUTED_PACKS", re.compile("Qzv"))
    monkeypatch.setattr(gate, "_cap_instrument_packs", lambda rec, emb_n: rec[:20])
    monkeypatch.setattr(gate, "pack_of", lambda rel, path: "Qzv")
    rows = [_row(id=i, filename=f"Hum {i}x.wav", rel_path=f"Acme/Qzv/Hum {i}x.wav", path=f"/l/Acme/Qzv/Hum {i}x.wav", file_hash=f"h{i}", duration_s=30.0 + i / 7, **KEY) for i in range(40)]
    E = np.eye(512, dtype="float32")[:40]
    rec, _fm, _stats = gate._select_records(rows, dict(HUMS, patch_key=None), E, {i: i for i in range(40)}, homes=dict.fromkeys(range(40), "HUMS"), support={}, category="HUMS", why={})
    assert len(rec) > 20


def test_an_added_category_takes_one_file_a_patch_without_the_ear():
    names = ["Hum Zorbl C2", "Hum Zorbl C3", "Hum Zorbl G3", "Hum Vqx C5", "Hum Vqx F2"]
    rec = [dict(id=i, row=i, path=f"/l/Acme/Qzv/{n}.wav", ab=[], dur=5.0) for i, n in enumerate(names)]
    g = SimpleNamespace(category="HUMS", ear=None, rec=list(rec), floor=0, stats={}, why={}, drops=(), cfg=HUMS)
    listen.listen(g)
    assert {names[d["id"]] for d in g.rec} == {"Hum Zorbl C3", "Hum Vqx F2"} and set(g.why) == {"same_patch"}
    assert patches.note("Hum Vqx F2.wav") == 53
    g = SimpleNamespace(category="HUMS", ear=None, rec=list(rec), floor=0, stats={}, why={}, drops=(), cfg={})
    listen.listen(g)
    assert len(g.rec) == 5                      # a category that asks for nothing keeps them all


PARTS = [dict(match="reed", keys=[60, 72]), dict(match="brass", most=2)]


def _parted(names, cfg=HUMS, **said):
    rec = [dict(id=i, row=i, path=f"/l/Acme/Qzv/{n}.wav", ab=[], dur=5.0, **said.get(f"r{i}", {})) for i, n in enumerate(names)]
    E = np.eye(512, dtype="float32")[:len(rec)]
    g = SimpleNamespace(category="HUMS", ear=None, rec=rec, floor=0, stats={}, why={}, drops=(), emb_n=E, cfg=dict(cfg, parts=PARTS))
    listen.listen(g)
    return {names[d["id"]] for d in g.rec}, g.why


def test_a_part_takes_a_patch_at_each_of_its_keys():
    got, why = _parted(["Reed Zorbl C1", "Reed Zorbl C3", "Reed Zorbl E3", "Reed Zorbl B3", "Reed Vqx C1", "Reed Vqx C3", "Reed Vqx D3", "Hum Qzv C3", "Hum Qzv C4", "Reed Plim"])
    assert got == {"Reed Zorbl C3", "Reed Zorbl B3", "Reed Vqx C3", "Hum Qzv C3", "Reed Plim"}      # (nothing near C4: one)
    assert set(why) == {"same_patch"}
    # the last build's file, or one you keep, holds the key it is nearest to, never another's turn
    whole = [f"Reed Zorbl {n}{o}" for o in (2, 3, 4) for n in ("C", "D", "E", "F", "G", "A", "B")]
    for said in (dict(incumbent=True), dict(pin=True)):
        for at, want in (("C4", {"C3", "C4"}), ("C3", {"C3", "C4"}), ("B3", {"C3", "B3"})):
            assert _parted(whole, **{f"r{whole.index('Reed Zorbl ' + at)}": said})[0] == {f"Reed Zorbl {n}" for n in want}
    assert _parted(["Far Zorbl C5", "Reed Zorbl C6"])[0] == {"Far Zorbl C5", "Reed Zorbl C6"}
    assert _parted(["Reed Zorbl D3", "Reed Zorbl G3"], r1=dict(incumbent=True))[0] == {"Reed Zorbl G3"}     # (a newcomer doesn't push it out)
    # a patch in two folders is of one part, whichever comes first
    two = ["Reed/Zorbl C3", "Soft/Zorbl C4"]
    assert _parted(two)[0] == set(two) == _parted(two[::-1])[0]
    # one you keep is never the one given up, however close it sits to another
    got, _ = _parted(["Reed Zorbl C3", "Reed Zorbl D3", "Reed Zorbl C4"], r0=dict(pin=True), r1=dict(pin=True))
    assert got == {"Reed Zorbl C3", "Reed Zorbl D3", "Reed Zorbl C4"}


def test_a_part_holds_at_most_its_number():
    names = [f"Brass {w} C3" for w in ("Zorbl", "Vqx", "Qzv", "Plim", "Drux")]
    got, why = _parted([*names, "Hum Qzv C3"], r3=dict(pin=True))
    assert len(got) == 3 and {"Brass Plim C3", "Hum Qzv C3"} <= got
    assert set(why) == {"part_full"} and len(why["part_full"]) == 3 and set(why["part_full"].values()) == {2}


@pytest.mark.parametrize("engine, said", [
    (dict(parts=[dict(match="x")]), "needs patch_key"), (dict(patch_key=60, parts=[dict(most=2)]), "needs match"), (dict(patch_key=60, parts=dict(match="x")), "a list"),
    (dict(patch_key=60, parts=[dict(match="(")]), "isn't a regex"), (dict(patch_key=60, parts=[dict(match="x", keys=[])]), "keys"),
    (dict(patch_key=60, parts=[dict(match="x", keys=["C3"])]), "keys"), (dict(patch_key=60, parts=[dict(match="x", keys=[60, 64])]), "apart"), (dict(patch_key=60, parts=[dict(match="x", most=-1)]), "most"),
    (dict(claims=dict(match="(")), "isn't a regex"), (dict(claims=dict(unless="x")), "needs match"), (dict(claims="hum"), "needs match"),
    (dict(claims=dict(match="x", when="y")), "needs match"), (dict(claims=dict(match="x", min_s="20")), "seconds"),
    (dict(cut_to=90), "cut_to"), (dict(cut_to="30"), "cut_to"), (dict(patch_key="C3"), "patch_key"),
])
def test_a_wrong_setting_is_said_before_the_build(engine, said):
    entry = dict(kind="oneshot", noun="hum", prompts=["a hum"], engine=engine)
    with pytest.raises(taxonomy.TaxonomyError, match=said):
        taxonomy.with_added({"HUMS": entry})
    with pytest.raises(taxonomy.TaxonomyError, match="oneshot"):
        taxonomy.with_added({"HUMS": dict(entry, kind="gated", labels=["fx.nature"], engine=dict(claims=dict(match="x")))})


# --- the cut ------------------------------------------------------------------------------------

@pytest.mark.parametrize("shape", ["mono", "stereo", "out of phase"])
def test_a_long_sound_is_cut_to_its_steadiest_part(shape, tmp_path):
    sr, rng = 8000, np.random.default_rng(0)
    level = np.concatenate([np.linspace(0, 1, 20 * sr), 0.5 + 0.4 * np.sin(np.arange(20 * sr) / sr * 3), np.full(35 * sr, 0.6), np.linspace(0.6, 0, 10 * sr), np.zeros(40 * sr)])
    y = 0.9 * level * rng.uniform(-1, 1, len(level))
    y = y if shape == "mono" else np.stack([y, -y if "phase" in shape else y], axis=1)
    sf.write(tmp_path / "x.wav", y, sr, subtype="FLOAT")
    out, got = audio.read_steadiest(tmp_path / "x.wav", 30)
    assert got == sr and len(out) == 30 * sr and out.ndim == y.ndim
    mono = out if out.ndim == 1 else out[:, 0]
    assert abs(mono[0]) < 1e-9 and abs(mono[-1]) < 1e-6
    rms = np.sqrt(np.square(mono[2 * sr:28 * sr].reshape(-1, sr)).mean(1))
    assert rms.min() > 0.29 and rms.max() / rms.min() < 1.1         # the held part: not the swell, the wobble or the silence


def test_a_short_or_silent_or_broken_file_is_read_all_the_same(tmp_path):
    sr = 8000
    for n in (25 * sr, 30 * sr):
        sf.write(tmp_path / "a.wav", np.full(n, 0.5), sr)
        assert len(audio.read_steadiest(tmp_path / "a.wav", 30)[0]) == n and audio.read_steadiest(tmp_path / "a.wav", 30)[0][0] == pytest.approx(0.5, abs=1e-3)
    y = np.zeros(40 * sr)
    y[5 * sr] = np.nan
    sf.write(tmp_path / "b.wav", y, sr, subtype="FLOAT")
    out = audio.read_steadiest(tmp_path / "b.wav", 30)[0]
    assert len(out) == 30 * sr and np.isfinite(out).all()


# --- a whole build ------------------------------------------------------------------------------

CHILD = r'''
def main():
    import json, os, sys
    from pathlib import Path
    import numpy as np
    work = Path(sys.argv[1]).resolve()
    home, lib, out = work / "home", work / "lib" / "SampleLibrary", work / "out" / "FourierCurated"
    for d in (home, lib, out.parent, work / "locks"):
        d.mkdir(parents=True, exist_ok=True)
    (work / "mine.yaml").write_text("""
add_categories:
  HUMS:
    kind: oneshot
    noun: hum
    roles: [no_sets]
    prompts: [a dark hum, a bright hum, a metallic hum]
    engine: {dims: [[br, [dark, bright]]], noise: '(?!x)x', cut_to: 5, claims: {match: /hums/, min_s: 3}}
    budget: 40
""")
    (work / "fourier.toml").write_text(f"""size = "fixed"
    overlay = "mine.yaml"
    [advanced]
    BUDGETS = {{KICKS = 4}}
    [output]
    master = "{out}"
    """)
    os.environ.update(FOURIER_HOME=str(home), FOURIER_CURATED_DIR=str(out), FOURIER_LOCK_DIR=str(work / "locks"),
                      FOURIER_CONFIG=str(work / "fourier.toml"), FOURIER_LIBRARY=str(lib))
    for k in ("FOURIER_RESOLVED_CONFIG", "FOURIER_NO_STICKY"):
        os.environ.pop(k, None)
    import fourier.analysis.clap_features as CF
    from fourier import demo, synthlib as S
    CF.embed_text = demo.fake_embed_text
    plan, real = S._plan, demo.audio_embedding
    demo.audio_embedding = lambda f: real(S.SynthFile(**{**vars(f), "rel": f.rel.replace("/Hums/", "/Pads/")})) if "/Hums/" in f.rel else real(f)

    def more():
        def hum(r, i):
            n = int(S.SR * (4 if i % 4 else 70))
            y = 0.4 * np.sin(2 * np.pi * (90 + 7 * i) * np.arange(n) / S.SR)
            return y.astype(np.float32)
        return plan() + [(f"Acme Hums {i % 5}/Hums/Qzv {i:02d}.wav", lambda r, i=i: hum(r, i),
                          dict(classes=["OneShot"], categories=["Tone Pads & Textures"], harmonicity=0.9, noisiness=0.1)) for i in range(60)]
    S._plan = more
    demo.fill_db(home / "library.db", lib, S.generate(lib))
    from fourier.cli import main as cli
    from fourier.packs import manifests
    try:
        cli(["--db", str(home / "library.db"), "build", "--all", "--no-scan", "-j", "1", "--out", str(out)], standalone_mode=False)
    except SystemExit as e:
        assert not e.code, e.code
    import soundfile as sf
    m = manifests.read(out / "manifest.json")["categories"]
    src = {c: [e["src"] for e in v["entries"]] for c, v in m.items()}
    long = [(sf.info(e["src"]).duration, sf.info(str(out / "HUMS" / e["out"]) if not (out / e["out"]).exists() else str(out / e["out"])).duration)
            for e in m["HUMS"]["entries"]]
    json.dump(dict(src=src, long=long), open(sys.argv[2], "w"))

if __name__ == "__main__":
    main()
'''


@pytest.mark.slow
def test_a_build_with_a_claiming_category_passes_verify(tmp_path):
    (tmp_path / "child.py").write_text(CHILD)
    r = run_child([sys.executable, str(tmp_path / "child.py"), str(tmp_path / "w"), str(tmp_path / "out.json")])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    got = json.loads((tmp_path / "out.json").read_text())
    assert len(got["src"]["HUMS"]) >= 30 and all("/Hums/" in p for p in got["src"]["HUMS"])      # claimed files have no cap of routed ones
    assert not any("/Hums/" in p for c, v in got["src"].items() if c != "HUMS" for p in v)
    assert any(a > 60 for a, _b in got["long"]) and all(b <= 5.01 for _a, b in got["long"])
