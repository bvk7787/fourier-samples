"""Frozen sets (packs/frozen.py): scenes and kits that keep their own sounds."""
# ruff: noqa: F811 (fixtures of other test files, asked for by name)
import hashlib
import json
import re
import shutil

import numpy as np
import pytest
import soundfile as sf
import yaml
from click.testing import CliRunner

from fourier.cli import main
from fourier.devices.loader import DeviceLoader
from fourier.packs import frozen as F
from fourier.packs import samples_ii as S
from fourier.packs import squid as Q
from fourier.packs import squid_list as L

from .test_samples_ii import KIT, SR, hit, put, rig  # noqa: F401 (rig is a fixture)
from .test_squid_device import _dev
from .test_squid_list import _put, _scene, _tone, mine  # noqa: F401 (mine is a fixture)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def _publish(releases):
    """The manifest each release has: where every file of it came from."""
    for rel in (p for p in releases.iterdir() if p.is_dir()):
        cats = {}
        for p in sorted(rel.rglob("*.wav")):
            cat, out = p.relative_to(rel).as_posix().split("/", 1)
            cats.setdefault(cat, dict(entries=[]))["entries"].append(dict(
                out=out, src=f"Acme/Raw/{p.stem}.wav", out_md5=hashlib.md5(p.read_bytes()).hexdigest()))
        (rel / "manifest.json").write_text(json.dumps(dict(categories=cats)))


@pytest.fixture
def scenes(mine):
    _publish(mine.root.parent)
    return mine


def _make(name, device="squid_salmple", **kw):
    said = []
    got = F.make(name, _dev() if device == "squid_salmple" else DeviceLoader().load(device), said.append, **kw)
    return (*got, said)


def _files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*"))
            if p.is_file() and not p.name.startswith(".")}


def _pin(path, pin):
    path.write_text(f"frozen: {pin}\n" + re.sub(r"^frozen: .*\n", "", path.read_text(), flags=re.M))


# --- scenes ---------------------------------------------------------------------------------

@pytest.mark.acceptance("A36")
def test_frozen_scenes_render_the_same_banks_with_the_release_gone(scenes):
    mine = scenes
    before = _files(mine()[0] / "Set Mine")
    made, changes, _path, _said = _make("my-scenes")
    assert made.label == "my-scenes/v1" and changes == [] and len(made.doc["sounds"]) == 8
    _pin(mine.dir / "squid_scenes.yaml", "my-scenes/v1")
    shutil.rmtree(mine.root.parent)                     # every release
    out, said, _got = mine("frozen")
    assert _files(out / "Set Mine") == before
    assert any("frozen set my-scenes/v1" in x for x in said) and not any("WARNING" in x for x in said)


def test_a_sound_is_found_by_its_hash_and_says_where_it_came_from(scenes):
    mine, rel = scenes, "DRUMLOOPS/a/stomp.wav"
    made = _make("my-scenes")[0]
    sha = made.doc["files"][f"v5/{rel}"]
    assert made.sound(sha).name == f"{sha}.wav" and F._sha(made.sound(sha)) == sha == F._sha(mine.root / rel)
    s = made.doc["sounds"][sha]
    assert (s["release"], s["release_file"], s["library"]) == ("v5", rel, "Acme/Raw/stomp.wav")
    assert made.users(sha) == "ZORBL, QZV"
    _put(mine, rel, _tone(200, 2))                      # not what v5 was published with
    with pytest.raises(F.FrozenError, match="isn't as release v5 was published"):
        _make("other")
    (mine.root / "manifest.json").write_text("{")
    with pytest.raises(F.FrozenError, match="v5's manifest can't be read"):
        _make("other")
    assert F.names() == ["my-scenes"] and not (F.sets_dir() / "other").exists()


@pytest.mark.acceptance("A36")
@pytest.mark.parametrize("how, says", [("missing", "is missing"), ("changed", "changed")])
def test_a_frozen_sound_gone_or_changed_stops_the_render_and_is_named(scenes, how, says):
    mine = scenes
    made = _make("my-scenes")[0]
    _pin(mine.dir / "squid_scenes.yaml", "my-scenes/v1")
    out = mine()[0]
    before = _files(out)
    p = made.file("v5", "FX/a/boom.wav")
    p.chmod(0o644)
    if how == "missing":
        p.unlink()
    else:
        p.write_bytes(p.read_bytes()[:-2] + b"\0\1")
    assert (mine.root / "FX/a/boom.wav").is_file()      # the release has it, and it isn't used
    with pytest.raises(Q.TemplateError, match=f"set my-scenes/v1: ZORBL, QZV: FX/a/boom.wav {says}"):
        mine()
    assert _files(out) == before
    r = CliRunner().invoke(main, ["sets", "check"])
    assert r.exit_code == 1 and "FX/a/boom.wav" in r.output


@pytest.mark.acceptance("A37")
def test_an_update_is_a_new_version_that_says_what_changes_and_keeps_the_old_sounds(scenes):
    mine = scenes
    f = mine.dir / "squid_scenes.yaml"
    v1 = _make("my-scenes")[0]
    first = _files(v1.path)
    assert _make("my-scenes", update=True)[:2] == (None, [])
    assert F.versions("my-scenes") == [1]
    with pytest.raises(F.FrozenError, match="`fourier sets update my-scenes` makes v2"):
        _make("my-scenes")
    # a later release brings a scene of its own; v5 is gone
    for rel, y in {"VOX/a/shout": _tone(700, .4, 5), "DRUMLOOPS/a/one": _tone(100, 4), "PADS/a/p": _tone(262, 4)}.items():
        put(mine.root.parent / f"v6/{rel}.wav", y)
    _publish(mine.root.parent)
    shutil.rmtree(mine.root)
    a, b, c = _scene(), _scene("QZV", 170), dict(_scene("ACME", 120), release="v6")
    a["voices"][0]["tune"] = -5
    c |= dict(breaks=[dict(file="DRUMLOOPS/a/one.wav", bars=2)] * 2, shots=["VOX/a/shout.wav"],
              atmos="PADS/a/p.wav", voices=[{"file": "PADS/a/p.wav", "as": "key"}] * 3)
    mine.write(b, a, c)
    _pin(f, "my-scenes/v1")
    _made, changes, _path, _said = _make("my-scenes", update=True, dry_run=True)
    want = ["+ ACME (new)",
            "~ ZORBL: voice 1: VOX/a/ooh_e3.wav as voice tune -4 -> VOX/a/ooh_e3.wav as voice tune -5",
            "~ QZV: number 2 -> 1", "~ ZORBL: number 1 -> 2"]
    assert changes == want and F.versions("my-scenes") == [1]
    _out, said, _got = mine()
    assert any("has changes my-scenes/v1 doesn't" in x for x in said)       # and still renders v1
    v2, changes, _path, _said = _make("my-scenes", update=True)
    assert v2.label == "my-scenes/v2" and changes == want and _files(v1.path) == first
    _pin(f, "my-scenes/v2")
    out, said, _got = mine("two")
    assert (out / "Set Mine/Bank 3/info.txt").read_text() == "120 ACME"
    assert not any("has changes" in x for x in said)


def test_a_render_says_when_fouriers_processing_changed(scenes, monkeypatch):
    mine = scenes
    _make("my-scenes")
    _pin(mine.dir / "squid_scenes.yaml", "my-scenes/v1")
    monkeypatch.setitem(L.GOAL, "bass", -31.0)
    _out, said, _got = mine()
    assert any("2 of my-scenes/v1 don't sound as they did" in x and "ZORBL, QZV" in x for x in said)
    assert _make("my-scenes", update=True, dry_run=True)[1] == [
        f"~ {n}: sounds different: Fourier's own processing changed" for n in ("ZORBL", "QZV")]


@pytest.mark.parametrize("pin, says", [("my-scenes", "a set and its version"), ("../x/v1", "a set and its version"),
                                       ("my-scenes/v3", r"there's no set my-scenes/v3 .*\(my-scenes has v1\)"),
                                       ("nope/v1", "there's no set nope/v1")])
def test_a_pin_that_names_no_set_stops(scenes, pin, says):
    mine = scenes
    _make("my-scenes")
    _pin(mine.dir / "squid_scenes.yaml", pin)
    with pytest.raises(Q.TemplateError, match=says):
        mine()


# --- kits -----------------------------------------------------------------------------------

def _long(rig):
    """A long recording of 9 snares, 24-bit at 48 kHz."""
    x = np.concatenate([hit(200, .5 + .005 * i, .03, .4, 90 + i, 1.0) for i in range(9)])
    sf.write(str(rig.folder / "Long.wav"), np.stack([x, x * .9], 1), 48000, subtype="PCM_24")
    return dict(KIT, name="ACME", snare=dict(file="Acme/Tape/Long.wav", within=12))


@pytest.mark.acceptance("A36")
def test_frozen_kits_render_the_same_files_with_the_library_gone(rig):
    rig.write(_long(rig), dict(KIT, name="QZV", level={"hat": 3}, snare_rules=False))
    rig.render()
    before, lock = _files(rig.out), S.lock_path("samples_ii").read_bytes()
    made = _make("my-kits", "samples_ii")[0]
    cut = [s for s in made.doc["sounds"].values() if s["length"]]
    assert len(cut) == 7 and all(s["library"] == "Acme/Tape/Long.wav" and s["library_hash"] for s in cut)
    assert max(s["bytes"] for s in cut) < 48000 * 6 * 1.1       # the take, not the recording
    _pin(rig.recipe, "my-kits/v1")
    shutil.rmtree(rig.library)
    S.lock_path("samples_ii").write_text("not read")
    _r, said = rig.render()
    assert _files(rig.out) == before and "WARNING" not in said
    assert S.lock_path("samples_ii").read_text() == "not read" and lock


@pytest.mark.acceptance("A36")
def test_a_frozen_take_gone_stops_the_kits_and_is_named(rig):
    rig.render()
    before = _files(rig.out)
    made = _make("my-kits", "samples_ii")[0]
    _pin(rig.recipe, "my-kits/v1")
    made.sound(made.doc["kits"]["ACME"]["kick"]["takes"][0]).unlink()
    with pytest.raises(F.FrozenError, match=r"set my-kits/v1: ACME: Acme/Tape/Kick \d.wav is missing"):
        rig.render()
    assert _files(rig.out) == before


@pytest.mark.acceptance("A37")
def test_an_update_of_kits_picks_only_what_the_recipe_changed(rig):
    rig.render()
    v1 = _make("my-kits", "samples_ii")[0]
    for i in range(8):                                  # what a fresh pick of the snares would take
        put(rig.folder / f"Snare 9{i}.wav", hit(200, .9 + .005 * i, .03, .4, 60 + i))
        put(rig.folder / f"Tom {i}.wav", hit(60, .5 + .01 * i, .04, .01, 70 + i))
        (rig.folder / f"Ride {i}.wav").unlink()         # the set has its own
    rig.write(dict(KIT, name="ACME", kick="Acme/Tape/Tom *.wav"))
    v2, changes, _path, _said = _make("my-kits", "samples_ii", update=True)
    assert [c.split(":")[1].strip() for c in changes] == ["kick"] and "in Acme/Tape/Tom" in changes[0]
    for piece in ("snare", "hat", "open", "ride"):
        assert v2.doc["kits"]["ACME"][piece] == v1.doc["kits"]["ACME"][piece]


def test_kits_freeze_as_you_know_them_or_not_at_all(rig):
    rig.render()
    known = rig.takes("snare")
    for i in range(8):
        put(rig.folder / f"Snare 9{i}.wav", hit(200, .9 + .005 * i, .03, .4, 60 + i))
    made = _make("my-kits", "samples_ii")[0]
    assert [made.origin(t).split("/")[-1] for t in made.doc["kits"]["ACME"]["snare"]["takes"]] == known
    (rig.folder / known[0]).unlink()
    with pytest.raises(F.FrozenError, match=f"ACME: snare: Acme/Tape/{known[0]} is gone. Nothing was frozen"):
        _make("other", "samples_ii")


@pytest.mark.parametrize("sub", ["PCM_16", "PCM_24", "FLOAT"])
def test_a_take_is_cut_sample_for_sample(tmp_path, sub):
    from fourier.packs.take_rules import Take, _read
    x = np.random.default_rng(3).uniform(-1, 1, (96000, 2))
    sf.write(str(tmp_path / "a.wav"), x, 48000, subtype=sub)
    t = Take(str(tmp_path / "a.wav"), .3337, .7771)
    got = F._cut(t, tmp_path / "b.wav")
    assert (_read(str(got)) == _read(t.path, t.at, t.length)).all() and sf.info(str(got)).subtype == sub


# --- the commands ---------------------------------------------------------------------------

def test_the_commands(rig):
    run = lambda *a: CliRunner().invoke(main, ["sets", *a])
    assert "no sets in" in run("list").output
    r = run("freeze", "my-kits", "samples_ii")
    assert r.exit_code == 0 and "frozen: my-kits/v1" in r.output, r.output
    assert "my-kits/v1  samples_ii: 1 kits, 29 sounds" in run("list").output
    assert "all as frozen" in run("check", "my-kits").output
    assert "nothing to update" in run("update", "my-kits").output
    rig.write(dict(KIT, name="ACME", snare_rules=False))
    r = run("update", "my-kits", "--dry-run")
    assert "~ ACME: snare_rules: None -> False" in r.output and "stays the newest" in r.output
    assert "frozen: my-kits/v2" in run("update", "my-kits").output
    for args, says in ((("update", "nope"), "no set nope"), (("freeze", "A B", "samples_ii"), "set name"),
                       (("freeze", "x", "m8_tracker"), "no scenes or kits")):
        r = run(*args)
        assert r.exit_code == 2 and says in r.output, r.output


def test_a_stopped_freeze_leaves_nothing(rig, monkeypatch):
    monkeypatch.setattr(F, "heard_kit", lambda p: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        _make("my-kits", "samples_ii")
    assert list(F.sets_dir().iterdir()) == []


def test_the_source_is_kept_as_it_was(rig):
    made = _make("my-kits", "samples_ii")[0]
    assert made.source.read_bytes() == rig.recipe.read_bytes()
    assert yaml.safe_load(made.source.read_text())["kits"][0]["name"] == "ACME"


# --- damage, and what an update must not get wrong --------------------------------------------

def _harm(made, how):
    p = made.path / F.MANIFEST
    for f in (p, made.source):
        f.chmod(0o644)
    doc = json.loads(p.read_text())
    if how == "two sounds swapped":
        a, b = list(doc["files"])[:2]
        doc["files"][a], doc["files"][b] = doc["files"][b], doc["files"][a]
        p.write_text(json.dumps(doc))
    elif how == "a key gone":
        del doc["plays"]
        p.write_text(json.dumps(doc))
    elif how == "no manifest":
        p.unlink()
    elif how == "an empty list":
        made.source.write_text("")
    elif how == "another version's":
        shutil.copytree(made.path, made.path.parent / "v7")
        return "my-scenes/v7"
    return "my-scenes/v1"


@pytest.mark.parametrize("how, says", [("two sounds swapped", "damaged or changed"), ("a key gone", "damaged or changed"),
                                       ("no manifest", "missing, damaged"), ("an empty list", "source.yaml changed"),
                                       ("another version's", "holds my-scenes/v1")])
def test_a_damaged_set_stops_the_render_and_check_says_so(scenes, how, says):
    made = _make("my-scenes")[0]
    _pin(scenes.dir / "squid_scenes.yaml", _harm(made, how))
    with pytest.raises(Q.TemplateError, match=says):
        scenes()
    r = CliRunner().invoke(main, ["sets", "check"])
    assert r.exit_code == 1 and says.split()[0] in r.output
    assert CliRunner().invoke(main, ["sets", "list"]).exit_code == 0


def test_two_frozen_lines_stop(scenes):
    _make("my-scenes")
    f = scenes.dir / "squid_scenes.yaml"
    f.write_text("frozen: my-scenes/v2\nfrozen: my-scenes/v1\n" + f.read_text())
    with pytest.raises(Q.TemplateError, match="frozen is there twice"):
        scenes()


def test_an_update_leaves_a_kit_its_own_takes_when_two_share_a_source(rig):
    for i in range(8):          # two notes: the snare rules keep one of them, and without them the louder
        put(rig.folder / f"Snare {i}.wav", hit(200 if i < 5 else 260, .5 + .01 * i, .03, .1, 10 + i))
    a, q = dict(KIT, name="ACME"), dict(KIT, name="QZV", snare_rules=False)
    rig.write(a, q)
    v1 = _make("my-kits", "samples_ii")[0]
    kits = v1.doc["kits"]
    assert kits["ACME"]["snare"]["takes"] != kits["QZV"]["snare"]["takes"]
    rig.write(a, dict(q, kick="Acme/Tape/Kick [0-4].wav"), dict(a, name="ZORBL"))
    v2, changes, _path, _said = _make("my-kits", "samples_ii", update=True)
    assert v2.doc["kits"]["ACME"] == kits["ACME"] and v2.doc["kits"]["QZV"]["snare"] == kits["QZV"]["snare"]
    assert v2.doc["kits"]["ZORBL"]["snare"] == kits["ACME"]["snare"]
    assert not any("ACME" in c for c in changes) and "+ ZORBL (new)" in changes


def test_a_kit_you_rendered_is_frozen_as_you_heard_it(rig):
    rig.render()
    v1 = _make("my-kits", "samples_ii")[0]
    for i in range(8):
        put(rig.folder / f"Snare 9{i}.wav", hit(200, .9 + .005 * i, .03, .4, 60 + i))
    rig.write(dict(KIT, name="ACME"), dict(KIT, name="QZV"))
    rig.render()
    heard = rig.takes("snare", "QZV")
    v2 = _make("my-kits", "samples_ii", update=True)[0]
    names = lambda s, kit: [s.origin(t).split("/")[-1] for t in s.doc["kits"][kit]["snare"]["takes"]]
    assert names(v2, "QZV") == heard != names(v2, "ACME") == names(v1, "ACME")


def test_a_list_written_another_way_can_be_frozen_too(scenes):
    _make("my-scenes")
    a, b = _scene(), _scene("QZV", 170)
    a["shots"] = [dict(file=f) for f in a["shots"]]
    scenes.write(a, b)
    v2, changes, _path, _said = _make("my-scenes", update=True)
    assert v2.label == "my-scenes/v2" and changes == [
        "squid_scenes.yaml is written another way; what it plays is the same"]
    a["voices"][2]["tune"] = 12.0
    a["breaks"][0]["bars"] = 4.0
    scenes.write(a, b)
    assert _make("my-scenes", update=True)[:2] == (None, [])
    a["voices"][2]["tune"] = 12.00001
    a["shots"] = [a["shots"][0], a["shots"][1], a["shots"][0]]
    scenes.write(a, b)
    changes = _make("my-scenes", update=True, dry_run=True)[1]
    assert "~ ZORBL: shots: in VOX/a/hey.wav" in changes and any("tune 12 -> " in c for c in changes)


def test_freezing_kits_needs_the_whole_library(rig, tmp_path, monkeypatch):
    import os
    monkeypatch.setenv("FOURIER_LIBRARY", os.pathsep.join([str(tmp_path / "Unplugged"), str(rig.library)]))
    S.places.reset()
    with pytest.raises(F.FrozenError, match="Unplugged isn't there"):
        _make("my-kits", "samples_ii")


def test_a_failed_first_freeze_leaves_another_runs_alone(rig, monkeypatch):
    other = F.sets_dir() / "my-kits" / ".v1-other"
    other.mkdir(parents=True)
    monkeypatch.setattr(F, "heard_kit", lambda p: (_ for _ in ()).throw(OSError("stopped")))
    with pytest.raises(OSError, match="stopped"):
        _make("my-kits", "samples_ii")
    assert other.is_dir()


def test_a_deleted_versions_number_isnt_used_again(rig):
    _make("my-kits", "samples_ii")
    rig.write(dict(KIT, name="ACME", snare_rules=False))
    v2 = _make("my-kits", "samples_ii", update=True)[0]
    shutil.rmtree(v2.path)
    assert _make("my-kits", "samples_ii", update=True)[0].label == "my-kits/v3"


def test_a_list_with_a_new_name_updates_with_list(scenes):
    _make("my-scenes")
    scenes.write(_scene("QZV", 170))
    (scenes.dir / "squid_scenes.yaml").rename(scenes.dir / "mine.yaml")
    t = scenes.dir / "squid_templates.yaml"
    t.write_text(t.read_text().replace("squid_scenes.yaml", "mine.yaml"))
    with pytest.raises(F.FrozenError, match="--list"):
        _make("my-scenes", update=True)
    assert _make("my-scenes", update=True, source="mine.yaml")[1] == ["- ZORBL (gone)", "~ QZV: number 2 -> 1"]
