"""`fourier sync` puts your frozen sets on the card with the render (cli/releases.py, _sets)."""
# ruff: noqa: F811 (fixtures of other test files, asked for by name)
import json
import os
from types import SimpleNamespace

import pytest

from fourier.packs import frozen as F
from fourier.packs import set_export as E

from .test_guards_cli import _device_edit, _files, _flat, _render, _run, env, no_rsync  # noqa: F401 (fixtures)

KELP, DUSTY = "SCENES/089 ZORBL/BASS_low.wav", "KITS/QZVY/KICK_one.wav"


def _export(env, name="render-sets", files=(KELP, "SCENES/174 QZV/KEY_soft.wav", DUSTY), scenes="my-scenes/v1", kits="my-kits/v1"):
    base = env.tmp / name / E.FOLDER
    for f in files:
        (base / f).parent.mkdir(parents=True, exist_ok=True)
        (base / f).write_bytes(f.encode())
    for top, label in (("SCENES", scenes), ("KITS", kits)):
        if label and (base / top).is_dir():
            (base / top / E.VERSION).write_text(label + "\n")
    return base


@pytest.fixture
def card(env, no_rsync):
    vol = env.tmp / "CARD"
    vol.mkdir()
    r = _render(env)
    return SimpleNamespace(vol=vol, render=r, main=vol / "Samples/Fourier", sets=vol / "Samples/Fourier-Sets",
                           sync=lambda *a: _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), *a))


def _scene(base, length):
    """A set file whose path on the card has this many characters."""
    f = base / "SCENES" / ("Q" * (length - len("/Samples/Fourier-Sets/SCENES//x.wav"))) / "x.wav"
    f.parent.mkdir()
    f.write_bytes(b"x")


def _audio(root):
    return {k: v for k, v in _files(root).items() if k.endswith(".wav") and "/._" not in k}


@pytest.mark.acceptance("A39")
def test_a_sync_loads_the_render_and_the_sets(env, card):
    base = _export(env)
    (base / "notes.txt").write_text("mine")                     # no set's: stays here
    res = card.sync()
    out = _flat(res.output)
    assert res.exit_code == 0, res.output
    assert _audio(card.main) == _audio(card.render) and _audio(card.sets) == _audio(base)
    assert (card.sets / "SCENES/version.txt").read_text() == "my-scenes/v1\n" and not (card.sets / "notes.txt").exists()
    assert not any(x in out for x in ("--overwrite-changed", "Can't tell")) and out.count("Eject the card") == 1 and out.endswith("Eject the card before removing it.")
    # each folder has a record of its own, and a second sync has nothing to do
    recs = {p.stem: json.loads(p.read_text())["cards"] for p in (env.tmp / "fourier-home/cards").iterdir()}
    assert {k: [e["card_dir"] for e in v.values()] for k, v in recs.items()} == {
        "m8_tracker": ["/Samples/Fourier"], "m8_tracker-sets": ["/Samples/Fourier-Sets"]}
    assert "in Fourier-Sets on the card, 3 in the export of my-scenes/v1, my-kits/v1" in out
    again = _flat(card.sync("--dry-run").output)
    assert again.count("nothing to copy") == 2 and "Eject" not in again


@pytest.mark.acceptance("A39")
def test_a_set_file_the_device_changed_is_kept_and_delete_takes_none(env, card):
    base = _export(env)
    assert card.sync().exit_code == 0
    edited = _device_edit(card.sets, KELP)
    (card.sets / "KITS/MINE").mkdir()
    (card.sets / "KITS/MINE/own.wav").write_bytes(b"mine")
    (base / "SCENES/174 QZV/KEY_soft.wav").unlink()             # the next version has no such scene
    (card.render / "02_SNARES/c.wav").unlink()
    from fourier.packs.render import write_render_marker
    write_render_marker(card.render, "m8_tracker", release="v1")
    res = card.sync("--delete")
    assert res.exit_code == 0 and KELP in res.output, res.output
    assert not (card.main / "02_SNARES").exists()
    assert (card.sets / KELP).read_bytes() == edited and (card.sets / "KITS/MINE/own.wav").read_bytes() == b"mine"
    assert (card.sets / "SCENES/174 QZV/KEY_soft.wav").exists()
    assert card.sync("--overwrite-changed").exit_code == 0 and (card.sets / KELP).read_bytes() == KELP.encode()


@pytest.mark.acceptance("A39")
@pytest.mark.parametrize("spoil, says", [
    (lambda b: (b / "SCENES" / E.VERSION).unlink(), "isn't an export of a set"),
    (lambda b: os.rename(b / "KITS", b / ".KITS-old"), "didn't finish"),
    (lambda b: (b / ".export-abc").mkdir(), "didn't finish"),
    (lambda b: _scene(b, 128), "127 characters"),
])
def test_an_export_that_isnt_ready_stops_the_sync_before_it_copies(env, card, spoil, says):
    spoil(_export(env))
    res = card.sync()
    out = _flat(res.output)
    assert res.exit_code == 1 and says in out and "Nothing was copied" in out and "--no-sets" in out, out
    assert not (card.vol / "Samples").exists()
    assert card.sync("--no-sets").exit_code == 0 and card.main.is_dir() and not card.sets.exists()


def test_a_path_as_long_as_the_device_takes_loads(env, card):
    _scene(_export(env), 127)
    assert card.sync().exit_code == 0 and len(list(card.sets.rglob("x.wav"))) == 1


@pytest.mark.acceptance("A39")
@pytest.mark.parametrize("at", ["Fourier-Sets", "Fourier-Sets/SCENES"])
@pytest.mark.parametrize("link", [False, True])
def test_a_file_or_a_link_in_the_sets_place_stops_before_the_render_is_copied(env, card, at, link):
    _export(env)
    mine = env.tmp / "mine"
    mine.mkdir()
    p = card.vol / "Samples" / at
    p.parent.mkdir(parents=True)
    p.symlink_to(mine) if link else p.write_bytes(b"mine")
    for dry in ([], ["--dry-run"]):
        res = card.sync(*dry)
        assert res.exit_code == 1 and "Nothing was copied" in _flat(res.output), res.output
    assert not card.main.exists() and not _files(mine) and (link or p.read_bytes() == b"mine")


@pytest.mark.acceptance("A39")
def test_a_folder_where_a_set_file_goes_stops_it_too(env, card):
    _export(env)
    (card.sets / DUSTY).mkdir(parents=True)
    res = card.sync()
    assert res.exit_code == 1 and "is a folder, and the sync has a file" in _flat(res.output), res.output
    assert not card.main.exists()


@pytest.mark.acceptance("A39")
def test_an_older_version_than_you_render_stops_it(env, card, monkeypatch):
    _export(env)
    monkeypatch.setattr(E, "_frozen_to", lambda: ({"my-scenes": "my-scenes/v2", "other": "other/v9"}, {}))
    out = _flat(card.sync().output)
    assert "my-scenes/v1, and yours is frozen to my-scenes/v2" in out and "--for m8_tracker`" in out, out
    assert not (card.vol / "Samples").exists()
    monkeypatch.setattr(E, "_frozen_to", lambda: ({"my-scenes": "my-scenes/v1"}, {"kits": "it's a list"}))
    assert "Can't tell which version of your kits you use now (it's a list)" in _flat(card.sync("--dry-run").output)
    assert card.sync().exit_code == 0 and card.sets.is_dir()


def test_without_an_export_only_the_render_goes_and_sets_you_have_are_named(env, card, monkeypatch):
    res = card.sync()
    assert res.exit_code == 0 and "sets" not in res.output and not card.sets.exists(), res.output
    monkeypatch.setattr(F, "names", lambda: ["my-scenes"])
    monkeypatch.setattr(E, "pins", lambda: ["my-scenes/v2"])
    out = _flat(card.sync().output)
    assert "my-scenes) aren't in this sync" in out and "-sets my-scenes/v2 --for m8_tracker`" in out, out


def test_a_new_only_folder_and_a_device_with_folders_of_its_own_go_without_the_sets(env, card, monkeypatch):
    from fourier.cli import releases as rel
    from fourier.packs.render import write_render_marker
    _export(env)
    write_render_marker(card.render, "m8_tracker", release="v2", new_only=True)
    res = card.sync()
    assert res.exit_code == 0 and "--new-only folder goes on its own" in _flat(res.output), res.output
    assert card.main.is_dir() and not card.sets.exists()
    monkeypatch.setattr(E, "beside", lambda out: pytest.fail("looked for sets"))
    for bank_sets, roots in ((["x"], ()), ([], ("Pool/Fourier",))):
        s = rel._Sync("d", "v", "r", *[False] * 5, dev=SimpleNamespace(bank_sets=bank_sets), marker={}, roots=roots)
        assert rel._sets(s) == []


@pytest.mark.parametrize("spell", ["{}/", "{}/.", "."])
def test_the_export_is_found_however_the_render_is_named(env, card, spell, monkeypatch):
    _export(env)
    monkeypatch.chdir(card.render)
    res = _run(env, "sync", "m8_tracker", str(card.vol), "--from", spell.format(card.render))
    assert res.exit_code == 0 and card.sets.is_dir(), res.output


def test_an_export_waits_while_a_sync_reads_it(env, card, monkeypatch):
    """`fourier sets export` holds the folder it writes."""
    held = []
    from fourier.cli import sets
    monkeypatch.setattr(sets, "hold_home", lambda outputs: held.extend(outputs))
    monkeypatch.setattr(E, "export", lambda *a: held.append("export"))
    assert _run(env, "sets", "export", str(env.tmp / "render-sets"), "my-scenes/v1").exit_code == 0
    assert held == [str(env.tmp / "render-sets" / E.FOLDER), "export"]
    from fourier import homelock
    took = []
    monkeypatch.setattr(homelock, "hold", lambda c, outputs=(), reads=(): took.append((list(outputs), list(reads))))
    _export(env)
    card.sync()
    assert ([], [str(env.tmp / "render-sets" / E.FOLDER)]) in took and ([os.path.realpath(card.sets)], []) in took


def test_a_card_folder_of_the_sets_own_name_stops(env, card, monkeypatch):
    _export(env)
    from fourier.devices.loader import DeviceLoader
    dev = DeviceLoader().load("m8_tracker")
    dev.card_dir = "/Samples/fourier-sets"
    monkeypatch.setattr(DeviceLoader, "load", lambda self, d: dev)
    res = card.sync()
    assert res.exit_code == 1 and "where your frozen sets go too" in _flat(res.output), res.output
    assert not (card.vol / "Samples").exists()


def test_a_copy_that_stops_names_the_command_you_ran(env, card, monkeypatch):
    base = _export(env)
    import fourier.platforms as plat
    real = plat.copy_file_whole

    def full(src, *a, **k):
        if str(src).startswith(str(base)):
            raise OSError(28, "No space left on device")
        return real(src, *a, **k)
    monkeypatch.setattr(plat, "copy_file_whole", full)
    res = card.sync()
    assert res.exit_code == 1 and "m8_tracker-sets/" not in res.output, res.output
    assert "fourier sync m8_tracker" in _flat(res.output) and "fourier sync m8_tracker-sets" not in _flat(res.output)
    monkeypatch.setattr(plat, "copy_file_whole", real)
    assert card.sync().exit_code == 0 and _audio(card.sets) == _audio(base)


def test_a_problem_with_the_render_still_loads_the_sets_and_fails(env, card):
    base = _export(env)
    (card.main / "01_KICKS").mkdir(parents=True)
    (card.main / "01_KICKS/a.wav").write_bytes(b"someone else's")          # no sync recorded it
    res = card.sync()
    assert res.exit_code == 1 and "Eject the card" not in res.output, res.output
    assert _audio(card.sets) == _audio(base) and (card.main / "01_KICKS/a.wav").read_bytes() == b"someone else's"
    assert "--overwrite-changed goes for both" in _flat(res.output)


@pytest.mark.acceptance("A39")
def test_a_problem_with_the_sets_alone_fails_too(env, card):
    _export(env)
    (card.sets / "KITS/QZVY").mkdir(parents=True)
    (card.sets / DUSTY).write_bytes(b"mine")
    res = card.sync()
    assert res.exit_code == 1 and "Eject the card" not in res.output, res.output
    assert (card.sets / DUSTY).read_bytes() == b"mine" and _audio(card.main) == _audio(card.render)
