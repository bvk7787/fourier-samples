"""Device profiles of your own (~/.config/fourier/devices) load beside the package's, and
the package's own device profiles stay as they were."""
from fourier.devices.loader import DeviceLoader

TINY = ("id: {id}\nname: {name}\nstatus: unverified\nload: copy\n"
        "audio:\n  sample_rate: {{value: {rate}, status: unverified}}\n")


def _write(folder, fname, **kw):
    folder.mkdir(parents=True, exist_ok=True)
    kw.setdefault("name", kw["id"])
    kw.setdefault("rate", 32000)
    (folder / fname).write_text(TINY.format(**kw))


def test_a_profile_of_your_own_loads_beside_the_package_ones(tmp_path):
    mine = tmp_path / "mine"
    _write(mine, "box.yaml", id="zz_box", name="Zz Box")
    loader = DeviceLoader(user_dirs=[mine])
    assert "zz_box" in loader.list_devices() and "m8_tracker" in loader.list_devices()
    p = loader.load("zz_box")
    assert (p.origin, p.sample_rate, p.verified) == ("user", 32000, False)
    assert "your own profile" in p.summary()
    assert loader.load("m8_tracker").origin == "package"


def test_the_package_profiles_set_none_of_the_new_rules():
    """digitakt_2 and m8_tracker render as they always have: no name rules, WAV, no length
    limit, a slice limit at or above the master's grid."""
    for did in ("digitakt_2", "m8_tracker"):
        p = DeviceLoader(user_dirs=[]).load(did)
        assert p.ascii_names is None and p.max_name_length is None and p.max_duration_s is None
        assert p.formats == ["wav"] and p.bit_depth == 16 and p.max_slices >= 64


def test_devices_show_prints_the_profile_file(tmp_path, monkeypatch):
    """`fourier devices show <id>` names the file, the one to copy for a device of your own
    (docs/usage.md), and the docs and help send you there."""
    from pathlib import Path

    from click.testing import CliRunner

    from fourier.cli import main
    from fourier.devices.loader import DEFAULT_DEVICES_DIR
    mine = tmp_path / "mine"
    _write(mine, "box.yaml", id="zz_box", name="Zz Box")
    monkeypatch.setenv("FOURIER_DEVICES", str(mine))
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    for did, path, who in (("generic_sd_card", DEFAULT_DEVICES_DIR / "generic_sd_card.yaml",
                            "the package's profile"), ("zz_box", mine / "box.yaml", "your own profile")):
        r = CliRunner().invoke(main, ["devices", "show", did])
        assert r.exit_code == 0, r.output
        assert f"File: {path} ({who})" in " ".join(r.output.split()), r.output
        assert path.is_file()
    root = Path(__file__).resolve().parents[1]
    for doc in ("docs/usage.md", "docs/device-profiles.md", "src/fourier/cli/devices.py"):
        assert "package's `config/devices`" not in (root / doc).read_text()
        assert "package's are in\n    config/devices" not in (root / doc).read_text()


def test_names_in_the_output_are_never_rich_markup(tmp_path, monkeypatch):
    """A profile, file or folder name with brackets prints as it is: Rich would take "[bold]"
    for a style and drop it (devices list's table, a build's log lines)."""
    from click.testing import CliRunner

    from fourier.cli import _app, main
    mine = tmp_path / "mine"
    _write(mine, "box.yaml", id="zz_box", name="Zorbl [bold] box")
    monkeypatch.setenv("FOURIER_DEVICES", str(mine))
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(_app.console, "width", 200)     # wide enough for the name column anywhere
    r = CliRunner().invoke(main, ["devices", "list"])
    assert r.exit_code == 0 and "Zorbl [bold] box" in r.output, r.output
    with _app.console.capture() as cap:
        _app.say_plain("KICKS: Acme/[bonus]/Kick [a-z] 01.wav")
    assert cap.get().strip() == "KICKS: Acme/[bonus]/Kick [a-z] 01.wav"


def test_a_root_needs_a_folder_level_for_the_categories(tmp_path):
    """paths.root counts as one of folder_depth's levels: with folder_depth 1 the render would
    still write root/CATEGORY, one level more than the profile allows, so it's refused."""
    import pytest

    from fourier.devices.loader import DeviceProfileError
    mine = tmp_path / "mine"
    mine.mkdir()
    paths = ("paths:\n  root: {{value: SAMPLES, status: unverified}}\n"
             "  folder_depth: {{value: {d}, status: unverified}}\n")
    for d in (1, 2):
        (mine / "flat.yaml").write_text("id: zz_flat\nname: Flat\nstatus: unverified\n"
                                        "load: card-sync\n" + paths.format(d=d))
        loader = DeviceLoader(user_dirs=[mine])
        if d == 1:
            with pytest.raises(DeviceProfileError, match="folder_depth 1 leaves no level"):
                loader.load("zz_flat")
        else:
            assert loader.load("zz_flat").folder_depth == 2
    (mine / "flat.yaml").write_text("id: zz_flat\nname: Flat\nstatus: unverified\nload: card-sync\n"
                                    "paths:\n  folder_depth: {value: 1, status: unverified}\n")
    assert DeviceLoader(user_dirs=[mine]).load("zz_flat").folder_depth == 1    # no root: fine
