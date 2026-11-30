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
