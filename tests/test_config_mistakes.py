"""Mistakes in fourier.toml end in one plain line that names the file, never a crash with a
bug-report file; a key nothing reads is named, with the key it's closest to."""
import pytest
from click.testing import CliRunner

from fourier import layers, places
from fourier.cli import main


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.delenv(layers.ENV_CONFIG, raising=False)
    monkeypatch.setattr(layers, "USER_CONFIG", tmp_path / "no-user-config.toml")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _resolve(cfg, text):
    (cfg / "fourier.toml").write_text(text)
    return layers.resolve()


def test_a_misspelled_setting_is_named_with_the_one_it_resembles(cfg):
    r = _resolve(cfg, 'overlya = "mine.yaml"\nsise = "4GB"\ntempo = "85-180"\n')
    said = " ".join(r.warnings)
    assert "'overlya'" in said and "did you mean overlay?" in said
    assert "'sise'" in said and "did you mean size?" in said
    assert "tempo" not in said                              # a known knob is no warning


def test_every_key_fourier_reads_is_known(cfg):
    r = _resolve(cfg, 'library = ["/x"]\ndevices = ["m8_tracker"]\n'
                      'sononym_db = "/x.db"\nproviders = ["path"]\n'
                      'size = "fixed"\ntempo = "85-180"\nvendors = "auto"\ncategories = { VOX = 1 }\n'
                      '[output]\nmaster = "/m"\n[sources]\nvendor_max = 0.5\n'
                      '[advanced]\nVENDOR_MAX_SHARE = 0.4\n')
    assert r.warnings == []


def test_an_overlay_key_nothing_reads_is_named(cfg):
    (cfg / "mine.yaml").write_text("tempo: 85-180\nadvance:\n  VENDOR_MAX_SHARE: 0.4\n")
    r = _resolve(cfg, 'overlay = "mine.yaml"\n')
    assert any("mine.yaml" in w and "did you mean advanced?" in w for w in r.warnings), r.warnings


def test_a_places_mistake_ends_in_one_line_and_no_bug_report(cfg, monkeypatch):
    home = cfg / "home"
    monkeypatch.setenv("FOURIER_HOME", str(home))
    (cfg / "fourier.toml").write_text("library = 7\n")
    monkeypatch.setenv(layers.ENV_CONFIG, str(cfg / "fourier.toml"))
    monkeypatch.delenv("FOURIER_LIBRARY", raising=False)
    places.reset()
    try:
        r = CliRunner().invoke(main, ["doctor"])
    finally:
        places.reset()
    out = " ".join(r.output.split())
    assert "library must be a folder or a list of folders" in out, r.output
    assert "bug report" not in out and "`fourier config edit` opens it to fix" in out
    assert not list(home.rglob("error-*.txt"))


def test_help_works_with_a_broken_config_and_the_error_waits_for_a_command(cfg, monkeypatch):
    from fourier.settings import ENV
    home = cfg / "home"
    monkeypatch.setenv("FOURIER_HOME", str(home))
    monkeypatch.delenv(ENV, raising=False)
    (cfg / "fourier.toml").write_text("[advanced]\nNOPE = 2\n")
    monkeypatch.setenv(layers.ENV_CONFIG, str(cfg / "fourier.toml"))
    for args in (["--help"], ["build", "--help"], ["tools", "scan", "--help"],
                 ["why", "kick", "--help"], ["config", "--help"]):
        r = CliRunner().invoke(main, args)
        assert r.exit_code == 0 and "Usage:" in r.output, (args, r.output)
        assert "NOPE" not in r.output, (args, r.output)
    assert not home.exists()                       # help writes nothing
    r = CliRunner().invoke(main, ["build", "--dry-run"])
    assert r.exit_code == 2 and "`NOPE`" in r.output, r.output


def test_a_knob_value_mistake_ends_in_one_line_and_no_bug_report(cfg, monkeypatch):
    """A size with every category off divided by zero, and a number in sources.favor ended
    in a TypeError: each is one plain line now."""
    home = cfg / "home"
    monkeypatch.setenv("FOURIER_HOME", str(home))
    off = ", ".join(f'{c} = "off"' for c in layers.defaults()["curate_config.CATEGORY_ORDER"])
    for text, said in ((f'size = "5GB"\ncategories = {{ {off} }}\n', "no category has a budget"),
                       ("sources = { favor = [1] }\n", "sources.favor = [1]"),
                       ("sources = { vendor_max = true }\n", "vendor_max = True")):
        (cfg / "fourier.toml").write_text(text)
        monkeypatch.setenv(layers.ENV_CONFIG, str(cfg / "fourier.toml"))
        r = CliRunner().invoke(main, ["config", "show"])
        assert r.exit_code == 2 and said in " ".join(r.output.split()), r.output
        assert "bug report" not in r.output
    assert not list(home.rglob("error-*.txt"))
