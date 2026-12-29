"""Loading the CLAP model makes no network request (analysis/clap_features.py): it loads
from the pinned revision's folder in the Hugging Face cache with the Hub offline and
Transformers' safetensors conversion off, and stops when it isn't there (only the README's command
downloads it). Every test here fails any socket connection."""
import importlib.util
import logging
import os
import socket
import sys
import types
from pathlib import Path

import pytest

from fourier.analysis import clap_features as CF


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError(f"network access: {a[1:] if len(a) > 1 else a}")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture
def hf_cache(tmp_path, monkeypatch):
    """An empty Hugging Face cache of the test's own, and a clean process state."""
    for var in ("HF_HUB_OFFLINE", "DISABLE_SAFETENSORS_CONVERSION", "HF_HOME", "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.setenv(var, "")          # restored (or removed) after the test, whatever the
        monkeypatch.delenv(var)              # loader sets meanwhile
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    CF._load_model_and_processor.cache_clear()
    yield tmp_path / "hub"
    CF._load_model_and_processor.cache_clear()


def _snapshot(hub):
    snap = hub / "models--laion--clap-htsat-unfused" / "snapshots" / CF.CLAP_REVISION
    snap.mkdir(parents=True)
    for name in ("config.json", "preprocessor_config.json", "vocab.json", "merges.txt",
                 "tokenizer_config.json", "pytorch_model.bin"):
        (snap / name).write_text("{}")
    return snap


@pytest.fixture
def fake_clap(monkeypatch):
    """Stand-ins for transformers and torch that record how the model was loaded."""
    calls = []

    class Loader:
        def __init__(self, name):
            self.name = name

        def from_pretrained(self, what, **kw):
            import os
            calls.append((self.name, str(what), kw, os.environ.get("HF_HUB_OFFLINE"),
                          os.environ.get("DISABLE_SAFETENSORS_CONVERSION")))
            return types.SimpleNamespace(eval=lambda: None, to=lambda device: "model")

    tf = types.ModuleType("transformers")
    tf.ClapModel, tf.ClapProcessor = Loader("model"), Loader("processor")
    torch = types.ModuleType("torch")
    no = types.SimpleNamespace(is_available=lambda: False)
    torch.backends = types.SimpleNamespace(mps=no)
    torch.cuda = no
    torch.Tensor = type("Tensor", (), {})       # scipy looks for it once torch is imported
    torch.device = lambda name: name
    tlog = types.ModuleType("transformers.utils.logging")
    tlog.set_verbosity_error = lambda: calls.append(("quiet", "verbosity"))
    tlog.disable_progress_bar = lambda: calls.append(("quiet", "bars"))
    tu = types.ModuleType("transformers.utils")
    tu.logging = tlog
    tf.utils = tu
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setitem(sys.modules, "transformers.utils", tu)
    monkeypatch.setitem(sys.modules, "transformers.utils.logging", tlog)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return calls


@pytest.mark.acceptance("A18")
def test_a_downloaded_model_loads_offline(hf_cache, fake_clap, no_network):
    snap = _snapshot(hf_cache)
    assert CF.cached_snapshot() == snap
    CF._load_model_and_processor()
    # Transformers' progress bars ("Loading weights" on every load) and notices are off
    assert fake_clap[:2] == [("quiet", "verbosity"), ("quiet", "bars")]
    del fake_clap[:2]
    # both from the revision's folder, local files only, the Hub offline, no conversion thread
    assert [(name, what, kw) for name, what, kw, _o, _d in fake_clap] == [
        ("processor", str(snap), {"local_files_only": True}),
        ("model", str(snap), {"local_files_only": True})]
    assert all(off == "1" and conv == "true" for *_x, off, conv in fake_clap)
    # the Hub's token notice stays out of the output
    assert logging.getLogger("huggingface_hub.utils._http").level == logging.ERROR


def test_a_damaged_model_names_the_whole_folder_to_delete(hf_cache, fake_clap, no_network, monkeypatch):
    """A snapshot links to the files in blobs/: with only the snapshot deleted, the download
    linked the damaged file again."""
    snap = _snapshot(hf_cache)

    def broken(*_a, **_k):
        raise OSError("config.json is not a valid JSON file")
    monkeypatch.setattr(sys.modules["transformers"].ClapModel, "from_pretrained", broken)
    with pytest.raises(OSError) as e:
        CF._load_model_and_processor()
    whole = hf_cache / "models--laion--clap-htsat-unfused"
    assert snap.is_relative_to(whole)
    assert f"delete {whole}, then `uvx --from huggingface_hub hf download " in str(e.value)


def test_nothing_downloads_the_model(hf_cache, fake_clap, no_network):
    """Without the model in the cache, loading it stops with one line that has the command."""
    from fourier.cli._app import user_errors
    assert CF.cached_snapshot() is None
    with pytest.raises(CF.ClapModelMissing) as e:
        CF._load_model_and_processor()
    assert str(e.value) == (
        "the CLAP model isn't downloaded: `uvx --from huggingface_hub hf download "
        f"{CF.CLAP_MODEL_ID} --revision {CF.CLAP_REVISION}` downloads it (about 600 MB, once)")
    assert isinstance(e.value, user_errors())                  # one line, no bug report
    readme = (Path(__file__).parents[1] / "README.md").read_text()
    assert CF.MODEL_GET.split("`")[1] in readme                # the same command there
    assert [c for c in fake_clap if c[0] != "quiet"] == []     # from_pretrained never ran


def test_an_incomplete_download_is_not_a_cached_model(hf_cache):
    snap = _snapshot(hf_cache)
    (snap / "pytorch_model.bin").unlink()
    assert CF.cached_snapshot() is None


def test_the_readme_downloads_the_pinned_model():
    """The README's command is the only thing that downloads the model."""
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    assert f"hf download {CF.CLAP_MODEL_ID} --revision {CF.CLAP_REVISION}" in readme


def test_doctor_finds_the_model_without_the_hub(hf_cache, no_network, monkeypatch):
    from fourier.cli import enrich as E
    from fourier.cli import doctor as S
    def real(path):                          # the encoder itself, not a test's stand-in
        pass
    real.__module__ = CF.__name__
    monkeypatch.setattr(CF, "embed_audio_file", real)
    assert not S.clap_model_cached()
    _snapshot(hf_cache)
    assert S.clap_model_cached() and not E.clap_model_missing()


# a Hugging Face cache holding the pinned model, which full.yml's weekly job downloads; the
# suite otherwise never reads the machine's own cache (conftest.py)
REAL_HF_CACHE = os.environ.get("FOURIER_TEST_HF_CACHE")


@pytest.mark.skipif(not REAL_HF_CACHE, reason="needs FOURIER_TEST_HF_CACHE, a Hugging Face cache "
                                              "with the pinned CLAP model, and the [clap] extra")
def test_the_real_model_loads_with_no_network(hf_cache, no_network, monkeypatch):
    assert importlib.util.find_spec("transformers") and importlib.util.find_spec("torch")
    monkeypatch.setenv("HF_HUB_CACHE", REAL_HF_CACHE)
    assert CF.cached_snapshot(), f"the pinned revision isn't in {REAL_HF_CACHE}"
    model, processor, device = CF._load_model_and_processor()     # (hf_cache clears it after)
    assert model is not None and processor is not None


def test_an_unchanged_index_is_not_written_again(tmp_path, monkeypatch):
    """A build that embedded nothing new leaves the CLAP index's files as they were (the same
    ids and vectors, in any order); a changed embedding writes them again."""
    import numpy as np

    from fourier.db import session as DS
    from fourier.db.models import Sample, SampleFeatures
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "idx"))        # the index: <home>/clap_index.npz
    DS._engine = DS._SessionLocal = None
    DS.init_db(tmp_path / "t.db")
    rng = np.random.default_rng(1)
    with DS.session_scope() as s:
        for i in range(1, 6):
            s.add(Sample(id=i, path=f"/l/{i}.wav", filename=f"{i}.wav"))
            s.add(SampleFeatures(sample_id=i, clap_embedding=CF.embedding_to_bytes(rng.standard_normal(512))))
    with DS.session_scope() as s:
        path = CF.build_index(s)
        assert CF.build_index.wrote is True
        files = [path, *CF._fast_paths(path)]
        before = [p.stat().st_mtime_ns for p in files]
        assert CF.build_index(s) == path and CF.build_index.wrote is False
        assert [p.stat().st_mtime_ns for p in files] == before
        s.query(SampleFeatures).filter_by(sample_id=3).update(
            {"clap_embedding": CF.embedding_to_bytes(rng.standard_normal(512))})
    with DS.session_scope() as s:
        CF.build_index(s)
        assert CF.build_index.wrote is True
        ids, emb = CF.load_index()
        got = {int(i): np.asarray(e) for i, e in zip(ids, emb)}
        want = CF.bytes_to_embedding(s.query(SampleFeatures).filter_by(sample_id=3).one().clap_embedding)
        assert np.array_equal(got[3], want)
    DS._engine = DS._SessionLocal = None
