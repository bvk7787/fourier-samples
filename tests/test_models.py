"""The store of sealed models (packs/models.py): what's sealed stays as it was, and is older than the answers after it."""
from __future__ import annotations

import json
import multiprocessing
import re
from pathlib import Path

import pytest

import fourier
from fourier.packs import answers, models
from fourier.packs.state import Unreadable

CARD = "# taste/stars.1\nRidge on four stars.\nLicence: MIT\n"
SCORES = [(7, "KICKS", 0.5), (9, "PADS", -1.25)]


@pytest.fixture(params=["annotations", "answers"])
def log(request, tmp_path, monkeypatch):
    """A scratch home whose answers are in the listening apps' log, or in the one log of every answer."""
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path))
    path = tmp_path / request.param / "log.jsonl"
    path.parent.mkdir()
    path.write_text('{"id": 1}\n{"id": 2}\n{"id": 3')       # (the last line is still being written)
    return path


def _seal(name="taste/stars.1", **more):
    models.seal_model(name, **{"scores": SCORES, "rated": [("ab12", "KICKS", 4), ("0f", "PADS", 1)], "card": CARD, **more})


def test_a_model_reads_back_and_its_line_says_where_the_log_stood(log, tmp_path):
    _seal()
    assert models.scores("taste/stars.1") == {(7, "KICKS"): 0.5, (9, "PADS"): -1.25}
    assert models.read("taste/stars.1", "rated.tsv") == b"0f\tPADS\t1\nab12\tKICKS\t4\n"
    row, = models.registry()
    assert (row["log"], row["lines"]) == (f"{log.parent.name}/log.jsonl", 2)
    assert row["log_sha"] == answers.sha(b'{"id": 1}\n{"id": 2}\n') and set(row["files"]) == {"scores.npy", "rated.tsv", "card.md"}
    log.write_text('{"id": 1}\n{"id": 2}\n{"id": 3}\n{"id": 4}\n')
    models.check("taste/stars.1")                           # answers after the seal change nothing


def test_a_changed_file_is_refused(log, tmp_path):
    _seal()
    path = tmp_path / "models/taste/stars.1/scores.npy"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.chmod(0o644)
    path.write_bytes(data)
    with pytest.raises(Unreadable, match="isn't the file that was sealed"):
        models.scores("taste/stars.1")
    path.unlink()
    with pytest.raises(Unreadable, match="isn't the file that was sealed"):
        models.scores("taste/stars.1")


@pytest.mark.parametrize("now", ['{"id": 1}\n', '{"id": 1}\n{"id": 9}\n{"id": 3}\n', "", '{"id": 1}\n{"id": 2}'])
def test_a_log_that_lost_or_changed_a_line_is_refused(log, now):
    _seal()
    log.write_text(now)
    with pytest.raises(Unreadable, match="has lost or changed a line"):
        models.scores("taste/stars.1")


def test_a_seal_on_the_apps_log_still_holds_once_the_home_has_its_own(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path))
    for folder in ("annotations", "answers"):
        (tmp_path / folder).mkdir()
    (tmp_path / "annotations/log.jsonl").write_text("{}\n")
    _seal()
    (tmp_path / "answers/log.jsonl").write_text("{}\n{}\n")
    _seal("taste/stars.2")
    assert [(r["log"], r["lines"]) for r in models.registry()] == [("annotations/log.jsonl", 1), ("answers/log.jsonl", 2)]
    models.check("taste/stars.1")


def test_a_name_is_used_once_and_a_card_has_its_licence(log):
    _seal()
    before = models.registry()
    with pytest.raises(ValueError, match="already a taste/stars.1"):
        _seal(scores=[(7, "KICKS", 9.0)])
    with pytest.raises(ValueError, match="licence"):
        _seal("taste/stars.2", card="# no idea")
    with pytest.raises(ValueError, match="needs a score"):
        _seal("taste/stars.2", scores=[(7, "KICKS", float("nan"))])
    with pytest.raises(ValueError, match="nothing called taste/stars.2"):
        models.check("taste/stars.2")
    assert models.registry() == before and models.scores("taste/stars.1")[7, "KICKS"] == 0.5


def test_numbers_only(log, tmp_path):
    """A pickle can run code when it's loaded, so none is read, whatever the registry says of it."""
    import numpy as np
    np.save(tmp_path / "x.npy", np.array([{}], object), allow_pickle=True)
    models.seal("model", "taste/bad.1", {"scores.npy": (tmp_path / "x.npy").read_bytes()})
    with pytest.raises(ValueError, match="[Oo]bject arrays"):
        models.scores("taste/bad.1")
    assert json.loads((tmp_path / "models/registry.jsonl").read_text())["id"] == "taste/bad.1"


def test_a_crash_while_sealing_leaves_nothing_in_the_way(log, tmp_path):
    """Before its line is whole, a seal never happened: the folder and the half line go when the name is sealed again."""
    _seal()
    left = tmp_path / "models/taste/stars.2"
    left.mkdir()
    (left / "scores.npy").write_bytes(b"half")
    book = tmp_path / "models/registry.jsonl"
    book.write_bytes(book.read_bytes() + b'{"act": "model", "id": "taste/st')
    assert models.scores("taste/stars.1")[7, "KICKS"] == 0.5
    with pytest.raises(ValueError, match="nothing called taste/stars.2"):
        models.check("taste/stars.2")
    _seal("taste/stars.2", scores=[(7, "KICKS", 2.0)])
    assert models.scores("taste/stars.2") == {(7, "KICKS"): 2.0} and [r["id"] for r in models.registry()] == ["taste/stars.1", "taste/stars.2"]


def _seal_many(go, wins):
    go.wait()
    for i in range(40):
        try:
            _seal(f"taste/s.{i}")
            wins.put(i)
        except ValueError:
            pass


def test_two_writers_at_once(log):
    ctx = multiprocessing.get_context("spawn")
    go, wins = ctx.Event(), ctx.Queue()
    both = [ctx.Process(target=_seal_many, args=(go, wins)) for _ in range(2)]
    for p in both:
        p.start()
    go.set()
    got = sorted(wins.get(timeout=30) for _ in range(40))
    for p in both:
        p.join()
    assert got == list(range(40)) and wins.empty() and len(models.registry()) == 40
    for i in got:
        models.check(f"taste/s.{i}")


@pytest.mark.parametrize("name", ["../../x.1", "/tmp/x.1", "taste/../x.1", "taste/.x", "x.1", "taste//x.1", "taste/x 1", "taste/stars/1"])
def test_a_name_stays_in_the_store(log, tmp_path, name):
    with pytest.raises(ValueError, match="isn't a name for a model"):
        _seal(name)
    assert not (tmp_path / "models").exists()


def test_no_build_reads_a_model():
    src = Path(fourier.__file__).parent
    names = re.compile(r"^\s*from (\.|\.\.|\.packs|\.\.packs|fourier\.packs) import .*\bmodels\b|packs\.models|home_path\(\"models\"", re.M)
    assert {p.relative_to(src).as_posix() for p in src.rglob("*.py") if names.search(p.read_text(encoding="utf-8"))} <= {"packs/models.py", "packs/contest.py"}
