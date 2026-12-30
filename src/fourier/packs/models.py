"""Models that say what they think of your sounds, kept in <home>/models. No build reads them.

A model is a folder that never changes, named JOB/RECIPE.N: taste/stars.2 is the recipe `stars`, taught a second time.

  scores.npy   its score for each sound it was asked about: (sample id, category, score), higher is better. Never a pickle
  rated.tsv    the ratings it learned from: the sound's hash, its category, your stars
  card.md      one page: what it is, what it was taught on, how it did, where it's weak, and its licence

registry.jsonl has a line for each thing sealed, only ever added to: the checksum of every file, and how long your answer log
was, with its checksum. So a prediction can be shown to be older than the answers that test it: check() refuses files that
changed since, and a log that lost or changed a line from before. The log's order decides, not a clock.
"""
from __future__ import annotations

import contextlib
import fcntl
import io
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

from ..paths import home_path
from . import answers
from .state import Unreadable

SCORES = np.dtype([("id", "i8"), ("category", "U16"), ("score", "f8")])


def _log() -> Path:
    """The log your answers are in: the listening apps' own, until this home has the one log of every answer."""
    return Path(answers.log_path() if os.path.exists(answers.log_path()) else answers.app_log_path())


def _lines(path: Path) -> list[bytes]:
    """Its whole lines (one still being written doesn't count yet)."""
    return path.read_bytes().splitlines(keepends=True) if path.exists() else []


def _mark() -> dict:
    lines = [x for x in _lines(_log()) if x.endswith(b"\n")]
    return {"log": _log().relative_to(home_path()).as_posix(), "lines": len(lines), "log_sha": answers.sha(b"".join(lines))}


@contextlib.contextmanager
def _locked():
    """Hold the store against other writers."""
    home_path("models").mkdir(parents=True, exist_ok=True)
    with open(home_path("models", "registry.lock"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def registry() -> list[dict]:
    """Every whole line. One that a crash cut short was never a seal."""
    return [json.loads(x) for x in _lines(home_path("models", "registry.jsonl")) if x.endswith(b"\n")]


def seal(act: str, name: str, files: dict[str, bytes], **more) -> None:
    """Keep these files as <home>/models/<name> for good, and add the registry's line. A name is used once."""
    if not re.fullmatch(r"\w[\w.-]*/\w[\w.-]*", name):
        raise ValueError(f"{name!r} isn't a name for a model: JOB/RECIPE.N, in letters, digits, dots and dashes")
    into = home_path("models", name)
    new = into.with_name(f".{into.name}.new")
    with _locked():
        if any(r["id"] == name for r in registry()):
            raise ValueError(f"there's already a {name} in {home_path('models')}, and what's sealed never changes")
        for left in (new, into):                # (a crash's: it has no line, so it was never sealed)
            shutil.rmtree(left, ignore_errors=True)
        new.mkdir(parents=True)
        for file, data in files.items():
            (new / file).write_bytes(data)
            (new / file).chmod(0o444)
        os.replace(new, into)
        row = {"act": act, "id": name, "t": answers._now(), "files": {f: answers.sha(d) for f, d in files.items()}, **_mark(), **more}
        with open(home_path("models", "registry.jsonl"), "a+b") as f:
            f.seek(0)
            f.truncate(f.read().rfind(b"\n") + 1)
            f.write((json.dumps(row, sort_keys=True) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())


def check(name: str) -> dict:
    """What the registry says of a sealed name. Unreadable when its files, or the answers from before it, have changed."""
    row = next((r for r in registry() if r["id"] == name), None)
    if row is None:
        raise ValueError(f"nothing called {name} was sealed")
    for file, sha in row["files"].items():
        path = home_path("models", name, file)
        if not path.exists() or answers.sha(path.read_bytes()) != sha:
            raise Unreadable(f"{path} isn't the file that was sealed, so it proves nothing")
    before = _lines(home_path(row["log"]))[:row["lines"]]
    if len(before) < row["lines"] or answers.sha(b"".join(before)) != row["log_sha"]:
        raise Unreadable(f"{home_path(row['log'])} has lost or changed a line from before {name} was sealed")
    return row


def read(name: str, file: str) -> bytes:
    """A sealed file, once check() passes."""
    check(name)
    return home_path("models", name, file).read_bytes()


def seal_model(name: str, scores, rated, card: str) -> None:
    """scores: (sample id, category, score) rows. rated: (sound's hash, category, stars) rows."""
    table = np.array([tuple(r) for r in scores], SCORES)
    if not len(table) or not np.isfinite(table["score"]).all():
        raise ValueError(f"{name}: every sound needs a score")
    if "licence:" not in card.lower():
        raise ValueError(f"{name}: its card doesn't give its licence")
    data = io.BytesIO()
    np.save(data, table, allow_pickle=False)
    seal("model", name, {"scores.npy": data.getvalue(), "card.md": card.encode(),
                         "rated.tsv": "".join(sorted(f"{h}\t{c}\t{int(s)}\n" for h, c, s in rated)).encode()})


def scores(name: str) -> dict[tuple[int, str], float]:
    table = np.load(io.BytesIO(read(name, "scores.npy")), allow_pickle=False)
    return {(int(i), str(c)): float(s) for i, c, s in table}
