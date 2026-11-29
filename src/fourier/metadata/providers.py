"""Which metadata providers a build uses.

  sononym   the classifier: classes (one-shot / loop), categories and measurements, from
            Sononym's analysis (`fourier tools scan`)
  ableton   tags: Live's auto-tags (`fourier tools scan --only ableton`), extra category votes
  path, audio  the built-in providers (metadata/shadow.py): their labels are recorded and
            scored against Sononym's, and route nothing
  fourier:sound  the sound model (metadata/sound.py): a report only, on whenever its
            weights are, not named here

Sononym is required: `fourier tools scan` and `fourier build` stop without its database
(cli/ingest.require_sononym). By default a build uses Sononym and Live when the library has
their data. fourier.toml can name them instead, and the list must include sononym:

    providers = ["sononym", "ableton"]      # or ["sononym"]: Live's tags left out
"""
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import text

SONONYM, ABLETON = "sononym", "ableton"
SOUND = "fourier:sound"         # metadata/sound.py: on with its weights, never in `providers`
CONFIGURABLE = (SONONYM, ABLETON)          # what fourier.toml's providers may name


class ProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class Active:
    names: tuple            # every provider in use
    classifiers: tuple      # the one whose labels and measurements route samples: (sononym,)
    tags: tuple             # tag providers (extra category votes)
    source: str             # "fourier.toml" or "auto"


def configured() -> list[str] | None:
    """The names fourier.toml lists (`providers = [...]`), or None for automatic."""
    from ..layers import _read, find_config
    path = find_config()
    names = _read(path).get("providers") if path else None
    if names is None:
        return None
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ProviderError(f"{path}: providers must be a list of names")
    bad = [n for n in names if n not in CONFIGURABLE]
    if bad:
        raise ProviderError(f"{path}: unknown providers {', '.join(bad)} (known: {', '.join(CONFIGURABLE)})")
    if SONONYM not in names:
        raise ProviderError(f"{path}: providers must include sononym, as in providers = "
                            f"[\"sononym\", \"ableton\"] (Sononym is required, Live optional)")
    return names


def has_data(session, name: str) -> bool:
    sql = {SONONYM: "SELECT 1 FROM sononym_meta LIMIT 1",
           ABLETON: "SELECT 1 FROM samples WHERE ableton_tags IS NOT NULL LIMIT 1"}.get(name)
    return True if sql is None else session.execute(text(sql)).first() is not None


_CACHE: dict = {}


def active(session) -> Active:
    """The providers this database and config use (worked out once per process)."""
    key = str(session.get_bind().url)
    if key not in _CACHE:
        names = configured()
        source = "fourier.toml"
        if names is None:
            source = "auto"
            names = [SONONYM, *([ABLETON] if has_data(session, ABLETON) else [])]
        tags = (ABLETON,) if ABLETON in names else ()
        _CACHE[key] = Active(tuple(dict.fromkeys([SONONYM, *tags, *names])), (SONONYM,), tags, source)
    return _CACHE[key]


def forget() -> None:
    """Tests, or after changing the config: work it out again."""
    _CACHE.clear()


def describe(a: Active) -> str:
    return f"providers: {', '.join(a.names)} [{a.source}]"
