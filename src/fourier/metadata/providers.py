"""Which metadata providers a build uses.

  sononym   the classifier: classes (one-shot / loop), categories and measurements, from
            Sononym's analysis (`fourier tools scan`)
  ableton   tags: Live's auto-tags (`fourier tools scan --only ableton`), extra category votes

Sononym is required: `fourier tools scan` and `fourier build` stop without its database
(cli/ingest.require_sononym). A build uses Live's tags when the database holds them.
"""
from __future__ import annotations

from sqlalchemy import text

SONONYM, ABLETON = "sononym", "ableton"


def has_data(session, name: str) -> bool:
    sql = {SONONYM: "SELECT 1 FROM sononym_meta LIMIT 1",
           ABLETON: "SELECT 1 FROM samples WHERE ableton_tags IS NOT NULL LIMIT 1"}.get(name)
    return True if sql is None else session.execute(text(sql)).first() is not None


_CACHE: dict = {}


def names(session) -> tuple:
    """The providers this database gives, worked out once per process: sononym, and ableton
    when it holds Live's tags."""
    key = str(session.get_bind().url)
    if key not in _CACHE:
        _CACHE[key] = (SONONYM, ABLETON) if has_data(session, ABLETON) else (SONONYM,)
    return _CACHE[key]


def live(session) -> bool:
    """Live's tags are in use for this database."""
    return ABLETON in names(session)


def forget() -> None:
    """Tests, or after a scan: work it out again."""
    _CACHE.clear()


def describe(session) -> str:
    return f"providers: {', '.join(names(session))}"
