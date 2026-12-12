"""What earlier syncs wrote on a card, kept per device in the Fourier home: the card's id
(written in the card folder), and for each card folder the files a sync wrote, their state
when written, the copies about to be made, and the bank sets and banks it created. Only the
same card, in the same card folder, is trusted with a record.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .guards import _resolve

CARD_MARK = ".fourier-card"     # in the card folder: this card's id (sync skips dotfiles)


def mark_dir(dest, roots=()) -> Path:
    """The folder that holds this card's id: the first root, else dest."""
    return Path(dest) / roots[0].strip("/") if roots else Path(dest)


# 3: every md5 in a card's state is one known for the card file's bytes. Format 2 also
# recorded the render's md5 for card files it took as the same by size and time alone; its
# state is read as old_state, until a sync records each file anew.
CARD_RECORD = 3


def card_record(device_id: str) -> Path:
    """What earlier `fourier sync`s of a device copied, per card, in the Fourier home."""
    from .paths import home_path
    return home_path("cards", f"{device_id}.json")


def card_id(dest, create: bool = False) -> str | None:
    """The id Fourier wrote on this card (in <card folder>/.fourier-card); with create, one
    is written when there's none."""
    f = Path(dest) / CARD_MARK
    try:
        v = f.read_text().strip()
        if v:
            return v
    except OSError:
        pass
    if not create:
        return None
    import uuid
    v = uuid.uuid4().hex
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(v + "\n")
    return v


def _card_dir(dest, volume) -> str:
    try:
        return "/" + _resolve(dest).relative_to(_resolve(volume)).as_posix()
    except ValueError:
        return str(_resolve(dest))


def _load_cards(device_id: str) -> dict:
    try:
        doc = json.loads(card_record(device_id).read_text())
    except Exception:
        return {}
    cards = doc.get("cards") if isinstance(doc, dict) else None
    if not isinstance(cards, dict):
        return {}                                       # the old one-card format isn't trusted
    if doc.get("fourier_card_record") != CARD_RECORD:
        for e in cards.values():                        # format 2: its md5s may not be the card's
            if isinstance(e, dict):
                e["old_state"] = _states(e.pop("state", None))
    return cards


def _card_entry(device_id: str | None, dest=None, volume=None, roots=()) -> dict:
    """What earlier syncs recorded for this card folder: trusted only for the same card (its
    id) and the same card folder; {} otherwise."""
    if not device_id or dest is None or volume is None:
        return {}
    cid = card_id(mark_dir(dest, roots))
    e = _load_cards(device_id).get(cid) if cid else None
    if not isinstance(e, dict) or e.get("card_dir") != _card_dir(dest, volume):
        return {}
    return e


def synced_files(device_id: str | None, dest=None, volume=None, roots=()) -> set[str]:
    """The files earlier syncs copied into this card folder: trusted only for the same card
    (its id) and the same card folder."""
    return set(_card_entry(device_id, dest, volume, roots).get("files", []))


def _states(d) -> dict[str, list]:
    """{file: [size, mtime (whole seconds), md5]} from a record, leaving out malformed rows."""
    out = {}
    for rel, v in (d or {}).items() if isinstance(d, dict) else ():
        if isinstance(v, list) and len(v) == 3 and isinstance(v[0], int) and isinstance(v[2], str):
            out[rel] = v
    return out


def synced_state(device_id: str | None, dest=None, volume=None, roots=()) -> tuple[dict, dict, dict]:
    """(state, pending, old) earlier syncs recorded for this card folder: what each file they
    wrote was when written ([size, mtime, md5]); what a sync about to copy expected to write (a
    copy that stops leaves either the old file or the new one in place); and the state format
    2 recorded, whose md5 can be the render's for a card file that held other audio."""
    e = _card_entry(device_id, dest, volume, roots)
    return _states(e.get("state")), _states(e.get("pending")), _states(e.get("old_state"))


def synced_units(device_id: str | None, dest=None, volume=None, roots=()) -> tuple[set, set]:
    """(bank set folders, "Set X/Bank N" folders) earlier syncs created on this card."""
    e = _card_entry(device_id, dest, volume, roots)
    return set(e.get("sets") or ()), set(e.get("banks") or ())


def record_card(device_id: str, render_dir, dest, volume, files, state: dict,
                pending: dict | None = None, old: dict | None = None, roots=(),
                sets=(), banks=()) -> None:
    """Record what Fourier put in this card folder: the files it wrote (names) and, for each
    file whose contents it knows, [size, mtime, md5] as it left it; and the bank set and bank
    folders it created (sets, banks), which are the only ones a sync writes into."""
    cid = card_id(mark_dir(dest, roots), create=True)
    cards = _load_cards(device_id)
    try:
        st_dev = os.stat(volume).st_dev
    except OSError:
        st_dev = None
    files = set(files)
    cards[cid] = {"dest": str(_resolve(dest)), "card_dir": _card_dir(dest, volume),
                  "volume": str(volume), "st_dev": st_dev, "render": str(render_dir),
                  "files": sorted(files),
                  "state": {k: state[k] for k in sorted(state) if k in files},
                  "pending": {k: v for k, v in sorted((pending or {}).items())},
                  "old_state": {k: v for k, v in sorted((old or {}).items()) if k in files},
                  **({"sets": sorted(sets), "banks": sorted(banks)} if sets or banks else {})}
    f = card_record(device_id)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"fourier_card_record": CARD_RECORD, "cards": cards}, indent=0))
    os.replace(tmp, f)
