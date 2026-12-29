"""The device limits behind `devices = [...]` in fourier.toml: the names every device shares are
sized for the tightest one."""
from __future__ import annotations

from typing import Any

from .settings import ConfigError


def devices(value, known) -> dict:
    """The devices a build is for, by profile id (`fourier devices show <id>` prints its file).
    Their tightest path limit sizes the master's names (STEM_MAX, FAMILY_NAME_MAX), which
    every device shares: the limit less the card folder, the longest category folder, "/",
    ".wav" and room for a "_2", split between family and file name as the defaults split it
    (44:46 for the M8's 127).
    A profile whose limits leave too little room for names (device_problems) sizes nothing:
    doctor names it as a FAIL and a build stops on it, while every other command runs."""
    from .devices.loader import DeviceLoader
    ids = [value] if isinstance(value, str) else value
    if not isinstance(ids, list) or not all(isinstance(d, str) for d in ids):
        raise ConfigError("devices: a list of device ids (fourier devices list)")
    loader = DeviceLoader()
    known_ids = loader.list_devices()
    bad = [d for d in ids if d not in known_ids]
    if bad:
        raise ConfigError(f"devices: unknown {bad} (known: {', '.join(known_ids)})")
    order = known["curate_config.CATEGORY_ORDER"]
    room, names = [], []
    for d in ids:
        p = loader.load(d)
        if limit_problem(p, order):
            continue
        if p.max_path_length:
            room.append(path_room(p, order))
        if p.max_name_length:
            names.append(p.max_name_length)
    out: dict[str, Any] = {}
    if room:
        family, stem = split_room(min(room))
        if stem < known["curate_config.STEM_MAX"]:
            out["curate_config.STEM_MAX"] = stem
        if family < known["curate_config.FAMILY_NAME_MAX"]:
            out["curate_config.FAMILY_NAME_MAX"] = family
    # a profile's longest file name (paths.max_name_length): the master's names fit it with
    # ".wav" and a "_2" (NAME_ROOM); only ever down, and only when a profile sets one
    if names:
        stem = min(names) - NAME_ROOM
        if stem < out.get("curate_config.STEM_MAX", known["curate_config.STEM_MAX"]):
            out["curate_config.STEM_MAX"] = stem
    return out


def longest_category(order) -> int:
    """The longest numbered category folder ("08_DRUMLOOPS") and its "/"."""
    return max((len(f"{i + 1:02d}_{c}") for i, c in enumerate(order)), default=0) + 1


def card_prefix(card_dir: str, root: str = "") -> str:
    return "/".join(x for x in ((card_dir or "").rstrip("/"), (root or "").strip("/")) if x)


def path_room(p, order, limit: int | None = None) -> int:
    """The characters a profile's path limit (or `limit`) leaves for a family folder and a
    file name: the limit less the card folder and device root, the longest category folder,
    "/", ".wav" and a "_2"."""
    prefix = card_prefix(p.card_dir, getattr(p, "root", ""))
    limit = p.max_path_length if limit is None else limit
    return limit - (len(prefix) + 1 if prefix else 0) - longest_category(order) - 1 - 4 - 2


def split_room(total: int) -> tuple[int, int]:
    """(family, file name) characters of a path room, split as the defaults split it."""
    fam0, stem0 = FAMILY_SPLIT
    family = int(round(total * fam0 / (fam0 + stem0)))
    return family, total - family


NAME_MIN = 12                # the fewest characters a path limit may leave a family folder or file name
STEM_MIN = 8                 # the fewest characters a name limit may leave a file name


def min_room() -> int:
    """The smallest path room that leaves NAME_MIN characters to both names."""
    total = 2 * NAME_MIN
    while min(split_room(total)) < NAME_MIN:
        total += 1
    return total


def limit_problem(p, order) -> str | None:
    """Why a profile's limits leave too little room for the master's names, with the fix, or
    None. The path limit must leave min_room() characters past its card folder and the
    longest category folder; the name limit STEM_MIN past ".wav" and a "_2"."""
    where = getattr(p, "yaml_path", None) or f"{p.device_id}.yaml"
    if p.max_path_length:
        total = path_room(p, order)
        if total < min_room():
            need = p.max_path_length + min_room() - total
            prefix = card_prefix(p.card_dir, getattr(p, "root", ""))
            return (f"its path limit of {p.max_path_length} leaves {max(total, 0)} characters for "
                    f"folder and file names (after {prefix or 'the card root'} and the category "
                    f"folders, up to {longest_category(order) - 1} characters); the names need "
                    f"{min_room()}. Set paths.max_path_length to at least {need} (or null: no limit) "
                    f"in {where}, or take {p.device_id} out of devices = [...] in fourier.toml")
    if p.max_name_length and p.max_name_length - NAME_ROOM < STEM_MIN:
        return (f"its name limit of {p.max_name_length} leaves {p.max_name_length - NAME_ROOM} "
                f"characters for a name (after \".wav\" and a \"_2\"); the names need {STEM_MIN}. "
                f"Set paths.max_name_length to at least {STEM_MIN + NAME_ROOM} (or null: no limit) in "
                f"{where}, or take {p.device_id} out of devices = [...] in fourier.toml")
    return None


def device_problems(ids=None) -> list[tuple[str, str]]:
    """[(device id, problem)] for the configured devices (or these) whose limits leave too
    little room for the master's names (limit_problem): what doctor FAILs and a build stops
    on."""
    from .devices.loader import DeviceLoader
    from .packs.curate_config import CATEGORY_ORDER
    if ids is None:
        from .places import PlacesError
        from .places import devices as configured
        try:
            ids = configured()
        except PlacesError:
            return []                 # the config's own error says so
    loader = DeviceLoader()
    out = []
    for d in ids:
        try:
            p = loader.load(d)
        except Exception:
            continue                  # doctor's device line says why it didn't load
        why = limit_problem(p, CATEGORY_ORDER)
        if why:
            out.append((d, why))
    return out


NAME_ROOM = 6                # ".wav" and a "_2" after a master file name


FAMILY_SPLIT = (44, 46)      # family : file name, the defaults' split


