"""Knobs: the plain settings in fourier.toml (and in an overlay), each turned
into the settings it stands for (docs/design-history.md, "How it became configurable").

    # fourier.toml
    devices = ["m8_tracker"]                    # also sizes the names for the tightest path limit
    categories = { WAVES = "off", VOX = 0.5 }   # off, on, or a budget weight
    tempo = "85-180"                            # the 5-BPM loop bands span this range, and
                                                # loops fold by octaves into its top octave
    size = "library"                            # library (the default: a small library scales
                                                # the budgets down), fixed, auto, "5GB"
    vendors = "auto"                            # auto (each library's layout) | first-folder
    [sources]
    favor = ["acme synths", "(?:^|/)my pads/"]      # regexes on the file path (melodic categories)
    home = { "one-shot drums" = "KICKS" }           # pack -> its only category
    vendor_max = 0.4

In each layer (the overlay, fourier.toml) the knobs apply first and its
[advanced] table after, so an [advanced] setting beats a knob in the same file. A knob at
its default value sets nothing. `fourier config show` names the knob behind each value.
The knobs that are gone (loudness, retune, stereo, names, sets, fold, files, words, scale)
are in layers.RETIRED: builds always use their defaults.

A knob writes settings (settings.SETTABLE) and reads them, plus the constants in READS.
"""
from __future__ import annotations

import math
import re
from typing import Any

from .settings import ConfigError

KNOBS: dict = {}
# constants the knobs read besides the settings (layers.defaults() hands them over)
READS = ("curate_config.CATEGORY_ORDER", "curate_config.AVG_FILE_MB", "curate_config.SETS_SHARE",
         "curate_config.STORAGE_SHARE")


def knob(name):
    def wrap(fn):
        KNOBS[name] = fn
        return fn
    return wrap


def _number(v) -> bool:
    """A finite int or float, and not a bool (TOML's true is an int to Python)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _said(name, value) -> str:
    """name = value as a message shows it; a YAML key left with no value is "empty"."""
    return f"{name} is empty" if value is None else f"{name} = {value!r}"


def _choice(name, value, choices):
    if value not in choices:
        raise ConfigError(f"{_said(name, value)}: one of {', '.join(map(repr, choices))}")
    return value


@knob("devices")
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
    room, names, slices = [], [], []
    for d in ids:
        p = loader.load(d)
        if limit_problem(p, order):
            continue
        if p.max_path_length:
            room.append(path_room(p, order))
        if p.max_name_length:
            names.append(p.max_name_length)
        if p.max_slices:
            slices.append(p.max_slices)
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
    # the grid loops.csv judges a loop's slices on follows the device with the fewest slices (audio.max_slices), when
    # one takes fewer than the grid; never up
    k = "sets.SLICE_MAX"
    if slices and k in known and min(slices) < known[k]:
        out[k] = int(min(slices))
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


@knob("categories")
def categories(value, known) -> dict:
    """{CATEGORY: "off" | "on" | weight}: off leaves the category out of the build (its
    folder number stays free), on brings back one an earlier layer switched off, a weight
    scales its budget."""
    if not isinstance(value, dict):
        raise ConfigError("categories: a table of CATEGORY = off, on or a weight")
    order = known["curate_config.CATEGORY_ORDER"]
    budgets = dict(known["curate_config.BUDGETS"])
    was = set(known["curate_config.CATEGORIES_OFF"])
    off = set(was)
    for cat, v in value.items():
        c = str(cat).upper()
        if c not in order:
            raise ConfigError(f"categories: {cat!r} is not a category ({', '.join(order)})")
        if v in ("off", False):
            off.add(c)
        elif v in ("on", True):
            off.discard(c)                  # on again, over an earlier layer's off
        elif _number(v) and 0 <= v <= WEIGHT_MAX:
            if c in budgets:
                budgets[c] = int(round(budgets[c] * float(v)))
        else:
            raise ConfigError(f"categories: {_said(cat, v)}: off, on or a weight (0 to {WEIGHT_MAX})")
    out: dict[str, Any] = {}
    if off != was:
        out["curate_config.CATEGORIES_OFF"] = off
    if budgets != known["curate_config.BUDGETS"]:
        out["curate_config.BUDGETS"] = budgets
    return out


WEIGHT_MAX = 1000          # a category's largest weight: far more files than any library holds


TEMPO_FLOOR, TEMPO_CEIL = 60, 201      # the outermost band edges (DRUMLOOPS keeps 60-200 BPM)


def tempo_bands(lo: int, hi: int) -> tuple:
    """5-BPM bands from lo to hi, two coarse ones below (60, 75) and one above (hi + 10). A
    range that isn't a multiple of 5 BPM wide ("118-140") has its inner edges on multiples of
    5 (118, 120, 125, ... 140)."""
    below = [e for e in (TEMPO_FLOOR, 75) if e < lo]
    above = [e for e in (hi + 10,) if e < TEMPO_CEIL]
    if (hi - lo) % 5:
        mid = [lo] + [b for b in range(lo - lo % 5 + 5, hi, 5)] + [hi]
    else:
        mid = list(range(lo, hi + 1, 5))
    return tuple(below + mid + above + [TEMPO_CEIL])


def fold_window(lo: int, hi: int) -> tuple:
    """(window, range) the loops' tempos fold into: the range's top octave [hi / 2, hi), and
    the range itself when it doesn't hold that whole octave (lo above hi / 2): a fold that
    would leave the range doesn't happen, so a loop stays at its own tempo (a 174 BPM loop
    in a 118-140 style isn't halved to 87; in 70-100 a 120 isn't halved to 60). A range that
    holds the octave (85-180, the default; 70-180) folds exactly as the window says, and gives no range."""
    window = (hi / 2.0, float(hi))
    return window, ((float(lo), float(hi)) if lo > hi / 2.0 else None)


@knob("tempo")
def tempo(value, known) -> dict:
    """"lo-hi" (BPM): where the 5-BPM drum-loop tempo bands lie (outside it, coarse bands),
    and where detected loop tempos fold by octaves (half and double time): into the range's top
    octave, never out of the range (fold_window). A stated tempo doesn't fold."""
    m = re.fullmatch(r"\s*(\d{2,3})\s*-\s*(\d{2,3})\s*", str(value))
    if not m:
        raise ConfigError(f"{_said('tempo', value)}: a range like \"85-180\"")
    lo, hi = int(m.group(1)), int(m.group(2))
    if not (TEMPO_FLOOR < lo < hi < TEMPO_CEIL - 10):
        raise ConfigError(f"tempo = {value!r}: {TEMPO_FLOOR} < low < high < {TEMPO_CEIL - 10}")
    out: dict[str, Any] = {}
    bands = tempo_bands(lo, hi)
    if bands != tuple(known["curate_config.TEMPO_BANDS"]):
        out["curate_config.TEMPO_BANDS"] = bands
    window, rng = fold_window(lo, hi)
    if window != tuple(known["curate_config.TEMPO_FOLD"]):
        out["curate_config.TEMPO_FOLD"] = window
    k = "curate_config.TEMPO_FOLD_RANGE"
    if k in known and rng != (tuple(known[k]) if known[k] else None):
        out[k] = rng
    return out


def _scaled(budgets: dict, total: int) -> dict:
    """The budgets in the same proportions, summing to total (largest remainders)."""
    s = sum(budgets.values())
    if not s:
        return dict(budgets)
    raw = {c: b * total / s for c, b in budgets.items()}
    out = {c: int(v) for c, v in raw.items()}
    for c in sorted(raw, key=lambda c: raw[c] - out[c], reverse=True)[:total - sum(out.values())]:
        out[c] += 1
    return out


def _live_budgets(known) -> dict:
    off = known["curate_config.CATEGORIES_OFF"]
    return {c: b for c, b in known["curate_config.BUDGETS"].items() if c not in off}


def master_mb(budgets: dict, known) -> float:
    """The master's estimated size in MB for these budgets, its derived sets included."""
    avg = known["curate_config.AVG_FILE_MB"]
    return sum(b * avg.get(c, 0.5) for c, b in budgets.items()) * (1 + known["curate_config.SETS_SHARE"])


def storage_limit_mb(known) -> tuple[float, str] | None:
    """(STORAGE_SHARE of the smallest storage among fourier.toml's devices, that device), or
    None when no configured device states its storage."""
    from .devices.loader import DeviceLoader
    from .places import PlacesError, devices
    try:
        ids = devices()
    except PlacesError:
        return None
    sizes = []
    for d in ids:
        try:
            p = DeviceLoader().load(d)
        except ValueError as e:              # DeviceProfileError, or no such profile
            raise ConfigError(f"size = \"auto\" reads the storage of each device, and the {d} "
                              f"profile doesn't load: {e}") from None
        if p.storage_mb:
            sizes.append((p.storage_mb, d))
    if not sizes:
        return None
    mb, dev = min(sizes)
    return mb * known["curate_config.STORAGE_SHARE"], dev


@knob("size")
def size(value, known) -> dict:
    """"library", the default: the budgets, scaled down for a small library (LIBRARY_SCALE,
    packs/scale.py); "fixed": the budgets as they are, whatever the library's size; "auto":
    the budgets, scaled down (never up) so the master fits STORAGE_SHARE of the smallest
    configured device's storage, and a category its pool can't fill hands its surplus to the
    others (POOL_SURPLUS); or a card size ("5GB", "800MB"): the budgets keep their proportions
    and are scaled so the master, with its derived sets, fits (AVG_FILE_MB per category,
    SETS_SHARE for 00_KITS). Every value but "fixed" also scales to the library."""
    scale = value != "fixed"
    out: dict[str, Any] = {}
    if known["curate_config.LIBRARY_SCALE"] != scale:
        out["curate_config.LIBRARY_SCALE"] = scale
    if value in ("library", "fixed"):
        if known["curate_config.POOL_SURPLUS"]:
            out["curate_config.POOL_SURPLUS"] = False
        return out
    live = _live_budgets(known)
    if value == "auto":
        if not known["curate_config.POOL_SURPLUS"]:
            out["curate_config.POOL_SURPLUS"] = True
        cap = storage_limit_mb(known)
        if cap and master_mb(live, known) > cap[0]:
            total = max(100, int(sum(live.values()) * cap[0] / master_mb(live, known)))
            out["curate_config.BUDGETS"] = {**known["curate_config.BUDGETS"], **_scaled(live, total)}
        return out
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(GB|MB)\s*", str(value), re.I)
    if not m:
        raise ConfigError(f"{_said('size', value)}: library, fixed, auto, or a size like \"5GB\" or \"800MB\"")
    mb = float(m.group(1)) * (1000 if m.group(2).upper() == "GB" else 1)
    if not master_mb(live, known):
        raise ConfigError(f"size = {value!r}: no category has a budget to scale (each is off or "
                          f"weighted 0); switch one on in categories = {{...}}, or leave size out")
    files = mb / master_mb(live, known) * sum(live.values())
    if not math.isfinite(files):
        raise ConfigError(f"size = {value!r}: too big to count; give a card size like \"5GB\"")
    total = int(files)
    if total < 100:
        raise ConfigError(f"size = {value!r}: too small for a master (about {total} files)")
    new = {**known["curate_config.BUDGETS"], **_scaled(live, total)}
    if new != known["curate_config.BUDGETS"]:
        out["curate_config.BUDGETS"] = new
    return out


@knob("vendors")
def vendors(value, known) -> dict:
    """auto, the default (each library folder's layout decides: vendor/pack folders, folders by
    sound type with no vendor cap, an umbrella folder whose packs are the vendors, a flat folder
    of files; packs/vendors.py) or first-folder (the first folder under the library folder is
    always a sample's vendor, for the per-vendor cap)."""
    from .packs.vendors import MODES
    v = _choice("vendors", value, MODES)
    return {} if v == known["curate_config.VENDORS"] else {"curate_config.VENDORS": v}


@knob("sources")
def sources(value, known) -> dict:
    """favor: regexes on the file path (their files are nudged toward selection in the melodic
    categories: notes, VOX and PHRASES); home:
    {pack: CATEGORY}, a pack whose every file has one home; vendor_max: the most of a
    category one vendor may supply (0 to 1)."""
    if not isinstance(value, dict):
        raise ConfigError("sources: a table with favor, home and vendor_max")
    extra = set(value) - {"favor", "home", "vendor_max"}
    if extra:
        raise ConfigError(f"sources: unknown keys {sorted(extra)} (favor, home, vendor_max)")
    out: dict[str, Any] = {}
    # an empty YAML key (its lines commented out) or "" is no pattern
    pats = value.get("favor") or []
    pats = [pats] if isinstance(pats, str) else pats
    if not isinstance(pats, list) or not all(isinstance(p, str) and p.strip() for p in pats):
        raise ConfigError(f"sources.favor = {value['favor']!r}: a pattern or a list of patterns "
                          f"(text, not empty)")
    if pats:
        for p in pats:
            try:
                re.compile(p)
            except re.error as e:
                raise ConfigError(f"sources.favor: {p!r}: {e}") from None
        out["curate_config.FAVORED_SOURCES"] = re.compile("|".join(f"(?:{p})" for p in pats), re.I)
    if not isinstance(value.get("home") or {}, dict):
        raise ConfigError(f"sources.home = {value['home']!r}: a table of pack = CATEGORY")
    if value.get("home"):
        order = known["curate_config.CATEGORY_ORDER"]
        bad = [_said(repr(k), v) for k, v in value["home"].items() if str(v).upper() not in order]
        if bad:
            raise ConfigError(f"sources.home: not categories: {', '.join(bad)}")
        out["curate_config.PACK_HOME"] = {k: str(v).upper() for k, v in value["home"].items()}
    if "vendor_max" in value:
        v = value["vendor_max"]
        if not _number(v) or not 0 < v <= 1:
            raise ConfigError(f"{_said('sources.vendor_max', v)}: a share, above 0 and at most 1")
        if float(v) != known["curate_config.VENDOR_MAX_SHARE"]:
            out["curate_config.VENDOR_MAX_SHARE"] = float(v)
    return out


def apply(doc: dict, known: dict) -> list[tuple[str, str, object]]:
    """[(knob, qualified setting, value)] for the knobs a config document sets. known: the
    values so far (the defaults, with the earlier layers' overrides), which a knob adjusts
    (a category weight scales the budget an earlier layer set) or compares with."""
    out, now = [], dict(known)
    for name, fn in KNOBS.items():           # in order: categories' weights before size
        if name in doc:
            for k, v in fn(doc[name], now).items():
                out.append((name, k, v))
                now[k] = v
    return out


# each knob in plain words, for `fourier config explain <knob>` (the docstrings above are the
# exact rules, shown with --detail)
PLAIN_HELP = {
    "devices": ('The samplers you build for, by profile name (`fourier devices list`). File and '
                'folder names are cut to fit the strictest one.', 'devices = ["digitakt_2", "m8_tracker"]'),
    "categories": ("Leave a category out, bring one back, or give it more or fewer files than the "
                   "default (1.5 is half as many again).", 'categories = { BLIPS = "off", PADS = 1.5 }'),
    "tempo": ("The drum-loop tempos you play at (85-180 unless you set it). Loops are sorted into 5-BPM folders across this "
              "range, and half- or double-time loops are filed at the tempo they'd play at in it.",
              'tempo = "120-140"'),
    "size": ('How big the master is. "library", the default, builds the budgets, scaled down '
             'for a small library; "fixed" builds the full budgets whatever the library\'s size; '
             '"auto" fits half of your smallest device\'s storage; "4GB" or "800MB" fits a card.',
             'size = "4GB"'),
    "vendors": ("How Fourier tells which sample maker a file comes from, so no one maker fills a "
                'category: "auto" works it out from your folders.', 'vendors = "auto"'),
    "sources": ("Favor some packs in the melodic categories, send a whole pack to one category, or change how much of a "
                "category one maker may supply (0 to 1).",
                'sources = { favor = ["Acme"], home = { "Acme Pads" = "PADS" }, vendor_max = 0.5 }'),
}
