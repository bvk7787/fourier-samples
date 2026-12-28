"""Settings: the few curation values a config may set, applied where each is defined.

SETTABLE below is the whole list: what the six knobs write (fourier/knobs.py), the library
rules an overlay sets (pack and folder names of one person's library) and the categories it
adds. Every other value in the curation modules is a plain constant.
A setting is defined as

    VENDOR_MAX_SHARE = _setting("VENDOR_MAX_SHARE", 0.4,
        "The most of a category one vendor may supply, 0 to 1.")

where _setting = for_module("curate_config"), and the last argument is the one line on what the
setting does that `fourier config explain` prints (about()). With no resolved config the
default comes back unchanged. With $FOURIER_RESOLVED_CONFIG pointing at a resolved.json, an
override for "curate_config.VENDOR_MAX_SHARE" replaces the default at the moment it is defined, so
everything computed from it follows: derived values, default arguments bound at def time,
names other modules import, and spawned workers, which inherit the environment variable.

resolved.json is {"version": 1, "values": {"<module>.<NAME>": <encoded value>}}. The
encoding keeps Python types JSON loses (tuples, sets, regexes, dict key types and order);
see encode(). An override must keep its default's kind: a number stays a number, a regex
stays a regex, a set stays a set. An unknown or mistyped key is an error.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache

ENV = "FOURIER_RESOLVED_CONFIG"
VERSION = 1
_MISSING = object()


class ConfigError(ValueError):
    """A resolved config that can't apply: bad file, unknown key, wrong kind."""


# Every setting, "<module>.<NAME>" -> what sets it: a knob (fourier/knobs.py), "library" (a
# rule about one person's packs and folders, for their overlay's advanced: table) or the
# overlay's add_categories. Add one rarely: a new value is a constant unless
# a knob or a library overlay needs to set it (CONTRIBUTING.md).
_LIBRARY_RULES = """
    ACOUSTIC_MALLET_PACKS CLASSIC_BREAK_PATH_RE CLASSIC_BREAK_PROMPTS CLASSIC_BREAK_RE
    DRUM_MACHINES_EXTRA FX_PROMPTS_EXTRA GENRE_WORDS_EXTRA INSTRUMENT_LABELS_EXTRA
    INSTRUMENT_PACKS INSTRUMENT_ROOTS INST_ROUTED_PACKS MACHINE_ALIASES MIRROR_ROOT_RE
    NAMEABLE_EXTRA NAMEABLE_VENDORS NAME_BOILERPLATE NAME_RESERVED NEVER_IN
    ORCH_PACKS ORCH_PACK_EXCLUDE ORCH_PATH_RE ORCH_ROOTS PACK_SUFFIX_RE PERC_SOURCE_RE PIANO_PACKS
    SYNTH_EMULATION_PACKS UMBRELLA_VENDORS VOX_CHOIR_EXTRA WAVE_PATH_WORDS
"""
SETTABLE: dict[str, str] = {
    **{f"curate_config.{n}": "library" for n in _LIBRARY_RULES.split()},
    "sets.KIT_ACOUSTIC_PACKS": "library",
    "curate_config.ADDED_CATEGORIES": "add_categories",
    "curate_config.FAVORED_SOURCES": "library, sources",
    "curate_config.PACK_HOME": "library, sources",
    "curate_config.VENDOR_MAX_SHARE": "sources",
    "curate_config.VENDORS": "vendors",
    "curate_config.KIT_ACOUSTIC_SHARE": "library",
    "curate_config.NEAR_COPY_COS": "library",
    "curate_config.NEAR_COPY_MACHINES_EXTRA": "library",
    "curate_config.DRIVEN_RE": "library",
    "curate_config.NEVER_PICK": "library",
    "curate_config.BAND_SHARES": "library",
    "curate_config.LOOP_STYLES": "library",
    "curate_config.CLASSIC_BREAK_TEMPOS": "library",
    "curate_config.INSTRUMENT_NAMED_EXTRA": "library",
    "curate_config.PACK_MOST": "library",
    "curate_config.PATCH_NAMING": "library",
    "curate_config.SLOW_LOOP_SHARE": "library",
    "curate_config.UNUSUAL_SHARE": "library",
    "curate_config.TEMPO_BANDS": "tempo",
    "curate_config.TEMPO_FOLD": "tempo",
    "curate_config.TEMPO_FOLD_RANGE": "tempo",
    "curate_config.BUDGETS": "categories, size",
    "curate_config.CATEGORIES_OFF": "categories",
    "curate_config.POOL_SURPLUS": "size",
    "curate_config.LIBRARY_SCALE": "size",
    "curate_config.STEM_MAX": "devices",
    "curate_config.FAMILY_NAME_MAX": "devices",
    "sets.SLICE_MAX": "devices",
}
# the library rules: what an overlay's advanced: table is for
LIBRARY_RULES = frozenset(k for k, who in SETTABLE.items() if "library" in who.split(", "))


# ---------------------------------------------------------------------------
# Encoding: JSON that round-trips the settings' Python values
# ---------------------------------------------------------------------------

def encode(v):
    """A JSON-safe form of v that decode() turns back into an equal value of the same type."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, re.Pattern):
        return {"$re": v.pattern, "flags": v.flags}
    if isinstance(v, tuple):
        return {"$tuple": [encode(x) for x in v]}
    if isinstance(v, (set, frozenset)):
        items = sorted((encode(x) for x in v), key=lambda e: json.dumps(e, sort_keys=True))
        return {"$frozenset" if isinstance(v, frozenset) else "$set": items}
    if isinstance(v, list):
        return [encode(x) for x in v]
    if isinstance(v, dict):
        return {"$dict": [[encode(k), encode(x)] for k, x in v.items()]}   # order kept
    raise ConfigError(f"can't encode a {type(v).__name__}")


def decode(e):
    if isinstance(e, list):
        return [decode(x) for x in e]
    if not isinstance(e, dict):
        return e
    if "$re" in e:
        return re.compile(e["$re"], e.get("flags", 0))
    if "$tuple" in e:
        return tuple(decode(x) for x in e["$tuple"])
    if "$set" in e:
        return {decode(x) for x in e["$set"]}
    if "$frozenset" in e:
        return frozenset(decode(x) for x in e["$frozenset"])
    if "$dict" in e:
        return {decode(k): decode(x) for k, x in e["$dict"]}
    raise ConfigError(f"unknown encoded value {e!r}")


def canonical(values: dict) -> str:
    """One string per resolved config: the same values always give the same text."""
    return json.dumps({k: encode(values[k]) for k in sorted(values)}, sort_keys=True,
                      separators=(",", ":"))


def config_hash(values: dict) -> str:
    return hashlib.sha256(canonical(values).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# The resolved config
# ---------------------------------------------------------------------------

def write_resolved(path, values: dict) -> None:
    """Write a resolved.json holding these "<module>.<NAME>" overrides."""
    doc = {"version": VERSION, "values": {k: encode(v) for k, v in sorted(values.items())}}
    with open(path, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)


@lru_cache(maxsize=1)
def _load(path: str | None) -> dict:
    if not path:
        return {}
    try:
        with open(os.path.expanduser(path)) as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        raise ConfigError(f"{ENV}={path}: can't read it ({e})") from None
    if doc.get("version") != VERSION:
        raise ConfigError(f"{ENV}={path}: version {doc.get('version')!r}, expected {VERSION}")
    return {k: decode(v) for k, v in (doc.get("values") or {}).items()}


def overrides() -> dict:
    """The active overrides, "<module>.<NAME>" -> value (empty without the env var)."""
    return _load(os.environ.get(ENV) or None)


def reset() -> None:
    """Forget the loaded file (tests, or after changing the env var)."""
    _load.cache_clear()


# settings whose values are counts of files: whole numbers, 0 or more
COUNTS = ("curate_config.BUDGETS",)
# settings that hold a regex for each category, as text
REGEXES = ("curate_config.NEVER_IN", "curate_config.LOOP_STYLES")
# settings that hold [(regex, one of these words)]
RULES = {"curate_config.PATCH_NAMING": ("one", "each", "chords", "versions")}


def _coerce(key: str, value, default):
    if default is None:
        return value
    if key in COUNTS and isinstance(value, dict):
        bad = {k: v for k, v in value.items()
               if isinstance(v, bool) or not isinstance(v, int) or v < 0}
        if bad:
            k, v = next(iter(bad.items()))
            raise ConfigError(f"{key.split('.')[-1]}: {k} = {v!r}: a number of files, 0 or more")
    if key in REGEXES and isinstance(value, dict):
        for k, v in value.items():
            name = f"{key.split('.')[-1]}: {k}"
            if not isinstance(v, str):
                raise ConfigError(f"{name}: expected one regex, got a {type(v).__name__}")
            try:
                re.compile(v)
            except re.error as e:
                raise ConfigError(f"{name}: bad regex ({e})") from None
    if key in RULES and isinstance(value, list):
        name = key.split(".")[-1]
        for rule in value:
            if not isinstance(rule, (list, tuple)) or len(rule) != 2 or not isinstance(rule[0], str) or rule[1] not in RULES[key]:
                raise ConfigError(f"{name}: {rule!r}: expected [a regex, one of {', '.join(RULES[key])}]")
            try:
                re.compile(rule[0])
            except re.error as e:
                raise ConfigError(f"{name}: {rule[0]}: bad regex ({e})") from None
    if key == "curate_config.PACK_MOST" and isinstance(value, list):
        for rule in value:
            if not isinstance(rule, (list, tuple)) or len(rule) not in (2, 3) or not isinstance(rule[0], str) \
                    or any(isinstance(n, bool) or not isinstance(n, int) or n < 0
                           for n in (rule[1], *(x for own in rule[2:] for x in (own.values() if isinstance(own, dict) else (None,))))):
                raise ConfigError(f"PACK_MOST: {rule!r}: expected [a regex, a number of files], "
                                  "with {category: files} after it for the ones you set yourself")
            if len(rule) == 3 and sum(rule[2].values()) > rule[1]:
                raise ConfigError(f"PACK_MOST: {rule[0]}: its categories add up to more than {rule[1]}")
            try:
                re.compile(rule[0])
            except re.error as e:
                raise ConfigError(f"PACK_MOST: {rule[0]}: bad regex ({e})") from None
    if isinstance(default, bool):
        ok = isinstance(value, bool)
    elif isinstance(default, (int, float)):
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        if ok:
            value = type(default)(value)
    elif isinstance(default, re.Pattern):
        ok = isinstance(value, re.Pattern)
    elif isinstance(default, (set, frozenset)):
        ok = isinstance(value, (set, frozenset))
        value = type(default)(value) if ok else value
    else:
        ok = isinstance(value, type(default))
    if not ok:
        raise ConfigError(f"{key}: expected a {type(default).__name__} like its default, "
                          f"got a {type(value).__name__}")
    if isinstance(default, dict) and default:
        # each value of the kind of the default's value for that key; a key the default
        # lacks, of the kind all the default's values share (when they share one)
        kinds = {_kind(v) for v in default.values()}
        for k, v in value.items():
            d = default[k] if k in default else (next(iter(default.values())) if len(kinds) == 1 else None)
            if d is not None and _kind(v) != _kind(d):
                raise ConfigError(f"{key}: {k} = {v!r}: expected a {_kind(d)} like its default")
    return value


def _kind(v) -> str:
    """A value's kind for the check above: numbers are one kind (an int and a float both
    pass), as are a list, a tuple and a set."""
    if isinstance(v, bool):
        return "true or false"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, (list, tuple, set, frozenset)):
        return "list"
    if isinstance(v, re.Pattern):
        return "regex"
    return type(v).__name__


# "<module>.<NAME>" -> one line on what the setting does: its _setting()'s last argument
ABOUT: dict[str, str] = {}


def value(key: str, default):
    """Setting key's value: the resolved config's override, else default."""
    if key not in SETTABLE:
        raise KeyError(f"{key} is wrapped as a setting but isn't in settings.SETTABLE")
    v = overrides().get(key, _MISSING)
    return default if v is _MISSING else _coerce(key, v, default)


def for_module(module: str):
    """The _t(name, default, about) a curation module defines its settings with."""
    def _t(name: str, default, about: str):
        key = f"{module}.{name}"
        got = value(key, default)
        ABOUT[key] = about
        return got
    return _t


TUNABLE_MODULES = ("curate_config", "sets")       # the modules that define settings


def about(key: str) -> str:
    """One line on what the setting key ("<module>.<NAME>") does, from its definition."""
    import importlib
    importlib.import_module(f"fourier.packs.{key.split('.', 1)[0]}")
    return ABOUT[key]


def load_all_and_check() -> None:
    """Import the modules that define settings, then fail on any override key that isn't a
    setting."""
    import importlib
    for m in TUNABLE_MODULES:
        importlib.import_module(f"fourier.packs.{m}")
    check_keys()


def effective() -> dict:
    """"<module>.<NAME>" -> the value in use now, for every setting (overrides applied)."""
    import importlib
    return {k: getattr(importlib.import_module(f"fourier.packs.{k.split('.')[0]}"), k.split(".")[1])
            for k in sorted(SETTABLE)}


def tunables_hash() -> str:
    """One hash of every setting's value in use: equal hashes, equal settings."""
    return config_hash(effective())


def check_keys() -> None:
    """Fail on override keys that aren't settings: a typo or a constant."""
    unknown = sorted(set(overrides()) - set(SETTABLE))
    if unknown:
        raise ConfigError(f"not settings: {', '.join(unknown)}")
