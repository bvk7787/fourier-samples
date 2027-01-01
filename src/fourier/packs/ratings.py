"""Human ratings harvested from Ableton Live browser tags, and a per-build scorecard.

Workflow: preview the curated master in Live and tag files with a "Fourier" tag
group -- Fourier|Keep, Fourier|Drop, Fourier|Misfiled -- and optionally color them
with a Collection (Favorites is slot 1, red). Live persists both as XMP sidecars in
<folder>/Ableton Folder Info/*.xmp (ablFR:items -> filePath + colors + keywords, and
hideKeywords: Live's own tags the user hid). A folder's own sit in its own sidecar, beside
ablFR:items (Live 12.4 writes no items there for them); factory packs give a folder an item
in its parent's sidecar instead.
A rebuild replaces the master folder and its sidecars, so:

- `harvest` copies the tags and colors into a durable store (~/.fourier/ratings.json)
  keyed by SOURCE path (resolved through the master's manifest). `fourier build`
  runs it against the live master before every build.
- A tag that's gone never removes a rating: Live or a lost sidecar may have dropped it, and
  the two look alike. `fourier review rate <name> clear` removes one. A color goes when it
  disappears from the master it was harvested from.
- A tag that says what a rating given without Live says already leaves that rating as it is.
- A Favorite (Collection slot 1) on a file with no Fourier tag counts as Keep, and
  the write-back then puts a real Fourier|Keep tag on it. Explicit tags always win;
  un-favoriting later does not remove the Keep.
- `scorecard` scores any built master against the store: keep rate among rated
  files, drops a rebuild brought back, keeps a rebuild lost, misfiled still open.
- `apply_tags` writes stored ratings and colors back into a (rebuilt) master, so they
  show in Live's browser again. It preserves everything else Live stored and never
  rewrites a sidecar holding a field it does not understand.
- `live_tags` and `restore_live_tags` carry the rest of what Live stored (your own keywords
  and colors on files and folders, and whole any sidecar apply_tags leaves alone) from the
  master into the build that replaces it, following each file to its new path.
"""
from __future__ import annotations

import base64
import fcntl
import functools
import glob
import inspect
import json
import re
import os
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone

TAG_GROUP = "Fourier"
PRIORITY = {"drop": 3, "misfiled": 2, "keep": 1}   # conflicting tags: the strongest wins
# the scale: 4 is a Keep and 1 a Drop. 3 and 2 have no Live tag: they only order similar sounds
SCALE = {"keep": 4, "good": 3, "fine": 2, "drop": 1}
_NS = {"rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
       "ablFR": "https://ns.ableton.com/xmp/fs-resources/1.0/"}
_XMP_NS = "http://ns.adobe.com/xap/1.0/"
# per-item fields Fourier round-trips (hideKeywords: Live's own auto tags the user hid)
_ITEM_FIELDS = {"filePath", "colors", "keywords", "hideKeywords"}
# the sidecar's own ablFR: fields Fourier round-trips (any other leaves the sidecar alone)
_OWN_FIELDS = {"resource", "platform", "items", "colors", "keywords", "hideKeywords"}
# the key _parse_sidecar gives the folder's own tags among its items (no filePath is empty)
OWN = ""
# Live Collection slots that imply Keep on a file with no Fourier tag (slot 1 is
# Favorites, red). An explicit Fourier|... tag always wins.
FAVORITE_COLORS = {"1"}

# Live's sidecar names are fixed per sidecar type, not derived from the folder path
# (every factory pack's is c55d131f-...xmp). A user-tagged folder gets this one, so a
# sidecar written into a temp build still works after the build is moved into place.
LIVE_USER_XMP = "dc66a3fa-0fe1-5352-91cf-3ec237e9ee90.xmp"


def default_store():
    """The ratings: worked out from the answer log when this home has one (answers.py)."""
    from ..paths import home_path
    from . import answers
    return answers.store_path() if answers.on() else str(home_path("ratings.json"))


def _logged(store_path=None) -> bool:
    """Whether this store is the one worked out from the answer log, which only a line in the log changes."""
    from . import answers
    return answers.on() and os.path.abspath(store_path or default_store()) == os.path.abspath(answers.store_path())


def default_scorecards():
    from ..paths import home_path
    return str(home_path("scorecards"))


def live_master_dir():
    """The master you preview in Live: $FOURIER_CURATED_DIR, else [output] master (or
    ~/Music/FourierCurated) when it holds a manifest."""
    from ..places import master_dir
    env = os.environ.get("FOURIER_CURATED_DIR")
    if env:
        return os.path.expanduser(env)
    p = master_dir()
    return p if os.path.exists(os.path.join(p, "manifest.json")) else None


# ---------------------------------------------------------------------------
# Sidecar parsing
# ---------------------------------------------------------------------------
def _bag(li, field):
    return [k.text for k in li.findall(f"ablFR:{field}/rdf:Bag/rdf:li", _NS) if k.text]


def _parse_sidecar(xmp_path):
    """({filePath: {"keywords": [...], "colors": [...]}}, CreatorTool, unknown) where
    unknown is True if the sidecar or an item carries an ablFR: field Fourier does not
    round-trip. The folder's own colors and keywords (rdf:Description's own) are items[OWN].
    An entry's "hideKeywords" (Live's own tags the user hid) is there only when it has some."""
    items, unknown = {}, False
    try:
        root = ET.parse(xmp_path).getroot()
    except (ET.ParseError, OSError):
        return items, None, True
    ct = root.find(f".//{{{_XMP_NS}}}CreatorTool")
    for d in root.iter(f"{{{_NS['rdf']}}}Description"):
        if any(c.tag.startswith(f"{{{_NS['ablFR']}}}") and c.tag.split("}")[-1] not in _OWN_FIELDS
               for c in d):
            unknown = True
        own = {"keywords": _bag(d, "keywords"), "colors": _bag(d, "colors")}
        if _bag(d, "hideKeywords"):
            own["hideKeywords"] = _bag(d, "hideKeywords")
        if any(own.values()):
            items[OWN] = own
    for li in root.iter(f"{{{_NS['rdf']}}}li"):
        fp = li.find("ablFR:filePath", _NS)
        if fp is None or not fp.text:
            continue                                   # a keyword/color <li>, not an item
        for child in li:
            if child.tag.split("}")[-1] not in _ITEM_FIELDS:
                unknown = True
        it = items.setdefault(fp.text, {"keywords": [], "colors": []})
        it["keywords"].extend(_bag(li, "keywords"))
        it["colors"].extend(_bag(li, "colors"))
        if _bag(li, "hideKeywords"):
            it.setdefault("hideKeywords", []).extend(_bag(li, "hideKeywords"))
    return items, (ct.text if ct is not None else None), unknown


def read_folder_items(master_dir, unreadable=None, own=None):
    """{path relative to master: {"keywords": [...], "colors": [...]}} for every file
    Live tagged or colored. Folders whose sidecar can't be parsed are added to the
    `unreadable` set (paths relative to the master) so callers don't read them as
    'no tags'. A folder's own tags (in its own sidecar) are never a file's: they go in the
    `own` dict, by the folder's path, when one is given."""
    out = {}
    pattern = os.path.join(glob.escape(master_dir), "**", "Ableton Folder Info", "*.xmp")
    for x in glob.glob(pattern, recursive=True):
        folder = os.path.dirname(os.path.dirname(x))
        items, creator, _ = _parse_sidecar(x)
        if creator is None and not items and unreadable is not None and not _parses(x):
            unreadable.add(os.path.relpath(folder, master_dir))
            continue
        for fp, it in items.items():
            rel = os.path.relpath(os.path.join(folder, fp), master_dir)
            if fp == OWN:
                if own is not None:
                    own[rel] = it
                continue
            o = out.setdefault(rel, {"keywords": [], "colors": []})
            o["keywords"].extend(it["keywords"])
            o["colors"].extend(it["colors"])
    return out


def _parses(xmp_path):
    try:
        ET.parse(xmp_path)
        return True
    except (ET.ParseError, OSError):
        return False


# "Fourier|Move-SNARES": misfiled here AND belongs in SNARES. Stored
# as a Misfiled with a target; curation pins the file in the target category.
MOVE_RE = re.compile(r"^move(?:[-_ ]to)?[-_ ]+([a-z0-9_]+)$", re.I)


def _category_named(word):
    """The current category a Move tag names (case-insensitive, renamed ones followed)."""
    from .curate_config import CATEGORIES, RENAMED_CATEGORIES
    w = (word or "").strip().upper()
    w = RENAMED_CATEGORIES.get(w, w)
    return w if w in CATEGORIES else None


def move_target(keywords):
    """The category a 'Fourier|Move-<CAT>' keyword names, else None."""
    for k in keywords or []:
        g, sep, v = k.partition("|")
        if sep and g.strip().lower() == TAG_GROUP.lower():
            m = MOVE_RE.match(v.strip())
            if m and _category_named(m.group(1)):
                return _category_named(m.group(1))
    return None


def verdict_of(keywords):
    """'keep' / 'drop' / 'misfiled' from Live keywords like 'Fourier|Keep', else None.
    A 'Fourier|Move-<CAT>' tag is a Misfiled (with a target, move_target)."""
    vs = []
    for k in keywords or []:
        g, sep, v = k.partition("|")
        v = v.strip().lower()
        if sep and g.strip().lower() == TAG_GROUP.lower():
            if v in PRIORITY:
                vs.append(v)
            elif MOVE_RE.match(v) and _category_named(MOVE_RE.match(v).group(1)):
                vs.append("misfiled")
    return max(vs, key=PRIORITY.get) if vs else None


def verdict_named(text) -> str:
    """The stored verdict for a rating as given: 4, 3, 2 and 1 are keep, good, fine and drop."""
    t = str(text or "").strip().lower()
    return next((v for v, n in SCALE.items() if t == str(n)), t)


def rating_label(r) -> str:
    """A stored rating in words: "4 (keep)", "3 (good)", "misfiled"."""
    v = str(r.get("verdict") or "").lower()
    return f"{SCALE[v]} ({v})" if v in SCALE else v


def tag_label(r):
    """The Live keyword for a stored rating: Fourier|Keep, ..., Fourier|Move-SNARES. None for a
    3 or a 2, which Live has no tag for."""
    if r.get("verdict") in ("good", "fine"):
        return None
    if r.get("verdict") == "misfiled" and r.get("target"):
        return f"{TAG_GROUP}|Move-{r['target']}"
    return f"{TAG_GROUP}|{r['verdict'].capitalize()}"


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------
def moved_note(text) -> dict:
    """What to leave at a store's old path once the answer log has taken its place. load_store says text. A version from before
    the log stops on it in every command that reads ratings, where it would read a damaged or missing store as none."""
    return {"ratings": {"moved": text}, "taught": ["moved"], "held": ["moved"]}


def load_store(path=None):
    """The ratings, or an empty store before the first. A file that can't be read is Unreadable."""
    from . import answers
    from .state import Unreadable, ratings_unreadable
    path = path or default_store()
    if os.path.exists(path):
        try:
            with open(path) as f:
                store = json.load(f)
            if isinstance(moved := (store.get("ratings") or {}).get("moved"), str):
                raise Unreadable(moved)         # (a note at the old path, once the answer log took its place: it says where)
            for sect in ("ratings", "colors", "auto_misfiled", "taught", "held", "unpinned", "moved_out"):
                if not isinstance(store.get(sect, {}), dict):
                    raise ValueError(f"its {sect} aren't a list of sounds")
        except Unreadable:
            raise
        except (OSError, ValueError, AttributeError) as e:
            raise ratings_unreadable(path, e) from e
    elif _logged(path):
        raise Unreadable(f"{path} isn't there. `fourier review log` works it out from your answers.")
    elif answers.lost(path):
        raise Unreadable(f"your answers, {answers.log_path()}, are gone. Put a copy back with `fourier review log --restore`.")
    else:
        store = {"version": 1}
    store.setdefault("ratings", {})
    store.setdefault("colors", {})
    store.setdefault("auto_misfiled", {})
    # categories renamed or folded since a rating was stored (BELLS / MALLETS -> ACOUSTIC,
    # ...): a Keep or a Misfiled keeps pointing at the same folder under its new name
    from .curate_config import RENAMED_CATEGORIES
    from .rules import renamed_category
    for sect in ("ratings", "colors", "auto_misfiled", "taught"):
        for path, r in store.get(sect, {}).items():
            if not isinstance(r, dict):
                continue
            new = None
            if r.get("category") in RENAMED_CATEGORIES:
                new = renamed_category(r["category"], path, r.get("verdict"))
                r["category"] = new
            for k in ("other", "target"):
                if r.get(k) in RENAMED_CATEGORIES:
                    r[k] = renamed_category(r[k], path, "keep" if k == "target" else None)
            if isinstance(r.get("out"), str):
                head, _, rest = r["out"].partition("/")
                if head in RENAMED_CATEGORIES:
                    r["out"] = f"{new or RENAMED_CATEGORIES[head]}/{rest}"
    return store


def save_store(store, path=None):
    path = path or default_store()
    if _logged(path):
        from .answers import Stop
        raise Stop([f"{path} is worked out from your answers, so nothing else writes it"])
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(store, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


# what a home with an answer log refuses: Live's tags, and following moved files (answers.Files does)
LIVES = {"harvest", "apply_tags", "mark_clear", "rekey_by_hash"}
# the stores whose lock this process holds (store_lock): a function holding it may call another
_HELD: set = set()


def one_sounds(store_path=None) -> dict:
    """{file: every library file with exactly its audio} of the sounds you've rated that have more than one."""
    from .same_sound import copies
    store = load_store(store_path)
    return copies({*store["ratings"], *store.get("taught", {})})


def _by_sound(store_path=None, picked=None) -> dict:
    """The store as builds and verify read it: files with exactly the same audio are one sound (same_sound.py)."""
    from .same_sound import one_sound
    return one_sound(load_store(store_path), picked)


@contextmanager
def store_lock(path=None):
    """Hold the ratings store's lock (flock on <store>.lock) while it's loaded, changed and
    saved, so a rating given while a build harvests isn't lost when the harvest saves. A
    second holder waits; each holds it for one command's change of the store, never a build."""
    path = os.path.abspath(path or default_store())
    if path in _HELD:
        yield
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".lock", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX)
        except OSError:
            pass                    # a file system that can't lock: rate without the guard
        _HELD.add(path)
        try:
            yield
        finally:
            _HELD.discard(path)


def locks_store(fn):
    """fn loads, changes and saves the ratings store (its store_path): it runs holding
    store_lock."""
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def run(*args, **kwargs):
        if _logged(sig.bind(*args, **kwargs).arguments.get("store_path")):
            from . import answers
            if fn.__name__ in LIVES:
                raise answers.Stop([f"{fn.__name__}: ratings no longer come from Live or go back there, and the answer log follows "
                                    f"moved files itself. Rate with the listening app or `fourier review rate`"])
            answers.catch_up()              # (what it changes is what you've said until now)
        with store_lock(sig.bind(*args, **kwargs).arguments.get("store_path")):
            return fn(*args, **kwargs)
    return run


def _manifest(master_dir):
    from . import manifests
    return manifests.read(os.path.join(master_dir, "manifest.json"))


def _colored_when_rated(store, src) -> bool:
    """True for a file rated 3 or 2, or unpinned (only_teach), that the store already held as a Favorite:
    that is the newer word, so an old Favorite doesn't turn it back into a Keep (a Favorite given since
    does)."""
    held = (store["colors"].get(src) or {}).get("colors") or ()
    newer = (store["ratings"].get(src) or {}).get("verdict") in ("good", "fine") or src in (store.get("unpinned") or {})
    return newer and bool(FAVORITE_COLORS & set(held))


# --- the tags an unpin left behind -------------------------------------------------------------------
# only_teach changes the store, but Live still shows the tags it came from: in the master, in its kits
# and in the review queue, and in the next master, which a build carries them into. store["unpinned"]
# says what they said, {source: {"said": ["keep", "misfiled>PERC"], "clear_in": [stamps]}}, apart from the
# ratings so that no later one can lose it. Such a tag is no news in any master until that master has
# been seen without it, or had it taken off (apply_tags): from then on, one there is yours.
CLEAR_KEPT = 12                # the masters and queues remembered as clear, the latest ones


def _says(keyword) -> str | None:
    """What one of Live's keywords says of a file ("keep", "misfiled>PERC"), or None for one that rates
    nothing."""
    v, to = verdict_of([keyword]), move_target([keyword])
    return f"misfiled>{to}" if to else v


def _mark_clear(u, stamp) -> bool:
    """Remember that the master (or queue) `stamp` no longer holds the tags of the unpinned entry u."""
    if not stamp or stamp in u["clear_in"]:
        return False
    u["clear_in"] = [*u["clear_in"], stamp][-CLEAR_KEPT:]
    return True


def _forget_old_tags(store, cands, copies, unreadable) -> set:
    """Takes the tags an unpin already took out of cands ({source: [a copy's rating and its tags]}),
    leaving what the copy's other tags say, and notes the masters and queues that no longer hold them.
    copies: {source: {stamp: {folders with a copy}}}. Returns the sources whose old tag was a Move:
    they're still Misfiled where they were."""
    moves = set()
    for src, u in (store.get("unpinned") or {}).items():
        for stamp, folders in copies.get(src, {}).items():
            if stamp in u["clear_in"]:
                continue
            found = False
            for c in cands.get(src, ()):
                old = [k for k in c["tags"] if _says(k) in u["said"]] if c["hstamp"] == stamp else []
                if not old:
                    continue
                found, left = True, [k for k in c["tags"] if k not in old]
                if c["source"] == "tag":
                    to = move_target(left)
                    c["v"], c["target"] = verdict_of(left), to if to != c["cat"] else None
                if any(">" in str(_says(k)) for k in old):
                    moves.add(src)
            if not found and not folders & unreadable:
                _mark_clear(u, stamp)
    return moves


@locks_store
def mark_clear(stamps, store_path=None) -> None:
    """Note that these masters or review queues (their stamps) hold no tag from before an unpin: new
    ones, or ones Live hasn't been in. The next tag on a sound there counts."""
    store = load_store(store_path)
    if any([_mark_clear(u, stamp) for u in (store.get("unpinned") or {}).values() for stamp in stamps]):
        save_store(store, store_path)


def not_after_going_back() -> None:
    """Stops what would read Live's tags in a home that had the answer log and went back to ratings.json: no tag was
    written while the log counted, so they'd undo the newer ratings."""
    from ..paths import home_path
    from .answers import on
    from .state import Unreadable
    away = sorted(home_path().glob("answers.off-*"))
    if away and not on():
        raise Unreadable(f"you went back from the answer log ({away[-1]}), and this would read Live's older tags over your newer "
                         "ratings. Switch to the log again first. Nothing was changed.")


@locks_store
def harvest(master_dir=None, store_path=None, log=print):
    """Merge the master's Fourier|... tags and Collection colors into the store. A tag adds or
    changes a rating and never removes one."""
    if store_path is None:
        not_after_going_back()
    master_dir = master_dir or live_master_dir()
    if not master_dir or not os.path.exists(os.path.join(master_dir, "manifest.json")):
        log("ratings: no master with a manifest to harvest")
        return {}
    man = _manifest(master_dir)
    stamp = man.get("generated") or ""
    by_out = {}
    for cat, cd in man.get("categories", {}).items():
        for e in cd.get("entries", []):
            by_out[os.path.join(cat, e["out"])] = (cat, e)
    # a rating made on a set copy (KITS/) counts for the curated file it copies
    for sname, sd in (man.get("sets") or {}).items():
        for e in sd.get("entries", []):
            cat, _, out = (e.get("came_from") or "").partition("/")
            if cat and out:
                by_out[os.path.join(sname, e["out"])] = (cat, dict(e, family=out.split("/")[0], out=out))
    # the review queue (<master>/_REVIEW): map its links back to their sources
    from .review import REVIEW_DIR, review_index
    rix = review_index(master_dir) or {}
    qid = rix.get("id")
    for name, it in (rix.get("items") or {}).items():
        by_out[os.path.join(REVIEW_DIR, name)] = (
            it["category"], dict(src=it["src"], family=it.get("family"), out=it["out"]),
            qid, it.get("bucket"))
    unreadable: set = set()
    own: dict = {}
    items = read_folder_items(master_dir, unreadable, own)
    tagged = sorted(f for f, it in own.items() if verdict_of(it["keywords"]))
    if tagged:                      # a rating is a file's: a folder's Fourier| tag is none
        log(f"ratings: {len(tagged)} folder(s) carry a Fourier| tag, which rates nothing (rate "
            f"the files in it): {', '.join(tagged[:3])}")
    store = load_store(store_path)          # (after the sidecars: the store as it is now)
    R, C = store["ratings"], store["colors"]
    # files an older version's library walk found moved since this master was built: a tag
    # on the old file's copy is the moved file's rating
    moved = store.get("moved") or {}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    seen_r, seen_c = set(), set()
    s = dict(added=0, changed=0, untagged=0, unmatched=0, colored=0, from_favorites=0,
             unreadable=0)
    s["unreadable"] = len(unreadable)
    # gather every copy of a source's rating first (master copy + review-queue copy)
    cands = defaultdict(list)
    copies: dict = defaultdict(lambda: defaultdict(set))    # source -> master or queue -> folders with a copy
    for rel, hit in by_out.items():
        copies[_moved_to(moved, hit[1]["src"])][hit[2] if len(hit) > 2 else stamp].add(os.path.dirname(rel))
    for rel, it in items.items():
        v = verdict_of(it["keywords"])
        colors = sorted(set(it["colors"]))
        source = "tag"
        if v is None and not colors:
            continue
        hit = by_out.get(rel)
        if v is None and FAVORITE_COLORS & set(colors) and not (hit and _colored_when_rated(
                store, _moved_to(moved, hit[1]["src"]))):
            v, source = "keep", "favorite"          # a Favorite implies Keep
        if hit is None:
            s["unmatched"] += 1          # tagged file not in this manifest (stray/renamed)
            continue
        tgt = move_target(it["keywords"]) if v == "misfiled" else None
        if tgt and tgt != hit[0]:
            from .library_ratings import check_move
            try:
                check_move(dict(src=hit[1]["src"], category=hit[0]), tgt)
            except ValueError as err:                   # (no build could follow it: it only leaves its category)
                log(f"ratings: {os.path.basename(rel)}: {err}")
                tgt = None
        cands[_moved_to(moved, hit[1]["src"])].append(dict(
            v=v, tags=it["keywords"], colors=colors, source=source, cat=hit[0], e=hit[1],
            target=tgt if tgt != hit[0] else None,
            hstamp=hit[2] if len(hit) > 2 else stamp, via=hit[3] if len(hit) > 3 else None,
            queue=rel.startswith(REVIEW_DIR + os.sep)))
    seen_r |= _forget_old_tags(store, cands, copies, unreadable) & {src for src, r in R.items() if r["verdict"] == "misfiled"}
    for src, cs in cands.items():
        old = R.get(src)
        rated = [c for c in cs if c["v"] is not None]
        if rated:
            # copies disagree (e.g. a stale queue Keep vs a new Drop on the master copy):
            # the copy that differs from the stored verdict is the new action; among those,
            # Drop > Misfiled > Keep, then the review queue (where active rating happens)
            new = [c for c in rated if old is None or c["v"] != old["verdict"]] or rated
            c = max(new, key=lambda c: (PRIORITY[c["v"]], c["queue"]))
            v, cat, e = c["v"], c["cat"], c["e"]
            seen_r.add(src)
            fresh = old is None or old["verdict"] != v or (v == "misfiled" and (
                old.get("target") != c["target"] or old.get("category") != cat))
            if old is None:
                s["added"] += 1
            elif fresh:
                s["changed"] += 1
            if fresh and c["source"] == "favorite":
                s["from_favorites"] += 1
            # (a rating given without Live, which its tag only repeats, stays as it was given)
            if fresh or old.get("master") != MANUAL_STAMP:
                R[src] = dict(verdict=v, category=cat, family=e.get("family"),
                              out=os.path.join(cat, e["out"]), master=c["hstamp"],
                              rated_at=now if fresh else old.get("rated_at", now),
                              source=c["source"] if fresh else old.get("source", "tag"),
                              via=c["via"] if fresh else old.get("via"))
                if v == "misfiled" and c["target"]:
                    R[src]["target"] = c["target"]
                if not fresh and old.get("hash"):
                    R[src]["hash"] = old["hash"]
                if old and old.get("notes"):
                    R[src]["notes"] = old["notes"]
                # the master the verdict was given in (never re-stamped; the scorecard's "back")
                rated_in = ((rix.get("master") or stamp) if c["queue"] else c["hstamp"]) if fresh \
                    else old.get("rated_in")
                if rated_in:
                    R[src]["rated_in"] = rated_in
        colors = sorted({x for c in cs for x in c["colors"]})
        if colors:
            c = cs[0]
            seen_c.add(src)
            _h = (C.get(src) or {}).get("hash")
            C[src] = dict(colors=colors, category=c["cat"], family=c["e"].get("family"),
                          out=os.path.join(c["cat"], c["e"]["out"]), master=c["hstamp"],
                          **({"hash": _h} if _h else {}))
    # harvested from THIS master earlier but gone now. A rating stays, and is only counted: a tag
    # removed in Live and a lost sidecar look alike. A color goes. A folder whose sidecar
    # couldn't be read tells us nothing.
    def _gone(D, seen):
        return [src for src, r in D.items() if r.get("master") in ({stamp, qid} - {None}) and src not in seen
                and not (r.get("master") == qid and REVIEW_DIR in unreadable)
                and os.path.dirname(r.get("out") or "") not in unreadable]
    s["untagged"] = len(_gone(R, seen_r))
    for src in _gone(C, seen_c):
        del C[src]
    s["colored"] = len(C)
    save_store(store, store_path)
    s["total"] = len(R)
    # what the harvest found, leaving out what's zero (without Live it finds nothing to say)
    found = [f"+{s['added']} new" + (f" ({s['from_favorites']} from Favorites)" if s["from_favorites"] else "")
             if s["added"] else "", f"{s['changed']} changed" if s["changed"] else "",
             f"{s['unmatched']} unmatched" if s["unmatched"] else ""]
    found = [x for x in found if x]
    if found or s["colored"]:
        log(f"ratings: {', '.join(found) or 'no changes'}; {s['total']} rated"
            + (f", {s['colored']} colored" if s["colored"] else "")
            + f" in {store_path or default_store()}")
    if s["untagged"]:
        log(f"ratings: {s['untagged']} rated file(s) have lost their tag in Live and keep their rating "
            f"(`fourier review rate <name> clear` removes one)")
    if unreadable:
        log(f"ratings: WARNING {len(unreadable)} sidecar(s) couldn't be read, their ratings were kept "
            f"as stored: {', '.join(sorted(unreadable)[:3])}")
    return s


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------
KEEPS_CROWD = 0.25          # share of a category's files that are Keeps before `review score` says so


def _rated_before(r, stamp):
    """True if this rating was made in an earlier master than `stamp` (a later build had
    the chance to act on it). Uses rated_in, which harvest never re-stamps; older ratings
    without it fall back to comparing rated_at with the build time."""
    if r.get("rated_in"):
        return r["rated_in"] != stamp
    try:
        built = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        return datetime.fromisoformat(r["rated_at"].replace("Z", "+00:00")) < built
    except (KeyError, ValueError, AttributeError):
        return r.get("master") != stamp


def scorecard(master_dir, store_path=None):
    """Score a built master against the ratings store."""
    man = _manifest(master_dir)
    stamp = man.get("generated") or ""
    store = load_store(store_path)
    R = store["ratings"]
    present = {e["src"]: cat for cat, cd in man.get("categories", {}).items()
               for e in cd.get("entries", [])}
    rows = {}

    def row(c):
        return rows.setdefault(c, dict(files=0, rated=0, keep=0, good=0, fine=0, drop=0, misfiled=0,
                                       drops_back=0, keeps_lost=0, misfiled_moved=0))
    for cat, cd in man.get("categories", {}).items():
        row(cat)["files"] = len(cd.get("entries", []))
    for src, r in R.items():
        v, now_cat = r["verdict"], present.get(src)
        if now_cat is None:
            # (a Keep given since this build on a sound it left out isn't lost: the next one adds it)
            if v == "keep" and (r.get("out", "") is not None or _rated_before(r, stamp)):
                row(r["category"])["keeps_lost"] += 1
            continue
        if v == "misfiled" and now_cat != r["category"]:
            row(r["category"])["misfiled_moved"] += 1      # a rebuild re-homed it
            continue
        x = row(now_cat)
        x["rated"] += 1
        x[v] += 1
        if v == "drop" and _rated_before(r, stamp):
            x["drops_back"] += 1                           # dropped earlier, rebuild kept it
    held = Counter(cat for src, cat in present.items() if (R.get(src) or {}).get("verdict") == "keep")
    for src, t in (store.get("taught") or {}).items():         # (these teach and break ties: ratings applied too)
        if src in present and src not in R:
            x = row(present[src])
            x["rated"] += 1
            x[{4: "keep", 3: "good", 2: "fine", 1: "drop"}[t["stars"]]] += 1
    for c, x in rows.items():
        x["held"] = held[c]
        x["keep_rate"] = round((x["keep"] + x["good"]) / x["rated"], 3) if x["rated"] else None
    tot = {k: sum(x[k] for x in rows.values())
           for k in ("files", "rated", "keep", "good", "fine", "drop", "misfiled", "drops_back",
                     "keeps_lost", "misfiled_moved")}
    tot["keep_rate"] = round((tot["keep"] + tot["good"]) / tot["rated"], 3) if tot["rated"] else None
    return dict(master=stamp, master_dir=master_dir, categories=rows, totals=tot,
                scored_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def save_scorecard(sc, scorecards_dir=None):
    """Persist a scorecard (history keyed by master stamp); return the previous one."""
    d = scorecards_dir or default_scorecards()
    os.makedirs(d, exist_ok=True)
    key = "".join(ch if ch.isalnum() else "-" for ch in (sc.get("master") or "unknown"))
    prev = None
    others = sorted(p for p in glob.glob(os.path.join(d, "*.json"))
                    if os.path.basename(p) != key + ".json")
    if others:
        with open(max(others, key=os.path.getmtime)) as f:
            prev = json.load(f)
    with open(os.path.join(d, key + ".json"), "w") as f:
        json.dump(sc, f, indent=1)
    return prev


def format_scorecard(sc, prev=None):
    def pct(v):
        return "  -  " if v is None else f"{100 * v:4.0f}%"
    lines = [f"scorecard  master {sc['master']}",
             f"{'category':12s} {'files':>5s} {'rated':>5s} {'keep%':>6s} {'Δkeep':>6s} "
             f"{'drops':>5s} {'back':>4s} {'lost':>4s} {'misf':>4s}"]
    pc = (prev or {}).get("categories", {})
    for cat, x in list(sc["categories"].items()) + [("TOTAL", sc["totals"])]:
        p = pc.get(cat) if cat != "TOTAL" else (prev or {}).get("totals")
        d = ("" if (p is None or x["keep_rate"] is None or p.get("keep_rate") is None)
             else f"{100 * (x['keep_rate'] - p['keep_rate']):+5.0f}")
        if cat != "TOTAL" and not (x["rated"] or x["keeps_lost"] or x["misfiled_moved"]):
            continue
        lines.append(f"{cat:12s} {x['files']:5d} {x['rated']:5d} {pct(x['keep_rate']):>6s} {d:>6s} "
                     f"{x['drop']:5d} {x['drops_back']:4d} {x['keeps_lost']:4d} {x['misfiled']:4d}")
    lines.append("back = dropped earlier but kept by this build; lost = kept earlier, gone now; "
                 "misf = misfiled still in the same folder")
    if any(x.get("good") or x.get("fine") for x in sc["categories"].values()):
        lines.append("keep% = rated 4 or 3")
    lines.append("keep% shows that your ratings were applied. It isn't how good the build is: only sounds you "
                 "hadn't heard when it chose them can tell you that")
    for cat, x in sc["categories"].items():
        if x["held"] > KEEPS_CROWD * x["files"] and x["held"] >= 20:
            lines.append(f"{cat}: {x['held']} of its {x['files']} files are Keeps, which every build holds; "
                         f"rating some 3 leaves more room for new sounds")
    return lines


# ---------------------------------------------------------------------------
# Write-back: re-apply stored ratings and colors as Live tags after a rebuild
# ---------------------------------------------------------------------------
def _render_xmp(items, creator):
    """Render a Live user sidecar. items: {filePath: {"keywords", "colors"}} (a bare
    list is taken as keywords), each written as Live orders them (colors, keywords,
    hideKeywords); items[OWN], the folder's own, go before ablFR:items, which is left out
    when there are no items, as Live writes a folder's own sidecar."""
    from xml.sax.saxutils import escape

    def bag(field, vals):
        if not vals:
            return ""
        lis = "".join(f"\n                        <rdf:li>{escape(v)}</rdf:li>" for v in vals)
        return (f"\n                  <ablFR:{field}>"
                f"\n                     <rdf:Bag>{lis}"
                "\n                     </rdf:Bag>"
                f"\n                  </ablFR:{field}>")
    def own_bag(field, vals):      # the folder's own, as Live writes them
        if not vals:
            return ""
        lis = "".join(f"\n               <rdf:li>{escape(v)}</rdf:li>" for v in vals)
        return (f"         <ablFR:{field}>\n            <rdf:Bag>{lis}\n            </rdf:Bag>\n"
                f"         </ablFR:{field}>\n")
    lis = []
    for fp in sorted(set(items) - {OWN}):
        it = items[fp]
        if isinstance(it, list):
            it = {"keywords": it, "colors": []}
        if not (it.get("keywords") or it.get("colors") or it.get("hideKeywords")):
            continue
        lis.append(
            '\n               <rdf:li rdf:parseType="Resource">'
            f"\n                  <ablFR:filePath>{escape(fp)}</ablFR:filePath>"
            + bag("colors", it.get("colors")) + bag("keywords", it.get("keywords"))
            + bag("hideKeywords", it.get("hideKeywords")) +
            "\n               </rdf:li>")
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    own = items.get(OWN) or {}
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 6.0.0">\n'
        '   <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '      <rdf:Description rdf:about=""\n'
        '            xmlns:dc="http://purl.org/dc/elements/1.1/"\n'
        '            xmlns:ablFR="https://ns.ableton.com/xmp/fs-resources/1.0/"\n'
        '            xmlns:xmp="http://ns.adobe.com/xap/1.0/">\n'
        '         <dc:format>application/vnd.ableton.folder</dc:format>\n'
        '         <ablFR:resource>folder</ablFR:resource>\n'
        '         <ablFR:platform>mac</ablFR:platform>\n'
        + own_bag("colors", own.get("colors")) + own_bag("keywords", own.get("keywords"))
        + own_bag("hideKeywords", own.get("hideKeywords")) +
        ('         <ablFR:items>\n'
         f'            <rdf:Bag>{"".join(lis)}\n'
         '            </rdf:Bag>\n'
         '         </ablFR:items>\n' if lis else "") +
        f'         <xmp:CreatorTool>{escape(creator or "Fourier ratings write-back")}</xmp:CreatorTool>\n'
        f'         <xmp:CreateDate>{now}</xmp:CreateDate>\n'
        f'         <xmp:MetadataDate>{now}</xmp:MetadataDate>\n'
        '      </rdf:Description>\n'
        '   </rdf:RDF>\n'
        '</x:xmpmeta>\n')


@locks_store
def apply_tags(master_dir, store_path=None, log=print):
    """Write stored ratings (Fourier|Keep etc.) and Collection colors back into a master
    so a rebuilt master shows them in Live's browser again. Only Fourier|... keywords
    and the stored files' colors change; everything else Live stored is preserved, and
    a sidecar with a field Fourier does not understand is left untouched. A 'misfiled'
    rating is not re-applied once a rebuild has moved the file to another category.
    The tags an unpin left behind come off every copy, once in each master."""
    if not master_dir or not os.path.exists(os.path.join(master_dir, "manifest.json")):
        log("ratings: no master to apply tags to")
        return {}
    man = _manifest(master_dir)
    where = {e["src"]: (cat, e) for cat, cd in man.get("categories", {}).items()
             for e in cd.get("entries", [])}
    store = load_store(store_path)
    want = defaultdict(lambda: defaultdict(dict))   # folder -> filename -> {verdict, colors}
    for src, r in store["ratings"].items():
        hit = where.get(src)
        if hit is None:
            continue
        cat, e = hit
        if r["verdict"] == "misfiled" and cat != r.get("category"):
            continue
        fam, fn = os.path.split(e["out"])
        want[os.path.join(master_dir, cat, fam)][fn]["verdict"] = tag_label(r)
    stamp, held = man.get("generated") or "", {}
    for src, places in _copies_of(man, store.get("unpinned") or ()).items():
        u = store["unpinned"][src]
        if stamp not in u["clear_in"]:
            held[src] = places
            for rel in places:
                folder, fn = os.path.split(os.path.join(master_dir, rel))
                want[folder][fn]["old"] = u["said"]
    for src, c in store["colors"].items():
        hit = where.get(src)
        if hit is None:
            continue
        cat, e = hit
        fam, fn = os.path.split(e["out"])
        want[os.path.join(master_dir, cat, fam)][fn]["colors"] = list(c["colors"])
    s = dict(files=0, folders_written=0, folders_skipped=0)
    left = set()                    # the folders whose sidecar Fourier leaves alone
    for folder, files in want.items():
        info = os.path.join(folder, "Ableton Folder Info")
        path = os.path.join(info, LIVE_USER_XMP)
        items, creator, unknown = (_parse_sidecar(path) if os.path.exists(path)
                                   else ({}, None, False))
        if unknown:
            s["folders_skipped"] += 1
            left.add(folder)
            log(f"ratings: left {path} untouched (unrecognized sidecar field)")
            continue
        changed = False
        for fn, w in files.items():
            it = items.setdefault(fn, {"keywords": [], "colors": []})
            new_kw = [k for k in it["keywords"] if _says(k) not in w.get("old", ())]
            if "verdict" in w:
                new_kw = [k for k in it["keywords"]
                          if k.partition("|")[0].strip().lower() != TAG_GROUP.lower()]
                new_kw = new_kw + ([w["verdict"]] if w["verdict"] else [])
            new_col = w.get("colors", it["colors"])
            s["files"] += 1
            if new_kw != it["keywords"] or new_col != it["colors"]:
                it["keywords"], it["colors"] = new_kw, new_col
                changed = True
        if changed:
            os.makedirs(info, exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                f.write(_render_xmp(items, creator))
            os.replace(tmp, path)
            s["folders_written"] += 1
    if held:                        # (read again: Live may keep a tag in a sidecar Fourier didn't write)
        unreadable: set = set()
        shown = read_folder_items(master_dir, unreadable)
        clean = [src for src, places in held.items() if not any(
            os.path.dirname(rel) in unreadable or os.path.join(master_dir, os.path.dirname(rel)) in left
            or any(_says(k) in store["unpinned"][src]["said"] for k in (shown.get(rel) or {}).get("keywords", ())) for rel in places)]
        if any([_mark_clear(store["unpinned"][src], stamp) for src in clean]):
            save_store(store, store_path)
    if s["files"] or s["folders_skipped"]:
        log(f"ratings: applied {s['files']} files to {master_dir} "
            f"({s['folders_written']} sidecars written, {s['folders_skipped']} skipped)")
    return s


def _copies_of(man, srcs) -> dict:
    """{source: [its paths in a master, kits included]} for these sources."""
    out: dict = defaultdict(list)
    came = {}
    for cat, cd in (man.get("categories") or {}).items():
        for e in cd.get("entries", []):
            if e["src"] in srcs:
                out[e["src"]].append(os.path.join(cat, e["out"]))
                came[f"{cat}/{e['out']}"] = e["src"]
    for name, sd in (man.get("sets") or {}).items():
        for e in sd.get("entries", []):
            if e.get("came_from") in came:
                out[came[e["came_from"]]].append(os.path.join(name, e["out"]))
    return out


LIVE_TAGS_HELD = "live-tags-{}.json"  # in the home: a one-category build's snapshot of a master
LIVE_TAGS_KEPT = "live-tags-kept"      # in the home: the sidecars no build could carry, by date


def _key_of(man):
    """{master path: key}: a category's file keyed by its source, a set's copy (KITS/)
    by its set and the source of the file it copies."""
    srcs = {os.path.join(cat, e["out"]): e["src"] for cat, cd in man.get("categories", {}).items()
            for e in cd.get("entries", [])}
    out = {p: "\0" + s for p, s in srcs.items()}
    for sname, sd in (man.get("sets") or {}).items():
        for e in sd.get("entries", []):
            s = srcs.get(os.path.normpath(e.get("came_from") or "."))
            if s:
                out[os.path.join(sname, e["out"])] = f"{sname}\0{s}"
    return out


def _top(rel):
    return rel.split(os.sep, 1)[0]


def live_tags(master_dir, tops=None, log=None):
    """What a master's Live sidecars hold beside the ratings, for restore_live_tags to put
    back once a build has replaced them: each file's own keywords (every one but Fourier|...)
    and colors, by its source; each folder's, by its path, both its own (all its keywords, in
    its own sidecar) and an item for it in its parent's; and whole each sidecar apply_tags
    leaves untouched (a field Fourier doesn't read, or one it can't parse), with the source
    of each path it names. tops: only the folders under these (the categories a one-category
    build replaces, and the sets, which every build makes anew). A snapshot of this master
    that a build held and never let go of (hold_live_tags: it stopped) adds what's gone from
    the master since: an entry for a path the master no longer holds with an entry in its
    sidecar (its folder cleared, half written again, or the file gone or now another file's),
    and a folder's own tags where its own sidecar is gone. Where the master still holds them,
    it wins, a tag removed in Live included. log: where to name the snapshots held of other
    masters (kept until they're built)."""
    from .review import REVIEW_DIR
    kept: dict = {"master": os.path.realpath(master_dir) if master_dir else None,
                  "tops": None, "files": [], "dirs": [], "own": [], "whole": []}
    if not master_dir or not os.path.exists(os.path.join(master_dir, "manifest.json")):
        return kept
    man = _manifest(master_dir)
    held = _held(kept["master"])
    if log:
        _say_others_held(kept["master"], log)
    if tops is not None:
        kept["tops"] = sorted(set(tops) | set(man.get("sets") or {}) | set((held or {}).get("tops") or ()))
    skip = {REVIEW_DIR}             # the review queue is harvested, never kept
    keys = _key_of(man)
    entries = set()                 # (path, sidecar name) of every entry the master's sidecars hold
    pattern = os.path.join(glob.escape(master_dir), "**", "Ableton Folder Info", "*.xmp")
    for x in sorted(glob.glob(pattern, recursive=True)):
        folder = os.path.relpath(os.path.dirname(os.path.dirname(x)), master_dir)
        if _top(folder) in skip or (kept["tops"] is not None and _top(folder) not in kept["tops"]):
            continue
        items, creator, unknown = _parse_sidecar(x)
        name = os.path.basename(x)
        entries |= {(os.path.normpath(os.path.join(folder, fp)), name) for fp in items if fp != OWN}
        if unknown:
            with open(x, "rb") as f:
                data = base64.b64encode(f.read()).decode("ascii")
            rels = {r: keys.get(r) for r in (os.path.normpath(os.path.join(folder, fp))
                                             for fp in items)} if _parses(x) else None
            kept["whole"].append([folder, name, data, rels, "current"])
            continue
        for fp, it in items.items():
            hide = it.get("hideKeywords") or []
            if fp == OWN:           # (no build writes a folder's own Fourier| tags: all kept)
                kept["own"].append([folder, name, it["keywords"], it["colors"], creator, hide])
                continue
            rel = os.path.normpath(os.path.join(folder, fp))
            kw = [k for k in it["keywords"] if k.partition("|")[0].strip().lower() != TAG_GROUP.lower()]
            if not (kw or it["colors"] or hide):
                continue
            if rel in keys:
                kept["files"].append([keys[rel], rel, name, kw, it["colors"], creator, hide])
            elif os.path.isdir(os.path.join(master_dir, rel)):
                kept["dirs"].append([rel, name, kw, it["colors"], creator, hide])
    def gone(rel, name):            # the master no longer holds rel with its sidecar entry
        return (rel, name) not in entries or not os.path.lexists(os.path.join(master_dir, rel))
    held = held or {}               # after what's there now: its colors come first
    kept["files"] += [x for x in held.get("files") or []
                      if gone(x[1], x[2]) or keys.get(x[1]) != x[0]]   # (or its path another file's)
    kept["dirs"] += [x for x in held.get("dirs") or [] if gone(x[0], x[1])]
    sidecar_gone = lambda x: not os.path.exists(os.path.join(master_dir, x[0], "Ableton Folder Info", x[1]))  # noqa: E731
    kept["own"] += [x for x in held.get("own") or [] if sidecar_gone(x)]
    kept["whole"] += [[*x[:4], "held"] for x in held.get("whole") or [] if sidecar_gone(x)]
    return kept


def _say_others_held(master, log):
    """Name the snapshots held of other masters (a master moved after a build stopped)."""
    from ..paths import fourier_home
    for p in sorted(fourier_home().glob(LIVE_TAGS_HELD.format("*"))):
        try:
            other = json.loads(p.read_text()).get("master")
        except (OSError, ValueError, AttributeError):
            other = None
        if other != master:
            log(f"ratings: {p} holds Live's tags of {other or 'another master'}, from a "
                f"one-category build that stopped; it's kept until that master is built")


def _held_path(master):
    import hashlib
    from ..paths import home_path
    return home_path(LIVE_TAGS_HELD.format(hashlib.sha1(str(master).encode()).hexdigest()[:12]))


def hold_live_tags(kept):
    """Keep live_tags' snapshot of a master in the home until let_go_live_tags, so a
    one-category build that stops after it removed its folders doesn't lose their tags: the
    next build of that master uses it."""
    _put_sidecar(str(_held_path(kept["master"])), json.dumps(kept).encode())


def _held(master):
    try:
        with open(_held_path(master)) as f:
            held = json.load(f)
    except (OSError, ValueError):
        return None
    return held if isinstance(held, dict) and held.get("master") == master else None


def let_go_live_tags(master_dir):
    """Drop the snapshot hold_live_tags kept of this master: its tags are in place (a swap
    put in the build they were restored into, or a one-category build restored them), or its
    folders were never removed."""
    try:
        os.remove(_held_path(os.path.realpath(master_dir)))
    except FileNotFoundError:
        pass


def restore_live_tags(kept, master_dir, log=print):
    """Put what live_tags kept back into a master a build wrote (a whole build's <out>.next, or
    the master a one-category build rebuilt in place), before apply_tags writes the ratings,
    in kept's folders. A file's keywords and colors follow its source to its path now, its
    folder or name changed; two files the build made one give it the keywords of both and
    the first one's colors; a file the build left out takes them with it. A folder's go back
    when the build still has the folder. A sidecar kept whole goes back as it was only when
    each path it names holds the same source as before and the folder has no sidecar of its
    own; otherwise it's set aside in <home>/live-tags-kept/<date>, under a name of its own
    that says whether it was the master's or a held snapshot's, and the log names it. A file
    the build put in two places (a kit's hit in two kits) gets them in both."""
    from ..paths import home_path
    tops = kept.get("tops")
    inside = lambda rel: tops is None or _top(rel) in tops     # noqa: E731
    keys = _key_of(_manifest(master_dir))
    where = defaultdict(list)
    for rel, k in keys.items():
        where[k].append(rel)
    aside = None
    for folder, name, data, rels, origin in kept["whole"]:
        path = os.path.join(master_dir, folder, "Ableton Folder Info", name)
        if rels is None:
            why = "Fourier can't read its sidecar"
        else:
            why = ("a path it names holds another file now"
                   if any(keys.get(r) != k for r, k in rels.items()) else
                   "the new build has no such folder"
                   if not os.path.isdir(os.path.join(master_dir, folder)) else
                   "the new build wrote a sidecar there" if os.path.exists(path) else "")
            if not why:
                _put_sidecar(path, base64.b64decode(data))
                continue
            why = "its sidecar holds a field Fourier doesn't read, and " + why
        aside = aside or home_path(LIVE_TAGS_KEPT, datetime.now().strftime("%Y-%m-%d-%H%M%S"))
        stem, n = os.path.join(aside, folder, "Ableton Folder Info", f"{name[:-4]}.{origin}"), 1
        dest = stem + ".xmp"
        while os.path.lexists(dest):            # never over another one set aside
            n += 1
            dest = f"{stem}-{n}.xmp"
        _put_sidecar(dest, base64.b64decode(data))
        log(f"ratings: WARNING Live's tags in {folder} weren't carried into the new build: {why}. "
            f"The old sidecar is kept at {dest}")
    # (folder, sidecar name) -> {file name: [keywords, colors, hidden keywords]}
    want: dict = defaultdict(dict)
    creators = {}

    def add(folder, fn, name, kw, colors, creator, hide=()):
        w = want[(folder or ".", name)].setdefault(fn, [[], [], []])
        w[0] += [k for k in kw if k not in w[0]]
        w[1] = w[1] or colors
        w[2] += [k for k in hide if k not in w[2]]
        creators.setdefault((folder or ".", name), creator)
    for k, _rel, name, *tags in kept["files"]:
        for new in where.get(k, []):
            if inside(new):
                add(*os.path.split(new), name, *tags)
    for rel, name, *tags in kept["dirs"]:
        if inside(rel) and os.path.isdir(os.path.join(master_dir, rel)):
            add(*os.path.split(rel), name, *tags)
    for folder, name, *tags in kept.get("own", []):
        if inside(folder) and os.path.isdir(os.path.join(master_dir, folder)):
            add(folder, OWN, name, *tags)
    for (folder, name), files in want.items():
        path = os.path.join(master_dir, folder, "Ableton Folder Info", name)
        items, creator, unknown = (_parse_sidecar(path) if os.path.exists(path)
                                   else ({}, None, False))
        if unknown:                 # one kept whole just above: left as Live wrote it
            continue
        changed = False
        for fn, (kw, colors, hide) in files.items():
            it = items.setdefault(fn, {"keywords": [], "colors": []})
            add_kw = [k for k in kw if k not in it["keywords"]]
            add_hide = [k for k in hide if k not in it.get("hideKeywords", [])]
            if add_kw or add_hide or (colors and not it["colors"]):
                it["keywords"] += add_kw
                it["colors"] = it["colors"] or colors
                if add_hide:
                    it["hideKeywords"] = it.get("hideKeywords", []) + add_hide
                changed = True
        if changed:
            _put_sidecar(path, _render_xmp(items, creator or creators[(folder, name)]).encode())


def _put_sidecar(path, data: bytes):
    """Write a file whole: a temporary file beside it, renamed over it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _without_mirror_twins(m):
    """Drop a rating on a mirror-folder copy (a top-level folder of copies, curate_config
    MIRROR_ROOT_RE) when the same file name is rated outside the mirrors: the copy isn't
    curated, the original carries the rating (harvest can bring the copy's back from an
    older master's sidecars)."""
    from .curate_config import MIRROR_ROOT_RE
    from ..places import library_rel as rel
    outside = {os.path.basename(k).lower() for k in m if not MIRROR_ROOT_RE.search(rel(k))}
    return {k: v for k, v in m.items()
            if not (MIRROR_ROOT_RE.search(rel(k)) and os.path.basename(k).lower() in outside)}


def keep_pins(store_path=None, picked=None):
    """{source path: category} for every file rated Keep (incl. Favorites). Curation
    always selects these, in the category they were rated in. picked: same_sound.one_sound's."""
    R = _by_sound(store_path, picked)["ratings"]
    pins = {src: r["category"] for src, r in R.items() if r.get("verdict") == "keep"}
    # a Move-<CAT> pins the file in its target (and stays Misfiled where it was rated)
    pins.update({src: r["target"] for src, r in R.items()
                 if r.get("verdict") == "misfiled" and r.get("target")})
    return _without_mirror_twins(pins)


def pending_keeps(generated, store_path=None, picked=None):
    """The sources rated Keep outside the master (library_ratings) since the build that made it
    (its manifest's `generated`): the next build adds them, and this master owes them nothing."""
    R = _by_sound(store_path, picked)["ratings"]
    return {src for src, r in R.items() if r.get("verdict") == "keep" and r.get("out", "") is None
            and generated and r.get("rated_in") == generated}


@locks_store
def rekey_by_hash(session, store_path=None, log=print):
    """Ratings survive a library reorganisation. Every stored
    rating / color / auto-misfile records its source's file hash (Sample.file_hash); one
    whose source path is gone from the library moves to the one existing file with that
    hash (the same file name first). A hash stored before files were hashed in full (of the
    first 8 KB, Sample.quick_hash) moves it only to a file of the same name. A rated file
    whose audio was replaced at its path (its hash is neither of the file's now) takes its
    rating along when exactly one other file holds that audio in full; otherwise the rating
    stays, and the log names the file once, to listen to again. Returns {"hashed", "moved",
    "orphaned", "changed"}."""
    from sqlalchemy import select
    from ..db.models import Sample
    store = load_store(store_path)
    by_path, by_hash, by_quick, quick_of = {}, defaultdict(list), defaultdict(list), {}
    for row in session.execute(select(Sample.path, Sample.file_hash, Sample.quick_hash)).all():
        p, h, q = (*row, None)[:3]
        by_path[p] = h
        quick_of[p] = q
        if h:
            by_hash[h].append(p)
        if q and q != h:
            by_quick[q].append(p)        # (a rating stored before its file was hashed in full)
    s = dict(hashed=0, moved=0, orphaned=0, changed=0)
    replaced = []
    for sect in ("ratings", "colors", "auto_misfiled", "taught", "held", "unpinned"):
        D = store.get(sect, {})
        for src, r in list(D.items()):
            if not isinstance(r, dict):
                continue
            if src in by_path and os.path.exists(src):
                if by_path[src] and r.get("hash") != by_path[src]:
                    if r.get("hash") and r["hash"] != quick_of.get(src):
                        # (a hash that equals its row's quick hash may be of the first 8 KB only)
                        at = [p for p in by_hash.get(r["hash"], ()) if quick_of[p] != r["hash"] and os.path.exists(p)]
                        if len(at) == 1 and at[0] not in D:
                            D[at[0]] = D.pop(src)
                            s["moved"] += 1
                            continue
                    if sect == "ratings" and r.get("hash") and r["hash"] != quick_of.get(src):
                        replaced.append(src)        # other audio at the rated path
                    r["hash"] = by_path[src]
                    s["hashed"] += 1
                continue
            exact = r.get("hash") in by_hash
            cands = [p for p in by_hash.get(r.get("hash")) or by_quick.get(r.get("hash"), [])
                     if p != src and os.path.exists(p)]
            same = [p for p in cands if os.path.basename(p).lower() == os.path.basename(src).lower()]
            # (a hash stored before its file was hashed in full is of its first 8 KB, which
            # another file can share: it follows only a file of the same name)
            pick = same if same or not exact else cands
            if len(pick) == 1 and pick[0] not in D:
                D[pick[0]] = D.pop(src)
                s["moved"] += 1
            elif src not in by_path:
                s["orphaned"] += 1
    save_store(store, store_path)
    s["hashed"] -= len(replaced)
    s["changed"] = len(replaced)
    if s["hashed"] or s["moved"] or s["orphaned"]:
        log(f"ratings: {s['hashed']} hashed, {s['moved']} followed a moved file, "
            f"{s['orphaned']} point at files no longer in the library")
    if replaced:
        log(f"ratings: {len(replaced):,} rated file(s) changed since you rated them (other "
            f"audio, or edited, at the same path). Each rating was kept; listen again, and rate "
            f"again (`fourier review rate`) where it no longer fits:")
        for src in sorted(replaced)[:10]:
            log(f"  {src} ({store['ratings'][src].get('verdict', '?')})")
        if len(replaced) > 10:
            log(f"  ... and {len(replaced) - 10:,} more")
    return s


def _moved_to(moved: dict, src: str) -> str:
    """Where a source an older walk found moved is now (moved: {old: new}), else the source."""
    seen = set()
    while src in moved and src not in seen:
        seen.add(src)
        src = moved[src]
    return src


def _shown_at(master_dir, srcs) -> list:
    """Every path in the master that holds one of these sources: kits and the review queue too."""
    from .review import REVIEW_DIR, review_index
    queue = (review_index(master_dir) or {}).get("items") or {}
    return [rel for places in _copies_of(_manifest(master_dir), srcs).values() for rel in places] + [
        os.path.join(REVIEW_DIR, name) for name, it in queue.items() if it["src"] in srcs]


def rated_in_live(master_dir, src) -> bool:
    """Whether Live still rates this source, by a Fourier tag or as a Favorite on one of its copies: the
    next harvest would store that rating again."""
    from . import answers
    if answers.on():
        return False
    items = read_folder_items(master_dir)
    return any(verdict_of(it["keywords"]) or FAVORITE_COLORS & set(it["colors"])
               for it in (items.get(rel) for rel in _shown_at(master_dir, {src})) if it)


@locks_store
def clear_ratings(master_dir, srcs, store_path=None) -> int:
    """Remove the stored ratings of these sources, and their Fourier|... tags from every copy in the
    master's sidecars (so a harvest doesn't bring them back). Returns how many were stored."""
    store = load_store(store_path)
    if _logged(store_path):
        from .answers import record
        some = [src for src in srcs if src in store["ratings"] or src in store["taught"]]
        record([("clear", src, {}, None) for src in some])
        return len(some)
    n = sum(1 for src in srcs if [x for x in (store["ratings"].pop(src, None), (store.get("taught") or {}).pop(src, None)) if x])
    save_store(store, store_path)
    if master_dir and os.path.exists(os.path.join(master_dir, "manifest.json")):
        untag(master_dir, srcs)
    return n


def untag(master_dir, srcs) -> None:
    """Take the Fourier|... tags off every copy of these sources in the master's sidecars. A new rating
    needs it too: apply_tags writes its tag on the category's file, and an older one on a kit's or the
    review queue's copy would win at the next harvest."""
    by_folder = defaultdict(set)
    for rel in _shown_at(master_dir, srcs):
        folder, fn = os.path.split(os.path.join(master_dir, rel))
        by_folder[folder].add(fn)
    for folder, names in by_folder.items():
        path = os.path.join(folder, "Ableton Folder Info", LIVE_USER_XMP)
        if not os.path.exists(path):
            continue
        items, creator, unknown = _parse_sidecar(path)
        if unknown:
            continue
        changed = False
        for fn in names:
            it = items.get(fn)
            if it is None:
                continue
            kw = [k for k in it["keywords"] if k.partition("|")[0].strip().lower() != TAG_GROUP.lower()]
            if kw != it["keywords"]:
                it["keywords"], changed = kw, True
        if changed:
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                f.write(_render_xmp(items, creator))
            os.replace(tmp, path)


def given(store) -> dict:
    """{source path: rating} of every rating in the store, the ones that only teach included."""
    words = {n: v for v, n in SCALE.items()}
    return {**{src: dict(t, verdict=words[t["stars"]], source="taught") for src, t in (store.get("taught") or {}).items()},
            **store["ratings"]}


def stored_matching(query, store_path=None) -> list:
    """[(source path, rating)] of the stored ratings whose source path (or its library path)
    holds the query, as find_rateable matches the master's files: an exact path, else a
    fragment (case, spaces and underscores aside)."""
    R = given(load_store(store_path))
    q = (query or "").strip()
    if not q:
        return []
    absq = os.path.abspath(os.path.expanduser(q))
    exact = [(src, r) for src, r in R.items() if src in (q, absq)]
    if exact:
        return exact
    nq = _norm(q)
    return [(src, r) for src, r in sorted(R.items())
            if nq in _norm(src) or nq in _norm(_short_src(src))]


def missing_keeps(session=None, store_path=None, pins=None) -> list:
    """[(source path, category)] of the Keep pins (keep_pins(), or these) whose source is
    gone: not on disk, or marked missing (missing_files). A build can't place them, so
    it and verify pass over them with a warning (`fourier review rate <name> clear` removes
    the rating)."""
    pins = keep_pins(store_path) if pins is None else pins
    gone = [(src, c) for src, c in sorted(pins.items()) if not os.path.lexists(src)]
    if session is not None:
        try:
            from sqlalchemy import text
            marked = {p for (p,) in session.execute(text("SELECT path FROM missing_files"))}
        except Exception:
            marked = set()
        have = {src for src, _ in gone}
        gone += [(src, c) for src, c in sorted(pins.items()) if src in marked and src not in have]
    return gone


def drop_set(store_path=None):
    """Source paths rated Drop. Curation leaves them out of every category (a Drop is a
    verdict on the sound, not its folder), with every edition and byte copy of them (and of
    those editions), and a rating given with `--set` with its set (curate.reach._rating_reach,
    identity.Reach); a plain Drop never covers its siblings."""
    return set(drop_categories(store_path))


def drop_categories(store_path=None):
    """{source path: the category it was rated Drop in}."""
    R = _by_sound(store_path)["ratings"]
    return _without_mirror_twins({src: r.get("category") for src, r in R.items() if r.get("verdict") == "drop"})


def levels(store_path=None):
    """{source path: "good" or "fine"} for the sounds rated 3 and 2: they never bring a file in or
    keep it out, they only order similar ones (curate/families.py _stable_pick)."""
    R = _by_sound(store_path)["ratings"]
    return _without_mirror_twins({src: r["verdict"] for src, r in R.items() if r.get("verdict") in ("good", "fine")})


def stars_by_source(store_path=None) -> dict:
    """{source path: (4 to 1, the category it was rated in or None)} for every file rated Keep,
    3, 2 or Drop, and every one you only taught with (teach; a rating of the same file wins): what
    the builds learn from (curate/taste.py)."""
    store = load_store(store_path)
    said = {src: (int(t["stars"]), t.get("category")) for src, t in store.get("taught", {}).items()
            if src not in store["ratings"]}
    said.update({src: (SCALE[r["verdict"]], r.get("category"))
                 for src, r in store["ratings"].items() if r.get("verdict") in SCALE})
    return _without_mirror_twins(said)


@locks_store
def teach(heard, store_path=None) -> int:
    """Store what you thought of sounds without choosing any: heard is [(source path, 4 to 1, the
    category you heard it in or None[, notes])]. Builds learn your taste from these where they can
    (stars_by_source) and break ties by them elsewhere (leans). No 4 is kept in and no 1 is left out."""
    store = load_store(store_path)
    T = store.setdefault("taught", {})
    said: list = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for src, stars, category, *notes in heard:
        if stars not in SCALE.values():
            raise ValueError(f"{stars!r}: 4 to 1")
        said.append(("rate", src, {"stars": stars, "category": category, "does": "teach", **({"notes": notes[0]} if notes and notes[0] else {})}, None))
        # (its hash stays, and its note until another replaces it)
        T[src] = {**{k: v for k, v in (T.get(src) or {}).items() if k in ("hash", "notes")},
                  "stars": stars, "category": category, "rated_at": now,
                  **({"notes": notes[0]} if notes and notes[0] else {})}
    _save(store, store_path, said)
    return len(heard)


def _save(store, store_path, said) -> None:
    """Save a changed store, or where there's an answer log add the answers that changed it: answers.record's said."""
    if _logged(store_path):
        from .answers import record
        record(said)
    else:
        save_store(store, store_path)


def _taught(src, t) -> tuple:
    """What only teaches as the answer it is, for the log."""
    is_ = {"does": "teach", "stars": t["stars"], "category": t.get("category"), "notes": t.get("notes") or ""}
    return "rate", src, is_, {"taught": {"rated_at": t["rated_at"]}} if t.get("rated_at") else None, t.get("hash")


def _as_said(src, r) -> tuple:
    """A stored rating as the answer it is, for the log. A 3 or a 2 teaches there, as it does from the listening apps."""
    is_ = {"category": r["category"], **{k: r[k] for k in ("target", "scope") if r.get(k)}}
    if r.get("notes") is not None:
        is_["notes"] = r["notes"]
    book = {"ratings": {k: r.get(k) for k in ("family", "out", "master", "source", "via", "rated_in", "rated_at")}}
    return ("misfiled", src, is_, book) if r["verdict"] == "misfiled" else ("rate", src, {**is_, "stars": SCALE[r["verdict"]]}, book)


def rating_scopes(store_path=None):
    """{source path: "set"} for the Drop and Misfiled ratings given for the file's whole set
    (`fourier review rate ... --set`, a `scope` column of `set` in `review import`)."""
    R = load_store(store_path)["ratings"]
    return {src: "set" for src, r in R.items() if r.get("scope") == "set" and r.get("verdict") in ("drop", "misfiled")}


def misfiled_map(store_path=None):
    """{source path: category} for every file rated Misfiled, plus automatic
    high-confidence detections the human has not rated. Curation never puts the file
    back in that category; compute_homes re-homes it to its next-best candidate."""
    store = _by_sound(store_path)
    R = store["ratings"]
    m = {**store.get("misfiled", {}), **{src: r["category"] for src, r in R.items() if r.get("verdict") == "misfiled"}}
    # automatic detections (review.auto_misfile) apply unless a human rated the file
    m.update({src: c for src, c in _auto_misfiled(store).items() if src not in m})
    return _without_mirror_twins(m)


def moved_out(store_path=None) -> dict:
    """{source path, and its hash: the categories you said it doesn't belong in}, whatever you said of it elsewhere since.
    It covers the sound itself, whichever copy; misfiled_map's latest rating covers its set too."""
    out: dict = {}
    for src, e in (_by_sound(store_path).get("moved_out") or {}).items():
        for k in {src, e["hash"]} - {None}:
            out.setdefault(k, set()).update(e["categories"])
    return out


def _auto_misfiled(store):
    """{source: category} of the automatic misfile detections a human hasn't rated Keep, Drop or
    Misfiled (a 3 or a 2 says nothing about the folder; one whose
    other category is its own says nothing and is skipped)."""
    R = store["ratings"]
    return {src: a["category"] for src, a in store.get("auto_misfiled", {}).items()
            if (R.get(src) or {}).get("verdict") not in PRIORITY and a.get("category")
            and a.get("other") != a.get("category")}


def auto_misfiled_srcs(store_path=None):
    """The sources misfiled_map holds by an automatic detection, not a rating: they cover their
    own recording and editions only, never their set (identity.Reach file_only)."""
    return set(_auto_misfiled(load_store(store_path)))


# ---------------------------------------------------------------------------
# Ratings without Live: `fourier review rate` and `fourier review import`
# ---------------------------------------------------------------------------
VERDICTS = ("keep", "good", "fine", "drop", "misfiled")
RATINGS_SAID = "4, 3, 2, 1, keep, good, fine, drop or misfiled"
# what a Drop or Misfiled rating covers beyond its file's recording and editions: "file" (a
# Drop: no other note of its set; a Misfiled: its multisample set) or "set" (the file's set or
# described patch, identity.patch_key: "I don't want this instrument")
SCOPES = ("file", "set")
# the `master` stamp of a rating given on the command line or from a CSV file. A harvest replaces
# such a rating only when a tag says something else
MANUAL_STAMP = "manual"


def _short_src(src):
    """A source's path under its library folder, else its last three parts."""
    try:
        from ..places import library_rel
        rel = library_rel(src)
    except Exception:  # noqa: BLE001 (no library configured: the tail of the path)
        rel = src
    return rel if rel != src else "/".join(src.replace("\\", "/").split("/")[-3:])


def rateable(master_dir):
    """Every file in the master a rating can name: [{src, category, family, out, path, also,
    short}], where path is CATEGORY/family/file.wav, also lists its copies (KITS/,
    the review queue's _REVIEW/ links) and short is its library path."""
    man = _manifest(master_dir)
    out, by_path = [], {}
    for cat, cd in man.get("categories", {}).items():
        for e in cd.get("entries", []):
            t = dict(src=e["src"], category=cat, family=e.get("family"), out=e["out"],
                     path=f"{cat}/{e['out']}", also=[], short=_short_src(e["src"]))
            out.append(t)
            by_path[t["path"]] = t
    for sname, sd in (man.get("sets") or {}).items():
        for e in sd.get("entries", []):
            t = by_path.get(e.get("came_from") or "")
            if t:
                t["also"].append(f"{sname}/{e['out']}")
    from .review import REVIEW_DIR, review_index
    for name, it in ((review_index(master_dir) or {}).get("items") or {}).items():
        t = by_path.get(f"{it.get('category')}/{it.get('out')}")
        if t:
            t["also"].append(f"{REVIEW_DIR}/{name}")
    return out


def _norm(s):
    """Lowercase, spaces and underscores alike: "Kick 01" finds "Kick_01.wav". Accents match
    however they're stored (macOS keeps some names decomposed)."""
    return re.sub(r"[\s_]+", " ", unicodedata.normalize("NFC", s or "").replace("\\", "/")).strip().lower()


def find_rateable(master_dir, query, targets=None):
    """The master's files a query names, as `fourier why` takes one: an exact source path,
    master path (CATEGORY/family/file.wav, a set copy or a review-queue link) or a file
    inside the master; else every file whose master path or library path holds the query
    as a fragment (case, spaces and underscores aside)."""
    ts = rateable(master_dir) if targets is None else targets
    q = (query or "").strip()
    if not q:
        return []
    md = os.path.abspath(master_dir)
    absq = os.path.abspath(os.path.expanduser(q))
    inside = os.path.relpath(absq, md).replace(os.sep, "/") if absq.startswith(md + os.sep) else None
    names = {q.replace("\\", "/"), inside} - {None}
    exact = [t for t in ts if q == t["src"] or absq == t["src"]
             or names & {t["path"], *t["also"]}]
    if exact:
        return exact
    nq = _norm(q)
    return [t for t in ts if nq in _norm(t["path"]) or nq in _norm(t["short"])
            or any(nq in _norm(a) for a in t["also"])]


@locks_store
def set_ratings(master_dir, rated, store_path=None, source="cli"):
    """Store ratings given without Live: rated is [(target, verdict, move_to[, scope[, notes]])] with
    targets from rateable(), or library_ratings.aim() for a sound the master doesn't hold (its
    `out` is None, and a Drop's category too when no build filed it). Each is stored as a
    harvested tag would be (keyed by source path, with its category, family and master path), so
    builds, `review score`, `queue` and `misfiles` read it the same way; its `master` is
    MANUAL_STAMP, so a harvest leaves it be until a tag says otherwise. move_to (misfiled only) is the category the file belongs in; scope "set" (drop
    or misfiled) gives the rating to the file's whole set (SCOPES)."""
    stamp = _manifest(master_dir).get("generated") or ""
    store = load_store(store_path)
    R = store["ratings"]
    said: list = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for t, verdict, move_to, *more in rated:
        v = verdict_named(verdict)
        if v not in VERDICTS:
            raise ValueError(f"rating {verdict!r}: one of {RATINGS_SAID}")
        scope = ((more[0] if more else None) or "").strip().lower() or None
        if scope not in (None, *SCOPES):
            raise ValueError(f"scope {scope!r}: one of {', '.join(SCOPES)}")
        if scope == "set" and v not in ("drop", "misfiled"):
            raise ValueError(f"a {v.capitalize()} is for one file: --set goes with drop or misfiled")
        tgt = None
        if move_to:
            if v != "misfiled":
                raise ValueError(f"a category to move to goes with misfiled, not {v}")
            tgt = _category_named(move_to)
            if tgt is None:
                raise ValueError(f"no category {move_to!r}")
        old = R.get(t["src"]) or {}
        R[t["src"]] = dict(verdict=v, category=t["category"], family=t.get("family"),
                           out=os.path.join(t["category"], t["out"]) if t["out"] else None, master=MANUAL_STAMP,
                           rated_at=now, source=source, via=None, rated_in=stamp)
        if old.get("verdict") == v and not t["out"]:
            # (the same rating again on a file outside the master isn't news: a Keep a build lost
            # stays lost to verify, and a Drop keeps the slot it left)
            R[t["src"]].update({k: old[k] for k in ("rated_in", "out") if k in old and old.get("category") == t["category"]})
            if v == "drop":
                R[t["src"]]["category"] = old.get("category")
        if tgt and tgt != t["category"]:
            R[t["src"]]["target"] = tgt
        if scope == "set":
            R[t["src"]]["scope"] = "set"
        if old.get("hash"):
            R[t["src"]]["hash"] = old["hash"]
        notes = ((more[1] if len(more) > 1 else None) or "").strip() or old.get("notes")
        if notes:
            R[t["src"]]["notes"] = notes
        said.append(_as_said(t["src"], {**R[t["src"]], "notes": ((more[1] if len(more) > 1 else None) or "").strip() or None}))     # (an older note goes on by itself)
    _save(store, store_path, said)
    return len(rated)


CSV_NAME = ("path", "name", "file")
CSV_RATING = ("rating", "verdict")
CSV_CATEGORY = ("category", "to", "move_to")
CSV_SCOPE = ("scope",)
CSV_NOTES = ("notes", "note")


def _csv_text(csv_path) -> str:
    """A CSV file's text: UTF-8, a byte order mark dropped. Line endings are left to the csv
    module. Anything else is a ValueError of one line."""
    data = open(csv_path, "rb").read()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"{csv_path} isn't UTF-8: save it as CSV UTF-8") from None


def _when(r) -> float:
    """When a rating was given (its rated_at), as a time to compare; 0 for one that doesn't say."""
    try:
        t = datetime.fromisoformat(str(r["rated_at"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return 0.0
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()


@locks_store
def only_teach(store_path=None, dry_run=False) -> dict:
    """Turn every stored 4, 3 and 2 into a rating that only teaches (teach), and take the category off
    every Misfiled that named one: nothing is pinned any more, and the build is free to choose. A 1
    still keeps its sound out, and a Misfiled still keeps it out of that category. A tag Live still
    shows doesn't bring the old rating back (harvest). A file you've taught with since keeps that later
    rating. Returns how many of each."""
    store = load_store(store_path)
    R, T, n = store["ratings"], store.setdefault("taught", {}), dict(keep=0, good=0, fine=0, moves=0)
    U = store.setdefault("unpinned", {})
    lines: list = []

    def unpinned(src, r, says):
        """Its tag, wherever Live still shows it, is old from here on (_forget_old_tags)."""
        said = (U.get(src) or {}).get("said") or []
        U[src] = dict(said=sorted({*said, says}), clear_in=[], **({"hash": r["hash"]} if r.get("hash") else {}))
    for src, r in sorted(R.items()):
        if r.get("target"):
            unpinned(src, r, f"misfiled>{r.pop('target')}")
            lines.append((*_as_said(src, {**r, "notes": r.get("notes") or ""}), r.get("hash")))
            if src in T:                    # (a misfiled is an answer in place of the older ones: what it was taught comes back)
                lines.append(_taught(src, T[src]))
            n["moves"] += 1
        if r.get("verdict") in ("keep", "good", "fine"):
            n[r["verdict"]] += 1
            old = dict(stars=SCALE[r["verdict"]], category=r.get("category"),
                       **{k: r[k] for k in ("rated_at", "notes", "hash") if r.get(k)})
            new = T.get(src) or {}
            T[src] = {**new, **old} if _when(old) >= _when(new) else {**old, **new}   # (the later word counts)
            unpinned(src, r, r["verdict"])
            lines.append(_taught(src, T[src]))
            del R[src]
    if not dry_run:
        _save(store, store_path, lines)
    return n


def leans(store_path=None) -> dict:
    """{source path: 1 for a 4 or a 3, -1 for a 2 or a 1} of the ratings that only teach: between picks
    that are otherwise equal, a build takes the first and passes over the second."""
    store = _by_sound(store_path)
    return _without_mirror_twins({src: 1 if t["stars"] >= 3 else -1 for src, t in store.get("taught", {}).items()
                                  if src not in store["ratings"]})


def liked_sources(store_path=None) -> set:
    """The sources you rated 4 or 3 yourself, whichever kind of rating (leans, levels)."""
    return {s for s, n in leans(store_path).items() if n > 0} | {s for s, n in levels(store_path).items() if n == "good"}


def agreed(store_path=None) -> set:
    """The sources you agreed to keep without rating them (hold): a pick among them is as hard to lose as
    one you rated 4 or 3 (curate.notes._held), and says nothing of your taste."""
    return set(_without_mirror_twins(load_store(store_path).get("held") or {}))


def keepers(store_path=None) -> set:
    """The sources that win over a copy of themselves, a set's other note or a newcomer: the ones you rated 4 or
    3, and the ones you agreed to keep, unless you rated those 2 or 1."""
    low = {s for s, n in leans(store_path).items() if n < 0} | {s for s, n in levels(store_path).items() if n == "fine"}
    return liked_sources(store_path) | (agreed(store_path) - low)


@locks_store
def hold(sources, note=None, store_path=None, release=False) -> int:
    """Agree to keep these sources while they're picked, or with release no longer. Returns how many changed."""
    store = load_store(store_path)
    H = store.setdefault("held", {})
    some = [s for s in dict.fromkeys(sources) if (s in H) == release]
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for src in some:
        if release:
            del H[src]
        else:
            H[src] = {"since": now, **({"notes": note} if note else {})}
    _save(store, store_path, [("release" if release else "hold", src, {"notes": note} if note else {}, None) for src in some])
    return len(some)


def liked_most(store_path=None) -> set:
    """The sources rated 4, whether that pins them (keep_pins) or only teaches."""
    return set(keep_pins(store_path)) | {src for src, (n, _c) in stars_by_source(store_path).items() if n == 4}


def read_ratings_csv(csv_path, master_dir, teaching=False):
    """Rows of a ratings CSV matched to the master's files, else to the library's
    (library_ratings.Library): (rated, skipped) where rated is
    [(target, verdict, move_to, scope, notes)] and skipped [(line, value, why)]. Columns (a header
    row, any order, case aside): `path` or `name` (what `review rate` takes), `rating` (4 to 1,
    their names, or misfiled), optional `notes`, an optional `category` (misfiled: the category it belongs in; keep, for a
    file outside the master: the one to keep it in) and an
    optional `scope` (drop or misfiled: `set` for the file's whole set, else `file`).
    Saved as UTF-8 (with or without a BOM), with any line endings.
    Rows that rate one file twice alike count once; rows that rate it differently are a
    ValueError naming their lines, and nothing is rated. teaching (teach): 4 to 1 only, and
    `category` is the one the sound was heard in."""
    import csv
    import io
    with io.StringIO(_csv_text(csv_path), newline="") as f:
        reader = csv.DictReader(f)
        cols = {(c or "").strip().lower(): c for c in (reader.fieldnames or [])}
        name_col = next((cols[c] for c in CSV_NAME if c in cols), None)
        rating_col = next((cols[c] for c in CSV_RATING if c in cols), None)
        cat_col = next((cols[c] for c in CSV_CATEGORY if c in cols), None)
        scope_col = next((cols[c] for c in CSV_SCOPE if c in cols), None)
        notes_col = next((cols[c] for c in CSV_NOTES if c in cols), None)
        if not name_col or not rating_col:
            raise ValueError(f"{csv_path}: needs a header row with a path (or name) column and a "
                             f"rating column; found {reader.fieldnames}")
        rows = []
        for r in reader:
            rows.append((reader.line_num, r))
    from .library_ratings import Library, lookup
    targets = rateable(master_dir)
    with Library(master_dir, targets) as lib:
        return _match_rows(csv_path, rows, name_col, rating_col, cat_col, scope_col,
                           lambda q: lookup(lib, q, targets), notes_col, teaching)


def _match_rows(csv_path, rows, name_col, rating_col, cat_col, scope_col, find, notes_col=None, teaching=False):
    """read_ratings_csv's rows, each matched by find(query)."""
    from .library_ratings import aim
    rated, skipped, seen = [], [], {}
    lines: dict = {}                  # the lines that rated each file, and what they said
    for line, r in rows:
        q = (r.get(name_col) or "").strip()
        v = verdict_named(r.get(rating_col))
        to = (r.get(cat_col) or "").strip() if cat_col else ""
        scope = (r.get(scope_col) or "").strip().lower() if scope_col else ""
        if not q and not v:
            continue
        if v not in VERDICTS:
            skipped.append((line, q, f"rating {v or '(empty)'!r}: one of {RATINGS_SAID}"))
            continue
        if teaching and (v == "misfiled" or scope):
            skipped.append((line, q, "teaching takes 4 to 1, for one file"))
            continue
        if to and v not in ("keep", "misfiled") and not teaching:
            skipped.append((line, q, f"a category goes with misfiled, not {v}"))
            continue
        if to and _category_named(to) is None:
            skipped.append((line, q, f"no category {to!r}"))
            continue
        if scope and scope not in SCOPES:
            skipped.append((line, q, f"scope {scope!r}: one of {', '.join(SCOPES)}"))
            continue
        if scope == "set" and v not in ("drop", "misfiled"):
            skipped.append((line, q, f"scope set goes with drop or misfiled, not {v}"))
            continue
        hits = find(q)
        if not hits:
            skipped.append((line, q, "no file in the master or the scanned library matches"))
            continue
        if len(hits) > 1:
            skipped.append((line, q, f"matches {len(hits)} files ({', '.join(h['path'] for h in hits[:3])}"
                                     f"{', ...' if len(hits) > 3 else ''}); give its path"))
            continue
        if to and v == "keep" and not hits[0].get("library") and not teaching:
            skipped.append((line, q, "a category goes with misfiled, not keep: the master holds it"))
            continue
        try:
            hit, to = (hits[0], to or None) if teaching else aim(hits[0], v, to or None)
        except ValueError as e:
            skipped.append((line, q, str(e)))
            continue
        key = hit["src"] if hit.get("library") else (hit["src"], hit["category"])
        named = hit["category"] if hit.get("library") and v == "keep" else _category_named(to) if to else None
        said = (v, named, scope or "file")
        lines.setdefault(key, []).append((line, said, hit["path"]))
        if key not in seen:                   # the same rating again counts once
            seen[key] = len(rated)
            rated.append((hit, v, to or None, scope or None, (r.get(notes_col) or "").strip() if notes_col else None))
    clash = [ls for ls in lines.values() if len({said for _l, said, _p in ls}) > 1]
    if clash:
        def what(said):
            v, to, scope = said
            return v + (f" to {to}" if to else "") + (" (set)" if scope == "set" else "")
        raise ValueError(f"{csv_path}: rows rate the same file differently, so nothing was "
                         f"rated; keep one row for each and import again:\n" + "\n".join(
                             f"  {ls[0][2]}: " + ", ".join(f"line {ln} {what(said)}"
                                                           for ln, said, _p in ls)
                             for ls in clash))
    return rated, skipped


def writes_sidecars(*masters) -> bool:
    """Whether a build writes the stored ratings back into its master as Live sidecars
    (apply_tags): when Live is one of the build's providers (its tags are in the database, or
    fourier.toml names it), or one of these masters already holds sidecars (someone rates it
    in Live's browser). Without Live a master gets none, and neither does one with an answer log."""
    from . import answers
    if answers.on():
        return False
    try:
        from ..db.session import db_exists, session_scope
        from ..metadata.providers import live
        if db_exists():
            with session_scope() as s:
                if live(s):
                    return True
    except Exception:  # noqa: BLE001 (no database or providers here: the masters decide)
        pass
    return any(m and os.path.isdir(m) and uses_live(m) for m in masters)


def uses_live(master_dir):
    """True when the master holds Live sidecars (someone rates it in Live's browser)."""
    from . import answers
    if answers.on():                    # (nobody rates in Live once the answer log is there)
        return False
    pattern = os.path.join(glob.escape(master_dir), "**", "Ableton Folder Info", "*.xmp")
    return next(iter(glob.iglob(pattern, recursive=True)), None) is not None
