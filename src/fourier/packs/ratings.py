"""Your ratings as builds and commands read them, a per-build scorecard, and the tags Live keeps in the master.

- Ratings are worked out from the answer log (answers.py) into <home>/answers/ratings.json, keyed by source path. What
  changes them here adds a line to the log. Nothing in Live rates a sound.
- `scorecard` scores any built master against them: the share of rated files you gave a 4 or a 3, 1s a rebuild brought back, 4s a
  rebuild lost, misfiled still open.
- Live keeps the keywords, colors and hidden tags you give files and folders as XMP sidecars in <folder>/Ableton Folder
  Info/*.xmp (ablFR:items -> filePath + colors + keywords, and hideKeywords: Live's own tags you hid). A folder's own sit in
  its own sidecar, beside ablFR:items (Live 12.4 writes no items there for them); factory packs give a folder an item in
  its parent's sidecar instead. A rebuild replaces the folders and their sidecars, so `live_tags` and `restore_live_tags`
  carry them into the new master, following each file to its new path. Fourier|... keywords, which rated files in Live in
  older versions, stay behind.
"""
from __future__ import annotations

import base64
import glob
import json
import re
import os
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone

TAG_GROUP = "Fourier"
_NS = {"rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
       "ablFR": "https://ns.ableton.com/xmp/fs-resources/1.0/"}
_XMP_NS = "http://ns.adobe.com/xap/1.0/"
# per-item fields Fourier round-trips (hideKeywords: Live's own auto tags the user hid)
_ITEM_FIELDS = {"filePath", "colors", "keywords", "hideKeywords"}
# the sidecar's own ablFR: fields Fourier round-trips (any other leaves the sidecar alone)
_OWN_FIELDS = {"resource", "platform", "items", "colors", "keywords", "hideKeywords"}
# the key _parse_sidecar gives the folder's own tags among its items (no filePath is empty)
OWN = ""
def default_store():
    """The ratings, worked out from the answer log (answers.py)."""
    from . import answers
    return answers.store_path()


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


def _parses(xmp_path):
    try:
        ET.parse(xmp_path)
        return True
    except (ET.ParseError, OSError):
        return False


def _category_named(word):
    """The current category a Move tag names (case-insensitive, renamed ones followed)."""
    from .curate_config import CATEGORIES, RENAMED_CATEGORIES
    w = (word or "").strip().upper()
    w = RENAMED_CATEGORIES.get(w, w)
    return w if w in CATEGORIES else None


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------
def load_store(path=None):
    """The ratings, or none before the first. A file that can't be read is Unreadable, and so are ratings without the answer log
    they came from. path: a store of its own.

    `ratings` has one entry for each sound you rated: its `stars` and the category you rated it in. What they do follows from the
    number alone: a 4 is in and stays, a 3 that's in stays and wins a close call, a 2 never comes in new and leaves when something
    good can replace it, and a 1 is out. `misfiled` has what you called Misfiled: the category, and a `target` where you said where it goes."""
    from . import answers
    from .state import Unreadable, ratings_unreadable
    if path is None:
        answers.there()
    path = path or default_store()
    store: dict = {"version": 1}
    if os.path.exists(path):
        try:
            with open(path) as f:
                store = json.load(f)
            for sect in ("ratings", "misfiled", "auto_misfiled", "taught", "held", "moved_out", "right"):
                if not isinstance(store.get(sect, {}), dict):
                    raise ValueError(f"its {sect} aren't a list of sounds")
        except (OSError, ValueError, AttributeError) as e:
            raise ratings_unreadable(path, e) from e
    elif path == default_store() and answers.on():
        raise Unreadable(f"{path} isn't there. `fourier review log` works it out from your answers.")
    # (a file an older Fourier worked out has words for stars, a category by its old name, or a sound's stars in two places)
    store.pop("barred", None)
    old = {s: store.pop(s, {}) for s in ("ratings", "taught", "misfiled", "auto_misfiled", "right")}
    store.update({s: {} for s in old if s != "taught"})
    for p in {p: None for x in old.values() for p in x}:
        for s, r in answers.today("import", {s: x[p] for s, x in old.items() if p in x}, p).items():
            store[s][p] = r
    return store


def latest() -> dict:
    """The ratings as they are now, for what adds to them. A home that never had any gets its answer log."""
    from . import answers
    if not answers.on():
        answers.there()
        answers.Files()                         # (it stops where there's no library to rate)
        answers.add("kinds", {}, {"right": {}, "names": {}}, by="fourier")
    answers.catch_up()
    return load_store()


def one_sounds(store_path=None) -> dict:
    """{file: every library file with exactly its audio} of the sounds you've rated, hold or said are filed right that have more than one."""
    from .same_sound import copies
    store = load_store(store_path)
    return copies({*store["ratings"], *store["right"], *store.get("held", {})})


def _by_sound(store_path=None, picked=None) -> dict:
    """The store as builds and verify read it: files with exactly the same audio are one sound (same_sound.py)."""
    from .same_sound import one_sound
    return one_sound(load_store(store_path), picked)


def _manifest(master_dir):
    from . import manifests
    return manifests.read(os.path.join(master_dir, "manifest.json"))


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------
FOURS_CROWD = 0.25          # share of a category's files that are 4s before the scorecard says so


def _rated_before(r, stamp):
    """True if this rating was made in an earlier master than `stamp` (a later build had
    the chance to act on it). Uses rated_in; older ratings
    without it fall back to comparing rated_at with the build time."""
    if r.get("rated_in"):
        return r["rated_in"] != stamp
    try:
        built = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        return datetime.fromisoformat(r["rated_at"].replace("Z", "+00:00")) < built
    except (KeyError, ValueError, AttributeError):
        return r.get("master") != stamp


def _waits(r, stamp) -> bool:
    """Whether this 4 was given since this build, on a sound it left out: the next one adds it."""
    return r.get("out", "") is None and not _rated_before(r, stamp)


# what each number does in every build: nothing else about an answer changes it
EFFECT = {4: "it's in, and stays", 3: "it stays if it's in, and wins when two sounds are close",
          2: "it never comes in new, and leaves when something good can replace it", 1: "it's out"}
COUNTS = ("files", "rated", "4", "3", "2", "1", "misfiled", "ones_back", "fours_lost", "misfiled_moved")


def _liked(x):
    """The share of the rated files in these counts that are 4s and 3s."""
    return round((x["4"] + x["3"]) / x["rated"], 3) if x["rated"] else None


def scorecard(master_dir, store_path=None):
    """Score a built master against the ratings store."""
    man = _manifest(master_dir)
    stamp = man.get("generated") or ""
    present = {e["src"]: cat for cat, cd in man.get("categories", {}).items()
               for e in cd.get("entries", [])}
    store = _by_sound(store_path, present)          # (a 4 whose audio is in as another file isn't lost)
    rows = {}

    def row(c):
        return rows.setdefault(c, dict.fromkeys(COUNTS, 0))
    for cat, cd in man.get("categories", {}).items():
        row(cat)["files"] = len(cd.get("entries", []))
    for src, r in store["misfiled"].items():
        if src in present and present[src] != r["category"]:
            row(r["category"])["misfiled_moved"] += 1      # a rebuild re-homed it
        elif src in present:
            x = row(present[src])
            x["rated"] += src not in store["ratings"]
            x["misfiled"] += 1
    held: Counter = Counter()
    for src, r in store["ratings"].items():
        stars, now_cat = r["stars"], present.get(src)
        if now_cat is None:
            if stars == 4 and not _waits(r, stamp):
                row(r["category"] or "no category")["fours_lost"] += 1
            continue
        x = row(now_cat)
        x["rated"] += 1
        x[str(stars)] += 1
        held[now_cat] += stars == 4
        if stars == 1 and _rated_before(r, stamp):
            x["ones_back"] += 1                            # rated 1 earlier, a rebuild still took it
    for c, x in rows.items():
        x["held"] = held[c]
        x["liked"] = _liked(x)
    tot: dict = {k: sum(x[k] for x in rows.values()) for k in COUNTS}
    tot["liked"] = _liked(tot)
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
             f"{'category':12s} {'files':>5s} {'rated':>5s} {'4+3%':>6s} {'Δ4+3':>6s} "
             f"{'1s':>5s} {'back':>4s} {'lost':>4s} {'misf':>4s}"]
    pc = (prev or {}).get("categories", {})
    for cat, x in list(sc["categories"].items()) + [("TOTAL", sc["totals"])]:
        p = pc.get(cat) if cat != "TOTAL" else (prev or {}).get("totals")
        d = ("" if (p is None or x["liked"] is None or p.get("liked") is None)
             else f"{100 * (x['liked'] - p['liked']):+5.0f}")
        if cat != "TOTAL" and not (x["rated"] or x["fours_lost"] or x["misfiled_moved"]):
            continue
        lines.append(f"{cat:12s} {x['files']:5d} {x['rated']:5d} {pct(x['liked']):>6s} {d:>6s} "
                     f"{x['1']:5d} {x['ones_back']:4d} {x['fours_lost']:4d} {x['misfiled']:4d}")
    lines.append("back = rated 1 earlier but still in this build; lost = rated 4 earlier, gone now; "
                 "misf = misfiled still in the same folder")
    lines.append("4+3% shows that your ratings were applied. It isn't how good the build is: only sounds you "
                 "hadn't heard when it chose them can tell you that")
    for cat, x in sc["categories"].items():
        if x["held"] > FOURS_CROWD * x["files"] and x["held"] >= 20:
            lines.append(f"{cat}: {x['held']} of its {x['files']} files are 4s, which every build holds; "
                         f"rating some 3 leaves more room for new sounds")
    return lines


# ---------------------------------------------------------------------------
# What Live keeps in the master, carried from build to build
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
        f'         <xmp:CreatorTool>{escape(creator or "Fourier")}</xmp:CreatorTool>\n'
        f'         <xmp:CreateDate>{now}</xmp:CreateDate>\n'
        f'         <xmp:MetadataDate>{now}</xmp:MetadataDate>\n'
        '      </rdf:Description>\n'
        '   </rdf:RDF>\n'
        '</x:xmpmeta>\n')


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
    back once a build has replaced them, every keyword but Fourier|...: each file's own keywords
    and colors, by its source; each folder's, by its path, both its own (in its own sidecar) and an
    item for it in its parent's; and whole each sidecar Fourier can't rewrite (a field it doesn't
    read, or one it can't parse), with the source of each path it names. tops: only the folders under these (the categories a one-category
    build replaces, and the sets, which every build makes anew). A snapshot of this master
    that a build held and never let go of (hold_live_tags: it stopped) adds what's gone from
    the master since: an entry for a path the master no longer holds with an entry in its
    sidecar (its folder cleared, half written again, or the file gone or now another file's),
    and a folder's own tags where its own sidecar is gone. Where the master still holds them,
    it wins, a tag removed in Live included. log: where to name the snapshots held of other
    masters (kept until they're built)."""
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
    keys = _key_of(man)
    entries = set()                 # (path, sidecar name) of every entry the master's sidecars hold
    pattern = os.path.join(glob.escape(master_dir), "**", "Ableton Folder Info", "*.xmp")
    for x in sorted(glob.glob(pattern, recursive=True)):
        folder = os.path.relpath(os.path.dirname(os.path.dirname(x)), master_dir)
        if kept["tops"] is not None and _top(folder) not in kept["tops"]:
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
            kw = [k for k in it["keywords"] if k.partition("|")[0].strip().lower() != TAG_GROUP.lower()]
            if fp == OWN:
                kept["own"].append([folder, name, kw, it["colors"], creator, hide])
                continue
            rel = os.path.normpath(os.path.join(folder, fp))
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
    the master a one-category build rebuilt in place), in kept's folders. A file's keywords and colors follow its source to its path now, its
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


def pinned(store_path=None, picked=None):
    """{source path: category} for every file rated 4. Curation
    always selects these, in the category they were rated in, or where routing homes them (None) when you said what it isn't and not
    where it goes, or a row of the packs table keeps its folder out of there: that category is only where you heard it. picked: same_sound.one_sound's."""
    from . import packtable
    from ..places import library_rel
    store = _by_sound(store_path, picked)
    pins = {src: None if {r["category"], "all"} & packtable.never(library_rel(src)) else r["category"]
            for src, r in store["ratings"].items() if r["stars"] == 4}
    # a Misfiled that names a category pins the file there (and stays Misfiled where it was rated), unless you rated it 2 or 1
    pins.update({src: r["target"] for src, r in store["misfiled"].items() if r.get("target") and not _low(store, src)})
    return pins


def _low(store, src) -> bool:
    return (store["ratings"].get(src) or {}).get("stars", 4) < 3


def pending_pins(generated, store_path=None, picked=None):
    """The sources rated 4 outside the master (library_ratings) since the build that made it
    (its manifest's `generated`): the next build adds them, and this master owes them nothing."""
    R = _by_sound(store_path, picked)["ratings"]
    return {src for src, r in R.items() if r["stars"] == 4 and _waits(r, generated or "")}


def _last_stars(store_path=None) -> dict:
    """{source path: (its entry, every file with exactly its audio)} of each sound you rated, by the file you gave its last stars on."""
    from .same_sound import copies
    R = load_store(store_path)["ratings"]
    same, last = copies(R), _by_line(R.values())
    sounds = {src: same.get(src, {src}) for src in R}
    return {src: (R[src], files) for src, files in sounds.items() if src == max(files & R.keys(), key=lambda p: (last(R[p]), p))}


def twos(generated, store_path=None) -> set:
    """Every file of the sounds you had rated 2 before this build (its manifest's `generated`)."""
    return {p for r, files in _last_stars(store_path).values() if r["stars"] == 2 and _rated_before(r, generated or "") for p in files}


def fours(store_path=None) -> dict:
    """{source path: every file with exactly its audio} of every sound whose last stars are a 4."""
    return {src: files for src, (r, files) in _last_stars(store_path).items() if r["stars"] == 4}


def answered(master_dir, query) -> list:
    """The sounds a query names, as [{"files", "short", "said"}], said: whether you've answered for it. A sound is named as for
    a rating (library_ratings.lookup), or by the path you answered it under, whose file may be gone. Files with exactly the
    same audio are one sound, whichever you answered."""
    from .library_ratings import Library, lookup
    from .same_sound import copies
    store, q = load_store(), (query or "").strip()
    said = {src for sect in ("ratings", "misfiled", "held", "right") for src in store.get(sect, {})}
    hits = {src for src in said if q in (src, _short_src(src)) or src == os.path.abspath(os.path.expanduser(q))}
    if q and not hits:
        targets = rateable(master_dir)
        with Library(master_dir, targets) as lib:
            found = lookup(lib, q, targets)
            whole = lib.exact or any(q in (t["path"], t["src"], *t["also"]) for t in found)
        hits = {t["src"] for t in found} | ({src for src in said if _norm(q) in _norm(src)} if not whole else set())
    same = copies(said)
    sounds = {tuple(sorted({src, *same.get(src, ())})) for src in hits}
    return [{"files": f, "short": _short_src(min(said & {*f} or f)), "said": bool(said & {*f})} for f in sorted(sounds)]


def in_words(line) -> str:
    """A line of the answer log, as you'd say it."""
    from .answers import today
    act, is_ = line["act"], today(line["act"], line["is"], line["on"].get("path"))
    if act == "import":                         # (all a store held for the sound goes at once)
        held = [*(_rated(is_[k]) for k in ("ratings", "misfiled") if k in is_), "held" if is_.get("held") else ""]
        return f"all that was said before the log ({', '.join(x for x in held if x)})"
    if act == "misfiled":
        return f"the move from {is_['category']} to {is_['target']}" if is_.get("target") else f"the misfiled in {is_['category']}"
    return {"rate": f"the {is_.get('stars')}", "right": "filed right", "pin": f"the {is_.get('stars')}"}.get(act, f"the {act}")


def _rated(e) -> str:
    """A stored rating in words: "4 in KICKS", "moved from KICKS to CLAPS", "misfiled in KICKS"."""
    if e.get("target"):
        return f"moved from {e['category']} to {e['target']}"
    return str(e.get("stars") or "misfiled") + (f" in {e['category']}" if e.get("category") else "")


def standing(files) -> str:
    """What you've said of a sound that counts now, as a build reads it."""
    store, words = _by_sound(), []
    at = lambda sect: next((store[sect][f] for f in files if f in store.get(sect, {})), None)     # noqa: E731
    r, wrong, right, out = (at(sect) for sect in ("ratings", "misfiled", "right", "moved_out"))
    if r:
        words.append(_rated({**r, "category": None} if right else r))
    if wrong:
        words.append(_rated(wrong))
    if right:
        words.append(f"filed right in {right['category']}")
    if shut := [c for c in (out or {}).get("categories", ()) if not (wrong and wrong["category"] == c)]:
        words.append(f"kept out of {', '.join(shut)}")
    return ", ".join([*words, *(["held"] if at("held") else [])]) or "nothing of yours"


def missing_pins(session=None, store_path=None, pins=None) -> list:
    """[(source path, category)] of the sounds a rating gives a place (pinned(), or these) whose source is
    gone: not on disk, or marked missing (missing_files). A build can't place them, so
    it and verify pass over them with a warning (`fourier review rate <name> undo` takes
    the rating back)."""
    pins = pinned(store_path) if pins is None else pins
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


def ones(store_path=None) -> dict:
    """{source path: the category it was rated in} for every file rated 1. Curation leaves them out of every category (a 1 is
    about the sound, not its folder), with every edition and byte copy of them (and of
    those editions), and a rating given with `--set` with its set (curate.reach._rating_reach,
    identity.Reach); a plain 1 never covers its siblings."""
    R = _by_sound(store_path)["ratings"]
    return {src: r.get("category") for src, r in R.items() if r["stars"] == 1}


def stars_by_source(store_path=None) -> dict:
    """{source path: (4 to 1, the category it was rated in or None)} for every sound you rated, by the file its last stars are on: what
    the builds learn from (curate/taste.py)."""
    return {src: (r["stars"], r.get("category")) for src, (r, _files) in _last_stars(store_path).items()}


def rating_scopes(store_path=None):
    """{source path: "set"} for the 1s and Misfileds given for the file's whole set."""
    store = load_store(store_path)
    return {src: "set" for S in (store["ratings"], store["misfiled"]) for src, r in S.items() if r.get("scope") == "set" and r.get("stars", 1) == 1}


def misfiled_map(store_path=None):
    """{source path: category} for every file rated Misfiled, plus automatic
    high-confidence detections the human has not rated. Curation never puts the file
    back in that category; compute_homes re-homes it to its next-best candidate."""
    store = _by_sound(store_path)
    m = {src: r["category"] for src, r in store["misfiled"].items()}
    # the detector's stored guesses apply unless a human rated the file
    m.update({src: c for src, c in _auto_misfiled(store).items() if src not in m})
    return m


def moved_out(store_path=None) -> dict:
    """{source path, and its hash: the categories you said it doesn't belong in}, whatever you said of it elsewhere since.
    It covers the sound itself, whichever copy; misfiled_map's latest rating covers its set too."""
    out: dict = {}
    for src, e in (_by_sound(store_path).get("moved_out") or {}).items():
        for k in {src, e["hash"]} - {None}:
            out.setdefault(k, set()).update(e["categories"])
    return out


def filed(store_path=None) -> dict:
    """{source path: category} of every sound you said is filed right, with every file that is the same sound, and of every one you
    moved there and rated 2: no build puts it in another category. It can still leave it out."""
    from .curate_config import CATEGORIES
    store = load_store(store_path)
    if not store["right"] and not (any(e.get("target") for e in store["misfiled"].values()) and any(r["stars"] < 3 for r in store["ratings"].values())):
        return {}
    store = _by_sound(store_path)
    at = {**{src: e["target"] for src, e in store["misfiled"].items() if e.get("target") and _low(store, src)},
          **{src: e["category"] for src, e in store["right"].items()}}
    return {src: c for src, c in at.items() if c in CATEGORIES}


def filed_bands() -> dict:
    """{source path: band} of every drum loop you filed as full, tops or a fill, with every file that is the same sound."""
    if not any(e.get("band") for e in load_store()["right"].values()):
        return {}
    return {src: e["band"] for src, e in _by_sound()["right"].items() if e.get("band")}


def _auto_misfiled(store):
    """{source: category} of the automatic misfile detections a human hasn't rated 4, 1 or
    Misfiled, or said are filed right (a 3 or a 2 says nothing about the folder; one whose
    other category is its own says nothing and is skipped)."""
    said = {src for src, r in store["ratings"].items() if r["stars"] in (4, 1)} | {*store["misfiled"], *store["right"]}
    return {src: a["category"] for src, a in store["auto_misfiled"].items()
            if src not in said and a.get("category") and a.get("other") != a.get("category")}


def auto_misfiled_srcs(store_path=None):
    """The sources misfiled_map holds by an automatic detection, not a rating: they cover their
    own recording and editions only, never their set (identity.Reach file_only)."""
    return set(_auto_misfiled(load_store(store_path)))


# ---------------------------------------------------------------------------
# Giving ratings: `fourier review rate`
# ---------------------------------------------------------------------------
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
    short}], where path is CATEGORY/family/file.wav, also lists its copies (KITS/)
    and short is its library path."""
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
    return out


def _norm(s):
    """Lowercase, spaces and underscores alike: "Kick 01" finds "Kick_01.wav". Accents match
    however they're stored (macOS keeps some names decomposed)."""
    return re.sub(r"[\s_]+", " ", unicodedata.normalize("NFC", s or "").replace("\\", "/")).strip().lower()


def find_rateable(master_dir, query, targets=None):
    """The master's files a query names, as `fourier why` takes one: an exact source path,
    master path (CATEGORY/family/file.wav, a set copy) or a file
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


def set_ratings(master_dir, rated):
    """Add ratings to the answer log: rated is [(target, "4" to "1" or "misfiled", move_to[, notes])] with targets from rateable(), or
    library_ratings.aim() for a sound the master doesn't hold (its `out` is None, and a 1's category too when no build
    filed it). move_to (misfiled only) is the category the file belongs in."""
    from .answers import record
    stamp = _manifest(master_dir).get("generated") or ""
    store = latest()
    said: list = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for t, rating, move_to, *notes in rated:
        if rating not in ("4", "3", "2", "1", "misfiled"):
            raise ValueError(f"rating {rating!r}: 4 to 1, or misfiled")
        R = store["misfiled" if rating == "misfiled" else "ratings"]
        says = {} if rating == "misfiled" else {"stars": int(rating)}
        tgt = None
        if move_to:
            if rating != "misfiled":
                raise ValueError("it's in the master: a category goes with misfiled")
            tgt = _category_named(move_to)
            if tgt is None:
                raise ValueError(f"no category {move_to!r}")
            if tgt == t["category"]:
                raise ValueError(f"it's in {tgt} already: say where it belongs, or right")
        old = R.get(t["src"]) or {}
        r = R[t["src"]] = dict(says, category=t["category"], family=t.get("family"),
                               out=os.path.join(t["category"], t["out"]) if t["out"] else None, master="manual",
                               rated_at=now, source="cli", via=None, rated_in=stamp)
        if old and all(old.get(k) == v for k, v in says.items()) and not t["out"]:
            # (the same rating again on a file outside the master isn't news: a 4 a build lost
            # stays lost to verify, and a 1 keeps the slot it left)
            r.update({k: old[k] for k in ("rated_in", "out") if k in old and old.get("category") == t["category"]})
            if rating == "1":
                r["category"] = old.get("category")
        is_ = {"category": r["category"], **({"target": tgt} if tgt else {}),
               **({"notes": note} if (note := ((notes[0] if notes else None) or "").strip()) else {})}      # (an older note goes on by itself)
        book = {"ratings": {k: r.get(k) for k in ("family", "out", "master", "source", "via", "rated_in", "rated_at")}}
        said.append(("misfiled", t["src"], is_, book) if rating == "misfiled" else ("rate", t["src"], {**is_, **says}, book))
    record(said)
    return len(rated)


def say_of(src, act, category, note=None, band=None) -> None:
    """Add that a sound is filed right in this category (a drum loop, in this band of it), or that you agreed to keep it (hold)."""
    from .answers import record
    if act == "hold":
        hold([src], note)
        return
    latest()
    record([(act, src, {"category": category, **({"band": band} if band else {}), **({"notes": note} if note else {})}, None)])


def _by_line(entries):
    """What puts these answers in the order you gave them: the line of the answer log, or the time where some have none."""
    return (lambda e: e["n"]) if all(e.get("n") for e in entries) else _when


def _when(r) -> float:
    """When a rating was given (its rated_at), as a time to compare; 0 for one that doesn't say."""
    try:
        t = datetime.fromisoformat(str(r["rated_at"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return 0.0
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()


def leans(store_path=None) -> dict:
    """{source path: 1 for a 3, -1 for a 2}: between picks that are otherwise equal, a build takes the first, and it brings in no
    new one of the second."""
    worth = {3: 1, 2: -1}
    return {src: worth[r["stars"]] for src, r in _by_sound(store_path)["ratings"].items() if r["stars"] in worth}


def agreed(store_path=None) -> set:
    """The sources you agreed to keep without rating them (hold), with every file that is the same sound: a pick among them is as hard to lose as
    one you rated 4 or 3 (curate.notes._held), and says nothing of your taste."""
    return set(_by_sound(store_path)["held"])


def keepers(store_path=None) -> set:
    """The sources that win over a copy of themselves, a set's other note or a newcomer: the ones you rated
    3 (a 4 is pinned), and the ones you agreed to keep, unless you rated those 2."""
    lean = leans(store_path)
    return {s for s, n in lean.items() if n > 0} | {s for s in agreed(store_path) if lean.get(s) != -1}


def hold(sources, note=None) -> int:
    """Agree to keep these sources while they're picked. Returns how many weren't held yet."""
    from .answers import record
    held = latest()["held"]
    some = [s for s in dict.fromkeys(sources) if s not in held]
    record([("hold", src, {"notes": note} if note else {}, None) for src in some])
    return len(some)


def liked_most(store_path=None) -> set:
    """The sources rated 4, whether the build pins that file or another with its audio (pinned)."""
    return set(pinned(store_path)) | {src for src, (n, _c) in stars_by_source(store_path).items() if n == 4}
