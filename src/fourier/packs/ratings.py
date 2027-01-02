"""Your ratings as builds and commands read them, a per-build scorecard, and the tags Live keeps in the master.

- Ratings are worked out from the answer log (answers.py) into <home>/answers/ratings.json, keyed by source path. What
  changes them here adds a line to the log. Nothing in Live rates a sound.
- `scorecard` scores any built master against them: keep rate among rated files, drops a rebuild brought back, keeps a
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
# the scale: 4 is a Keep and 1 a Drop. 3 and 2 only order similar sounds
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


def verdict_named(text) -> str:
    """The stored verdict for a rating as given: 4, 3, 2 and 1 are keep, good, fine and drop."""
    t = str(text or "").strip().lower()
    return next((v for v, n in SCALE.items() if t == str(n)), t)


def rating_label(r) -> str:
    """A stored rating in words: "4 (keep)", "3 (good)", "misfiled"."""
    v = str(r.get("verdict") or "").lower()
    return f"{SCALE[v]} ({v})" if v in SCALE else v


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------
def load_store(path=None):
    """The ratings, or none before the first. A file that can't be read is Unreadable, and so are ratings without the answer log
    they came from. path: a store of its own."""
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
            for sect in ("ratings", "auto_misfiled", "taught", "held", "moved_out", "right"):
                if not isinstance(store.get(sect, {}), dict):
                    raise ValueError(f"its {sect} aren't a list of sounds")
        except (OSError, ValueError, AttributeError) as e:
            raise ratings_unreadable(path, e) from e
    elif path == default_store() and answers.on():
        raise Unreadable(f"{path} isn't there. `fourier review log` works it out from your answers.")
    store.setdefault("ratings", {})
    store.setdefault("auto_misfiled", {})
    # categories renamed or folded since a rating was stored (BELLS / MALLETS -> ACOUSTIC,
    # ...): a Keep or a Misfiled keeps pointing at the same folder under its new name
    from .curate_config import RENAMED_CATEGORIES
    from .rules import renamed_category
    for sect in ("ratings", "auto_misfiled", "taught", "right"):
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
    """{file: every library file with exactly its audio} of the sounds you've rated or said are filed right that have more than one."""
    from .same_sound import copies
    store = load_store(store_path)
    return copies({*store["ratings"], *store.get("taught", {}), *store.get("right", {})})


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
KEEPS_CROWD = 0.25          # share of a category's files that are Keeps before `review score` says so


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
    skip = {REVIEW_DIR}             # the review queue is made anew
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


def _without_mirror_twins(m):
    """Drop a rating on a mirror-folder copy (a top-level folder of copies, curate_config
    MIRROR_ROOT_RE) when the same file name is rated outside the mirrors: the copy isn't
    curated, the original carries the rating."""
    from .curate_config import MIRROR_ROOT_RE
    from ..places import library_rel as rel
    outside = {os.path.basename(k).lower() for k in m if not MIRROR_ROOT_RE.search(rel(k))}
    return {k: v for k, v in m.items()
            if not (MIRROR_ROOT_RE.search(rel(k)) and os.path.basename(k).lower() in outside)}


def keep_pins(store_path=None, picked=None):
    """{source path: category} for every file rated Keep. Curation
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


def clear_ratings(srcs) -> int:
    """Remove the ratings of these sources. Returns how many had one."""
    from .answers import record
    store = latest()
    some = [src for src in srcs if src in store["ratings"] or src in store["taught"]]
    record([("clear", src, {}, None) for src in some])
    return len(some)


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


def teach(heard) -> int:
    """Store what you thought of sounds without choosing any: heard is [(source path, 4 to 1, the
    category you heard it in or None[, notes])]. Builds learn your taste from these where they can
    (stars_by_source) and break ties by them elsewhere (leans). No 4 is kept in and no 1 is left out."""
    from .answers import record
    said: list = []
    for src, stars, category, *notes in heard:
        if stars not in SCALE.values():
            raise ValueError(f"{stars!r}: 4 to 1")
        said.append(("rate", src, {"stars": stars, "category": category, "does": "teach", **({"notes": notes[0]} if notes and notes[0] else {})}, None))
    latest()
    record(said)
    return len(heard)


def _taught(src, t) -> tuple:
    """What only teaches as the answer it is."""
    is_ = {"does": "teach", "stars": t["stars"], "category": t.get("category"), "notes": t.get("notes") or ""}
    return "rate", src, is_, {"taught": {"rated_at": t["rated_at"]}} if t.get("rated_at") else None, t.get("hash")


def _as_said(src, r) -> tuple:
    """A stored rating as the answer it is. A 3 or a 2 teaches there, as it does from the listening apps."""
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


def filed(store_path=None) -> dict:
    """{source path: category} of every sound you said is filed right, with every file that is the same sound: no build
    puts it in another category. It can still leave it out."""
    from .curate_config import CATEGORIES
    if not load_store(store_path).get("right"):
        return {}
    return {src: e["category"] for src, e in _by_sound(store_path)["right"].items() if e["category"] in CATEGORIES}


def _auto_misfiled(store):
    """{source: category} of the automatic misfile detections a human hasn't rated Keep, Drop or
    Misfiled, or said are filed right (a 3 or a 2 says nothing about the folder; one whose
    other category is its own says nothing and is skipped)."""
    R = store["ratings"]
    return {src: a["category"] for src, a in store.get("auto_misfiled", {}).items()
            if (R.get(src) or {}).get("verdict") not in SAYS_WHERE and src not in (store.get("right") or {}) and a.get("category")
            and a.get("other") != a.get("category")}


def auto_misfiled_srcs(store_path=None):
    """The sources misfiled_map holds by an automatic detection, not a rating: they cover their
    own recording and editions only, never their set (identity.Reach file_only)."""
    return set(_auto_misfiled(load_store(store_path)))


# ---------------------------------------------------------------------------
# Giving ratings: `fourier review rate` and `fourier review import`
# ---------------------------------------------------------------------------
VERDICTS = ("keep", "good", "fine", "drop", "misfiled")
SAYS_WHERE = ("keep", "drop", "misfiled")       # those that say whether it belongs in the category: the detector's guess gives way
RATINGS_SAID = "4, 3, 2, 1, keep, good, fine, drop or misfiled"
# what a Drop or Misfiled rating covers beyond its file's recording and editions: "file" (a
# Drop: no other note of its set; a Misfiled: its multisample set) or "set" (the file's set or
# described patch, identity.patch_key: "I don't want this instrument")
SCOPES = ("file", "set")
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


def set_ratings(master_dir, rated, source="cli"):
    """Add ratings to the answer log: rated is [(target, verdict, move_to[, scope[, notes]])] with
    targets from rateable(), or library_ratings.aim() for a sound the master doesn't hold (its
    `out` is None, and a Drop's category too when no build filed it). move_to (misfiled only) is the
    category the file belongs in; scope "set" (drop or misfiled) gives the rating to the file's whole set (SCOPES)."""
    from .answers import record
    stamp = _manifest(master_dir).get("generated") or ""
    R = latest()["ratings"]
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
                           out=os.path.join(t["category"], t["out"]) if t["out"] else None, master="manual",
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
        said.append(_as_said(t["src"], {**R[t["src"]], "notes": ((more[1] if len(more) > 1 else None) or "").strip() or None}))     # (an older note goes on by itself)
    record(said)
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


def only_teach(dry_run=False) -> dict:
    """Turn every stored 4, 3 and 2 into a rating that only teaches (teach), and take the category off
    every Misfiled that named one: nothing is pinned any more, and the build is free to choose. A 1
    still keeps its sound out, and a Misfiled still keeps it out of that category. A file you've taught
    with since keeps that later rating. Returns how many of each."""
    from .answers import record
    store = load_store() if dry_run else latest()
    T, n = store.get("taught", {}), dict(keep=0, good=0, fine=0, moves=0)
    lines: list = []
    for src, r in sorted(store["ratings"].items()):
        if r.pop("target", None):
            lines.append((*_as_said(src, {**r, "notes": r.get("notes") or ""}), r.get("hash")))
            if src in T:                    # (a misfiled is an answer in place of the older ones: what it was taught comes back)
                lines.append(_taught(src, T[src]))
            n["moves"] += 1
        if r.get("verdict") in ("keep", "good", "fine"):
            n[r["verdict"]] += 1
            old = dict(stars=SCALE[r["verdict"]], category=r.get("category"),
                       **{k: r[k] for k in ("rated_at", "notes", "hash") if r.get(k)})
            new = T.get(src) or {}
            lines.append(_taught(src, {**new, **old} if _when(old) >= _when(new) else {**old, **new}))   # (the later word counts)
    if not dry_run:
        record(lines)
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


def hold(sources, note=None, release=False) -> int:
    """Agree to keep these sources while they're picked, or with release no longer. Returns how many changed."""
    from .answers import record
    held = latest()["held"]
    some = [s for s in dict.fromkeys(sources) if (s in held) == release]
    record([("release" if release else "hold", src, {"notes": note} if note else {}, None) for src in some])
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


