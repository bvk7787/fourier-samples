"""Why each sound came, left or moved between two finished builds, and whether it had to.

A sound stays from build to build unless changing it has a clear benefit: you rated, held or
decided it; it was misfiled, broken, gone or a copy; what comes in fills a real gap; or it beats
the sound it replaces by BETTER_MARGIN where the score is proven (SCORED). A sound that left
without one is a side effect: "put back" names it and what sits in its place. The same goes for a folder's
name. `fourier diff --record` prints it, and fails when a category has more than MAX_BACK to put back.

Only rules, from what the builds and your ratings store recorded: the manifests, the new build's why
log, the ratings with their dates, a list of your decisions, and CLAP for how alike two sounds are.
It reads finished builds and changes nothing.
"""
from __future__ import annotations

import csv
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np

from ..places import library_rel
from . import why_log
from .builddiff import MATCH_SHARE, _entries_by_src, _families, _library_moves

# A newcomer fills a gap when it is farther from every pick of the last build than this share of those
# picks are from each other (the category's own measure). Over past builds 0 to 3 newcomers a category did.
GAP_SHARE = 0.95
# Where a pick's score has been tested on ratings it hadn't seen, a better one must beat it by this much: of
# pairs of loops this far apart, the higher was rated better or the same in 94%.
SCORED, BETTER_MARGIN = {"DRUMLOOPS"}, 0.3
MAX_BACK = 5            # the most a category may have to put back before a build fails
COPIES = {"copy", "twins", "cross_copy"}
BROKEN = {"mostly_silent", "hygiene", "too_quiet", "soft_layers", "chain_gated", "ir_preview"}
FIELDS = ["change", "category", "path", "reason", "evidence", "other"]
DECIDED = ("in", "out", "rename", "larger", "smaller")


def read_decisions(path) -> dict:
    """{(what, category, library path or folder name): (date, why)} from a tab-separated file of what you decided:
    date, what (in, out, rename, larger or smaller), category, path or folder (empty for a size), why, one a line."""
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for n, row in enumerate(csv.reader(f, delimiter="\t"), 1):
            if not row or row[0].startswith("#"):
                continue
            if len(row) != 5 or not re.fullmatch(r"\d{4}-\d\d-\d\d", row[0]) or row[1] not in DECIDED:
                raise ValueError(f"{path}:{n}: expected a date (2026-01-31), one of {', '.join(DECIDED)}, a category, "
                                 "a path or folder, and why, tab-separated")
            out[(row[1], row[2], row[3])] = (row[0], row[4])
    return out


class Said:
    """What you had said of a sound when a build was made: your ratings store, your held picks and your
    decisions. made: the build's time; what you rated or held after it is no reason for what it did."""

    def __init__(self, store: dict, decisions: dict | None = None, made: str | None = None):
        early = lambda v, key: not made or not v.get(key) or _time(v[key]) <= _time(made)     # noqa: E731
        self.ratings, self.taught, self.held, self.filed = (
            {s: v for s, v in (store.get(k) or {}).items() if early(v, key)}
            for k, key in (("ratings", "rated_at"), ("taught", "rated_at"), ("held", "since"), ("right", "rated_at")))
        self.decisions = decisions or {}
        self.where_old = dict[str, list[str]]()        # the categories the old build had it in (record)

    def stars(self, src):
        """(4 to 1, the category or None, the day), or None for one you haven't rated 1 to 4."""
        from .ratings import SCALE
        r = self.ratings.get(src) or {}
        if r.get("verdict") in SCALE:
            return SCALE[r["verdict"]], r.get("category"), (r.get("rated_at") or "")[:10]
        t = self.taught.get(src) or {}
        return (int(t["stars"]), t.get("category"), (t.get("rated_at") or "")[:10]) if t.get("stars") else None

    def decision(self, what, category, path=""):
        got = self.decisions.get((what, category, path))
        return f"{got[1]} ({got[0]})" if got else None

    def why_in(self, category, src):
        if said := self.decision("in", category, library_rel(src)):
            return "decided", said
        r = self.ratings.get(src) or {}
        if r.get("verdict") == "misfiled" and r.get("target") == category:
            return "misfiled", f"you moved it here from {r.get('category')} ({(r.get('rated_at') or '')[:10]})"
        if (f := self.filed.get(src)) and f["category"] == category not in self.where_old.get(src, [category]):
            return "filed right", f"you said it's filed right here ({f['rated_at'][:10]})"
        got = self.stars(src)
        if got and got[0] >= 3 and got[1] in (category, None):
            return "liked", f"you rated it {got[0]} ({got[2]})"
        if src in self.held and not (got and got[0] <= 2):
            h = self.held[src]
            return "held", f"on a list you hold ({(h.get('since') or '')[:10]}{', ' + h['notes'] if h.get('notes') else ''})"
        return None

    def why_out(self, category, src, left, kept, where_old, where_new):
        """A cause of its own, or None. left: the why log's (reason, detail), or None; kept: the sound the detail names, or None."""
        if said := self.decision("out", category, library_rel(src)):
            return "decided", said
        r, why, got = self.ratings.get(src) or {}, left[0] if left else None, self.stars(src)
        if r.get("verdict") == "misfiled" and r.get("category") == category:
            return "misfiled", f"you called it the wrong kind here ({(r.get('rated_at') or '')[:10]})" + (f", for {r['target']}" if r.get("target") else "")
        if (f := self.filed.get(src)) and f["category"] != category:
            return "filed right", f"you said it's filed right in {f['category']} ({f['rated_at'][:10]})"
        if src in where_new and why != "rated_misfiled":
            # (it's still in the build, so only a fix of where it belongs is a reason to move it)
            return ("duplicate", f"{where_new[src]} had it too") if why == "dup_source" and where_new[src] in self.where_old.get(src, ()) else None
        if got and got[0] <= 2:
            return "disliked", f"you rated it {got[0]} ({got[2]})"
        if why in ("never_pick", "rated_drop"):
            return "disliked", ("a copy of one you rated 1" if why == "rated_drop" else "on your list of files not to pick (NEVER_PICK)")
        if why == "rated_misfiled" and left[1]:         # (a name, or "@auto" when a detection said so)
            return "misfiled", "a check of its sound found it the wrong kind here" if str(left[1]).startswith("@auto") \
                else f"the same recording or patch as {left[1]}, which you called the wrong kind here"
        if why == "slow_share":
            return "decided", "you raised the slow loops' share (SLOW_LOOP_SHARE)"
        if why == "missing":
            return "source gone", "no longer in the library"
        if why in COPIES and kept in where_new and kept in where_old:       # (another copy taking its place is a swap like any other)
            return "duplicate", f"the same recording as {os.path.basename(kept)}, which is in {where_new[kept]}"
        if why in BROKEN and not self.why_in(category, src):
            return "broken", why_log.FILTER_WORDS.get(why, why).format(cat=category)
        return None


def _time(t: str) -> datetime:
    d = datetime.fromisoformat(t.replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _pairs(left, right, alike, first=()):
    """Each of `left` with one of `right`, the most alike first (first: pairs known to belong together), one to
    one: [(left, right, likeness or None)]."""
    left, right = sorted(left), sorted(right)
    if not left or not right:
        return []
    S = alike(left, right)
    known, S = S is not None, np.zeros((len(left), len(right))) if S is None else np.array(S, dtype=float)
    B = S.copy()
    for a, b in first:
        if a in left and b in right:
            B[left.index(a), right.index(b)] += 2
    out, L, R = [], set(range(len(left))), set(range(len(right)))
    for k in np.argsort(-B, axis=None, kind="stable"):
        i, j = divmod(int(k), len(right))
        if i in L and j in R:
            out.append((left[i], right[j], round(float(S[i, j]), 2) if known else None))
            L.discard(i)
            R.discard(j)
    return out


def _gaps(rest, picks, vec) -> dict:
    """{src: evidence} for the newcomers that each fill a gap, the farthest first: far from every old pick and from
    the ones already counted, by the category's own measure (GAP_SHARE)."""
    rest, picks = [s for s in rest if s in vec], [s for s in picks if s in vec]
    if not rest or len(picks) <= 20:
        return {}
    X = np.stack([vec[s] for s in sorted(picks)])
    near = X @ X.T
    np.fill_diagonal(near, -1)
    limit = float(np.quantile(1 - near.max(1), GAP_SHARE))
    far = {s: 1 - float((X @ vec[s]).max()) for s in rest}
    out: dict = {}
    while far:
        s = max(far, key=lambda k: (far[k], k))
        if far[s] < limit:
            break
        out[s] = f"{far.pop(s):.2f} from the nearest pick, where {GAP_SHARE:.0%} are under {limit:.2f} apart"
        far = {k: min(d, 1 - float(vec[s] @ vec[k])) for k, d in far.items()}
    return out


def record(old: dict, new: dict, said: Said, left_why, vectors=None, src_of=lambda detail: None) -> dict:
    """{"rows": [...], "back": {category: n}, "folders": [...]} of old against new (manifests), one row a sound in or
    out of a category. left_why(category, src): the new build's (reason, detail) for one it left out, or None; src_of(detail):
    the source a reason's detail names, or None; vectors(srcs): {src: unit CLAP vector}, None without an index."""
    rows, back = [], Counter()
    where_old = {e["src"]: c for c, m in old["categories"].items() for e in m.get("entries", ())}
    where_new = {e["src"]: c for c, m in new["categories"].items() for e in m.get("entries", ())}
    said.where_old = defaultdict(list)
    for c, m in old["categories"].items():
        for e in m.get("entries", ()):
            said.where_old[e["src"]].append(c)
    cats = sorted(set(old["categories"]) | set(new["categories"]))
    moved: dict[str, list] = {}
    for cat in cats:                    # (a file whose library folder was renamed is the same sound)
        eo, en = _entries_by_src(old, cat), _entries_by_src(new, cat)
        moved[cat] = _library_moves(old, new, cat, set(en) - set(eo), set(eo) - set(en))
        where_old.update((b, cat) for _a, b in moved[cat])
    for cat in cats:
        eo, en, same = _entries_by_src(old, cat), _entries_by_src(new, cat), moved[cat]
        out, came = set(eo) - set(en) - {a for a, _ in same}, set(en) - set(eo) - {b for _, b in same}
        if not out and not came:
            continue
        vec = vectors({*eo, *came}) if vectors else {}

        def alike(a, b, vec=vec):
            if not vec or any(s not in vec for s in (*a, *b)):
                return None
            return np.stack([vec[s] for s in a]) @ np.stack([vec[s] for s in b]).T

        def add(change, src, why, other="", cat=cat):
            rows.append(dict(change=change, category=cat, path=library_rel(src), reason=why[0], evidence=why[1],
                             other=library_rel(other) if other else ""))
        left = {s: left_why(cat, s) for s in out}
        kept = {s: src_of(w[1]) if w else None for s, w in left.items()}
        cause = {s: w for s in out if (w := said.why_out(cat, s, left[s], kept[s], where_old, where_new))}
        good = {s: w for s in came if (w := said.why_in(cat, s))}
        good |= {s: ("fills a gap", e) for s, e in _gaps(sorted(came - set(good)), eo, vec).items()}
        # what you rated 4 or 3, held or decided is never what something else takes the place of
        yours = {s for s in out if s not in cause and said.why_in(cat, s)}
        free, fill = {s for s in out if s not in cause and s not in yours}, came - set(good)
        known = [(a, b) for b, a in kept.items() if a]          # (the build says which one it left for)

        def swap(a, b, like, why):
            add("in", a, why, b)
            add("out", b, ("replaced", f"by {os.path.basename(a)}: {why[1]}" + (f"; {like} alike" if like is not None else "")), a)
        if cat in SCORED:               # (a score only counts where both builds recorded one)
            for a, b, like in _pairs(fill, free, alike, known):
                x, y = en[a].get("chance"), eo[b].get("chance")
                if x is not None and y is not None and x - y >= BETTER_MARGIN:
                    swap(a, b, like, ("better match", f"a {x:.0%} chance you'd like it, against {y:.0%}"))
                    free.discard(b)
                    fill.discard(a)
        # what comes in with a reason takes the place of what left with one, then the room the category grew by,
        # and only then a pick without one
        first = _pairs(good, cause, alike, known)
        for a, b, _ in first:
            add("in", a, good[a], b)
            add("out", b, cause[b], a)
        spare, extra = set(cause) - {b for _a, b, _ in first}, set(good) - {a for a, _b, _ in first}
        need = max(0, len(extra) - max(0, len(en) - len(eo)))
        swaps = sorted(_pairs(extra, free, alike, known), key=lambda p: (-(p[2] or 0), p))[:need]
        for a, b, like in swaps:
            swap(a, b, like, good[a])
            free.discard(b)
        for a in sorted(extra - {a for a, _b, _ in swaps}):
            add("in", a, good[a])
        fills = _pairs(spare, fill, alike, [(b, a) for a, b in known])
        for b, a, _ in fills:
            add("out", b, cause[b], a)
            add("in", a, ("takes the place", f"of {os.path.basename(b)}: {cause[b][1]}"), b)
        fill -= {a for _b, a, _ in fills}
        for b in sorted(spare - {b for b, _a, _ in fills}):
            add("out", b, cause[b])
        larger, smaller = said.decision("larger", cat), said.decision("smaller", cat)
        if larger and len(en) > len(eo):
            grew = sorted(fill)[:max(0, len(fill) - len(free | yours))]
            for a in grew:
                add("in", a, ("decided", f"{cat} grew: {larger}"))
            fill -= set(grew)
        if smaller and len(en) < len(eo):
            cut = sorted(free)[:max(0, len(free | yours) - len(fill))]
            for b in cut:
                add("out", b, ("size cut", smaller))
            free -= set(cut)
        took = {b: a for b, a, _ in _pairs(free | yours, fill, alike, [(b, a) for a, b in known])}
        for b in sorted(free | yours):
            got = left[b]
            words = f"left as a side effect: {why_log.FILTER_WORDS.get(got[0], got[0]).format(cat=cat)}" if got else "left with no reason recorded"
            mine = said.why_in(cat, b)
            add("out", b, ("put back", (f"{mine[1]}, and it " if mine else "") + words + (f"; now in {where_new[b]}" if b in where_new else "")), took.get(b, ""))
            back[cat] += 1
        gave = {a: b for b, a in took.items()}
        for a in sorted(fill):
            add("in", a, ("side effect", "came in for no reason of its own" + (f"; it was in {where_old[a]}" if a in where_old else "")), gave.get(a, ""))
    return dict(rows=rows, back=dict(back), folders=_folders(old, new, said))


def _tempo(name):
    m = re.search(r"(?<!\d)(\d{3})(?:-(\d{3}))?bpm", name)
    return (int(m[1]), int(m[2] or m[1])) if m else None


def _untrue(name, cat, entries) -> str | None:
    """What an old folder name says that the files now in the folder don't, or None."""
    from .curate.families import _backed
    files = [library_rel(e["src"]) + " | " + " ".join(e.get("ableton") or []) for e in entries]
    if not _backed(name.replace("-", " "), files, cat, entries[0].get("band")):
        return "the old name says an instrument too few of its files play"
    span, bpm = _tempo(name), [float(e.get("bpm_fold") or e["bpm"]) for e in entries if e.get("bpm")]
    if span and bpm and not (span[0] - 1 <= min(bpm) and max(bpm) <= span[1] + 1):
        return f"its loops now run from {min(bpm):.0f} to {max(bpm):.0f} BPM"
    return None


def _folders(old, new, said) -> list[dict]:
    """Every folder of the old build whose name is gone, where its files went, and why, or "put back"."""
    out, fo, fn = [], _families(old), _families(new)
    for cat in sorted(set(fo) & set(fn)):
        en = _entries_by_src(new, cat)
        for name in sorted(set(fo[cat]) - set(fn[cat])):
            to = Counter(en[s]["family"] for s in fo[cat][name] if s in en)
            if not to:
                continue
            now, n = to.most_common(1)[0]
            decided = said.decision("rename", cat, name)
            had = len(fo[cat][name])
            moved = "most of its files left" if sum(to.values()) < MATCH_SHARE * had else "its files are spread over other folders now" \
                if n < MATCH_SHARE * had else "its name still fits"
            untrue = _untrue(name, cat, [e for e in en.values() if e["family"] == now])
            reason, evidence = ("decided", decided) if decided else ("not true any more", untrue) if untrue else \
                ("put back", moved)
            out.append(dict(change="folder", category=cat, path=name, reason=reason, evidence=evidence,
                            other=", ".join(f"{f} ({k})" for f, k in to.most_common(4))))
    return out


def failures(rec: dict, most: int = MAX_BACK) -> list[str]:
    return [f"{cat}: {n} to put back, and {most} is the most" for cat, n in sorted(rec["back"].items()) if n > most]


def format_record(rec: dict, old: dict, new: dict, most: int = MAX_BACK) -> str:
    """The record as a markdown page: every change with its reason, side effects first."""
    rows, line = rec["rows"], lambda r: f"- {r['path']}: {r['reason']}, {r['evidence']}" + (f" ({r['other']})" if r["other"] else "")     # noqa: E731
    n = Counter(r["change"] for r in rows)
    lines = ["# Why each sound changed", "", f"From the build of {old.get('generated') or '?'} to {new.get('generated') or '?'}: "
             f"{n['out']} out, {n['in']} in, {sum(rec['back'].values())} to put back.", ""]
    bad = failures(rec, most)
    lines += ["**Fails:** " + "; ".join(bad) + ".", ""] if bad else []
    side = [r for r in rows if r["reason"] == "put back"]
    if side:
        lines += ["## Put back", "", "These left for no benefit. In brackets, what came in instead.", ""]
        lines += [f"- {r['category']}: {r['path']}, {r['evidence']}" + (f" ({r['other']})" if r["other"] else "") for r in side] + [""]
    if rec["folders"]:
        lines += ["## Folder names", ""] + [f"- {r['category']}: {r['path']} is now {r['other']}. {r['reason'].capitalize()}: {r['evidence']}" for r in rec["folders"]] + [""]
    by = defaultdict(list)
    for r in rows:
        if r["reason"] not in ("put back", "side effect"):
            by[r["category"]].append(r)
    for cat, rs in sorted(by.items()):
        lines += [f"## {cat}", ""]
        for change, words in (("out", "Out:"), ("in", "In:")):
            some = [line(r) for r in rs if r["change"] == change]
            lines += [words, "", *some, ""] if some else []
    return "\n".join(lines)


def summary(old: dict, new: dict, said: Said) -> str:
    """A table by category, for two builds too far apart to trace each sound."""
    lines = ["# What changed, by category", "", f"From the build of {old.get('generated') or '?'} to {new.get('generated') or '?'}.", "",
             "| Category | Before | Now | Stayed | In | of them liked or held | Out | of them disliked |", "|---|---|---|---|---|---|---|---|"]
    tot = Counter()
    for cat in sorted(set(old["categories"]) | set(new["categories"])):
        o, n = set(_entries_by_src(old, cat)), set(_entries_by_src(new, cat))
        row = dict(old=len(o), new=len(n), kept=len(o & n), came=len(n - o), liked=sum(bool(said.why_in(cat, s)) for s in n - o),
                   out=len(o - n), low=sum((said.stars(s) or (9,))[0] <= 2 for s in o - n))
        tot.update(row)
        lines.append(f"| {cat} | " + " | ".join(f"{row[k]:,}" for k in ("old", "new", "kept", "came", "liked", "out", "low")) + " |")
    return "\n".join([*lines, "| **All** | " + " | ".join(f"{tot[k]:,}" for k in ("old", "new", "kept", "came", "liked", "out", "low")) + " |", ""])


def write_rows(rec: dict, path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows([*rec["rows"], *rec["folders"]])
