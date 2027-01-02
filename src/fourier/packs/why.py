"""`fourier why <file>`: where a sample landed and which rule put it there.

PRECEDENCE is the order the rules apply in: a 4, a 1 and a name override first
(curate.gate._select_records, in each category), then routing (curate.homes.route_rows runs
ROUTE_STEPS in order), whose first rule to decide a file's home wins. Each build records how
routing homed every sample (packs/why_log.py: route_of), and which 4 or override took a
file into a category; `explain` reads those records for one sample and reports the rule that decided,
the rules before it that changed its candidates, the classifier votes, and where the
current master holds the file. It runs no rule itself. A file with a home but no place in
the master says what the last build recorded for it (the per-vendor share, a near-duplicate
of which file, a gate, the budget, or a category left empty).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from ..places import library_rel

# What each rule does and where it applies, by rule id. PRECEDENCE puts them in order.
_RULES = {
    "rated_1": ("rated 1: out of every category", "selection"),
    "pin": ("rated 4 in X, or Misfiled for X: in X, whatever the rules below say", "selection"),
    "override": ("a NAME_OVERRIDES word (kalimba, cowbell, ...): that category, whatever the rules below "
                 "say", "selection"),
    "not_analyzed": ("no CLAP embedding yet: no home until it's analyzed", "homes"),
    "mirror": ("a copy in a mirror folder (a pack reorganised into another folder): left out, the original "
               "counts", "homes"),
    "claimed": ("a file a category of your overlay claims (add_categories, `claims`): there", "homes + selection"),
    "inst_pack": ("an instrument-routed pack (INST_ROUTED_PACKS): its instrument category only", "homes"),
    "ir_preview": ("a reverb impulse response, a preset preview or a wavetable over WAVE_MAX_DUR "
                   "(for a wavetable synth): left out", "homes"),
    "phrase": ("a musical phrase (producer-marked, whole bars): PHRASES", "homes"),
    "acoustic": ("an acoustic instrument by tag, name or orchestra folder (ORCH_PATH_RE): ACOUSTIC, "
                 "unless a classifier agrees with a drum name or a drum-hit folder", "homes"),
    "organ": ("a named organ one-shot (not a stab): PIANO, unless a classifier agrees with a drum name or "
              "a drum-hit folder", "homes"),
    "drum_name": ("named as exactly one kind of drum (DRUM_NAME_RULES): that drum category", "homes"),
    "drum_folder": ("named for nothing, in a drum-hit folder (DRUM_HITS_FOLDER_RE), and a classifier files "
                    "it with a drum: that drum category", "homes"),
    "unvoted": ("no classifier votes for a category that takes files by home: no home (PIANO, ACOUSTIC "
                "or WAVES may still take it)", "homes"),
    "family": ("Live's tags name one family (drum, tonal, vocal, fx): never a category of another", "homes"),
    "noise": ("a category's noise words in its name: never that category", "homes"),
    "fx_drum_leak": ("a drum by Sononym whose only FX evidence is Live's \"Sound FX\": never FX", "homes"),
    "fx_folder": ("an FX folder's sound the classifier hears as FX only: never PADS (FX_FOLDER_NOT)",
                  "homes"),
    "keys": ("keys (by name, or CLAP's piano anchor): never SYNTH / SUB / FX; a keys chord one-shot may go "
             "to STABS", "homes"),
    "scratch": ("a named scratch: FX", "homes"),
    "fx_transition": ("a named riser / downlifter / sweep: FX", "homes"),
    "perc_source": ("a SYNTH candidate from a drum / percussion folder or pack (PERC_SOURCE_RE): PERC",
                    "homes"),
    "keys_named": ("named as keys: never a drum category", "homes"),
    "stabs_named": ("STABS holds sounds named, or in a folder named, as chords or stabs: not STABS by a classifier's label alone", "homes"),
    "stab": ("named as a stab or chord, short: STABS", "homes"),
    "folder_named": ("in a folder that names one kind of sound (Bass, Chords, Vocals) and rules out the category "
                     "the votes give: the one it names", "homes"),
    "never_in": ("your library's own rule keeps it out of X (NEVER_IN): its next-best category", "homes + selection"),
    "misfiled": ("rated Misfiled in X (or auto-detected): never X", "homes + selection"),
    "reserved": ("a NAME_RESERVED word: that category only", "homes + selection"),
    "votes": ("Sononym and Live's tags (else path words) vote; most votes wins", "homes"),
    "clap": ("a tie in votes: the category whose CLAP anchor is closest", "homes"),
    "twin": ("a byte-identical copy: its twin's home (PHRASES if either is a phrase)", "homes"),
    "filed": ("you said it's filed right in X: X, whatever the rules say", "homes + selection"),
    "pack_home": ("a pack with a fixed home (PACK_HOME, set by a library overlay): out of every other "
                  "category", "selection"),
    "scope": ("PIANO, ACOUSTIC, WAVES and a CLAP-gated category take files by their own rules (instrument, "
              "waves, gate), not by home", "selection"),
}

# Routing's steps: curate.homes.route_rows runs them on each row, in this order, until a rule
# decides. READ_ROW and READ_VOTES read the row and the classifiers' votes and decide nothing.
# The drum rules act twice: they take a drum-named file from the acoustic or organ rule, and
# after the vetoes they name its drum. The last step, votes, breaks a tie by CLAP.
READ_ROW, READ_VOTES = "read_row", "read_votes"
ROUTE_STEPS = ("not_analyzed", "mirror", "claimed", "inst_pack", "ir_preview", "phrase", "reserved", READ_ROW, "acoustic",
               "organ", "drum_name", "drum_folder", READ_VOTES, "unvoted", "family", "noise",
               "fx_drum_leak", "fx_folder", "keys", "scratch", "fx_transition", "drum_name",
               "drum_folder", "perc_source", "keys_named", "stabs_named", "stab", "folder_named", "never_in",
               "misfiled", "votes")

# Every place a rule acts, in order: a 1, a 4 and a name override first, in each
# category's selection; then routing's rules (its read steps left out), the votes step's CLAP
# tie-break, and twins and what you said is filed right once every row is routed; then the selection rules that read a home.
# `fourier why --rules` prints this list and `fourier why` numbers each step by it.
ACTS = (("rated_1", "pin", "override") + tuple(s for s in ROUTE_STEPS if s not in (READ_ROW, READ_VOTES))
        + ("clap", "twin", "filed", "pack_home", "scope"))
# what each act of a rule that acts twice does there (the --rules table says it)
_ACT_NOTES = {
    ("drum_name", 1): "first act: takes a file a classifier also files with that drum from the "
                      "acoustic or organ rule",
    ("drum_name", 2): "second act: decides, once the vetoes and a scratch or transition name ran",
    ("drum_folder", 1): "first act: as drum_name's",
    ("drum_folder", 2): "second act: decides, when drum_name didn't",
}

# (rule id, what it does, where it applies), each rule once, where it first acts.
PRECEDENCE = [(rid, *_RULES[rid]) for rid in dict.fromkeys(ACTS)]
RULE_IDS = [r[0] for r in PRECEDENCE]


@dataclass
class Why:
    path: str
    matched: list = field(default_factory=list)     # [(rule id, detail)]: the steps routing took, in order
    decided: tuple | None = None                     # (rule id, category or None)
    votes: dict = field(default_factory=dict)       # {provider: [categories]}, e.g. {"sononym": [...], "ableton": [...]}
    rating: dict | None = None                       # your stars for it, as stored
    misfiled: dict | None = None                     # your Misfiled for it, as stored
    in_master: list = field(default_factory=list)   # [(category, out)]
    left_out: list = field(default_factory=list)    # [(category, why the last build left it out)]
    gate: list = field(default_factory=list)        # [(category, its CLAP gate result)] for a file in the master
    recorded: bool = False                           # the last build recorded its reasons
    tempo: tuple | None = None                       # a loop's (bpm or None, source, measured, bars, beats)
    differ: list = field(default_factory=list)       # [(what, "174 (Sononym) / 87 (Fourier's own analysis)")]
    sources: dict = field(default_factory=dict)      # {what: source} the last build took (why log)
    twin: tuple | None = None                        # (a file with exactly its audio, where the master holds it)
    route: tuple | None = None                       # what routing recorded (why_log.route_of), or None
    home: str | None = None                          # the home routing gave it, or None
    routes: bool = True                              # the master's build recorded its routes
    pending: str | None = None                       # a rating given after the build, and what it will do


NO_ROUTES = "this build didn't record how files were routed: run `fourier build` and ask again"
NOT_ROUTED = "the last build didn't route this file (it's newer): run `fourier build` and ask again"


def _unrouted(w: Why) -> str | None:
    """The line for a file whose routing no build recorded, else None."""
    return None if w.route else NO_ROUTES if not w.routes else NOT_ROUTED


def _rows(session, query, limit=5):
    from sqlalchemy import or_
    from ..db.models import Sample
    from ..metadata.rows import HOME_FIELDS, fetch, sample_select
    q = sample_select(*HOME_FIELDS, session=session)
    exact = fetch(session, q.where(Sample.path == query))
    if exact:
        return exact
    like = f"%{query}%"
    return fetch(session, q.where(or_(Sample.filename.ilike(like), Sample.rel_path.ilike(like))).limit(limit))


# where a loop's tempo came from (metadata/resolve.py's source of packs.tempo._resolve_tempo's
# step), in words
_TEMPO_FROM = {"sononym": "Sononym's analysis", "fourier:audio": "Fourier's own analysis",
               "fourier:name": "its name", "fourier:folder": "its folder's name",
               "rex": "its REX2 file"}

# where a stored rating came from (its "source"), in words
_RATED_BY = {"tag": "a Live tag", "favorite": "a Live Favorite", "cli": "fourier review rate",
             "csv": "an imported list"}


def _rated_when(r: dict) -> str:
    """" (on 2026-01-02, by fourier review rate)" for a stored rating: when and how it was given."""
    day = (r.get("rated_at") or "")[:10]
    by = _RATED_BY.get(r.get("source") or "", r.get("source"))
    parts = ([f"on {day}"] if day else []) + ([f"by {by}"] if by else [])
    return f" ({', '.join(parts)})" if parts else ""


# rules whose line says no home after it (the home is in "decided by")
_NO_HOME_SAID = {"phrase", "organ", "not_analyzed", "mirror", "unvoted", "votes", "pin", "filed"}


def _cats(detail) -> str:
    return "/".join(detail) if isinstance(detail, list) else str(detail)


def _said(rule, detail, name_of=str) -> str:
    """One routing step or decision as the record has it, in words."""
    if rule == "not_analyzed":
        return "no CLAP embedding yet (`fourier build` analyzes it)"
    if rule == "mirror":
        return "a mirror-folder copy"
    if rule == "inst_pack":
        return f"pack {detail}"
    if rule == "ir_preview":
        from .curate_config import WAVE_MAX_DUR
        return (f"a wavetable longer than {WAVE_MAX_DUR:g} s (WAVE_MAX_DUR): for a wavetable synth"
                if detail == "long wavetable" else f"a {detail or 'impulse response or preview'}")
    if rule == "phrase":
        return "producer-marked phrase, whole bars"
    if rule == "acoustic":
        by = {"tags": "Live's tags", "name": "its name", "wind": "its name (a wind)",
              "folder": "its orchestra folder"}.get(str(detail), "tag / name / folder")
        return f"acoustic instrument by {by}"
    if rule == "organ":
        return "organ-named"
    if rule == "unvoted":
        return "no classifier votes for a category that takes files by home"
    if rule == "votes":
        return ", ".join(f"{c} {n}" for c, n in detail.items()) if isinstance(detail, dict) else _cats(detail)
    if rule == "clap":
        return f"tied in votes: {_cats(detail)}; CLAP's closest anchor wins"
    if rule == "twin":
        return f"a byte-identical copy of {name_of(detail)}: its home"
    if rule == "filed":
        return "you said it's filed right" + (f" ({detail[0]} would have it in {detail[1]})" if detail else "")
    if rule == "reserved":
        return f"NAME_RESERVED: {_cats(detail)} only"
    if rule == "override":
        return f"NAME_OVERRIDES rule {detail}"
    if rule == "pin":
        return "a 4 (or a Misfiled for it) took it in"
    took = {"family": "Live's tags name another family", "noise": "its name has the noise words of",
            "fx_drum_leak": "a drum by Sononym, FX only by Live's catch-all tag",
            "fx_folder": "an FX folder's sound the classifier hears as FX only",
            "keys": "keys (by name or CLAP's piano anchor)", "keys_named": "keys-named",
            "stabs_named": "not named as a stab", "misfiled": "rated Misfiled (or detected) in",
            "never_in": "your library's own rule (NEVER_IN) bars"}
    if rule in ("noise", "misfiled", "never_in"):
        return f"{took[rule]} {_cats(detail)}: kept out of it"
    if rule in took:
        return f"{took[rule]}: kept out of {_cats(detail)}"
    named = {"scratch": "scratch-named", "fx_transition": "riser / downlifter / sweep by name",
             "drum_name": "named as", "drum_folder": "a drum-hit folder, and a classifier says",
             "perc_source": "percussion folder or pack", "stab": "stab / chord-named, short",
             "folder_named": "its folder names that kind of sound"}
    if rule in named:
        if rule in ("drum_name", "drum_folder") and detail:
            return f"{named[rule]} {' / '.join(detail) if isinstance(detail, list) else detail}"
        return named[rule] + (f" -> {_cats(detail)}" if detail else "")
    return str(detail) if detail is not None else ""


def explain_row(r, route=None, manifest=None, store_path=None, live=True, why_docs=None,
                name_of=str, place_of=None, readings=None, twin_of=None, routes=True):
    """Why for one DB row. route: what the last build's routing recorded for it
    (why_log.route_of), or None. live: Live's tags are in use (metadata/providers.live), which
    names the tag votes. why_docs: category -> the last build's why log (why_log). readings:
    the sample's readings by source (metadata/resolve.readings), whose disagreements are shown.
    twin_of: row -> (name, place) of a file with exactly its audio that the master holds, or None.
    routes: the master's build recorded routes (else a missing route is said as NO_ROUTES)."""
    from .curate_config import CATEGORIES
    from .ratings import load_store
    from .rules import is_loop_row
    w = Why(path=r.path, route=route, routes=routes)
    store = load_store(store_path)
    w.rating, w.misfiled = store["ratings"].get(r.path), store["misfiled"].get(r.path)
    if is_loop_row(r):
        from ..metadata.resolve import loop_tempo
        got, _chain = loop_tempo(r, by_length=bool(route) and route[1] == "DRUMLOOPS")
        bpm = got.value
        bars = int(round(bpm * r.duration_s / 240.0)) if bpm and r.duration_s else None
        beats = int(round(bpm * r.duration_s / 60.0)) if bpm and r.duration_s else None
        w.tempo = (bpm, got.source, r.tempo_bpm or getattr(r, "bpm", None), bars, beats)
    if readings is not None:
        from ..metadata.resolve import differences
        w.differ = differences(readings)

    cand: list = []
    if route:
        rule, w.home, detail, son, ab, steps = route
        cand = sorted(set(son) | set(ab))
        if son or ab:
            w.votes = _credit(live, son, ab)
        said = detail if detail is not None or rule in _NO_HOME_SAID else ([w.home] if w.home else None)
        w.matched = [(s, _said(s, d, name_of)) for s, d in steps] + [(rule, _said(rule, said, name_of))]
        w.decided = (rule, w.home)
    for cat, cd in ((manifest or {}).get("categories") or {}).items():
        for e in cd.get("entries", []):
            if e.get("src") == r.path:
                w.in_master.append((cat, e["out"]))
    placed = w.in_master[0][0] if w.in_master else None
    for sname, sd in ((manifest or {}).get("sets") or {}).items():
        for e in sd.get("entries", []):
            if e.get("src") == r.path:
                w.in_master.append((sname, e["out"]))
    if placed:
        from .why_log import admitted_by
        took = admitted_by((why_docs(placed) or {}) if why_docs is not None else {}, r.id)
        if took:
            w.matched.insert(0, (took[0], _said(took[0], took[1], name_of)))
            w.decided = (took[0], placed)
        elif route and w.home != placed and not (w.home is None and route[0] == "inst_pack"):
            if (CATEGORIES.get(placed) or {}).get("kind") not in ("oneshot", "loop"):
                w.matched.append(("scope", f"{placed} takes files by its own rules"))
                w.decided = ("scope", placed)
        elif route:
            w.decided = (route[0], placed)
    w.pending = _pending(w.rating, w.misfiled, [c for c, _o in w.in_master if c in CATEGORIES])
    if not w.in_master and why_docs is not None:
        own = {c for c, cfg in CATEGORIES.items() if cfg.get("kind") not in ("oneshot", "loop")}
        _left_out(w, r.id, [w.home] if w.home else sorted(set(cand) | own), why_docs, name_of, place_of)
    if not w.in_master and twin_of is not None and not any("byte-identical" in t for _c, t in w.left_out):
        w.twin = twin_of(r)
        w.pending = None if w.twin else w.pending           # (a 4 whose audio is in as another file waits for nothing)
    elif why_docs is not None:
        from .why_log import gate_result, readmitted_result
        for cat, _o in w.in_master:
            doc = (why_docs(cat) or {}) if cat in CATEGORIES else {}
            for g in (gate_result(doc, r.id), readmitted_result(doc, r.id)):
                if g:
                    w.gate.append((cat, g))
            w.sources = w.sources or dict((doc.get("sources") or {}).get(str(r.id)) or {})
    return w


def _pending(rating, misfiled, placed) -> str | None:
    """What a rating the master doesn't reflect yet (given since its build) will do: a 4 on a
    file it doesn't hold, a 1 on one it holds, a Misfiled in a category it holds the file in,
    or for one it doesn't."""
    r, wrong = rating or {}, misfiled or {}
    stars, cat, to = r.get("stars"), r.get("category"), wrong.get("target")
    if stars == 4 and cat not in placed and r.get("out", "") is None:     # rated outside it
        return f"You've rated it 4 since this build: the next `fourier build` puts it in {cat}."
    if stars == 1 and placed:
        return "You've rated it 1 since this build: the next `fourier build` leaves it out."
    if to and placed and to not in placed:
        return f"You've moved it to {to} since this build: the next `fourier build` puts it in {to}."
    if wrong and not to and (cat := wrong["category"]) in placed:
        return (f"You've rated Misfiled in {cat} since this build: the next `fourier build` takes it "
                f"out of {cat}.")
    return None


def _left_out(w, sid, cats, why_docs, name_of, place_of=None):
    """What the last build recorded for a sample it didn't place, in each category it was
    a candidate for (why_log): the step that left it out, with a gate's value and threshold,
    and for a category left empty, its counts and this file's own reason."""
    from .curate.category import too_few_line
    from .why_log import describe, gate_result, reason_for
    for cat in cats:
        doc = why_docs(cat)
        if not doc:
            continue
        w.recorded = True
        g = gate_result(doc, sid)
        got = reason_for(doc, sid)
        # the CLAP gate's own failure is the gate result (with its scores)
        own = None if (got is None or (got[0] == "gated_out" and got[1] == "clap" and g)) else \
            describe(*got, doc, name_of=name_of, place_of=place_of)
        if doc.get("status") == "too_few":
            w.left_out.append((cat, f"{cat} was left empty: {too_few_line(doc)}"
                                    + (f"; this file {g}" if g else "")
                                    + ((f", then {own}" if g else f"; this file: {own}") if own else "")))
            continue
        if not got:
            continue
        if own is None:
            w.left_out.append((cat, g))                  # failed the gate, with its scores
        elif g:
            w.left_out.append((cat, f"{g}; left out because {own}"))
        else:
            w.left_out.append((cat, own))


_SOURCE = {"sononym": "sononym", "ableton": "Live tags", "path words": "path words (no Live)"}


def _credit(live, son_cats, ab_cats):
    """The votes under the names of the providers that cast them: {source: [categories]}."""
    tag_name = "ableton" if live else "path words"     # without Live, path words stand in
    return {"sononym": sorted(son_cats), tag_name: sorted(ab_cats)}


# each rule in plain words, for the one-line answer `fourier why` starts with
PLAIN = {
    "rated_1": "you rated it 1",
    "pin": "you rated it 4 there (or moved it there)",
    "override": "its name has a word that always goes there",
    "not_analyzed": "it isn't analyzed yet (no CLAP embedding)",
    "mirror": "it's a copy of a file in another folder, and the original counts",
    "inst_pack": "its pack is sorted by instrument",
    "ir_preview": "it's a reverb impulse response, a preset preview or a long wavetable (not a sample to play)",
    "phrase": "it's a musical phrase: a loop marked as one, in whole bars",
    "acoustic": "it's an acoustic instrument",
    "organ": "it's an organ",
    "unvoted": "no classifier votes for a category it could live in",
    "family": "Live's tags put it in another family of sounds",
    "noise": "its name has words its category leaves out",
    "fx_drum_leak": "it's a drum, not an effect",
    "fx_folder": "it's an effect from an FX folder, not a pad",
    "keys": "it's keys",
    "scratch": "it's a scratch",
    "fx_transition": "it's a riser, downlifter or sweep",
    "drum_name": "its name says which drum it is",
    "drum_folder": "it's a drum hit from a drum-hit folder",
    "perc_source": "it comes from a drum or percussion folder",
    "keys_named": "its name says it's keys, and keys are no drum",
    "stabs_named": "its name doesn't say it's a stab",
    "stab": "it's named as a stab or chord",
    "never_in": "your library's own rule keeps it out of another category",
    "misfiled": "you rated it misfiled in another category",
    "reserved": "its name has a word kept for that category",
    "votes": "its name, folders and sound point there",
    "clap": "its sound is closest there",
    "twin": "it's a byte-identical copy of another file, and goes where that one does",
    "filed": "you said it's filed right there",
    "pack_home": "its pack always goes there (your overlay or the sources setting)",
    "scope": "that category picks its files by its own rules",
}


def _plain_reason(why: str) -> str:
    """A left-out reason without the scores."""
    import re
    why = re.sub(r"^passed its CLAP gate \([^)]*\); (left out because )?", "", why)
    m = re.match(r"failed its CLAP gate \(score [^)]*\)", why)
    if m:
        return "it doesn't sound enough like the category (CLAP)" + why[m.end():]
    return why


def _does(r) -> str:
    """What these stars do in every build."""
    from .ratings import EFFECT
    return EFFECT[r["stars"]]


def headline(w: Why) -> str:
    """Where it is and why, or why it isn't there, in one sentence."""
    if w.in_master:
        c, o = w.in_master[0]
        fam = os.path.dirname(o)
        where = f"{c}/{fam}" if fam else c
        rule = w.decided[0] if w.decided else None
        reason = PLAIN.get(rule)  # type: ignore[arg-type]
        if w.rating and w.rating.get("stars") == 4 and rule != "pin":
            reason = reason or "you rated it 4"
        more = f" (and {len(w.in_master) - 1} more place{'s' if len(w.in_master) > 2 else ''})" \
            if len(w.in_master) > 1 else ""
        return f"In {where}{more}" + (f": {reason}." if reason else ".")
    if w.twin:
        return f"Not in the master: its audio is in as {w.twin[0]}, at {w.twin[1]}."
    if (w.rating or {}).get("stars") == 1:
        return "Not in the master: you rated it 1."
    rule = w.route[0] if w.route else None
    if rule in ("mirror", "ir_preview", "not_analyzed"):
        return f"Not in the master: {PLAIN[rule]}."
    if w.left_out:
        cat, why = w.left_out[0]
        return f"Not in the master: left out of {cat}, {_plain_reason(why)}."
    if w.route and w.home is None and rule in PLAIN:
        return f"Not in the master: routing gave it no home, {PLAIN[rule]}."
    return "Not in the master."


def format_short(w: Why) -> list[str]:
    """`fourier why` without --detail: the file, the one-line answer, and what to do."""
    out = [library_rel(w.path or ""), "  " + headline(w)]
    if _unrouted(w):
        out.append(f"  ({_unrouted(w)})")
    if w.rating:
        r = w.rating
        out.append(f"  your rating: {r['stars']}, so {_does(r)}")
        if r.get("notes"):
            out.append(f"  your note: {r['notes']}")
    if w.misfiled:
        out.append(f"  you called it misfiled in {w.misfiled['category']}" + (f", for {to}" if (to := w.misfiled.get("target")) else ""))
        if w.misfiled.get("notes"):
            out.append(f"  your note: {w.misfiled['notes']}")
    if w.pending:
        out.append(f"  {w.pending}")
    if w.tempo and w.tempo[0] is not None:
        out.append(f"  tempo: {w.tempo[0]:g} BPM")
    for cat, why in w.left_out[1:]:
        out.append(f"  also left out of {cat}: {_plain_reason(why)}")
    return out


def format_why(w: Why) -> list[str]:
    rel = library_rel(w.path or "")
    out = [rel]
    if w.in_master:
        out.append("  in the master: " + "; ".join(f"{c}/{o}" for c, o in w.in_master))
    else:
        out.append("  not in the master")
    if w.rating:
        r = w.rating
        out.append(f"  rating: {r['stars']}" + (f" in {r['category']}" if r.get("category") else "") + f"{_rated_when(r)}: {_does(r)}")
    if w.misfiled:
        r = w.misfiled
        out.append(f"  misfiled in {r['category']}" + (f" -> {r['target']}" if r.get("target") else "") + _rated_when(r))
    if w.pending:
        out.append(f"  {w.pending}")
    if w.tempo:
        bpm, src = w.tempo[:2]
        if bpm is None:
            out.append("  tempo: none that makes it whole bars (a drum loop needs one to sync)")
        else:
            # a stated tempo is taken at whole beats, whatever the bar count: say when it's odd
            from .tempo import BAR_COUNTS
            beats = w.tempo[4] if len(w.tempo) > 4 else None
            odd = (f"; {beats} beats, {beats / 4:g} bars" if beats and (beats % 4 or beats // 4 not in BAR_COUNTS)
                   else "")
            out.append(f"  tempo: {bpm:g} BPM (from {_TEMPO_FROM.get(src, src)}{odd})")
    if w.sources:
        from ..metadata.resolve import SAID_BY
        out.append("  the last build took: " + ", ".join(
            f"{what} from {SAID_BY.get(src, src)}" for what, src in sorted(w.sources.items())))
    if w.differ:
        out.append("  readings differ: " + "; ".join(f"{what} {txt}" for what, txt in w.differ))
    if _unrouted(w):
        out.append(f"  ({_unrouted(w)})")
    if w.decided:
        rule, cat = w.decided
        desc = dict((a, b) for a, b, _ in PRECEDENCE)[rule]
        out.append(f"  decided by: {rule}" + (f" -> {cat}" if cat else "") + f"  ({desc})")
    if w.votes:
        out.append("  votes: " + " | ".join(f"{_SOURCE.get(p, p)}: {', '.join(cats) or '-'}"
                                             for p, cats in w.votes.items()))
    for n, (rule, detail) in zip(act_numbers(w.matched, w.route[0] if w.route else None), w.matched):
        out.append(f"    {n:2d}. {rule:<14} {detail}")
    for cat, why in w.left_out:
        out.append(f"  left out of {cat}: {why}")
    for cat, g in w.gate:
        out.append(f"  {cat}: {g}")
    if w.twin and not w.in_master:
        out.append(f"  exactly the same audio as {w.twin[0]}, which the master holds ({w.twin[1]})")
    # a reason already given above (a 1, a mirror copy, an impulse response or
    # preview, a byte-identical copy, no home): no list of possible ones after it
    specific = w.twin or (w.rating or {}).get("stars") == 1 or (w.route and (
        w.route[0] in ("mirror", "ir_preview", "not_analyzed") or w.home is None))
    if not w.in_master and not w.left_out and not specific and w.route is not None:
        if w.recorded:
            out.append(f"  (home {w.home}, not among the candidates the last build's gates saw: a "
                       f"duplicate copy, clipped, too long, or rated 1)")
        else:
            out.append(f"  (home {w.home} but not in the master: the next `fourier build` records why)")
    return out


def explain(session, query, master_dir=None, store_path=None, limit=5):
    """[Why] for the samples a path or name fragment matches (at most `limit`), from what the
    last build into master_dir recorded."""
    from . import why_log
    man = None
    if master_dir and os.path.exists(os.path.join(master_dir, "manifest.json")):
        from . import manifests
        man = manifests.read(os.path.join(master_dir, "manifest.json"))
    rows = _rows(session, query, limit)
    try:
        from ..metadata.providers import live
        in_use = live(session)
    except Exception:
        in_use = True
    routes = why_log.read_routes(master_dir) if master_dir and rows else None
    docs = {}

    def why_docs(cat):
        if master_dir is None:
            return None
        if cat not in docs:
            docs[cat] = why_log.read(master_dir, cat)
        return docs[cat]

    def _row(sid):
        from sqlalchemy import text
        return session.execute(text("SELECT rel_path, path FROM samples WHERE id = :i"),
                               {"i": int(sid)}).first()

    def name_of(sid):
        got = _row(sid)
        return library_rel((got[0] or got[1]) if got else str(sid))

    placed = {}
    for cat, cd in ((man or {}).get("categories") or {}).items():
        for e in cd.get("entries", []):
            placed.setdefault(e.get("src"), f"{cat}/{e.get('out')}")

    def place_of(sid):
        """Where the master holds a sample ("KICKS/punchy/Kick 01.wav"), else None."""
        got = _row(sid)
        return placed.get(got[1]) if got else None
    def twin_of(r):
        """(name, place) of a byte-identical copy of r the master holds, or None."""
        h = getattr(r, "file_hash", None)
        if not h or not placed:
            return None
        from sqlalchemy import text

        from .same_sound import copies
        for sid, rel, path in session.execute(text(
                "SELECT id, rel_path, path FROM samples WHERE file_hash = :h AND id != :i ORDER BY id"),
                {"h": h, "i": int(r.id)}):
            if path in placed:
                return library_rel(rel or path), placed[path]
        return next(((library_rel(p), placed[p]) for p in sorted(copies({r.path}).get(r.path, ())) if p in placed), None)
    try:
        from ..metadata.resolve import readings
        rd = {x.sample_id: x for x in readings(session, [r.id for r in rows])}
    except Exception:                 # a database the readings can't be read from: none shown
        rd = {}
    return [explain_row(r, why_log.route_of(routes, r.id), man, store_path, in_use, why_docs, name_of,
                        place_of if man is not None else None, rd.get(r.id), twin_of, routes is not None)
            for r in rows]


def precedence_table() -> list[str]:
    """ACTS, numbered: each rule at each place it acts (`fourier why --rules`)."""
    out, nth = [], {}
    for i, rid in enumerate(ACTS):
        nth[rid] = nth.get(rid, 0) + 1
        desc, where = _RULES[rid]
        note = _ACT_NOTES.get((rid, nth[rid]))
        out.append(f"{i + 1:2d}. {rid:<14} {desc}{'; ' + note if note else ''}  [{where}]")
    return out


def act_numbers(matched, decided=None) -> list[int]:
    """The number (1-based, in ACTS) of each (rule id, detail) in `matched`, read in order: each
    at the first place its rule acts at or after the one before, so a route that names a drum
    rule twice reads in order. `decided`, the rule that decided the route: the last of its
    items is numbered by its rule's last act from there (a drum rule decides at its second)."""
    last = max((i for i, (rule, _d) in enumerate(matched) if rule == decided), default=None)
    pos, out = 0, []
    for i, (rule, _d) in enumerate(matched):
        at = [k for k, a in enumerate(ACTS) if a == rule]
        ahead = [k for k in at if k >= pos]
        k = (ahead[-1] if i == last else ahead[0]) if ahead else at[-1]
        out.append(k + 1)
        pos = max(pos, k)
    return out
