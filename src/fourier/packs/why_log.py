"""Why a build left each candidate out, kept beside the build for `fourier why`.

A build writes one small JSON file per category into its home
(`$FOURIER_HOME/why/<master key>/<CATEGORY>.json`, curate.category.left_out_doc): how many
candidates the category found and kept, its minimum, and for each candidate it left out
the step that did it (the per-vendor share, a near-duplicate and which file it repeats, a
CLAP gate, the budget, ...), by sample id, and the sample id of each file the previous
build held there ("prev", by its source path in that build's manifest), which the build
changelog and `fourier verify` read to say why each one left. Nothing of it goes into the
master, its manifest or a release, so a build's files are the same with or without it; a
file that can't be written is skipped, never a failed build.

Beside them, `_routes/` holds how routing (curate.homes.route_rows) homed every sample: the
rule that decided its home, or left it without one, with its detail, the classifiers' votes
and the earlier rules that changed its candidates (route_of). It is split by sample id into
files of ROUTES_PART ids (`_routes/<id // ROUTES_PART>.json`), so `fourier why` reads one
small file. The build writes them before its categories, and stamps them with its manifest's
`generated` once it writes the manifest (stamp_routes); routes whose stamp isn't the master's
were written by a build that didn't finish, and read as none.

The key is the master the build is for: `<master>.next` (a whole build on its way in) and
the master itself share one, so `fourier why` finds the latest build's reasons.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

# stats key -> how a reason reads (a count: "5 near-duplicates"; a sample: "a near-duplicate");
# {cat} is the category
FILTER_WORDS = {
    "near_dup": "near-duplicates",
    "vendor_capped": "over the per-vendor share",
    "gated_out": "failed the category's CLAP gate",
    "too_harmonic": "too harmonic for {cat}",
    "tempo_range": "outside {cat}'s tempo range",
    "excluded": "sounded like another category",
    "twins": "duplicate copies",
    "too_long": "over the length cap",
    "mostly_silent": "loops that are mostly silence",
    "duration": "outside {cat}'s length window",
    "note_gated": "outside the note range",
    "loop_gated": "loops in a one-shot category",
    "chain_gated": "sample chains",
    "nondrum_gated": "loops without drums",
    "no_tempo": "loops with no tempo",
    "pack_homed": "from packs with another home",
    "wave_out": "single-cycle waves",
    "loop_folder": "long files from loop folders",
    "bpm_named": "tempo-named phrases",
    "not_stab_named": "not named as stabs",
    "named_elsewhere": "named as another drum",
    "drum_folder": "drum hits from a drum-hit folder",
    "key_noise": "key or pedal noises, not notes",
    "override_capped": "over a name rule's share",
    "dir_capped": "over the per-folder cap",
    "pack_capped": "over the per-pack share",
    "instr_capped": "over an instrument pack's cap",
    "choir_capped": "over the choir share",
    "routed_capped": "over the routed share",
    "soft_layers": "soft velocity layers",
    "style_excluded": "off-style loops (DRUMLOOP_STYLE_EXCLUDE)",
    "too_quiet": "too quiet to export",
    "mirror_copies": "mirror-folder copies",
    "clap_readmitted": "gated loops readmitted to reach the minimum",
    "too_harmonic_readmitted": "too-harmonic loops readmitted to reach the minimum",
    "many_onsets": "not single notes (many onsets)",
    "chord_not_stab": "chords too long or metered for a stab",
    "not_one_pitch": "not one clear pitch",
    "cross_copy": "copies of a recording another category kept",
    "copy": "copies of a recording {cat} kept (another edition or a shorter cut)",
    "dup_source": "picked by another category too, which kept them",
    "over_budget": "over the budget",
    "never_here": "kept out of {cat} by your overlay (NEVER_IN)",
    "never_pick": "on your list of files not to pick (NEVER_PICK)",
    "sounds_like": "sound like something other than {cat}",
    "shakers_full": "shakers and tambourines past their share",
    "round": "gave their places to better sounds in an improvement round",
    "slow_share": "gave their places to slow loops when you raised SLOW_LOOP_SHARE",
    "one_drum": "almost the same hit as one {cat} took first, from the same machine or pack",
    "less_sure": "less surely {cat} than the ones taken first",
    "another_drum": "kicks with another drum in them",
    "a_loop": "loops and phrases",
    "folder_says": "in a folder that names another kind of sound",
    "same_patch": "other keys or takes of a patch {cat} has",
    "pack_most": "past the most files its pack may give {cat} (PACK_MOST)",
    "part_full": "past the most {cat} takes of their kind",
    "patch_dropped": "other keys of a patch you rated 1",
    "static": "sounds that sit still, past {cat}'s room for them",
    "sibling_capped": "over a multisample set's cap in a folder",
    "kit_unseated": "MPC program kit files with no folder in {cat} to ride in (or a full one)",
    "kit_unused": "MPC program kit files no 00_KITS kit uses",
    "one_note_per_c": "notes of a set retuned onto a C it already plays",
    "cross_note": "notes of a set another category plays on the same C",
    "long_wavetable": "wavetables for a wavetable synth",
    "fx_folder": "FX-folder sounds (never {cat})",
    "homed_elsewhere": "routed to another category",
    "rated_drop": "rated 1",
    "rated_low": "rated 2",
    "rated_misfiled": "rated Misfiled here (the file or its set)",
    "not_instrument": "not this instrument",
    "not_phrase": "not musical phrases",
    "not_wave": "not single-cycle waves",
    "not_scratch_named": "not named as scratches",
    "noise_named": "named as noise for {cat}",
    "not_analyzed": "not analyzed (no CLAP embedding)",
    "ir_preview": "impulse responses, previews and demos",
    "hygiene": "clipped or over a minute long",
    "missing": "gone from the library",
    "not_candidate": "no longer offered to {cat}",
}
# the why dict's key (curate.gate._readmit_gated) for candidates the floor readmitted past a check
# after the CLAP gate: {sample id: [reason, detail]}; a doc's "readmitted"
READMITTED = "_readmitted"
# ...and for candidates a 4 or a name override took into the category whatever their home
# (curate.gate._homed_by_rating_or_override): {sample id: ["pin", None] or ["override", rule]};
# a doc's "admitted"
ADMITTED = "_admitted"
# ...and for program kit files that ride cut to the category's length cap (they'd be too long:
# curate.gate._kit_file_too_long): {sample id: the cap, seconds}; a doc's "cut"
CUT = "_cut"
ROUTES = "_routes"          # the routes' folder in the why folder (no category's name)
ROUTES_PART = 4096         # sample ids per routes file: 62 files for 250k samples
_STAMP = "stamp.json"


def master_key(out_dir) -> str:
    """One key for a master and its `.next` build folder."""
    p = os.path.abspath(os.path.expanduser(str(out_dir))).rstrip("/")
    if p.endswith(".next"):
        p = p[:-len(".next")]
    return hashlib.sha1(p.encode()).hexdigest()[:16]


def folder(out_dir) -> Path:
    from ..paths import home_path
    return home_path("why", master_key(out_dir))


def write(out_dir, category: str, doc: dict) -> None:
    """Write one category's reasons (atomically); skipped when the home can't be written."""
    try:
        d = folder(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{category}.{os.getpid()}.json"
        tmp.write_text(json.dumps(doc, separators=(",", ":"), default=str))
        os.replace(tmp, d / f"{category}.json")
    except OSError:
        pass


def read(master_dir, category: str) -> dict | None:
    try:
        return json.loads((folder(master_dir) / f"{category}.json").read_text())
    except (OSError, ValueError):
        return None


def _put(path: Path, doc) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(doc, separators=(",", ":"), default=str))
    os.replace(tmp, path)


def write_routes(out_dir, routes: dict) -> None:
    """Write a build's routes (curate.homes.route_rows), beside its categories' reasons: one
    file per ROUTES_PART sample ids, unstamped until the build's manifest is written."""
    parts: dict = {}
    for k, v in routes.items():
        parts.setdefault(int(k) // ROUTES_PART, {})[str(k)] = v
    try:
        d = folder(out_dir) / ROUTES
        d.mkdir(parents=True, exist_ok=True)
        (d / _STAMP).unlink(missing_ok=True)
        for old in d.glob("*.json"):
            if old.stem not in {str(n) for n in parts}:
                old.unlink()
        for n, doc in parts.items():
            _put(d / f"{n}.json", doc)
    except OSError:
        pass


def stamp_routes(out_dir, generated) -> None:
    """Mark the routes as the build's whose manifest says `generated`."""
    d = folder(out_dir) / ROUTES
    try:
        if d.is_dir():
            _put(d / _STAMP, {"generated": generated})
    except OSError:
        pass


class Routes:
    """The last build's routes, read a file at a time: get(str(sample id)) -> its route."""

    def __init__(self, d: Path):
        self.d, self.parts = d, {}

    def get(self, key, default=None):
        n = int(key) // ROUTES_PART
        if n not in self.parts:
            try:
                self.parts[n] = json.loads((self.d / f"{n}.json").read_text())
            except (OSError, ValueError):
                self.parts[n] = {}
        return self.parts[n].get(str(key), default)


def read_routes(master_dir) -> Routes | None:
    """The routes of the build that made the master, or None: no build recorded them, or the
    last one to write them didn't finish (its stamp isn't the master manifest's)."""
    d = folder(master_dir) / ROUTES
    try:
        stamp = json.loads((d / _STAMP).read_text()).get("generated")
        made = json.loads((Path(master_dir) / "manifest.json").read_text()).get("generated")
    except (OSError, ValueError, AttributeError):
        return None
    return Routes(d) if stamp and stamp == made else None


def route_of(routes, sample_id) -> tuple | None:
    """(rule, home, detail, Sononym's votes, the tags' votes, steps) routing recorded for a
    sample, or None. `routes`: read_routes' Routes, or a dict by sample id (a str). steps:
    [[rule, detail], ...], the rules before the deciding one that changed its candidates."""
    got = (routes or {}).get(str(sample_id))
    if not got:
        return None
    got = list(got) + [None, None, None, [], [], []][len(got):]
    return tuple(got[:6])


def admitted_by(doc: dict, sample_id) -> tuple | None:
    """("pin", None) or ("override", rule) when a 4 or a name override took this sample into
    doc's category, else None."""
    got = (doc.get("admitted") or {}).get(str(sample_id))
    return tuple(got) if got else None


def reason_for(doc: dict, sample_id: int) -> tuple[str, object] | None:
    """(reason, detail) a category left this sample out for, or None."""
    sid = str(sample_id)
    for reason, ids in (doc.get("out") or {}).items():
        if sid in ids:
            return reason, ids[sid]
    return None


def prev_reason(doc: dict, src: str) -> tuple[str, object] | None:
    """(reason, detail) a category left out a file the previous build held there (by its
    source path in that build's manifest; the doc's "prev"), or None when none was recorded.
    A file the database no longer knows is "missing"; every file of a category left empty
    ("too_few") left with it."""
    prev = doc.get("prev") or {}
    if src not in prev:
        return ("category_empty", doc.get("need")) if doc.get("status") == "too_few" else None
    sid = prev[src]
    if sid is None:
        return "missing", None
    got = reason_for(doc, sid)
    if got is None and doc.get("status") == "too_few":
        return "category_empty", doc.get("need")
    return got


def gate_result(doc: dict, sample_id) -> str | None:
    """How a sample fared at its category's CLAP gate (the build's scores, doc["gate"]):
    passed, failed (score below the minimum, or not above the anti-prompts' score), or
    readmitted below it to reach the category's minimum. None when it never reached it."""
    g = (doc.get("gate") or {}).get(str(sample_id))
    if not g:
        return None
    lo = float(doc.get("gate_min") or 0.0)
    sb, sa = float(g[0]), float(g[1])
    why = (f"score {sb:.2f} < {lo:.2f}" if sb < lo else
           f"score {sb:.2f} not above its anti-prompts' {sa:.2f}" if sb <= sa else
           f"score {sb:.2f} >= {lo:.2f}, anti-prompts {sa:.2f}")
    if len(g) > 2 and g[2] == 2:
        return f"passed its CLAP gate ({why}, but you agreed to keep it or said it's filed right)"
    if len(g) > 2 and g[2]:
        return (f"readmitted below its CLAP gate ({why}) to reach the minimum of "
                f"{doc.get('need', '?')}: a loop by its own name, folder or audio")
    if sb > sa and sb >= lo:
        return f"passed its CLAP gate ({why})"
    return f"failed its CLAP gate ({why})"


def readmitted_result(doc: dict, sample_id) -> str | None:
    """How a sample in the master got past a check after its category's CLAP gate: readmitted
    to reach the minimum (doc["readmitted"]). None when it wasn't."""
    got = (doc.get("readmitted") or {}).get(str(sample_id))
    if not got:
        return None
    reason, detail = got
    return (f"readmitted past {gate_line(reason, detail, doc)} to reach the minimum of "
            f"{doc.get('need', '?')}: a loop by its own name, folder or audio")


def gate_line(reason: str, detail, doc: dict) -> str:
    """A check after the CLAP gate, with the file's value and the threshold."""
    cat = doc.get("category", "?")
    if reason == "too_harmonic" and isinstance(detail, list) and len(detail) == 2:
        return f"{cat}'s harmonicity gate (harmonicity {detail[0]:.2f} > {detail[1]:.2f}: too tonal)"
    if reason in ("too_harmonic", "harmonic"):
        return f"{cat}'s harmonicity gate (too tonal)"
    if reason == "tempo_range" and detail:
        got = f"; its tempo {detail[2]:g}" if len(detail) > 2 and detail[2] else ""
        return f"{cat}'s tempo range ({detail[0]} to {detail[1]} BPM{got})"
    return f"{cat}'s {reason} check"


def describe(reason: str, detail, doc: dict, name_of=lambda sid: str(sid), place_of=None) -> str:
    """One line for a left-out sample: what left it out of doc's category. `place_of`, a sample
    id -> where the master holds it ("KICKS/punchy/Kick 01.wav") or None."""
    cat = doc.get("category", "?")
    if reason == "near_dup":
        where = place_of(detail) if place_of else None
        if place_of is None:
            return f"a near-duplicate of {name_of(detail)} (CLAP), which {cat} kept"
        if where:
            return f"a near-duplicate of {name_of(detail)} (CLAP), which {cat} kept (in the master: {where})"
        return (f"a near-duplicate of {name_of(detail)} (CLAP), which {cat} kept as a candidate; "
                f"`fourier why` on it says where it went")
    if reason == "cross_copy":
        where = place_of(detail) if place_of else None
        tail = f"in the master: {where}" if where else "another category kept it"
        return (f"the same recording as {name_of(detail)} under another name (CLAP and the audio "
                f"agree); one copy stays ({tail})")
    if reason == "copy":
        where = place_of(detail) if place_of else None
        tail = f"in the master: {where}" if where else f"{cat} kept it"
        return (f"the same recording as {name_of(detail)} (another edition, or a shorter cut of it; "
                f"CLAP and the audio agree); one copy stays ({tail})")
    if reason == "dup_source":
        where = f" (it stays in {detail})" if detail else ""
        return (f"another category picked the same file and keeps it{where}: a file goes in one "
                f"category only")
    if reason == "twins" and detail is not None:
        where = place_of(detail) if place_of else None
        if where:
            return f"a byte-identical copy of {name_of(detail)}, which the master holds ({where})"
        return f"a byte-identical copy of {name_of(detail)}, which {cat} kept as a candidate"
    if reason == "too_harmonic":
        return f"failed {gate_line(reason, detail, doc)}"
    if reason == "tempo_range" and detail:
        return f"its tempo is outside {gate_line(reason, detail, doc)}"
    if reason == "vendor_capped":
        return (f"over the per-vendor share: {detail} has more than its share of {cat}'s "
                f"candidates (VENDOR_MAX_SHARE)")
    if reason == "pack_capped" and detail:
        return f"over the per-pack share: {detail} already gives {cat} its share (INSTRUMENT_PACK_MAX_SHARE)"
    if reason == "gated_out":         # ("harmonic": a build from before the harmonicity gate's own reason)
        gate = {"clap": f"{cat}'s CLAP gate (it sounds less like {cat} than its anti-prompts)",
                "harmonic": f"{cat}'s harmonicity gate (too tonal)"}.get(detail, f"{cat}'s gate")
        return f"failed {gate}"
    if reason == "over_budget":
        return (f"over budget: {cat} kept {doc.get('files', '?')} of its {doc.get('kept', '?')} "
                f"candidates (budget {doc.get('budget', '?')}); the folders' spread picks chose others")
    if reason == "too_long" and detail:
        return f"over {cat}'s length cap ({detail} s)"
    if reason == "mostly_silent" and detail:
        return (f"mostly silence: {detail[0]:.0%} of the loop is silent (before its first and after "
                f"its last sound, and its longest gap), over {cat}'s {detail[1]:.0%} "
                f"(LOOP_SILENT_SHARE_MAX)")
    if reason == "note_gated" and detail:
        return f"its note is outside {cat}'s range (MIDI {detail[0]} to {detail[1]})"
    if reason == "duration" and detail:
        return f"its length is outside {cat}'s window ({detail[0]} to {detail[1]} s)"
    if reason == "named_elsewhere" and detail:
        return f"named as a {detail} sound"
    if reason == "drum_folder":
        went = f" ({detail}, as a classifier has it)" if detail else ""
        return (f"a drum hit: its folder names drum hits and its name no instrument, so it's a "
                f"drum's{went}, not {cat}'s (DRUM_HITS_FOLDER_RE)")
    if reason == "key_noise":
        return (f"a key or pedal noise recorded beside an instrument's notes, not a note: out of "
                f"{cat} (KEY_NOISE_NAME_RE)")
    if reason == "pack_homed" and detail:
        return f"its pack's home is {detail} (PACK_HOME)"
    if reason == "instr_capped" and detail:
        return f"over the cap for instrument pack {detail}"
    if reason == "many_onsets" and detail:
        return (f"not a single note: {detail[0]:g} onsets, over {cat}'s {detail[1]:g} (a phrase, an arp "
                f"or a loop)")
    if reason == "chain_gated":
        return (f"it reads as a chain of separate sounds (a sample chain), and {cat} takes one "
                f"sound per file")
    if reason == "chord_not_stab":
        return f"a chord, and {cat} takes a chord only as a stab (one hit, at most a few seconds)"
    if reason == "not_one_pitch":
        return f"no single clear pitch ({cat} takes single notes, or chords as stabs)"
    if reason == "style_excluded":
        said = f" (\"{detail}\")" if detail else ""
        return (f"an off-style loop: its path names a style or folder Fourier leaves out of {cat}"
                f"{said}, DRUMLOOP_STYLE_EXCLUDE")
    if reason == "too_quiet":
        lvl = f" (RMS under {detail:g} dBFS)" if isinstance(detail, (int, float)) else ""
        return (f"too quiet: near-silent once trimmed{lvl}, so it was skipped at export; a louder "
                f"take or a normalized copy would be picked")
    if reason == "soft_layers":
        lvl = f" (peak {detail:g} dBFS)" if isinstance(detail, (int, float)) else ""
        return f"too quiet: a soft velocity layer{lvl} of a multisample whose louder take is a candidate"
    if reason == "sibling_capped":
        cap, kept = (detail if isinstance(detail, list) and len(detail) == 2 else ("?", []))
        names = ", ".join(kept[:4]) + (f" and {len(kept) - 4} more" if len(kept) > 4 else "")
        return (f"over its multisample set's cap: at most {cap} notes of one set in a {cat} folder "
                f"(SIBLING_CAP)" + (f"; the folder keeps {names}" if names else ""))
    if reason == "one_note_per_c":
        kept, c = (detail if isinstance(detail, list) and len(detail) == 2 else ("another note", "C"))
        return (f"retuned to C it would play {c}, which its set already plays in {cat} as {kept} "
                f"(one note per C)")
    if reason == "cross_note":
        kc, kept, c = (detail if isinstance(detail, list) and len(detail) == 3
                       else ("another category", "another note", None))
        return (f"retuned to C it would play {c or 'a C'}, which its set already plays in {kc} as {kept} "
                f"(one note per C across categories)")
    if reason == "round":
        return f"{name_of(detail[1])} took its place in an improvement round: {detail[0]}"
    if reason == "never_pick":
        return "it's on your library's own list of files not to pick (NEVER_PICK)"
    if reason == "never_here":
        return f"your library's own rule keeps it out of {cat} (NEVER_IN)"
    if reason == "sounds_like":
        return (f"it sounds more like {'an' if str(detail)[:1] in 'aeiou' else 'a'} {detail} than what {cat} holds "
                f"(heard by a model your clear file names taught)" if detail
                else f"it doesn't sound like what {cat} holds")
    if reason == "shakers_full":
        return f"a shaker or tambourine: {cat} has its share of them"
    if reason == "one_drum":
        return f"it sounds almost the same as {name_of(detail)}, a hit from the same machine or pack that {cat} took first"
    if reason == "less_sure":
        return f"it may be {cat}'s, but there were enough hits that surely are"
    if reason == "another_drum":
        return "it has another drum in it (treble that goes on after the kick's click), and there were enough kicks without one"
    if reason == "a_loop":
        return f"Live tags it a loop and it plays as one (its name says so, or it is hit more than once and stops while it still sounds): not a single {cat} sound"
    if reason == "folder_says":
        return f"its folder says {detail}, which is believed over its name and tags: not {cat}'s"
    if reason == "same_patch":
        return f"another key, take or setting of the patch {name_of(detail)} speaks for in {cat}"
    if reason == "part_full":
        return f"{cat} takes {detail} of its kind at most (`parts`), and has them"
    if reason == "pack_most":
        return f"its pack may give {cat} {detail} files at most (PACK_MOST), and others of it came first"
    if reason == "patch_dropped":
        return "another key of a patch you rated 1"
    if reason == "static":
        return f"it sits still (its level and brightness hardly move), and {cat} takes the ones that move first"
    if reason == "long_wavetable":
        got = (f" ({detail[0]:g} s, over WAVE_MAX_DUR {detail[1]:g} s)"
               if isinstance(detail, list) and len(detail) == 2 else "")
        return f"a wavetable for a wavetable synth{got}, not a sample to play: out of every category"
    if reason == "fx_folder":
        went = f"; it went to {detail}" if detail else ""
        return (f"an FX folder's sound the classifier hears as FX only: never {cat} "
                f"(FX_FOLDER_NOT){went}")
    if reason == "homed_elsewhere":
        return (f"routed to {detail}" if detail else "routed to no category") + \
            f" (`fourier why` on it says which rule); {cat} no longer takes it"
    if reason == "rated_drop":
        return "you rated it 1: out of every category"
    if reason == "rated_low":
        return "you rated it (or a copy or edition of it) 2: it never comes in new, and leaves when something good can replace it"
    if reason == "rated_misfiled":
        if detail == "@auto":
            return f"Fourier's misfile detector flagged it: out of {cat} (no rating of yours)"
        if isinstance(detail, str) and detail.startswith("@auto:"):
            return (f"the misfile detection flagged {detail[6:]}, a copy or edition of it: out of {cat} "
                    "(no rating of yours)")
        if detail:
            return f"you rated {detail}, of the same multisample set, Misfiled in {cat}"
        return f"you rated it Misfiled in {cat}"
    if reason == "not_instrument":
        by = {"pack": "its pack", "name": "its name", "tags": "Live's tags", "sound": "its sound (CLAP)"}
        return f"not {cat}'s instrument by {by.get(detail, 'its pack, name or sound')}"
    if reason == "not_phrase":
        return f"not a musical phrase (marked as one, in whole bars): {cat} holds phrases only"
    if reason == "not_wave":
        return f"not a single-cycle wave (a wave folder's file no longer than WAVE_MAX_DUR): {cat} holds waves only"
    if reason == "not_scratch_named":
        return f"not named as a scratch: {cat}'s scratches are named ones"
    if reason == "noise_named":
        return f"its name has a word {cat} leaves out (the category's noise words)"
    if reason == "not_analyzed":
        return "not analyzed yet (no CLAP embedding in the index)"
    if reason == "ir_preview":
        return f"a {detail or 'impulse response, preview or demo'}, not a sample to play"
    if reason == "hygiene":
        return f"{detail or 'clipped or over a minute long'}: never picked"
    if reason == "missing":
        return "gone from the library (moved, renamed or deleted, or no longer in the database)"
    if reason == "not_candidate":
        return f"no longer a {cat} candidate: its labels, Live tags or pack no longer offer it there"
    if reason == "category_empty":
        return f"{cat} was left empty (too few samples for its minimum of {detail})"
    words = FILTER_WORDS.get(reason)
    return f"left out by {reason}" + (f" ({words})" if words else "")
