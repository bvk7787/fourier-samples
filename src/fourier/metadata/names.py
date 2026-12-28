"""What a sample's path and Fourier's own measurements say about it, for curation's name
rules (packs/rules.py, packs/curate/) and the resolver's one-shot / loop
(metadata/resolve.py). Sononym classifies; these read the words of a file's name and folders
(config/providers/path.yaml) and its shape from the audio.

  path_labels    canonical labels from the library-relative path. The file's own name and
                 folder speak first; the folders above them (pack and vendor names) only when
                 those two give none. One-shot / loop words count only in the file's name and
                 its folder (shape_labels), never in a vendor's or pack's name ("Breaks and
                 Hits/Kicks/Kick 01")
  path_bpm       a tempo written in the name ("174bpm")
  audio_class    the shape of a sample from Fourier's measurements (sample_features): a loop
                 when it's long with several events, or long with several onsets (a groove with
                 no silence between its hits) unless it is sustained (mostly harmonic, slow
                 onsets: a pad); a one-shot when it's a single event (however long)
  audio_label    audio_class, except that a loop guess yields to the file's own name or
                 folder when they name an instrument or FX sound and no loop ("FX/Riser 04"
                 with onsets is a riser)
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

import yaml

from .vocab import CANONICAL, PROVIDERS_DIR

CLASSES = ("class.oneshot", "class.loop")
_BPM = re.compile(r"(?<!\d)(\d{2,3}) ?bpm(?![a-z])", re.I)

# the audio shape rules (audio_class): events are counted between silences, onsets by librosa
# (sample_features.onset_rate_hz); a file longer than ONSET_LOOP_MIN_S with at least
# LOOP_MIN_EVENTS onsets, at ONSET_LOOP_MIN_HZ or more, is a loop even with no silent gap
LOOP_MIN_S, LOOP_MIN_EVENTS, ONESHOT_MAX_S = 1.0, 4, 1.5
ONSET_LOOP_MIN_S, ONSET_LOOP_MIN_HZ = 1.5, 1.0
# ...unless it is sustained: mostly harmonic (HPSS, SUSTAINED_HPR or more), its onsets slower
# than SUSTAINED_MAX_HZ and no silence between them (a pad that changes chords, a swell): a
# one-shot, however long, as a single long event is
SUSTAINED_HPR, SUSTAINED_MAX_HZ = 0.8, 2.0

# A folder that says nothing about its files (a format, "Samples"): the one above it speaks
# for them when a file's shape is read (shape_scope)
_GENERIC_WORDS = frozenset({"wav", "wavs", "wave", "aif", "aiff", "flac", "mp3", "ogg", "audio",
                            "sample", "samples", "file", "files", "sound", "sounds", "bit", "khz",
                            "k", "format", "formats"})
# the drums a file's own name can name (path.yaml's labels): that name beats a folder's
# loop word ("Breaks/Kick 01" is a kick)
DRUM_HIT_LABELS = frozenset({"kick", "snare", "clap", "hat"})
# the instrument and FX sounds a file's own name or folder can name (path.yaml's labels, and
# every fx.*): that name beats a loop guess from the audio alone (audio_label)
SOUND_LABELS = frozenset({"bass", "lead", "keys", "pad", "stab", "bell", "blip", "zap", "scratch", "vocal"})


STRONG, WEAK, NEAR = "strong", "weak", "near"
_SECTIONS = {"weak": WEAK, "near_only": NEAR}


@lru_cache(maxsize=None)
def path_rules() -> tuple:
    """((canonical label, compiled regex, kind), ...) from config/providers/path.yaml: kind
    "strong" (the label's own list), "weak" (under `weak:`, a word that describes as often as
    it names: it gives its label only when no strong word in the same place gives one) or
    "near" (under `near_only:`, a weak word that counts in the file's name and folder but not
    in the folders above, where it's usually a pack name)."""
    doc = yaml.safe_load((PROVIDERS_DIR / "path.yaml").read_text()) or {}
    out = []

    def add(label, pats, kind):
        if label not in CANONICAL:
            raise ValueError(f"path.yaml: {label!r} is not a canonical label")
        out.append((label, re.compile("|".join(f"(?:{p})" for p in pats), re.I), kind))

    for key, val in doc.items():
        if key in _SECTIONS:
            for label, pats in (val or {}).items():
                add(label, pats, _SECTIONS[key])
        elif key != "not_words":
            add(key, val, STRONG)
    return tuple(out)


@lru_cache(maxsize=None)
def _not_words():
    """Case-sensitive words dropped before matching (path.yaml `not_words`): a name that
    isn't the thing it spells, like an all-caps TOM, a drum machine."""
    doc = yaml.safe_load((PROVIDERS_DIR / "path.yaml").read_text()) or {}
    pats = doc.get("not_words") or []
    return re.compile("|".join(f"(?:{p})" for p in pats)) if pats else None


# a name's words: separators, then letters from digits ("kick01", "BD01", "808Kick"; a
# plural "s" after a number stays on it: "808s"), then camelCase ("HiHat" -> "Hi Hat")
_SEPARATORS = re.compile(r"[/_\-.()\[\]]+")
_LETTER_DIGIT = re.compile(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])(?![sS](?![A-Za-z]))")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")


def words_of(text: str) -> str:
    """The text the path rules match: separators as spaces, letters split from digits and
    camelCase split, after the case-sensitive not_words are dropped."""
    words = _LETTER_DIGIT.sub(" ", _SEPARATORS.sub(" ", text or ""))
    nw = _not_words()
    words = nw.sub(" ", words) if nw else words
    return _CAMEL.sub(" ", words)


def _matches(text: str, near: bool) -> set:
    words = words_of(text)
    got = {kind: set() for kind in (STRONG, WEAK, NEAR)}
    for label, rx, kind in path_rules():
        if (near or kind != NEAR) and rx.search(words):
            got[kind].add(label)
    strong, weak = got[STRONG], got[WEAK] | got[NEAR]
    shape = {x for x in strong | weak if x in CLASSES}
    return shape | ((strong - shape) or (weak - shape))


def path_labels(rel_path: str) -> set:
    """Canonical labels a library-relative path suggests. The file's own name and folder
    speak first: the folders above them (pack and vendor names, "Synth Drums") give a
    category only when those two give none. One-shot / loop come from the file's name and
    its folder only (shape_labels)."""
    parts = (rel_path or "").split("/")
    near, far = _matches("/".join(parts[-2:]), True), _matches("/".join(parts[:-2]), False)
    return shape_labels(rel_path) | ((near - set(CLASSES)) or (far - set(CLASSES)))


def _generic_folder(name: str) -> bool:
    """A folder named for a format or as "Samples" ("WAV", "24-bit WAV Files", "Samples")."""
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", name.lower())
    return bool(words) and any(w in _GENERIC_WORDS for w in words) and all(
        w in _GENERIC_WORDS or w[0].isdigit() for w in words)


def shape_scope(rel_path: str) -> tuple[str, str]:
    """(the file's name, its folder): the text a file's shape and Live-tag words are read
    from. A generic folder ("WAV", "Samples") hands over to the one above it; the folders
    above that are vendor and pack names, which describe a whole pack, not this file."""
    parts = [p for p in (rel_path or "").split("/") if p]
    if not parts:
        return "", ""
    name, folders = parts[-1], parts[:-1]
    while folders and _generic_folder(folders[-1]) and len(folders) > 1:
        folders = folders[:-1]
    return name, (folders[-1] if folders else "")


def drum_hit_named(filename: str) -> bool:
    """The file's own name names a drum hit (a kick, snare, clap or hat)."""
    stem = os.path.splitext(os.path.basename(filename or ""))[0]
    return bool(_matches(stem, True) & DRUM_HIT_LABELS)


def shape_labels(rel_path: str) -> set:
    """One-shot / loop from the file's name, else its folder (shape_scope); a file whose
    own name names a drum hit takes no loop from its folder ("Breaks/Kick 01": the audio
    says)."""
    name, folder = shape_scope(rel_path)
    own = _matches(os.path.splitext(name)[0], True) & set(CLASSES)
    if own:
        return own
    got = _matches(folder, True) & set(CLASSES) if folder else set()
    return got - {"class.loop"} if drum_hit_named(name) else got


def near_labels(rel_path: str) -> set:
    """The category labels (no shape) the file's own name and folder give (shape_scope)."""
    name, folder = shape_scope(rel_path)
    return _matches(f"{os.path.splitext(name)[0]} {folder}", True) - set(CLASSES)


def names_a_sound(rel_path: str) -> bool:
    """The file's own name or folder names an instrument or FX sound (SOUND_LABELS, fx.*)."""
    return any(lab in SOUND_LABELS or lab.startswith("fx.") for lab in near_labels(rel_path))


def path_bpm(rel_path: str) -> float | None:
    m = _BPM.search(rel_path or "")
    bpm = float(m.group(1)) if m else None
    return bpm if bpm and 50 <= bpm <= 250 else None


def audio_class(duration_s, n_events, onset_rate_hz=None, harmonicity=None) -> str | None:
    """A loop: long, with several events, or (events are counted between silences, and a
    groove may have none) longer than ONSET_LOOP_MIN_S with several onsets at a steady
    rate, unless it is sustained (harmonicity, the harmonic share of its energy, at least
    SUSTAINED_HPR and onsets slower than SUSTAINED_MAX_HZ: a pad changing chords). A
    one-shot: a single event however long (a pad, a crash), or short when the events weren't
    counted. Anything else: no call."""
    if duration_s is None:
        return None
    if n_events is None:
        return "class.oneshot" if duration_s < ONESHOT_MAX_S else None
    if duration_s >= LOOP_MIN_S and n_events >= LOOP_MIN_EVENTS:
        return "class.loop"
    sustained = (harmonicity is not None and harmonicity >= SUSTAINED_HPR
                 and onset_rate_hz is not None and onset_rate_hz < SUSTAINED_MAX_HZ)
    if onset_rate_hz is not None and duration_s > ONSET_LOOP_MIN_S and not sustained \
            and onset_rate_hz >= ONSET_LOOP_MIN_HZ and onset_rate_hz * duration_s >= LOOP_MIN_EVENTS:
        return "class.loop"
    if n_events <= 1:
        return "class.oneshot"
    return None


def audio_label(rel_path: str, duration_s, n_events, onset_rate_hz=None, harmonicity=None) -> str | None:
    """The shape from the audio: audio_class, except that a loop guess from the audio alone
    yields to the path: a file whose own name or folder names an instrument or FX sound
    (names_a_sound) and has no loop word (shape_labels) is that sound, a one-shot. A riser,
    a pad or a bassline has onsets and no silent gap, as a groove has. A loop cut to a tempo
    its path states (on_path_grid: "Pack 125bpm/Bass/Lines/Riff A.wav") stays a loop."""
    cls = audio_class(duration_s, n_events, onset_rate_hz, harmonicity)
    if cls == "class.loop" and not shape_labels(rel_path) and names_a_sound(rel_path) \
            and not on_path_grid(rel_path, duration_s):
        return "class.oneshot"
    return cls


GRID_TOL_S = 0.010       # how far off a whole beat a file cut to its tempo's grid may end
GRID_MIN_BEATS = 4


_SHOTS_DIR = re.compile(r"(?<![a-z])shots?(?![a-z])", re.I)
# a file's own name that calls it one sound ("Synth Stab 03", "Brass Hit 2", "Pad Chord C",
# "Bass Note 4"): a held note bounced at whole bars stays a one-shot, whatever tremolo or a
# filter sweep made the audio hear. Only the singular word counts: a name with a plural
# ("Chord Stabs Am", "House Hits", "Notes", "Chords") names a phrase of them, and a loop
# word in the name ("Stab Loop") doesn't count either.
_ONESHOT_NAME = re.compile(r"(?<![a-z])(?:stab|hit|shot|one ?shot|note|chord)(?![a-z])", re.I)
_ONESHOTS_NAME = re.compile(r"(?<![a-z])(?:stabs|hits|shots|notes|chords)(?![a-z])", re.I)


def oneshot_named(rel_path: str) -> bool:
    """The file's own name calls it one sound (_ONESHOT_NAME) and has no plural of one
    (_ONESHOTS_NAME) and no loop or phrase word."""
    from ..packs.curate_config import PHRASE_LOOP_DIR_RE
    stem = re.sub(r"[_-]+", " ", os.path.splitext(os.path.basename(rel_path or ""))[0])
    stem = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", stem)
    return (bool(_ONESHOT_NAME.search(stem)) and not _ONESHOTS_NAME.search(stem)
            and not PHRASE_LOOP_DIR_RE.search(stem))


def oneshot_folder(rel_path: str) -> bool:
    """A folder of the path names single sounds ("One Shots", "Hits", "Shots", "Chords",
    curate_config.PHRASE_ONESHOT_DIR_RE) and no loops ("Chord Loops" names loops)."""
    from ..packs.curate_config import PHRASE_LOOP_DIR_RE, PHRASE_ONESHOT_DIR_RE
    return any((PHRASE_ONESHOT_DIR_RE.search(f) or _SHOTS_DIR.search(f)) and not PHRASE_LOOP_DIR_RE.search(f)
               for f in (rel_path or "").split("/")[:-1])


def on_path_grid(rel_path: str, duration_s) -> bool:
    """The file lasts a whole number of beats, GRID_MIN_BEATS or more (within GRID_TOL_S), at
    a tempo its path states ("Pack 125bpm/Synth Q1/Riff A-01.wav", 1.920 s), its name states
    no note and names no drum hit, and no folder or word of its path calls it a one-shot
    (oneshot_folder, shape_labels, oneshot_named): a loop cut to its pack's grid. A note
    bounced at exactly a bar names its note ("Bass E3"), calls itself one sound ("Synth Stab
    03") or sits in a one-shot folder ("Pack 124bpm/One Shots/Synths"), so it stays a note."""
    bpm = path_bpm(rel_path)
    if not bpm or not duration_s:
        return False
    if oneshot_folder(rel_path) or "class.oneshot" in shape_labels(rel_path) or drum_hit_named(rel_path) \
            or oneshot_named(rel_path):
        return False
    beats = duration_s * bpm / 60.0
    if round(beats) < GRID_MIN_BEATS or abs(beats - round(beats)) * 60.0 / bpm > GRID_TOL_S:
        return False
    stem = os.path.splitext(os.path.basename(rel_path))[0].replace("_", " ")
    return not _note_hits(stem)


# a note with its octave: on its own ("C#3", "Cs4") or glued to a lowercase patch name
# ("warmpadF#3"; not after a capital, so a model code isn't a note), or lowercase with a
# sharp ("g#3"), or lowercase as the name's last token ("Pad_e3", "Qz_b1") or before a
# sampler's hex code ending it ("Pad_g#36b00ff"). Not inside a vendor code either: never
# after a digit, and a word boundary after it, so a code's letters don't read as the root
# ("XY4zork_03" has no note)
_NOTE_TOKEN = re.compile(r"(?<![A-Z0-9])(?<![A-Za-z][A-Z])([A-G])(#|b|s)?(-?\d)(?![0-9A-Za-z])"
                         r"|(?<![A-Za-z0-9])([a-g])(#)(\d)(?![0-9A-Za-z])"
                         r"|(?<![A-Za-z0-9#])([a-g])(#|b|s)?(\d)(?:(?=[0-9a-f]*[a-f])[0-9a-f]{4,8})?$")


def _note_hits(probe):
    """The notes a name (with "_" as spaces) states: _NOTE_TOKEN's matches, less a pack or
    device code leading the name (a letter and a digit before a separator: "E7 qzv 052 e3",
    "G5 Zorbs 08"). A name that really starts with its note loses little: a measured root
    (Sononym's, pYIN's) still takes it to C."""
    m = list(_NOTE_TOKEN.finditer(probe))
    if m and m[0].start() == 0 and m[0].end() == 2 and probe[2:3] in (" ", "-"):
        m = m[1:]
    return m


# a kick in a name
KICK_WORD = r"kick|(?<![a-z])(?:bd|kiks?(?![a-z]))|bass[ _-]?drum"
# a tom in a name (always with this case, whatever the pattern around it ignores): never "TOM" in
# capitals, which is also a drum machine's name
TOM_WORD = r"(?-i:(?<![A-Za-z])(?:Tom|tom|Toms|toms)(?![a-z]))"


def tom_beside(own: str) -> str:
    """The pattern of a name that says tom to a category whose own word is `own`: the word, or TOM
    in capitals when a size comes before it or the name doesn't say `own` ("LOW TOM 3" and "LOW TOM
    OH 3" are toms, "Kick Zorbl TOM 13" a kick)."""
    capitals = r"(?-i:(?<![A-Za-z])TOMS?(?![A-Za-z]))"
    return (rf"(?:{TOM_WORD}|(?<![a-z])(?:lo|low|mid|hi|high|floor|rack)[ _-]?(?-i:TOMS?(?![A-Za-z]))"
            rf"|^(?!.*(?:{own})).*?{capitals})")
