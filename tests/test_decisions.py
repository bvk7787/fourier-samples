"""No sound goes to another category, or for another reason, unless the pull request says so.

    python tests/test_decisions.py            what moved against tests/data/decisions/expected.tsv
    python tests/test_decisions.py --update   writes the new answer there; its diff is the record

It runs Fourier's own routing and selection over about 8,300 invented sounds and stops each category once its pool
is chosen, before folders, names and audio. Everything is drawn by hash, and what a learned model or an audio file
would say is given, so every machine gets the same answer. The words are typed here, not read from the rules, so
that a word dropped from a rule still has its case.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "decisions"
LIB = "/nowhere/SampleLibrary"          # no such folder: a run can't read a real sound
PACKS = [f"{v}/One" for v in ("Acme", "Northwind", "Zorbl", "Qzv Works", "Plim", "Fenk", "Drovo", "Oskit")]
JUNK = ["Vqx", "Zorbl", "Qzv", "Plim", "Drovo", "Mirel", "Oskit", "Yarn", "Fenk", "Tulo"]

# kind: names | Sononym's category | Live's tag | folder | seconds | what CLAP hears | what the ear hears | category
KINDS = {k: (n.split(","), *r) for k, n, *r in (x.split("|") for x in """
kick|Kick,BD,Bass Drum,Kik|Perc Kicks|Kick|Kicks|0.4|kick punchy deep|kick -|KICKS
snare|Snare,SD,Snr|Perc Snares|Snare Hit|Snares|0.3|snare tight fat|snare -|SNARES
rim|Rimshot,Rim,Side Stick|Perc Snares|Rim|Rims|0.2|rimshot rim snare|rim -|
clap|Clap,Handclap|Perc Claps|Clap|Claps|0.3|clap dry layered|clap -|CLAPS
snap|Snap,Finger Snap|Perc Snips & Snaps|Clap|Snaps|0.2|clap single hand snap|clap -|
hat|Hat,HH,Closed Hat,Open Hat,OH|Perc Hats & Shakers|Closed Hihat|Hats|0.2|hat closed hi|hat -|HATS
shaker|Shaker,Tambourine,Maraca|Perc Hats & Shakers|Shaker|Shakers|0.3|shaker hit tambourine|perc -|
tom|Tom,Floor Tom,High Tom|Perc Toms|Low Tom|Toms|0.6|tom floor acoustic|tom -|TOMS
cymbal|Crash,Ride,Splash,China|Perc Cymbal Crashes|Crash|Cymbals|2.0|cymbal crash ride|cymbal fx|CYMBALS
conga|Conga,Bongo,Timbale,Djembe|Perc Bongos & Congas|Conga|Percussion|0.4|conga bongo hit djembe|perc -|PERC
wood|Woodblock,Clave,Guiro|Perc Wood Hits|Wood|Percussion|0.3|woodblock clave hit|perc -|
cowbell|Cowbell,Agogo|Perc Metal Hits|Cowbell|Percussion|0.4|cowbell agogo bell hit|perc string|
bass|Bass,Sub,Reese,Acid Bass|Tone Bass & LowKeys|Synth Bass|Bass|1.5|bass sub deep|tone bass|SUB
lead|Lead,Pluck,Arp Lead,Synth|Tone Leads & MidHiKeys|Lead|Leads|1.5|lead saw synth pluck|tone lead|SYNTH
bell|Bell,FM Bell|Tone Triangles & Bells|Bell|Bells|2.0|bell synth fm|tone lead|
pad|Pad,Warm Pad,Drone|Tone Pads & Textures|Pad|Pads|8.0|pad warm drone texture|tone pad|PADS
stab|Stab,Chord Stab,Orch Hit|Tone Stabs & Orch. Hits|Synth Keys|Stabs|0.8|stab chord hit rave|tone stab|STABS
chord|Chord,Cmaj7,Min7 Chord|Tone Leads & MidHiKeys|Synth Keys|Chords|1.8|chord synth stab|tone stab|
blip|Blip,Bleep,Zap|Tone Blips & HighKeys||Blips|0.2|blip bleep 8-bit|tone lead|BLIPS
zap|Zap,Laser Zap|Perc Zaps & Blips|Sound FX|Zaps|0.3|laser zap blip|tone fx|
vox|Vox,Vocal,Shout,Voice|Tone Voice & Acapella|Solo Voice|Vocals|1.2|vocal shout female|voice voice|VOX
choir|Choir,Choir Aah,Oohs|Tone Voice & Acapella|Choir|Choir|3.0|choir pad vocal|voice voice|
riser|Riser,Uplifter,Build Up|XFX Sweeps & Lasers|Sweep|Risers|4.0|riser build-up sweep|tone fx|FX
downlifter|Downlifter,Sweep Down,Fall|XFX Whooshes & Whips|Sweep|FX|3.0|downlifter fall sweep|tone fx|
impact|Impact,Boom,Explosion|XFX Explosions & Shots|Impact|Impacts|2.5|boom explosion impact|tone fx|
noise|Noise,Vinyl Noise,Hiss|XFX Noise & Distortion|Noise|Noise|3.0|white noise sweep|tone atmos|
foley|Foley Door,Paper Scrunch|XFX Cracks & Rustle|Field & Foley|Foley|1.0|vinyl crackle foley|tone atmos|
scratch|Scratch,Baby Scratch,Turntable|Perc Vinyl Scratches|Sound FX|Scratches|0.6|record scratch|tone fx|
piano|Piano,Grand Piano,Upright Piano|Tone Leads & MidHiKeys|Piano|Piano|3.0|grand piano note|tone keys|PIANO
epiano|Rhodes,Wurlitzer,Clavinet|Tone Leads & MidHiKeys|Electric Piano|Keys|2.5|rhodes electric piano note|tone keys|
organ|Organ,Hammond,Farfisa|Tone Leads & MidHiKeys|Organ|Organ|2.5|organ note|tone keys|
strings|Violin,Cello,Viola,Pizzicato|Tone Pads & Textures|Violin|Strings|3.0|lush strings string|tone string|
wind|Flute,Clarinet,Trumpet,Sax|Tone Leads & MidHiKeys|Flute|Winds|2.0|airy woodwinds brass|tone wind|ACOUSTIC
guitar|Guitar,Banjo,Harp,Mandolin|Tone Leads & MidHiKeys|Acoustic Guitar|Guitar|2.0|acoustic guitar note|tone string|
mallet|Kalimba,Marimba,Xylophone,Glockenspiel|Tone Triangles & Bells|Misc Mallets|Mallets|1.5|bright mallets bell|perc string|
""".split("\n") if x)}
SON, TAG, FOLDER, SECS, CLAP, EAR, HOME = range(1, 8)

# every instrument, drum and effect word a rule might read, one at a time; then names that only look like one
WORDS = """guitar|zither|lyre|harp|harpsichord|banjo|sitar|koto|mandolin|ukulele|cigar box|cigarbox|bouzouki|oud|balalaika
dulcimer|lute|violin|viola|cello|contrabass|double bass|upright bass|acoustic bass|string|strings|pizz|bowed|arco|erhu|kora
nylon gtr|steel string|nylon|flute|clarinet|oboe|bassoon|sax|saxophone|recorder|harmonica|accordion|kazoo|melodica|ocarina
pan pipe|panpipe|trumpet|trombone|tuba|horn|french horn|horns|brass|woodwind|whistle|air horn|fog horn|car horn|siren|xylo
xylophone|marimba|arimba|vibraphone|vibes|glock|glockenspiel|kalimba|thumb piano|mbira|music box|musicbox|toy piano|toypiano
steel drum|steelpan|steel pan|celesta|celeste|gamelan|chime|chimes|tubular|church bell|churchbell|hand bell|handbell
singing bowl|tibetan|bell tree|handpan|hang drum|hangdrum|cello harmonics|clavinet|the clav|clav|clave|claves|ah vox|timpani
gong|triangle|cowbell|agogo|conga|bongo|timbale|woodblock|wood block|cabasa|guiro|maraca|shaker|tambourine|tamborine|tamb
djembe|tabla|vibraslap|cajon|udu|kick|kik|bd|bass drum|snare|snr|sd|rim|rimshot|side stick|cross stick|clap|handclap|snap
finger snap|hat|hi-hat|hihat|hh|ch|oh|open hat|closed hat|pedal hat|tom|toms|rototom|crash|ride|splash|china|cymbal|zap
laser|blip|bleep|beep|coin|piano|pianet|rhodes|wurli|wurlitzer|organ|hammond|drawbar|farfisa|leslie|e-piano|ep|keys|bass|sub
reese|303|acid|808|wobble|growl|lead|pluck|arp|saw|square|supersaw|hoover|pad|drone|texture|atmos|swell|stab|stabs|stb
orch hit|orchestra hit|brass hit|string hit|horn hit|organ hit|choir hit|synth hit|chord hit|rave hit|chord|chords|maj7|min7
sus4|dim|vox|vocal|voice|choir|aah|ooh|shout|spoken|vocoder|talkbox|riser|uplifter|uplift|rise|build up|sweep|sweep up
downlifter|fall|sweep down|whoosh|impact|boom|explosion|noise|vinyl|hiss|foley|rain|wind|thunder|crackle|glitch|scratch
scratches|transformer|turntable|rewind|record stop|spinback|tape stop|reverse|key release|pedal noise|damper noise|key click
release|preview|demo|one shot|loop|fill|break
c sharp|sharp lead|greedy lead|picked bass|slap bass|the clave|subtle|brasserie|stringent|chord tom|hatch|padlock|claptrap
kickback|tomorrow|bellow|riding|organic|pianissimo|leader|voxel|scratchy lead|choirmaster|snapshot|crashing bass|harpoon
flutey pad|hornet|guitarish lead|celloesque|blipvert|stable|coil bass|sweeper|bassline""".replace("\n", "|").split("|")


def h(*key) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, key)).encode()).digest()[:8], "big")


def pick(seq, *key):
    return seq[h(*key) % len(seq)]


def _unit(v):
    return v / np.linalg.norm(v)


def _signs(key):
    return np.unpackbits(np.frombuffer(hashlib.sha256(key.encode()).digest(), np.uint8)).astype(np.float64) * 2 - 1


def embed_text(text):
    """Stands in for CLAP: a bag of words, so phrases that share words are alike."""
    return _unit(sum(_signs("w:" + w) for w in re.findall(r"[a-z0-9]+", text.lower())) + 1e-6).astype(np.float32)


class Library:
    def __init__(self):
        self.sounds, self.emb, self.said, self.held, self.last = {}, [], {}, {}, defaultdict(list)

    def add(self, rel, kind, *, son="=", tags="=", cls=("OneShot",), secs=None, heard=None, blur=None, like=None, take=None,
            bytes_of=None, said=None, was=None, **facts):
        """One sound; kind fills in what isn't said, and son / tags None is a classifier that says nothing. like: the sound
        it's close to; take: the recording it's a copy of; bytes_of: ...a byte copy of. said: its rating, or "held".
        was: the category it had in the last build. facts: measurements."""
        if rel in self.sounds:
            return
        k = KINDS[kind]
        son = [k[SON]] if son == "=" else son or []
        tags = [k[TAG]] if tags == "=" and k[TAG] else tags if isinstance(tags, list) else None if tags is None else []
        secs = float(k[SECS]) * (0.7 + h("d", rel) % 60 / 100) if secs is None else secs
        v = embed_text(heard or k[CLAP]) + (0.25 + h("b", rel) % 100 / 130 if blur is None else blur) * _unit(_signs("n:" + (like or rel)))
        self.emb.append((_unit(_unit(v) + 0.05 * _unit(_signs("m:" + rel))) if like else _unit(v)).astype(np.float32))
        tone = any(s.startswith("Tone") for s in son)
        self.sounds[rel] = dict(
            kind=kind, take=take or rel, duration_s=round(secs, 4), sample_rate=44100, channels=1, bit_depth=16,
            file_format="wav", file_size_bytes=1000, file_hash=hashlib.sha256((bytes_of or rel).encode()).hexdigest(),
            ableton_tags=None if tags is None else ["Loop" if "Loop" in cls else "One Shot", *tags], classes=list(cls), categories=son,
            brightness=0.2 + h("br", rel) % 60 / 100, noisiness=0.3, harmonicity=0.8 if tone else 0.3, crest_factor=4.0,
            peak_db=-1.0, attack_time_ms=5.0, decay_time_ms=secs * 700, sub_weight=0.2, is_clipped=0, onset_rate_hz=1 / max(secs, 0.5),
            chroma_concentration=2.5 if tone else 1.0, spectral_flatness_mean=0.3, rms_mean=0.1, dc_offset_ratio=0.0, n_events=1,
            bpm_reliable=0, clap_model="stand-in") | facts
        if said:
            self.said[rel] = said
        if was:
            self.last[was].append(rel)


def _plain(L):
    """Sounds everything agrees on, some of them in the last build."""
    for (kind, k), p, n in itertools.product(KINDS.items(), range(8), range(2)):
        L.add(f"{PACKS[p]}/{k[FOLDER] if p % 3 else 'One Shots'}/{pick(JUNK, kind, p, n)} {k[0][(p + n) % len(k[0])]}{' C3' * (n % 2)} {n}{p}.wav",
              kind, was=k[HOME] if h("was", kind, p, n) % 4 == 0 else None)


def _contested(L):
    """The name, the folder, Sononym and Live each say what they like."""
    for i in range(300):
        a, b, c, d = (pick(list(KINDS), w, i) for w in "abcd")
        t = h("t", i) % 6
        L.add(f"{pick(PACKS, 'p', i)}/{pick([KINDS[b][FOLDER]] * 3 + ['One Shots', 'Drum Hits', 'Drums', 'Sounds'], 'f', i)}/"
              f"{pick(JUNK, 'j', i)}{' ' * (i % 4 > 0)}{pick(KINDS[a][0], 'n', i) if i % 4 else ''}"
              f"{pick(['', ' C3', ' F#2', ' Vqx', ' 120bpm', ' Am', ' 7'], 'tail', i)} {i:03}.wav", pick([a, c, d], "h", i),
              son=None if h("s", i) % 10 == 0 else [KINDS[pick([a, c, c], "s2", i)][SON]] + [KINDS[d][SON]] * (h("s3", i) % 6 == 0),
              tags=None if t == 0 else [] if t == 1 else [KINDS[a if t == 2 else d][TAG] or "Pad"],
              cls=pick([["OneShot"]] * 12 + [["Loop"], [], ["OneShot", "Loop"], ["Loop", "OneShot"]], "c", i),
              secs=float(KINDS[a][SECS]) * pick([0.3, 0.8, 1.0, 1.5, 4.0], "l", i), n_events=pick([1, 1, 1, 1, 1, 2, 3], "e", i),
              chroma_concentration=pick([0.9, 1.4, 1.7, 2.5], "ch", i))


def _words(L):
    """Each word alone: where no classifier helps, where they disagree, with a tag that says little, among drums, on a folder."""
    for w in dict.fromkeys(WORDS):
        t, (a, b), n = w.title(), (pick(PACKS, "wa", w), pick(JUNK, "wb", w)), h(w) % 90 + 10
        L.add(f"{a}/One Shots/{b} {t} 3.wav", "lead", tags=None, secs=1.4, heard=f"{w} note")
        L.add(f"{a}/Sounds/{w.replace(' ', '-')}_{b}.wav", "bell", tags=["Lead"], secs=1.6, heard=f"{w} synth")
        L.add(f"{a}/Sounds/{t} {n}.wav", "lead", tags=[pick(["Misc Plucked", "Misc Strings", "Misc Woodwind", "Misc Mallets"], w)], secs=1.5)
        L.add(f"{a}/Drums/{b}{t.replace(' ', '')}.wav", "cowbell", tags=["Sound FX"], secs=0.5, heard=f"{w} hit")
        L.add(f"{a}/{t}/{b} {n}.wav", "bass", tags=["Lead"], secs=1.0, heard=w)


def _pairs(L):
    """Two kinds at once: both named, or one named by the folder and voted as the other, or both and a third voted too."""
    for a, b in itertools.permutations(KINDS, 2):
        A, B, i = KINDS[a], KINDS[b], h("i", a, b) % 90 + 10
        n, m, p = pick(A[0], "pa", a, b), pick(B[0], "pb", a, b), pick(PACKS, "pp", a, b)
        if i % 3 == 0:
            L.add(f"{p}/Sounds/{n} {m} {i}.wav", a, tags=[B[TAG]] if B[TAG] and i % 2 else "=", blur=0.3)
        elif i % 3 == 1:
            L.add(f"{p}/{B[FOLDER]}/{pick(JUNK, 'pj', a, b)} {i}.wav", a, tags="=" if i % 2 else [], blur=0.3)
        else:
            L.add(f"{p}/One Shots/{m}_{n}_{i}.wav", b, son=[A[SON], KINDS[pick(list(KINDS), "p3", a, b)][SON]], blur=0.3)
    # two names that each belong to a naming rule, voted as neither: the rules' order decides
    for a, b in itertools.permutations(("scratch", "piano", "epiano", "organ", "riser", "stab", "chord", "kick", "snare", "conga", "guitar", "wind", "vox"), 2):
        L.add(f"{pick(PACKS, a, b)}/Sounds/{pick(KINDS[a][0], 'fa', b)} {pick(KINDS[b][0], 'fb', a)} {h(a, b) % 900 + 100}.wav",
              pick(("blip", "pad", "cowbell", "lead", "noise", "bass"), a, b), tags=None, secs=float(KINDS[a][SECS]), blur=0.3)


def _edges(L):
    """One sound each side of every limit a measurement can cross."""
    for kind, k in KINDS.items():
        def edge(what, _at=f"{pick(PACKS, 'edge', kind)}/{k[FOLDER]}", _name=k[0][0], _kind=kind, **facts):
            L.add(f"{_at}/{what.format(_name)}.wav", _kind, blur=0.2, **facts)
        for s in (0.05, 2.9, 3.1, 3.9, 4.1, 4.4, 4.9, 5.1, 7.9, 8.1, 9.9, 10.1, 11.9, 12.1, 14.9, 15.1, 19.9, 20.1, 29.9, 30.1, 59.0, 61.0):
            edge(f"Edge {{}} {int(s * 100)}ms", secs=s, onset_rate_hz=1 / s)
        for s in (0.25, 0.5, 3.5, 5.5):
            edge(f"Loops/Edge {{}} {s}", secs=s)
        edge("Edge {} hot", is_clipped=1)
        for n, reg, echo in ((2, 0.5, 0), (3, 0.1, 0), (3, 0.3, 0), (4, 0.1, 1)):
            edge(f"Edge {{}} events {n}{int(reg * 10)}{echo}", n_events=n, event_regularity=reg, event_echo=echo)
        for hits, tag, sure in ((6, 1, 0), (7, 1, 0), (6, 0, 1), (7, 0, 1), (1, 1, 0)):
            edge(f"Edge {{}} hits {hits}{tag}{sure}", tags=[t for t in (k[TAG], "Loop" * tag) if t], secs=1.0, onset_rate_hz=float(hits), bpm_reliable=sure, tempo_bpm=120.0)
        for note in (11, 13, 20, 22, 25, 35, 37, 63, 65, 92, 94, 95, 97, 99, 101):
            edge(f"Edge {{}} pitch {note}", base_note=float(note), base_note_confidence=pick((0.9, 0.6), kind, note))
        for c, har in itertools.product((1.5, 1.7), (0.3, 0.6, 0.9)):
            edge(f"Edge {{}} tone {int(c * 10)}{int(har * 10)}", chroma_concentration=c, harmonicity=har)
        for q, peak in enumerate((-3.0, -18.0, -20.0, -30.0)):                  # one set at four strengths
            edge(f"Layers/Soft {{}} C{q + 1}", peak_db=peak)
        for rms, word in ((0.1, "a"), (0.1, "b"), (0.1, "c"), (0.001, "release"), (0.05, "release loud")):
            edge(f"Takes/{{}} {word}", rms_mean=rms)
    for extra, kind in itertools.product(("Previews", "Demos", "Impulse Responses", "Construction Kit"), ("kick", "lead", "pad", "piano")):
        L.add(f"{PACKS[0]}/{extra}/Vqx {KINDS[kind][0][0]}.wav", kind)


def _crowds(L):
    """More of one thing than a category takes: an instrument word, a vendor, a pack, a patch, a run, copies."""
    for (w, kind), i in itertools.product((("Kalimba", "mallet"), ("Vibraphone", "mallet"), ("Cowbell", "cowbell"), ("Clavinet", "epiano"), ("Ah Vox", "vox"),
                                           ("Choir Aah", "choir")), range(16)):
        L.add(f"{PACKS[i % 8]}/Tuned/{pick(JUNK, w, i)} {w} {i:02}.wav", kind, tags=None if i % 2 else "=")
    for kind, i in itertools.product(("kick", "hat", "bass", "lead", "pad", "vox", "riser", "conga", "stab"), range(34)):
        L.add(f"Zorblax/One/{KINDS[kind][FOLDER]}/{pick(JUNK, 'v', kind, i)} {KINDS[kind][0][0]} {i:03}.wav", kind, blur=0.35)
    for w, kind, i in itertools.chain((("Piano", "piano", i) for i in range(12)), (("Cello", "strings", i) for i in range(25)), (("Oboe", "wind", i) for i in range(60))):
        L.add(f"Drovhall/One/{KINDS[kind][FOLDER]}/{pick(JUNK, w, i)} {pick(JUNK, 'x', w, i // 10)} {w} {i:02}.wav", kind, tags=[w])
    for kind, k in KINDS.items():
        for i in range(2):
            a = f"{PACKS[i]}/{k[FOLDER]}/Copy {k[0][0]} {i}.wav"
            L.add(a, kind, blur=0.6)
            L.add(f"{PACKS[i + 3]}/{k[FOLDER]}/Near {k[0][0]} {i}.wav", kind, blur=0.6, like=a, take=a if i else None)
            L.add(f"{PACKS[i + 4]}/Extras/Same bytes {i} {kind}.wav", kind, blur=0.6, like=a, take=a, bytes_of=a, son=["Perc Kicks"] if i else "=")
        for i, note in enumerate(("C1", "E2", "G2", "C3", "C4", "C6")):         # one patch, many keys
            L.add(f"{PACKS[2]}/{k[FOLDER]}/Set/Longname {k[0][0]} {note}.wav", kind, base_note=24.0 + 9 * i, base_note_confidence=0.9)
        for i in range(12 if k[SON].startswith("Tone") else 0):                 # one long numbered run
            L.add(f"{PACKS[5]}/{k[FOLDER]}/Run/Runner {k[0][0]} {i:03}.wav", kind)


def _loops(L):
    """Drum loops and phrases: whole bars or not, a tempo in the name, the folder, the file, or only measured. And waves."""
    for i in range(130):
        bpm, bars = pick([70, 85, 92, 100, 118, 124, 133, 140, 162, 172, 185, 210], "bpm", i), pick([1, 2, 4, 4, 2, 1.37], "bars", i)
        say = pick(["name", "folder", "none", "acid"], "say", i)
        n, f = f" {bpm}bpm" * (say == "name"), f" {bpm} BPM" * (say == "folder")
        facts = dict(secs=bars * 240 / bpm, tempo_bpm=float(bpm) if i % 5 else None, bpm=float(bpm) if i % 7 else None, bpm_reliable=int(i % 5 > 0),
                     onset_rate_hz=5.0, n_events=pick([1, 8, 16], "ev", i), **(dict(acid_bpm=float(bpm), acid_beats=int(bars * 4)) if say == "acid" else {}))
        L.add(f"{PACKS[i % 8]}/{pick(['Jungle', 'House', 'Trap', 'Lofi', 'Funk', 'Dubstep'], 'style', i)} Drum Loops{f}/{pick(JUNK, 'dl', i)} "
              f"{pick(['Break', 'Drum Loop', 'Hat Loop', 'Perc Loop', 'Amen', 'Beat', 'Groove'], 'dn', i)}{n} {i:03}.wav", "kick", son=None, cls=["Loop"],
              tags=pick([["Drum Loop"]] * 3 + [["Kick", "Snare Hit"], ["Synth Bass"], None], "dt", i), said="held" if i % 9 == 0 else None,
              heard=pick(["drum break", "jungle drum break", "drum loop acoustic", "melodic synth loop", "break"], "dh", i),
              harmonicity=pick([0.2, 0.5, 0.66, 0.7, 0.9], "har", i), **facts)
        name, kind = pick([("Bass Loop", "bass"), ("Acid Line", "bass"), ("Guitar Riff", "guitar"), ("Chord Loop", "chord"), ("Lead Riff", "lead"), ("Pad Loop", "pad")], "tn", i)
        L.add(f"{PACKS[i % 8]}/{pick(['Music Loops', 'Bass Loops', 'Melodies', 'Loops/Chords'], 'tf', i)}{f}/{pick(JUNK, 'tl', i)} {name}{n} {i:03}.wav",
              kind, cls=pick([["Loop"], ["Loop"], ["OneShot"]], "tc", i), harmonicity=0.85, **facts)
    for i, said in itertools.product(range(4), ("held", None)):                 # CLAP can't refuse a loop he agreed to keep
        L.add(f"{PACKS[i]}/Drum Loops/Said {said} Break {i} 120bpm.wav", "kick", son=None, cls=["Loop"], tags=["Drum Loop"], secs=8.0,
              heard="melodic synth loop", said=said, tempo_bpm=120.0, bpm=120.0, bpm_reliable=1, harmonicity=0.2, n_events=16, onset_rate_hz=5.0)
    for i in range(4):
        L.add(f"{PACKS[1]}/Sample Chains/Vqx {i} 120bpm.wav", "kick", son=None, cls=["Loop"], tags=["Drum Loop"], secs=4.0, heard="drum break", tempo_bpm=120.0, bpm=120.0)
    for i, s in enumerate((0.0003, 0.0058, 0.0116, 0.0464, 0.5, 1.9, 2.2, 6.0) * 4):
        L.add(f"{PACKS[i % 8]}/{('Wavetables', 'Single Cycles')[i % 3 // 2]}/{pick(JUNK, 'wv', i)} {pick(['Saw', 'Square', 'Organ', 'Gamelan', 'Kick'], 'wn', i)} {i}.wav",
              "lead", secs=s, heard="saw buzz sine tone")
        L.add(f"{PACKS[i % 8]}/Wavetables/Drumkit/{pick(JUNK, 'wk', i)} Kick {i}.wav", "kick", secs=(0.006, 0.02, 0.3)[i % 3])


def _house(L):
    """What overlay.yaml's library rules and the ratings act on. Each rated sound has one that sounds like it, rated a 3 too beside a 3 or a 4."""
    for kind, k in KINDS.items():
        name = f"{pick(JUNK, 'hr', kind)} {k[0][0]}"
        for pack in ("Drums", "Instruments", "Mirror", "Never", "Few", "Orchestra", "Claimed", "Barred", "Emulator"):
            L.add(f"House {pack}/One/{'Brass/Trombones/' * (pack == 'Orchestra')}{k[FOLDER]}/{name}.wav", kind,
                  bytes_of=f"{PACKS[0]}/{k[FOLDER]}/Copy {k[0][0]} 0.wav" if pack == "Mirror" else None)
        L.add(f"{PACKS[0]}/Sounds/{name} qzvword.wav", kind)
        for i, (verdict, target) in enumerate((("keep", None), ("good", None), ("fine", None), ("drop", None), ("misfiled", None), ("misfiled", "FX"), ("held", None)) * 2 if k[HOME] else ()):
            a = f"{'House Never/One' if i == 12 else PACKS[i % 8]}/{k[FOLDER]}/Said {verdict} {k[0][0]} {i}.wav"
            said = dict(verdict=verdict, category=k[HOME], rated_at="2026-01-01T00:00:00+00:00", source="cli", **({"target": target} if target else {}))
            L.add(a, kind, blur=0.7, said="held" if verdict == "held" else said)
            L.add(a.replace("Said", "Beside"), kind, blur=0.7, like=a, take=a if i > 6 else None, said=dict(said, verdict="good") if verdict in ("keep", "good") else None)


def library():
    L = Library()
    for part in (_plain, _contested, _words, _pairs, _edges, _crowds, _loops, _house):
        part(L)
    return L


def ear(L, model, kinds):
    """The odds ear.py's model (0 drums, 1 tones) would give: mostly right, sometimes unsure, now and then wrong."""
    out = np.zeros((len(L.sounds), len(kinds)), np.float32)
    for n, (rel, x) in enumerate(L.sounds.items()):
        k = KINDS[x["kind"]][EAR].split()[model]
        sure = pick((0.96, 0.96, 0.8, 0.8, 0.6, 0.6, 0.6, 0.42, 0.2), "e2", model, rel)
        out[n, kinds.index(k) if k in kinds else h("e1", model, rel) % len(kinds)] += sure
        out[n, h("e3", model, rel) % len(kinds)] += 1 - sure
    return out


def measured(name, rel):
    """What motion.py would measure: which basses and synths move, which kicks hold another drum, which synths repeat."""
    n = h("m", rel) % 10
    return (-20.0 if n == 9 else -90.0) if name == "treble-KICKS" else ([0.5, 3] if n < 4 else [0.0, 1]) if name == "hits-SYNTH" else [9.0, 1.0] if n < 5 else [0.5, 0.0]


class Spread:
    """Stands in for scikit-learn's KMeans: farthest point first, in whole numbers, the same on every machine and version."""

    def __init__(self, n_clusters, **_):
        self.k = n_clusters

    def fit(self, X):
        Q = np.rint(np.asarray(X, dtype=np.float64) * 1000).astype(np.int64)
        at, near, self.labels_ = [0], ((Q - Q[0]) ** 2).sum(1), np.zeros(len(Q), int)
        while len(at) < self.k:
            at.append(int(np.argmax(near)))
            d = ((Q - Q[at[-1]]) ** 2).sum(1)
            self.labels_[d < near] = len(at) - 1
            near = np.minimum(near, d)
        self.cluster_centers_ = np.asarray(X)[at]
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_


def start(home, config):
    """Points this process at an empty home and one config. Before the first import of fourier."""
    for k in [k for k in os.environ if k.startswith("FOURIER_")]:
        del os.environ[k]
    os.environ.update(FOURIER_HOME=str(home), FOURIER_CONFIG=str(config), FOURIER_DEVICES="none", FOURIER_LIBRARY="SampleLibrary",
                      FOURIER_LOCK_DIR=f"{home}/locks", FOURIER_RUNS_DIR=f"{home}/runs", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    from fourier import layers
    os.environ["FOURIER_RESOLVED_CONFIG"] = str(layers.write(layers.resolve(str(config))))


class _Chosen(Exception):
    pass


def decide(sounds, emb, embed, ratings, previous, measured, same_recording, given_ear=None):
    """{rel: (where it went, the rule and the earlier ones that touched it, what refused it)}, by the rules this process
    imports. sounds: {rel: its columns}, emb a unit row each; previous: a build's manifest. given_ear None: the ear learns here."""
    from fourier.analysis import clap_features
    from fourier.db import models as M, session as S
    from fourier.packs.curate import category as C, copies, homes as H, motion
    from fourier.packs.curate_config import CATEGORIES
    home = Path(os.environ["FOURIER_HOME"])
    (home / "ratings.json").write_text(json.dumps(ratings))
    (home / "builds").mkdir()
    (home / "builds" / "20260101T000000Z.json").write_text(json.dumps(previous))
    ids = {rel: n for n, rel in enumerate(sounds, 1)}
    S.init_db()
    s = S.get_session()
    for table in (M.Sample, M.SononymMeta, M.SampleFeatures):
        cols = set(table.__table__.columns.keys()) - {"id"}
        keys = sorted({k for x in sounds.values() for k in x} & cols)
        s.execute(table.__table__.insert(), [
            {k: x.get(k) for k in keys} | (dict(id=ids[rel], path=f"{LIB}/{rel}", rel_path=rel, filename=os.path.basename(rel))
                                          if table is M.Sample else dict(sample_id=ids[rel])) for rel, x in sounds.items()])
    s.commit()

    # what would open an audio file or a model answers from the case
    clap_features.embed_text = embed
    C.load_index = lambda *a, **k: (np.array(list(ids.values())), emb)
    C.index_stale = lambda *a, **k: (False, len(ids), len(ids))
    motion._measured = lambda paths, name, fn, fits: {p: v for p in paths if (v := measured(name, p[len(LIB) + 1:])) is not None}
    copies._same_recording = lambda a, b: same_recording(a[len(LIB) + 1:], b[len(LIB) + 1:])
    if given_ear:
        import sklearn.cluster
        from fourier.packs.curate import ear as E
        sklearn.cluster.KMeans = Spread
        drums, tones = sorted(E.DRUMS), sorted(E.TONES)
        C.hear = lambda *a, **k: E.Ear(given_ear(0, drums), drums, given_ear(1, tones), tones)

    routes, seen, select = {}, {}, C._select_records
    homes, support, votes = H.compute_homes(s, emb, {i: i - 1 for i in ids.values()}, lambda *a: None, routes=routes)

    def spy(rows, *a, **k):
        k.update(prev={r.path for r in rows}, why={})       # (a reason for every sound, not just past picks)
        seen[cat] = {d["id"] for d in select(rows, *a, **k)[0] if not d.get("rider")}, {r.id for r in rows}, k["why"]
        raise _Chosen
    C._select_records = spy
    for cat in CATEGORIES:
        try:
            C.build_taxonomy(s, cat, str(home / "out"), homes=homes, support=support, votes=votes, log=lambda *a: None)
        except _Chosen:
            pass

    def one(i):
        (rule, own), steps, out = routes[i][:2], routes[i][5:], []
        for c, (pool, offered, why) in seen.items():
            said = [r for r, them in why.items() if i in them and not r.startswith("_")]
            if i not in pool and c == own:
                out += said or ["no_reason" if i in offered else "never_offered"]
            elif i not in pool and CATEGORIES[c]["kind"] not in ("oneshot", "loop"):    # (these choose by name, whatever its home)
                out += [f"{c}:{r}" for r in said if r not in ("homed_elsewhere", "not_phrase", "not_wave", "not_instrument", "not_candidate")]
        return "+".join(c for c in seen if i in seen[c][0]) or "-", " ".join([f"{rule}>{own}", *(x[0] for x in (steps[0] if steps else ()))]), " ".join(sorted(out))
    return {rel: one(i) for rel, i in ids.items()}


def invented():
    L = library()
    ratings = dict(version=1, ratings={f"{LIB}/{r}": dict(x, hash=L.sounds[r]["file_hash"]) for r, x in L.said.items() if x != "held"},
                   held={f"{LIB}/{r}": dict(since="2026-01-01T00:00:00+00:00") for r, x in L.said.items() if x == "held"})
    previous = dict(manifest_version=2, generated="2026-01-01T00:00:00Z", categories={
        c: dict(entries=[dict(src=f"{LIB}/{r}", family="one", out=f"one/{n}.wav") for n, r in enumerate(rels)]) for c, rels in L.last.items()})
    return decide(L.sounds, np.stack(L.emb), embed_text, ratings, previous, measured,
                  lambda a, b: L.sounds[a]["take"] == L.sounds[b]["take"], lambda model, kinds: ear(L, model, kinds))


def difference(old, new, names=3, most=20):
    """What moved, grouped by where from, where to and why; "" when nothing did."""
    by, other = defaultdict(list), 0
    for rel in sorted(old.keys() & new.keys()):
        a, b = ((d[0] if d[0] != "-" else f"out ({d[2] or 'no category'})", d[1].split()[0]) for d in (old[rel], new[rel]))
        if old[rel][0] != new[rel][0]:
            by[f"{a[0]} -> {b[0]}" + (f", {a[1]} -> {b[1]}" if a[1] != b[1] else "")].append(os.path.basename(rel))
        other += old[rel] != new[rel] and old[rel][0] == new[rel][0]
    if not by and not other and old.keys() == new.keys():
        return ""
    groups = sorted(by.items(), key=lambda g: (-len(g[1]), g[0]))
    return "\n".join([f"{sum(map(len, by.values()))} of {len(new)} sounds moved, {other} stayed for another reason, "
                      f"{len(new.keys() - old.keys())} are new, {len(old.keys() - new.keys())} are gone.",
                      *(f"{len(g):5}  {k}: {', '.join(g[:names])}" for k, g in groups[:most]),
                      *([f"       and {len(groups) - most} smaller groups"] if len(groups) > most else [])])


def read(path):
    return {rel: tuple(d) for rel, *d in (ln.rstrip("\n").split("\t") for ln in path.read_text().splitlines())} if path.exists() else {}


def main(run, path, update):
    new = run()
    said = difference(read(path), new)
    if update:
        path.write_text("".join("\t".join((rel, *new[rel])) + "\n" for rel in sorted(new)))
    print(said or f"{len(new)} sounds, nothing moved")
    return bool(said) and not update


def test_no_sound_moves_unless_the_pull_request_says_so():
    r = subprocess.run([sys.executable, __file__], capture_output=True, text=True)
    assert r.returncode == 0, f"{r.stdout}{r.stderr[-2000:]}\nMeant? python tests/test_decisions.py --update, and say why each group moved."


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent / "src"))
    with tempfile.TemporaryDirectory(prefix="fourier-decisions-") as tmp:
        start(tmp, DATA / "config.toml")
        sys.exit(main(invented, DATA / "expected.tsv", "--update" in sys.argv))
