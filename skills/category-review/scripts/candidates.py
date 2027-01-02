#!/usr/bin/env python3
"""candidates.py MASTER: the sounds of a build whose evidence disagrees with their category, most doubtful first.

  candidates.py MASTER                     every pick of the build
  candidates.py MASTER --before OLD.json   only what came in or changed category since an older manifest
  candidates.py MASTER --only PATHS.txt    only these library paths (one a line, then a tab and the category to ask about)

Prints a tab-separated table for the skill's review (../SKILL.md). It reads the build's manifest.json, and in the Fourier home
library.db, the ear's cache and your answers, and writes nothing. It opens no audio.

Sounds you have answered about are left out, with every copy of the same audio: called misfiled, filed right, or rated. Whoever
rates a sound hears it in its category and can say it's misfiled there.
"""
import argparse
import csv
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

# The ear's kinds that fit each category (fourier/packs/curate/ear.py). A category that isn't here has no kind of its own.
FITS = {"KICKS": {"kick"}, "SNARES": {"snare", "rim"}, "CLAPS": {"clap"}, "HATS": {"hat"}, "CYMBALS": {"cymbal"}, "TOMS": {"tom"},
        "PERC": {"perc"}, "SUB": {"bass"}, "SYNTH": {"lead", "keys"}, "STABS": {"stab", "keys"}, "PADS": {"pad", "atmos"},
        "PIANO": {"keys"}, "ACOUSTIC": {"string", "wind", "keys"}, "VOX": {"voice"}, "FX": {"fx", "atmos"}}
DRUMS = {"KICKS", "SNARES", "CLAPS", "HATS", "CYMBALS", "TOMS", "PERC"}
ONE_HIT = DRUMS | {"SUB", "SYNTH", "STABS", "PIANO", "ACOUSTIC"}
COLUMNS = ("path", "category", "doubt", "signs", "tags", "sononym", "seconds", "onsets", "note", "bright", "noisy", "harmonic", "rate_khz",
           "bits", "drum_ear", "tone_ear")


def tail(path, root):
    return path[len(root) + 1:] if path.startswith(root + "/") else path


def settled(home):
    """The path, and the start of the audio's hash, of every sound you have answered about."""
    try:
        store = json.loads((home / "answers" / "ratings.json").read_text())
    except FileNotFoundError:
        return set()
    out = set()
    for part in ("ratings", "taught", "right"):
        for path, a in store.get(part, {}).items():
            out |= {a.get("hash"), path}
    return out - {None}


def heard(home):
    """The newest ear: ({sample id: row}, arrays), or None when there's none for the library as it is now."""
    files = sorted((home / "cache" / "ear").glob("*.npz"), key=os.path.getmtime)
    if not files:
        return None
    z = np.load(files[-1], allow_pickle=False)
    ids = np.load(home / "clap_index.ids.npy")
    if len(ids) != len(z["drums"]) or len(ids) != len(z["tones"]):      # from before the last files were analyzed: its rows are others
        return None
    return {int(i): k for k, i in enumerate(ids)}, {k: z[k] for k in ("drums", "drum_kinds", "tones", "tone_kinds")}


def top(kinds, p, n=3):
    return " ".join(f"{kinds[i]}:{p[i]:.2f}" for i in np.argsort(-p)[:n])


def evidence(row, category, ear, lofi, real):
    (sid, _, _, dur, rate, bits, _, tags, labels, note, sure, bright, noisy, harm, events) = row
    signs, doubt, drum, tone = [], 0.5, "", ""
    if ear and sid in ear[0]:
        z, k = ear[1], ear[0][sid]
        drum, tone = top(z["drum_kinds"], z["drums"][k]), top(z["tone_kinds"], z["tones"][k])
        if category in FITS:
            kinds, p = (z["drum_kinds"], z["drums"][k]) if category in DRUMS else (z["tone_kinds"], z["tones"][k])
            doubt = 1 - float(sum(p[i] for i, name in enumerate(kinds) if name in FITS[category]))
            if doubt > .9:
                signs.append("ear")
    if category in ONE_HIT and (events or 0) >= 3:
        signs.append("hits")
    if category in real and (lofi or (bits or 16) < 16 or (rate or 44100) < 32000):
        signs.append("lo-fi")
    values = ("; ".join(json.loads(tags or "[]")), "; ".join(json.loads(labels or "[]")), dur, events,
              f"{note:.0f}" if note and (sure or 0) >= .5 else "", bright, noisy, harm, (rate or 0) / 1000, bits)
    return doubt + .25 * len([s for s in signs if s != "ear"]), " ".join(signs), values, drum, tone


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("master", type=Path)
    a.add_argument("--home", type=Path, default=Path(os.environ.get("FOURIER_HOME", "~/.fourier")).expanduser())
    a.add_argument("--before", type=Path)
    a.add_argument("--only", type=Path)
    a.add_argument("--lofi", help="a regex on the library path: packs your table calls driven")
    a.add_argument("--real", default="", help="the categories that promise a real player, with commas")
    a.add_argument("--all", action="store_true", help="sounds you answered about too: to test the skill, never to ask")
    a.add_argument("--most", type=int, default=90)
    a = a.parse_args()
    doc = json.loads((a.master / "manifest.json").read_text())
    root = os.path.expanduser(doc["src_roots"][0])
    picks = [(e["src"], c) for c, d in doc["categories"].items() for e in d["entries"]]
    if a.before:
        old = {(e["src"], c) for c, d in json.loads(a.before.read_text())["categories"].items() for e in d["entries"]}
        picks = [p for p in picks if p not in old]
    if a.only:
        picks = [tuple(x.split("\t")[:2]) for x in a.only.read_text().splitlines() if x.strip()]
    done, ear = set() if a.all else settled(a.home), heard(a.home)
    db = sqlite3.connect(f"file:{a.home / 'library.db'}?mode=ro&immutable=1", uri=True)
    ask = ("SELECT s.id, s.path, s.file_hash, s.duration_s, s.sample_rate, s.bit_depth, r.home, r.ab_tags, r.son_labels, m.base_note,"
           " m.base_note_confidence, m.brightness, m.noisiness, m.harmonicity, f.n_events FROM samples s LEFT JOIN sample_resolution r"
           " ON r.sample_id = s.id LEFT JOIN sononym_meta m ON m.sample_id = s.id LEFT JOIN sample_features f ON f.sample_id = s.id"
           " WHERE s.path = ?")
    out, missing = [], 0
    for rel, category in picks:
        row = db.execute(ask, (f"{root}/{rel}",)).fetchone()
        if row is None:
            missing += 1
        elif not {row[1], (row[2] or "")[:16]} & done:
            doubt, signs, values, drum, tone = evidence(row, category, ear, a.lofi and re.search(a.lofi, rel, re.I), a.real.split(","))
            out.append((rel, category, f"{doubt:.2f}", signs, *(f"{v:.2f}" if isinstance(v, float) else v for v in values), drum, tone))
    out.sort(key=lambda r: (-float(r[2]), r[0]))
    w = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    w.writerow(COLUMNS)
    w.writerows(out[:None if a.only else a.most])
    print(f"{len(picks)} picks, {missing} not in the database, {len(picks) - missing - len(out)} settled, {len(out)} looked at"
          + ("" if ear else ". No ear: the next build makes one, unless the library is too small to teach it"), file=sys.stderr)


if __name__ == "__main__":
    main()
