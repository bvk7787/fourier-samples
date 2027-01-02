"""The category-review skill: which sounds it lists, and that every line it can cite exists."""
import csv
import io
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "skills/category-review/scripts/candidates.py"
SOUNDS = [  # id, path in the library, category, sample rate, the ear's pick
    (1, "Acme/Toms/Tom 1.wav", "TOMS", 44100, "tom"),
    (2, "Acme/Toms/Tom 2.wav", "TOMS", 44100, "kick"),
    (3, "Acme/Toms/Tom 3.wav", "TOMS", 44100, "kick"),          # answered
    (4, "Qzv/Flutes/Flute 1.wav", "ACOUSTIC", 8000, "wind"),
    (5, "Qzv/Copies/Tom 3 copy.wav", "TOMS", 44100, "kick"),    # the same audio as 3
]


def home(tmp_path):
    h, master = tmp_path / "home", tmp_path / "master"
    for d in (h / "cache/ear", h / "answers", master):
        d.mkdir(parents=True)
    db = sqlite3.connect(h / "library.db")
    db.executescript("""create table samples (id, path, file_hash, duration_s, sample_rate, bit_depth);
        create table sample_resolution (sample_id, home, ab_tags, son_labels);
        create table sononym_meta (sample_id, base_note, base_note_confidence, brightness, noisiness, harmonicity);
        create table sample_features (sample_id, n_events);""")
    for i, p, _, rate, _ in SOUNDS:
        db.execute("insert into samples values (?,?,?,1.5,?,16)", (i, f"/lib/{p}", f"{3 if i == 5 else i:016d}", rate))
        db.execute("insert into sample_resolution values (?,'X','[\"One Shot\"]','[]')", (i,))
        db.execute("insert into sononym_meta values (?,48,.9,.1,.1,.9)", (i,))
        db.execute("insert into sample_features values (?,1)", (i,))
    db.commit()
    db.close()
    np.save(h / "clap_index.ids.npy", np.array([s[0] for s in SOUNDS]))
    drums, tones = (np.array([[.98 if s[4] == k else .02 for k in kinds] for s in SOUNDS]) for kinds in (["kick", "tom"], ["pad", "wind"]))
    np.savez(h / "cache/ear/a.npz", drums=drums, drum_kinds=np.array(["kick", "tom"]), tones=tones, tone_kinds=np.array(["pad", "wind"]))
    (h / "answers/ratings.json").write_text(json.dumps({"ratings": {"/lib/Acme/Toms/Tom 3.wav": {"hash": f"{3:016d}", "stars": 4}}}))
    cats: dict = {}
    for _, p, c, *_ in SOUNDS:
        cats.setdefault(c, {"entries": []})["entries"].append({"src": p})
    (master / "manifest.json").write_text(json.dumps({"src_roots": ["/lib"], "categories": cats}))
    return h, master


def run(h, master, *more):
    r = subprocess.run([sys.executable, str(SCRIPT), str(master), "--home", str(h), *more], capture_output=True, text=True, check=True)
    return list(csv.DictReader(io.StringIO(r.stdout), delimiter="\t"))


def test_the_doubtful_come_first_answered_sounds_stay_out_and_nothing_is_written(tmp_path):
    h, master = home(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    rows = run(h, master)
    assert [r["path"] for r in rows] == ["Acme/Toms/Tom 2.wav", "Acme/Toms/Tom 1.wav", "Qzv/Flutes/Flute 1.wav"]
    assert rows[0]["signs"] == "ear" and rows[0]["note"] == "48"
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_a_low_rate_counts_only_where_a_real_player_is_promised(tmp_path):
    h, master = home(tmp_path)
    assert not [r for r in run(h, master) if "lo-fi" in r["signs"]]
    assert [r["path"] for r in run(h, master, "--real", "ACOUSTIC") if "lo-fi" in r["signs"]] == ["Qzv/Flutes/Flute 1.wav"]


def test_only_what_changed(tmp_path):
    h, master = home(tmp_path)
    doc = json.loads((master / "manifest.json").read_text())
    doc["categories"]["TOMS"]["entries"] = [{"src": "Acme/Toms/Tom 1.wav"}]
    (tmp_path / "old.json").write_text(json.dumps(doc))
    assert [r["path"] for r in run(h, master, "--before", str(tmp_path / "old.json"))] == ["Acme/Toms/Tom 2.wav"]


def test_an_ear_from_before_the_last_files_is_not_read(tmp_path):
    h, master = home(tmp_path)
    np.save(h / "clap_index.ids.npy", np.arange(6))
    assert {r["drum_ear"] for r in run(h, master)} == {""}


def test_every_category_is_defined_and_every_cited_line_exists():
    from fourier.packs.curate_config import CATEGORY_ORDER
    page, skill = (ROOT / "docs/categories.md").read_text(), (ROOT / "skills/category-review/SKILL.md").read_text()
    assert [c for c in CATEGORY_ORDER if f"**{c}**" not in page and c in PUBLIC] == []
    entries = re.findall(r"^- `([A-Z]+\.\d+)` (.*?)(?=^- |^\S|^$)", page, re.M | re.S)
    assert set(re.findall(r"`([A-Z]+\.\d+)`", page + skill)) <= {name for name, _ in entries}
    assert [name for name, text in entries if not re.search(r"\b(said|code|guess)\b", text)] == []


PUBLIC = {"KICKS", "SNARES", "CLAPS", "HATS", "CYMBALS", "TOMS", "PERC", "DRUMLOOPS", "PHRASES", "SUB", "SYNTH", "STABS", "PADS", "PIANO",
          "ACOUSTIC", "WAVES", "FX", "BLIPS", "VOX"}
