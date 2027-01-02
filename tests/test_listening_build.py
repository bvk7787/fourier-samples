"""A whole build that listens, on an invented library whose clear names teach both models: the parts that
test_listen.py checks one at a time, joined up. The golden's library is too small to teach them."""
from __future__ import annotations

import json
import sys

import pytest

from childproc import run_child

pytestmark = [pytest.mark.slow]

CHILD = r'''
def main():
    import json, os, sys
    from pathlib import Path
    import numpy as np
    work, jobs = Path(sys.argv[1]).resolve(), sys.argv[2]
    home, lib, out = work / "home", work / "lib" / "SampleLibrary", work / "out" / "FourierCurated"
    for d in (home, lib, out.parent, work / "locks"):
        d.mkdir(parents=True, exist_ok=True)
    (work / "fourier.toml").write_text(f"""    [advanced]
LIBRARY_SCALE = false
    BUDGETS = {{KICKS = 4, SUB = 6, SYNTH = 6}}
    [output]
    master = "{out}"
    """)
    os.environ.update(FOURIER_HOME=str(home), FOURIER_CURATED_DIR=str(out), FOURIER_LOCK_DIR=str(work / "locks"),
                      FOURIER_CONFIG=str(work / "fourier.toml"), FOURIER_LIBRARY=str(lib))
    for k in ("FOURIER_RESOLVED_CONFIG", "FOURIER_NO_STICKY"):
        os.environ.pop(k, None)
    import fourier.analysis.clap_features as CF
    from fourier import demo, synthlib as S
    CF.embed_text = demo.fake_embed_text
    real = demo.audio_embedding

    def more():
        """Forty clear names a kind, which is what teaches the models, and what a listening build is for: kicks
        that sound like something else, basses sampled at several notes, and basses that sit still."""
        got, one = [], dict(classes=["OneShot"])

        def add(where, name, category, builder, n=40, a_pack=1, **meta):
            got.extend((f"{where.split('/')[0]} {'ABCD'[i // a_pack % 4]}/{where.split('/', 1)[1]}/{name(i)}.wav", lambda r, i=i: builder(r, i),
                        dict(one, categories=[category], **{k: v(i) if callable(v) else v for k, v in meta.items()})) for i in range(n))
        say = lambda word: lambda i: f"{word} {i + 1:02d}"
        for word, folder, category, builder in (
                ("Kick", "Kicks", "Perc Kicks", S.kick), ("Snare", "Snares", "Perc Snares", S.snare), ("Clap", "Claps", "Perc Claps", S.clap),
                ("Closed Hat", "Hats", "Perc Hats & Shakers", S.hat), ("Tom", "Toms", "Perc Toms", S.tom)):
            add(f"Synth Drums/Kit/{folder}", say(word), category, lambda r, i, b=builder: b(r, i % 4 + 0.1 * i), noisiness=0.5)
        for word, folder, category, builder in (
                ("Saw Lead", "Leads", "Tone Leads & MidHiKeys", lambda r, i: S.tone(r, 60 + i % 12, 0.8, "saw", 0.4, detune=i)),
                ("Warm Pad", "Pads", "Tone Pads & Textures", lambda r, i: S.pad(r, 48 + i % 12, i)),
                ("Chord Stab", "Stabs", "Tone Stabs & Orch. Hits", lambda r, i: S.stab(r, 60 + i % 12, i)),
                ("Vocal", "Vocals", "Tone Voice & Acapella", lambda r, i: S.vox(r, 48 + i % 12, i % 4))):
            add(f"Synth Tones/{folder}", say(word), category, builder, harmonicity=0.8)
        add("Zorbl/Kit/Kicks", say("Kick Odd"), "Perc Kicks", lambda r, i: S.kick(r, 0.1 * i), n=60)
        add("Zorbl/Tones/Bass", lambda i: f"Qzv{i // 4}/Qzv{i // 4} Bass C{i % 4 + 1}", "Tone Bass & LowKeys",
            lambda r, i: S.tone(r, 24 + 12 * (i % 4), 1.0 + 0.03 * i, "saw", 0.3, detune=i), n=24, a_pack=4, note=lambda i: 24.0 + 12 * (i % 4), harmonicity=0.9)
        add("Northwind/Tones/Bass", lambda i: f"Vex{i}/Vex{i} Bass C2", "Tone Bass & LowKeys",
            lambda r, i: 0.5 * np.sin(2 * np.pi * (60 + i) * np.arange(S.SR) / S.SR).astype(np.float32), note=36.0, harmonicity=0.9)
        return got

    def embedding(f):
        v = real(S.SynthFile(**{**vars(f), "rel": f"Bass/{f.rel.split('/')[-1]}"})) if "/Bass/" in f.rel else real(f)
        if "Kick Odd" in f.rel:                                     # between a kick and a tom, most of them nearer the tom
            i = int(f.rel[-6:-4])
            v = v + (0.7 + 0.02 * i) * demo.unit("concept", "tom")
            v = v / np.linalg.norm(v)
        return v.astype("float32")
    S._plan, demo.audio_embedding = more, embedding
    demo.fill_db(home / "library.db", lib, S.generate(lib))
    from fourier.cli import main as cli
    from fourier.packs import manifests, ratings

    def build():
        try:
            cli(["--db", str(home / "library.db"), "build", "--all", "--no-scan", "-j", jobs, "--out", str(out)], standalone_mode=False)
        except SystemExit as e:
            assert not e.code, e.code
        m = manifests.read(out / "manifest.json")["categories"]
        return {c: sorted((e["src"], e["out"], e["out_md5"]) for e in v["entries"]) for c, v in m.items()}
    first = build()
    why = {}
    run = max((home / "why").iterdir(), key=lambda d: d.stat().st_mtime)
    for c in ("KICKS", "SUB", "SYNTH"):
        why[c] = {r: len(x) for r, x in (json.loads((run / f"{c}.json").read_text()).get("out") or {}).items()}
    if jobs != "1":                                                 # (one build says whether the workers agree)
        json.dump(dict(first=first), open(sys.argv[3], "w"))
        sys.exit()
    picks = [e[0] for e in first["KICKS"]]
    from fourier.packs import answers                               # (it reads the settings, which the build loads)
    ratings.latest()
    answers.record([("rate", p, {"stars": 2, "category": c}, None) for p, c in [(p, "KICKS") for p in picks[:2]] + [(e[0], "SNARES") for e in first["SNARES"]]])
    taught, settled = build(), build()
    json.dump(dict(first=first, why=why, taught=taught, settled=settled == taught),
              open(sys.argv[3], "w"))

if __name__ == "__main__":
    main()
'''


@pytest.mark.acceptance("A32", "A33")
def test_a_build_listens_and_a_rebuild_keeps_its_picks(tmp_path):
    got = {}
    (tmp_path / "child.py").write_text(CHILD)
    for jobs in ("1", "2"):
        r = run_child([sys.executable, str(tmp_path / "child.py"), str(tmp_path / f"w{jobs}"), jobs, str(tmp_path / f"{jobs}.json")])
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        got[jobs] = json.loads((tmp_path / f"{jobs}.json").read_text())
    one, two = got["1"], got["2"]
    assert one["why"]["KICKS"].get("less_sure") or one["why"]["KICKS"].get("sounds_like"), one["why"]
    assert one["why"]["SUB"].get("same_patch") and one["why"]["SUB"].get("static"), one["why"]
    assert one["settled"]                                       # the same ratings, the same files
    assert one["taught"] != one["first"]                        # some you've rated 2 since lost their places
    cut = lambda d: {c: [[e[0].split("SampleLibrary/")[1], *e[1:]] for e in v] for c, v in d.items()}      # noqa: E731
    assert cut(one["first"]) == cut(two["first"])
