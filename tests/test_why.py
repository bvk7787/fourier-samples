"""fourier why: the routing precedence table and per-sample explanations, read from the
routes the build records (curate.homes.route_rows) and its why log."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fourier.packs import why as W
from fourier.packs import why_log

ROOT = Path(__file__).resolve().parents[1]


def _row(path, cats="", classes='["OneShot"]', tags="[]", dur=0.4, n_events=1):
    return SimpleNamespace(id=1, rel_path=path.split("SampleLibrary/")[-1], path=path,
                           filename=path.rsplit("/", 1)[-1], categories=cats, classes=classes,
                           ableton_tags=tags, harmonicity=0.2, chroma_concentration=None,
                           n_events=n_events, duration_s=dur, file_hash="h", bpm=None, tempo_bpm=None)


def route_one(r, monkeypatch, mirrors=()):
    """What the build's routing records for one row (curate.homes.route_rows, with a stand-in
    CLAP text encoder): why_log.route_of's (rule, home, detail, votes, votes, steps)."""
    from fourier.packs.curate import homes, prompts
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.ones(512, dtype="float32"))
    routes: dict = {}
    homes.route_rows([r], np.ones((1, 512), "float32") / np.sqrt(512), {r.id: 0}, frozenset(mirrors),
                     log=lambda *a: None, routes=routes)
    return why_log.route_of(why_log_json(routes), r.id)


def why_log_json(routes):
    """The routes as why_log writes and reads them (JSON: ids as str)."""
    import json
    return json.loads(json.dumps({str(k): v for k, v in routes.items()}))


def test_precedence_ids_unique_and_ordered():
    assert len(set(W.RULE_IDS)) == len(W.RULE_IDS)
    assert W.RULE_IDS.index("pin") < W.RULE_IDS.index("override") < W.RULE_IDS.index("drum_name") \
        < W.RULE_IDS.index("votes")
    assert len(W.precedence_table()) == len(W.ACTS)


def test_drum_name_decides(tmp_path, monkeypatch):
    r = _row("/lib/SampleLibrary/V/P/Snare 04.wav", cats='["Perc Kicks"]')
    w = W.explain_row(r, route_one(r, monkeypatch), store_path=str(tmp_path / "none.json"))
    assert w.decided == ("drum_name", "SNARES") and w.home == "SNARES"
    assert "KICKS" in w.votes["sononym"]


def test_the_votes_line_says_each_category_and_its_votes(tmp_path):
    w = W.explain_row(_row("/lib/SampleLibrary/V/P/Kick 1.wav"), KICK, store_path=str(tmp_path / "n.json"))
    assert "    32. votes          KICKS 1" in W.format_why(w)


def test_routes_are_read_a_file_at_a_time_and_only_for_the_build_that_made_the_master(tmp_path, monkeypatch):
    """The routes are split by sample id, so why reads one small file, and they count only
    once the build that wrote them wrote its manifest: a build that stopped before, or whose
    master never swapped in, leaves routes why doesn't read."""
    import json
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    master = tmp_path / "out" / "FourierCurated"
    master.mkdir(parents=True)
    (master / "manifest.json").write_text(json.dumps({"generated": "A", "categories": {}}))
    nxt = str(master) + ".next"
    why_log.write_routes(nxt, {1: ["votes", "KICKS", {"KICKS": 1}], 9000: ["mirror", None, None]})
    files = sorted(p.name for p in (why_log.folder(master) / why_log.ROUTES).iterdir())
    assert files == ["0.json", "2.json"] and 9000 // why_log.ROUTES_PART == 2
    assert why_log.read_routes(master) is None              # not stamped: the build didn't finish
    why_log.stamp_routes(nxt, "B")
    assert why_log.read_routes(master) is None              # ...or its master never swapped in
    why_log.stamp_routes(nxt, "A")
    got = why_log.read_routes(master)
    assert why_log.route_of(got, 9000)[0] == "mirror" and why_log.route_of(got, 2) is None
    assert set(got.parts) == {2, 0}
    why_log.write_routes(nxt, {5: ["votes", "SNARES", {"SNARES": 1}]})      # the next build
    assert why_log.read_routes(master) is None
    assert sorted(p.name for p in (why_log.folder(master) / why_log.ROUTES).iterdir()) == ["0.json"]


def test_every_rule_the_routes_name_is_in_the_table():
    """route_rows records rule ids from PRECEDENCE only (format_why numbers them by it)."""
    import re
    src = (ROOT / "src" / "fourier" / "packs" / "curate" / "homes.py").read_text()
    said = set(re.findall(r'say(?:\.veto|\.force)?\("([a-z_]+)"', src)) | {"twin", "votes", "clap"}
    assert said and said <= set(W.RULE_IDS), said - set(W.RULE_IDS)


def test_routing_runs_route_steps_and_precedence_follows_them():
    """route_rows runs one step per entry of ROUTE_STEPS, in that order (two read, and the drum
    rules act twice); ACTS numbers every act of a rule and PRECEDENCE lists each rule once,
    where it first acts."""
    from fourier.packs.curate import homes
    assert [step for step, _fn in homes._STEPS] == list(W.ROUTE_STEPS)
    assert {step: len(fns) for step, fns in homes._STEP_OF.items()} == \
        {step: W.ROUTE_STEPS.count(step) for step in W.ROUTE_STEPS}
    rules = [s for s in W.ROUTE_STEPS if s not in (W.READ_ROW, W.READ_VOTES)]
    assert list(W.ACTS[3:3 + len(rules)]) == rules
    assert [rule for rule in W.RULE_IDS if rule in rules] == list(dict.fromkeys(rules))
    assert W.ROUTE_STEPS.index(W.READ_ROW) < W.ROUTE_STEPS.index("acoustic")
    assert W.ROUTE_STEPS.index(W.READ_VOTES) < W.ROUTE_STEPS.index("unvoted")
    assert W.RULE_IDS[:3] == ["drop", "pin", "override"]
    assert W.RULE_IDS[-4:] == ["clap", "twin", "pack_home", "scope"]


def test_why_numbers_a_drum_route_in_order(tmp_path):
    """A drum rule's two acts have their own numbers: the one that took the file from the
    acoustic rule is listed before the vetoes, the one that decided after them."""
    first, second = [i + 1 for i, a in enumerate(W.ACTS) if a == "drum_folder"]
    route = ["drum_folder", "TOMS", None, ["TOMS", "PERC"], ["TOMS"],
             [["drum_folder", ["TOMS"]], ["family", ["PERC"]]]]
    w = W.explain_row(_row("/lib/SampleLibrary/V/P/Drum Hits/017.wav"), route,
                      store_path=str(tmp_path / "n.json"))
    nums = [int(line.split(".")[0]) for line in W.format_why(w) if line.startswith("    ")]
    assert nums == [first, W.ACTS.index("family") + 1, second] and nums == sorted(nums)
    # --rules says what each act does; a file's own "decided by" line keeps the rule's one line
    table = W.precedence_table()
    assert "first act" in table[first - 1] and "second act" in table[second - 1]
    assert "act" not in dict((r, d) for r, d, _ in W.PRECEDENCE)["drum_folder"]


def _route_positions(route):
    """Where in ROUTE_STEPS each part of a recorded route was said, in the order it was said:
    the steps, then the decision. A CLAP tie and a home a naming rule forced are said by the
    votes step; twin rewrites the decision once every row is routed."""
    rule, home = route[0], route[1]
    said = [st[0] for st in (route[5] if len(route) > 5 else [])]
    if rule != "twin":
        terminal = home is None or rule in ("phrase", "acoustic", "organ")
        said.append(rule if terminal else "votes")
    pos, out = 0, []
    for rid in said:
        rid = "votes" if rid == "clap" else rid
        nxt = [i for i, s in enumerate(W.ROUTE_STEPS) if s == rid and i >= pos]
        out.append(nxt[0] if nxt else None)
        pos = nxt[0] if nxt else pos
    return said, out


def test_routing_records_its_rules_in_route_steps_order(monkeypatch):
    """Every route route_rows records says its rules in ROUTE_STEPS' order, over rows of many
    shapes: drum hits an acoustic or organ name would take, keys, transitions, scratches, stabs,
    named reservations and Misfiled ratings."""
    import random
    from fourier.demo import fake_embed_text
    from fourier.packs import ratings, rules
    from fourier.packs.curate import homes, prompts
    monkeypatch.setattr(prompts, "embed_text", fake_embed_text)
    monkeypatch.setattr(rules, "NAME_RESERVED", [(("zorblword",), "SYNTH"), (("qzvkick",), "KICKS")])
    monkeypatch.setattr(rules, "NEVER_IN", {"PADS": r"[02468]\.wav"})         # a library's own rule: some pads are no PADS
    rng = random.Random(7)
    names = ["Kick", "Snare", "Tom", "Hat", "Violin", "Organ", "Piano", "Flute", "Riser", "Sweep",
             "Scratch", "Stab", "Chord", "Pad", "Laser", "Vox", "Synth", "Zorblword", "Qzvkick", ""]
    folders = ["FX", "Drum Hits", "Drums", "Percussion", "Loops/Music Loops", "Keys", "One Shots",
               "Hits/Qzv/Bass"]
    son = ["Perc Kicks", "Perc Snares", "Perc Toms", "Tone Leads", "Tone Pads", "Tone Bass",
           "Tone Stabs & Orch. Hits", "FX Misc", "Tone Voice & Acapella"]
    tags = ["Kick", "Snare Hit", "Low Tom", "Timpani", "Violin", "Organ", "Piano", "Pad", "Sound FX",
            "Sweep", "Synth Keys", "Solo Voice", "Lead"]
    rows = []
    for i in range(1200):
        name = " ".join(rng.sample(names, rng.choice((1, 1, 2)))).strip() or "Hit"
        rel = f"Acme {rng.choice(('Drums', 'Keys', 'Hits'))}/{rng.choice(folders)}/{name} {i:03d}.wav"
        rows.append(SimpleNamespace(
            id=i + 1, rel_path=rel, path="/lib/SampleLibrary/" + rel, filename=rel.rsplit("/", 1)[-1],
            categories=rng.sample(son, rng.choice((0, 1, 1, 2))),
            ableton_tags=rng.sample(tags, rng.choice((0, 1, 2))),
            classes=rng.choice((["OneShot"], ["OneShot"], ["Loop"], [])), harmonicity=rng.random(),
            chroma_concentration=rng.uniform(0.5, 3.5), n_events=rng.choice((1, 1, 3)),
            duration_s=rng.choice((0.3, 1.2, 4.0)), file_hash=f"h{rng.randrange(1100)}", bpm=None,
            tempo_bpm=None, canonical=None))
    misfiled = {r.path: rng.choice(("KICKS", "SNARES", "SYNTH", "FX", "STABS")) for r in rows[::25]}
    monkeypatch.setattr(ratings, "misfiled_map", lambda *a, **k: dict(misfiled))
    E = np.random.default_rng(7).normal(size=(len(rows), len(fake_embed_text("x")))).astype("float32")
    routes: dict = {}
    emb_n = E / np.linalg.norm(E, axis=1, keepdims=True)
    homes.route_rows(rows, emb_n, {r.id: i for i, r in enumerate(rows)}, log=lambda *a: None,
                     routes=routes)
    seen = set()
    for sid, route in routes.items():
        said, at = _route_positions(route)
        assert None not in at and at == sorted(at), (sid, route, said, at)
        seen |= set(said) | {route[0]}
    # a drum hit an acoustic name would take is the drum rule's before any vote is read
    early = (["drum_name", "family"], ["drum_folder", "family"])
    assert any(len(r) > 5 and [st[0] for st in r[5]][:2] in early for r in routes.values())
    # and every rule after phrase is said (the five before it need paths these rows lack; the
    # read steps say nothing)
    skip = {"not_analyzed", "mirror", "claimed", "inst_pack", "ir_preview", "phrase", W.READ_ROW, W.READ_VOTES}
    assert set(W.ROUTE_STEPS) - skip <= seen


def test_keep_pin_beats_name(tmp_path):
    from fourier.packs.ratings import save_store
    p = "/lib/SampleLibrary/V/P/Snare 04.wav"
    store = str(tmp_path / "r.json")
    save_store({"version": 1, "ratings": {p: {"verdict": "keep", "category": "PERC"}},
                "colors": {}, "auto_misfiled": {}}, store)
    man = {"categories": {"PERC": {"entries": [{"src": p, "out": "perc-x/Snare 04.wav"}]}}}
    from fourier.packs.curate.category import left_out_doc
    doc = left_out_doc("PERC", "built", 6, 6, {"total": 6}, {why_log.ADMITTED: {1: ["pin", None]}})
    w = W.explain_row(_row(p, cats='["Perc Snares"]'), ("drum_name", "SNARES", None, ["SNARES"], [], []),
                      manifest=man, store_path=store, why_docs=lambda cat: doc if cat == "PERC" else None)
    assert w.decided == ("pin", "PERC")
    assert w.in_master == [("PERC", "perc-x/Snare 04.wav")]
    text = "\n".join(W.format_why(w))
    assert "decided by: pin -> PERC" in text and "in the master: PERC/" in text


def test_not_selected_is_said(tmp_path):
    r = _row("/lib/SampleLibrary/V/P/Kick 1.wav", cats='["Perc Kicks"]')
    w = W.explain_row(r, KICK, manifest={"categories": {}}, store_path=str(tmp_path / "n.json"))
    text = "\n".join(W.format_why(w))
    assert "not in the master" in text and "(home KICKS but not in the master: the next `fourier " \
                                         "build` records why)" in text
    # no build recorded its routing: why runs no rule of its own, and says so in one line
    man = {"categories": {"KICKS": {"entries": [{"src": r.path, "out": "kick/Kick 1.wav"}]}}}
    w = W.explain_row(r, None, manifest=man, store_path=str(tmp_path / "n.json"), routes=False)
    assert w.decided is None and w.votes == {}
    line = "  (this build didn't record how files were routed: run `fourier build` and ask again)"
    assert W.format_short(w) == [r.rel_path, "  In KICKS/kick.", line]
    assert W.format_why(w)[2] == line and "decided by" not in "\n".join(W.format_why(w))


# what routing records for "Kick 1.wav", a kick by Sononym's vote
KICK = ("votes", "KICKS", {"KICKS": 1}, ["KICKS"], [], [])


def _doc(status="built", **out):
    from fourier.packs.curate.category import left_out_doc
    return left_out_doc("KICKS", status, 6 if status == "built" else 1, 6,
                        dict(total=8, near_dup=1, vendor_capped=0, gated_out=1),
                        {k: {1: v} for k, v in out.items()}, files=6, budget=825)


def _why(tmp_path, doc, **kw):
    w = W.explain_row(_row("/lib/SampleLibrary/V/P/Kick 1.wav", cats='["Perc Kicks"]'), KICK,
                      manifest={"categories": {}}, store_path=str(tmp_path / "n.json"),
                      why_docs=lambda cat: doc if cat == "KICKS" else None,
                      name_of=lambda sid: f"Acme/Pack/Item {sid}.wav", **kw)
    return "\n".join(W.format_why(w))


def test_why_says_what_the_build_recorded(tmp_path):
    """The real reason a build left a sample out (packs/why_log.py), not a list of guesses."""
    assert "left out of KICKS: a near-duplicate of Acme/Pack/Item 7.wav (CLAP), which KICKS kept" in \
        _why(tmp_path, _doc(near_dup=7))
    assert "over the per-vendor share: V has more than its share" in _why(tmp_path, _doc(vendor_capped="V"))
    assert "failed KICKS's CLAP gate" in _why(tmp_path, _doc(gated_out="clap"))
    assert "over budget: KICKS kept 6 of its 6 candidates (budget 825)" in \
        _why(tmp_path, _doc(over_budget=None))
    text = _why(tmp_path, _doc("too_few"))
    assert "left out of KICKS: KICKS was left empty: 8 found; 1 near-duplicates, 0 over the " \
           "per-vendor share, 1 failed the category's CLAP gate; need 6" in " ".join(text.split())
    # recorded, but not among the candidates the gates saw
    assert "not among the candidates the last build's gates saw" in _why(tmp_path, _doc())


def test_why_gives_each_files_clap_gate_result(tmp_path):
    """A gated category records each candidate's CLAP scores: why says the file failed (and
    by what), passed and was left out later (and why), or was readmitted to fill the minimum."""
    def doc(score, anti, out, readmitted=False, status="built"):
        d = _doc(status, **out)
        d.update(gate={"1": [score, anti] + ([1] if readmitted else [])}, gate_min=0.30)
        return " ".join(_why(tmp_path, d).split())
    assert "left out of KICKS: failed its CLAP gate (score 0.21 < 0.30)" in \
        doc(0.21, 0.1, {"gated_out": "clap"})
    assert "failed its CLAP gate (score 0.35 not above its anti-prompts' 0.40)" in \
        doc(0.35, 0.40, {"gated_out": "clap"})
    assert ("left out of KICKS: passed its CLAP gate (score 0.45 >= 0.30, anti-prompts 0.20); "
            "left out because a near-duplicate of Acme/Pack/Item 7.wav") in doc(0.45, 0.2, {"near_dup": 7})
    assert "passed its CLAP gate (score 0.45 >= 0.30, anti-prompts 0.20); left out because " \
           "failed KICKS's harmonicity gate" in doc(0.45, 0.2, {"gated_out": "harmonic"})
    assert "KICKS was left empty: 8 found;" in doc(0.1, 0.2, {}, status="too_few")
    assert "need 6; this file failed its CLAP gate (score 0.10 < 0.30)" in doc(0.1, 0.2, {}, status="too_few")
    # in the master: how it got past the gate
    from fourier.packs.curate.category import left_out_doc
    d = left_out_doc("KICKS", "built", 6, 6, dict(total=8), {}, gate={"1": [0.1, 0.2, 1]}, gate_min=0.3)
    p = "/lib/SampleLibrary/V/P/Kick 1.wav"
    w = W.explain_row(_row(p, cats='["Perc Kicks"]'), KICK, store_path=str(tmp_path / "n.json"),
                      manifest={"categories": {"KICKS": {"entries": [{"src": p, "out": "k/Kick 1.wav"}]}}},
                      why_docs=lambda cat: d if cat == "KICKS" else None)
    assert "KICKS: readmitted below its CLAP gate (score 0.10 < 0.30) to reach the minimum of 6: " \
           "a loop by its own name, folder or audio" in " ".join("\n".join(W.format_why(w)).split())


def test_why_names_the_near_duplicates_kept_partner_and_where_it_is(tmp_path):
    """A near-duplicate's line names the kept file it repeats (the build's partner, by id) and
    where the master holds it, or that it was kept as a candidate only."""
    assert ("left out of KICKS: a near-duplicate of Acme/Pack/Item 7.wav (CLAP), which KICKS "
            "kept (in the master: KICKS/punchy/Item 7.wav)") in " ".join(_why(
                tmp_path, _doc(near_dup=7), place_of=lambda sid: "KICKS/punchy/Item 7.wav" if sid == 7 else None
            ).split())
    text = " ".join(_why(tmp_path, _doc(near_dup=7), place_of=lambda sid: None).split())
    assert "which KICKS kept as a candidate; `fourier why` on it says where it went" in text


def test_why_gives_a_files_own_reason_in_a_category_left_empty(tmp_path):
    """A category left empty: its counts (each gate apart), then this file's own gates, with
    the value and threshold of the one that left it out."""
    from fourier.packs.curate.category import left_out_doc
    d = left_out_doc("DRUMLOOPS", "too_few", 3, 6, dict(total=5, gated_out=2, too_harmonic=3),
                     {"too_harmonic": {1: [0.74, 0.68]}}, gate={"1": [0.85, 0.5]}, gate_min=0.3)
    w = W.explain_row(_row("/lib/SampleLibrary/V/Loops/Loop 1.wav", classes='["Loop"]', dur=8.0),
                      ("votes", "DRUMLOOPS", {"DRUMLOOPS": 1}, ["DRUMLOOPS"], [], []),
                      manifest={"categories": {}}, store_path=str(tmp_path / "n.json"),
                      why_docs=lambda cat: d)
    w.left_out = []
    W._left_out(w, 1, ["DRUMLOOPS"], lambda cat: d, str)
    text = " ".join(" ".join(x for _c, x in w.left_out).split())
    assert ("DRUMLOOPS was left empty: 5 found; 0 near-duplicates, 0 over the per-vendor share, 2 "
            "failed the category's CLAP gate, 3 too harmonic for DRUMLOOPS; need 6; this file passed "
            "its CLAP gate (score 0.85 >= 0.30, anti-prompts 0.50), then failed DRUMLOOPS's "
            "harmonicity gate (harmonicity 0.74 > 0.68: too tonal)") in text, text


def test_why_log_round_trip(tmp_path, monkeypatch):
    from fourier.packs import why_log
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    master = tmp_path / "out" / "FourierCurated"
    why_log.write(str(master) + ".next", "KICKS", _doc(near_dup=7))     # a whole build's .next
    assert why_log.read(master, "KICKS")["out"] == {"near_dup": {"1": 7}}
    assert why_log.reason_for(why_log.read(master, "KICKS"), 1) == ("near_dup", 7)
    assert why_log.read(tmp_path / "elsewhere", "KICKS") is None
    assert not list(master.parent.glob("*")) if master.parent.exists() else True   # nothing in the master


def test_keys_leave_synth_and_why_says_so(tmp_path, monkeypatch):
    """Keys never home in SYNTH: a keys-named lead has no home, and PIANO's own rules may take it.
    why says what the build did (an older why ran the rules again and said the votes decided)."""
    r = _row("/lib/SampleLibrary/V/P/Wurli C3.wav", cats='["Tone Leads & MidHiKeys"]')
    route = route_one(r, monkeypatch)
    assert route[:3] == ("keys", None, ["SYNTH"])
    w = W.explain_row(r, route, manifest={"categories": {}}, store_path=str(tmp_path / "n.json"))
    assert W.headline(w) == "Not in the master: routing gave it no home, it's keys."
    man = {"categories": {"PIANO": {"entries": [{"src": r.path, "out": "keys/Wurli C3.wav"}]}}}
    w = W.explain_row(r, route, manifest=man, store_path=str(tmp_path / "n.json"))
    assert w.decided == ("scope", "PIANO") and [m[0] for m in w.matched] == ["keys", "scope"]


def test_drop_and_move_ratings(tmp_path, monkeypatch):
    from fourier.packs.curate.category import left_out_doc
    from fourier.packs.ratings import save_store
    p = "/lib/SampleLibrary/V/P/Snare 04.wav"
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))       # the build reads its home's ratings
    (tmp_path / "home").mkdir()
    store = str(tmp_path / "home" / "ratings.json")
    save_store({"version": 1, "ratings": {p: {"verdict": "drop", "category": "SNARES"}},
                "colors": {}, "auto_misfiled": {}}, store)
    r = _row(p, cats='["Perc Snares"]')
    w = W.explain_row(r, route_one(r, monkeypatch), manifest={"categories": {}}, store_path=store)
    assert W.headline(w) == "Not in the master: you rated it Drop."
    save_store({"version": 1, "ratings": {p: {"verdict": "misfiled", "category": "SNARES", "target": "PERC"}},
                "colors": {}, "auto_misfiled": {}}, store)
    route = route_one(r, monkeypatch)
    assert route[:2] == ("misfiled", None)         # never SNARES, and no other vote: no home
    doc = left_out_doc("PERC", "built", 6, 6, {"total": 6}, {why_log.ADMITTED: {1: ["pin", None]}})
    man = {"categories": {"PERC": {"entries": [{"src": p, "out": "perc/Snare 04.wav"}]}},
           "sets": {"KITS": {"entries": [{"src": p, "out": "kit-909/Snare 04.wav"}]}}}
    w = W.explain_row(r, route, manifest=man, store_path=store,
                      why_docs=lambda cat: doc if cat == "PERC" else None)
    assert w.decided == ("pin", "PERC")
    assert {"pin", "misfiled"} <= {m[0] for m in w.matched}
    assert w.in_master == [("PERC", "perc/Snare 04.wav"), ("KITS", "kit-909/Snare 04.wav")]
    assert "rating: misfiled in SNARES -> PERC" in "\n".join(W.format_why(w))


@pytest.mark.parametrize("rating, said", [
    ({"verdict": "drop", "category": "CLAPS"},
     "You've rated Drop since this build: the next `fourier build` leaves it out."),
    ({"verdict": "misfiled", "category": "CLAPS"},
     "You've rated Misfiled in CLAPS since this build: the next `fourier build` takes it out of CLAPS."),
    ({"verdict": "misfiled", "category": "CLAPS", "target": "PERC"},
     "You've rated Move-PERC since this build: the next `fourier build` puts it in PERC."),
    ({"verdict": "keep", "category": "CLAPS"}, None),
])
def test_a_rating_given_after_the_build_says_what_it_will_do(tmp_path, rating, said):
    """A file the master holds, rated after the build: why says what the rating will do, next to
    the routing that placed it."""
    from fourier.packs.ratings import save_store
    p = "/lib/SampleLibrary/V/P/Clap Zorbl.wav"
    store = str(tmp_path / "r.json")
    save_store({"version": 1, "ratings": {p: rating}, "colors": {}, "auto_misfiled": {}}, store)
    man = {"categories": {"CLAPS": {"entries": [{"src": p, "out": "clap/Clap Zorbl.wav"}]}}}
    w = W.explain_row(_row(p, cats='["Perc Claps"]'), ("drum_name", "CLAPS", None, ["CLAPS"], [], []),
                      manifest=man, store_path=store)
    assert w.pending == said
    if said:
        assert f"  {said}" in W.format_why(w) and f"  {said}" in W.format_short(w)
    # once the next build has left it out, nothing is pending
    w = W.explain_row(_row(p, cats='["Perc Claps"]'), ("drum_name", "CLAPS", None, ["CLAPS"], [], []),
                      manifest={"categories": {}}, store_path=store)
    assert w.pending is None


def test_a_mirror_copy(tmp_path, monkeypatch):
    p = "/lib/SampleLibrary/V/P/Snare 04.wav"
    r = _row(p, cats='["Perc Snares"]')
    w = W.explain_row(r, route_one(r, monkeypatch, mirrors={p}), manifest={"categories": {}},
                      store_path=str(tmp_path / "n.json"))
    assert w.decided == ("mirror", None)
    assert W.headline(w) == "Not in the master: it's a copy of a file in another folder, and the original counts."


# --- rule precedence edge cases -----------------------------------------------------------

def _routed(r, monkeypatch, tmp_path):
    return W.explain_row(r, route_one(r, monkeypatch), store_path=str(tmp_path / "n.json"))


def test_a_transition_name_beats_a_chord_name(tmp_path, monkeypatch):
    # a riser named with a chord word is FX's, not STABS'; verify wants named risers in FX
    w = _routed(_row("/lib/SampleLibrary/V/P/FX/Riser Chord Soft.wav", cats='["Tone Pads & Textures"]',
                     dur=2.0), monkeypatch, tmp_path)
    assert w.decided == ("fx_transition", "FX")
    assert "stab" not in [m[0] for m in w.matched]


def test_a_shapeless_file_from_a_percussion_folder_is_percs(tmp_path, monkeypatch):
    # with no classifier shape (Live only), a SYNTH vote from a Foley/Metallic folder is still PERC's
    w = _routed(_row("/lib/SampleLibrary/V/P/Foley/Metallic/Metallic 5.wav",
                     tags='["Bell", "One Shot"]', classes="[]"), monkeypatch, tmp_path)
    assert w.decided == ("perc_source", "PERC")


def test_a_loop_tagged_riser_chord_is_fx(tmp_path, monkeypatch):
    # a one-shot by the classifier's class is the transition rule's whatever Live's "Loop" says;
    # the stab rule doesn't take it back (one only the classifier calls a loop: neither rule)
    w = _routed(_row("/lib/SampleLibrary/V/P/FX/Riser Chord Soft.wav", cats='["Tone Pads & Textures"]',
                     tags='["Atmosphere", "Loop"]', dur=2.0), monkeypatch, tmp_path)
    assert w.decided == ("fx_transition", "FX") and "stab" not in [m[0] for m in w.matched], w.matched
    w = _routed(_row("/lib/SampleLibrary/V/P/FX/Riser Chord Soft.wav", cats='["Tone Pads & Textures"]',
                     classes='["Loop"]', tags='["Atmosphere", "Loop"]', dur=2.0), monkeypatch, tmp_path)
    assert "fx_transition" not in [m[0] for m in w.matched], w.matched


def test_the_votes_name_the_providers_that_cast_them(tmp_path, monkeypatch):
    r = _row("/lib/SampleLibrary/V/P/Kick 1.wav")
    r.canonical = ["class.oneshot", "kick"]           # Sononym's labels, canonical
    w = W.explain_row(r, route_one(r, monkeypatch), store_path=str(tmp_path / "n.json"),
                      live=False)
    assert w.votes == {"sononym": ["KICKS"], "path words": []}
    text = "\n".join(W.format_why(w))
    assert "votes: sononym: KICKS | path words (no Live): -" in text


def test_why_names_many_onsets_chords_and_chains():
    from fourier.packs.why_log import describe
    doc = {"category": "PIANO"}
    assert "not a single note" in describe("many_onsets", [12.0, 2.0], doc)
    assert "a chord" in describe("chord_not_stab", None, doc)
    said = describe("chain_gated", None, {"category": "SUB"})
    assert said == "it reads as a chain of separate sounds (a sample chain), and SUB takes one " \
                   "sound per file" and "chain_gated" not in said


@pytest.mark.slow
def test_why_explains_every_sample_of_the_synthetic_build_as_the_build_placed_it(tmp_path):
    """The guard against why drifting from the build: the synthetic build, then `fourier why` for
    each of its samples, placed or left out, against the manifest, the routes and the why log
    (synthetic_build.check_why; the golden's CI run does the same)."""
    from childproc import run_child
    r = run_child([sys.executable, str(ROOT / "tests" / "golden" / "synthetic_build.py"), str(tmp_path / "w")])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "synthetic why: 280 samples, 280 explained as the build placed them" in r.stdout, r.stdout[-3000:]
