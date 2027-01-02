"""Sounds that used to be lost before they were considered: shakers sent to HATS, held keys refused for
their tremolo, basses filed as synths, vocals nobody offered to VOX, driven or short breaks, and acoustic
drums crowded out by drum machines. Every pack and file here is invented."""
import re

import numpy as np
import pytest
import soundfile as sf

from fourier.metadata import resolve
from fourier.packs import rules, sets, tempo
from fourier.packs.curate import even, folders, gate, prompts
from fourier.packs.curate_config import CATEGORIES

from .test_curate import _row
from .test_even import draw, sounds, taken
from .test_why import _row as why_row
from .test_why import route_one


@pytest.mark.parametrize("name", ["Zorbl Shaker 04.wav", "Tambourine B.wav", "Tamb 2.wav", "Qzv_Maracas_1.wav", "Cabasa.wav"])
def test_a_shaker_is_percussion_and_no_hat(name):
    assert rules.drum_named(name) == "PERC"


# --- the folder names the kind ---------------------------------------------------------------------

@pytest.mark.parametrize("home, folder, name, dur, want", [
    ("SYNTH", "Bass", "Zorbl 04", 1.0, "SUB"),
    ("FX", "Bass", "Bass Drop", 3.0, None),                # its name says effect
    ("SYNTH", "Chords", "Zorbl 04", 2.0, "STABS"),
    ("SYNTH", "Chords", "Zorbl 04", 6.0, "PADS"),
    ("FX", "Vocals", "Zorbl 04", 1.0, "VOX"),
    ("SUB", "Vocals", "Zorbl 04", 1.0, "VOX"),
    ("SYNTH", "Percussion", "Zorbl 04", 0.4, "PERC"),
    ("SYNTH", "Claps", "Zorbl 04", 0.4, "CLAPS"),
    ("PADS", "Bass", "Zorbl 04", 1.0, None),               # PADS doesn't rule a bass folder out
    ("SYNTH", "Leads", "Zorbl 04", 1.0, None),
    ("SYNTH", "Loops", "Zorbl 04", 1.0, None),
    ("HATS", "Shakers", "04", 0.2, "PERC"),
    ("HATS", "Hats", "04", 0.2, None),
    ("SYNTH", "Claps/Layered", "Zorbl 04", 0.4, "CLAPS"),  # the folder that names it, wherever it is
    ("SYNTH", "Drum & Bass/Leads", "Zorbl 04", 1.0, None),  # a style is no sound
    ("SYNTH", "Bass House", "Zorbl 04", 1.0, None),
    ("FX", "FX/Bass Drops", "Zorbl 04", 3.0, None),
    ("SYNTH", "FX/Bass Drops", "Zorbl 04", 3.0, None),
    ("SYNTH", "Vocal Stabs", "Zorbl 04", 1.0, "VOX"),
    ("SYNTH", "Deep Bass", "Zorbl 04", 1.0, "SUB"),
])
def test_the_category_a_folder_names(home, folder, name, dur, want):
    assert folders.named_home(home, f"Acme/Qzv/{folder}/{name}.wav", name, dur) == want


def test_a_packs_name_blocks_nothing():
    assert folders.named_home("FX", "Acme/Zorbl Effects Vol 1/Bass/Qzv 04.wav", "Qzv 04", 1.0) == "SUB"


def test_a_bass_the_classifiers_call_a_synth_is_offered_to_sub(monkeypatch):
    r = why_row("/lib/SampleLibrary/Acme/Qzv/Bass/Zorbl 04.wav", tags='["Synth Keys"]')
    assert route_one(r, monkeypatch)[:2] == ("folder_named", "SUB")
    r = why_row("/lib/SampleLibrary/Acme/Qzv/Leads/Zorbl 04.wav", tags='["Synth Keys"]')
    assert route_one(r, monkeypatch)[1] == "SYNTH"
    r = why_row("/lib/SampleLibrary/Acme/Qzv/Bass/Zorbl 04.wav", tags='["Synth Keys"]', classes='["Loop"]')
    assert route_one(r, monkeypatch)[1] != "SUB"
    r = why_row("/lib/SampleLibrary/Acme/Qzv/Bass/Uplifter 04.wav", tags='["Sweep"]')
    assert route_one(r, monkeypatch)[1] == "FX"
    r = why_row("/lib/SampleLibrary/Acme/Qzv/Chords/Zorbl 04.wav", cats='["Tone Stabs & Orch. Hits"]')
    assert route_one(r, monkeypatch)[1] == "STABS"
    r = why_row("/lib/SampleLibrary/Acme/Qzv/Chords/Zorbl 04.wav", cats='["Tone Stabs & Orch. Hits"]', dur=6.0)
    assert route_one(r, monkeypatch)[1] == "PADS"               # STABS would refuse one that long


# --- one held note ---------------------------------------------------------------------------------

def _select(category, monkeypatch, **over):
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.ones(4, dtype="float32"))      # no CLAP model
    name = over.pop("filename")
    d = dict(id=1, filename=name, rel_path=f"Acme/Qzv/{name}", path=f"/l/Acme/Qzv/{name}", classes=["OneShot"], categories=[],
             canonical=["class.oneshot", "keys"], ableton_tags=["Piano"], chroma_concentration=3.0, harmonicity=0.9, duration_s=4.0, n_events=1)
    why: dict = {}
    gate._select_records([_row(**{**d, **over})], CATEGORIES[category], np.eye(4, dtype="float32")[:1], {1: 0}, category=category, why=why)
    return why


@pytest.mark.parametrize("name, out", [
    ("Zorbl Rhodes C3.wav", False), ("Zorbl Wurli_F#2.wav", False), ("Zorbl Clav A1.wav", False),
    ("Zorbl Pianet C3.wav", False), ("Zorbl_Farfisa_C3.wav", False),
    ("Zorbl Rhodes 04.wav", True), ("Zorbl Lead C3.wav", True), ("Zorbl Rhodes Riff C3.wav", True),
    ("Zorbl Piano Loop C4.wav", True), ("Zorbl Rhodes Groove A4.wav", True), ("Zorbl Piano Solo A2.wav", True),
    ("PianoLoop_C4.wav", True), ("Zorbl Rhodes Grooves A4.wav", True),
])
def test_a_keyboards_named_note_is_one_note_however_it_wobbles(name, out, monkeypatch):
    assert ("many_onsets" in _select("PIANO", monkeypatch, filename=name, onset_rate_hz=3.0)) is out


# --- drum loops ------------------------------------------------------------------------------------

def test_clipping_alone_leaves_no_drum_loop_out(monkeypatch):
    loop = dict(filename="Zorbl Break 170bpm.wav", classes=["Loop"], canonical=["class.loop"], ableton_tags=["Drum Loop"], duration_s=240 / 170, is_clipped=1)
    assert "hygiene" not in _select("DRUMLOOPS", monkeypatch, **loop)
    assert _select("DRUMLOOPS", monkeypatch, **{**loop, "duration_s": 90.0})["hygiene"] == {1: "over 60 s"}
    r = _row(id=1, path="/l/Acme/Qzv/b.wav", **{**loop, "filename": "b.wav"})
    clip = {c: gate._mkrec(r, "Qzv", "Acme/Qzv/b.wav", c, None, {1: 0})["clip"] for c in ("DRUMLOOPS", "KICKS")}
    assert clip == {"DRUMLOOPS": 0, "KICKS": 1}             # (what every later step leaves out by)
    assert _select("KICKS", monkeypatch, filename="Zorbl Kick.wav", is_clipped=1, duration_s=0.4).get("hygiene", {1: "clipped"}) == {1: "clipped"}


def _break(path, bpm, bars=1, cut=1.0, hits=(0, 3, 4, 6, 10, 11, 12, 14), sr=44100):
    n, rng = int(240 * bars / bpm * sr), np.random.default_rng(1)
    y = np.zeros(n, dtype="float32")
    for b in range(bars):
        for k in hits:
            a = int((b * 16 + k) * 15 / bpm * sr)
            m = min(2000, n - a)
            y[a:a + m] += (rng.normal(size=m) * np.exp(-np.arange(m) / 400) * 0.2).astype("float32")
    sf.write(path, y[:int(n * cut)], sr)
    return str(path)


def test_a_break_nothing_gives_a_tempo_takes_its_lengths_when_its_hits_agree(tmp_path):
    whole, two = _break(tmp_path / "a.wav", 170), _break(tmp_path / "b.wav", 165, bars=2)
    assert tempo._length_tempo(whole) == pytest.approx(170, abs=0.1) and tempo._length_tempo(two) == pytest.approx(165, abs=0.1)
    assert tempo._length_tempo(_break(tmp_path / "c.wav", 170, cut=0.8)) is None       # cut short: its bars aren't whole
    assert tempo._length_tempo(_break(tmp_path / "d.wav", 170, hits=(0, 4, 8))) is None     # too few hits to say
    assert tempo._length_tempo(str(tmp_path / "gone.wav")) is None
    r = _row(id=1, filename="a.wav", path=whole, duration_s=240 / 170, bpm=None, tempo_bpm=None)
    assert resolve.loop_tempo(r)[0].value is None                                       # (a phrase never does)
    got, src = resolve.loop_tempo(r, by_length=True)
    assert got.value == pytest.approx(170, abs=0.1) and src == "length" and got.source == resolve.AUDIO


def test_hits_at_random_hardly_ever_make_a_tempo(tmp_path):
    sr, rng, passed = 22050, np.random.default_rng(3), 0
    for k in range(120):
        y = np.zeros(int(1.45 * sr), dtype="float32")
        for a in np.sort(rng.uniform(0, 1.3, size=(6, 8, 12)[k % 3])):
            i = int(a * sr)
            y[i:i + 900] += (rng.normal(size=900) * np.exp(-np.arange(900) / 200) * 0.2).astype("float32")[:len(y) - i]
        sf.write(tmp_path / f"{k}.wav", y, sr)
        passed += tempo._length_tempo(str(tmp_path / f"{k}.wav")) is not None
    assert passed <= 8


# --- acoustic drums --------------------------------------------------------------------------------

def test_acoustic_kits_keep_a_least_share_of_the_places(monkeypatch):
    def kits(rec):
        return sum(d["vendor"] == "Vqx" for d in taken(rec))
    rec, emb = sounds([(300, "Acme", {}), (90, "Northwind", {}), (90, "Zorbl", {}), (60, "Vqx", {})])
    monkeypatch.setattr(even, "_pack_key2", lambda p: "/".join(p.split("/")[2:4]))
    monkeypatch.setattr(sets, "KIT_ACOUSTIC_PACKS", re.compile("Vqx"))
    even.spread("SNARES", rec, emb, draw, 40)
    before = kits(rec)
    monkeypatch.setitem(even.KIT_ACOUSTIC_SHARE, "SNARES", 0.4)
    for d in rec:
        d.pop("even", None)
        d["band"] = "snare"
    even.spread("SNARES", rec, emb, draw, 40)
    assert before < 16 <= kits(rec) and len({d["id"] for d in taken(rec)}) == 40


def test_the_last_builds_picks_give_up_only_the_places_acoustic_kits_are_owed(monkeypatch):
    rec, emb = sounds([(300, "Acme", {}), (90, "Northwind", {}), (90, "Zorbl", {}), (60, "Vqx", {})])
    monkeypatch.setattr(sets, "KIT_ACOUSTIC_PACKS", re.compile("Vqx"))
    monkeypatch.setattr(even, "_pack_key2", lambda p: "/".join(p.split("/")[2:4]))
    even.spread("KICKS", [d for d in rec if d["vendor"] != "Vqx"], emb, draw, 40)
    last = {d["id"] for d in taken(rec)}
    loved = taken(rec)[-1]["id"]                      # the least useful of them, but you rated it 3
    again = [dict({k: v for k, v in d.items() if k != "even"}, incumbent=d["id"] in last) for d in rec]
    again[loved].update(lean=1, heard=True)
    monkeypatch.setitem(even.KIT_ACOUSTIC_SHARE, "KICKS", 0.2)
    even.spread("KICKS", again, emb, draw, 40)
    now = {d["id"] for d in taken(again)}
    assert len(now - last) == 8 and all(rec[i]["vendor"] == "Vqx" for i in now - last) and loved in now
    third = [dict({k: v for k, v in d.items() if k != "even"}, incumbent=d["id"] in now) for d in again]
    even.spread("KICKS", third, emb, draw, 40)
    assert {d["id"] for d in taken(third)} == now                   # and the next build changes nothing


def test_kits_already_in_never_make_room_for_other_kits(monkeypatch):
    rec, emb = sounds([(300, "Acme", {}), (90, "Northwind", {}), (90, "Zorbl", {}), (60, "Vqx", {})])
    monkeypatch.setattr(sets, "KIT_ACOUSTIC_PACKS", re.compile("Vqx"))
    monkeypatch.setattr(even, "_pack_key2", lambda p: "/".join(p.split("/")[2:4]))
    kits = [d["id"] for d in rec if d["vendor"] == "Vqx"]
    even.spread("KICKS", [d for d in rec if d["vendor"] != "Vqx"], emb, draw, 40)
    now = {d["id"] for d in taken(rec)[:32]} | set(kits[:8])                 # eight kits in, near one another
    monkeypatch.setitem(even.KIT_ACOUSTIC_SHARE, "KICKS", 0.3)
    for build in range(3):
        again = [dict({k: v for k, v in d.items() if k != "even"}, incumbent=d["id"] in now) for d in rec]
        even.spread("KICKS", again, emb, draw, 40)
        last, now = now, {d["id"] for d in taken(again)}
        assert set(kits[:8]) <= now and len(now & set(kits)) == 12 and len(now - last) == (0 if build else 4)


def test_a_vendor_at_its_share_leaves_the_last_builds_picks_alone(monkeypatch):
    """The kit packs' vendor makes the drum machine too: the places its kits can't have go back to who had them."""
    rec, emb = sounds([(300, "Acme", {}), (90, "Northwind", {}), (90, "Zorbl", {}), (60, "Acme", {})])
    kits = {d["id"] for d in rec[480:]}
    monkeypatch.setattr(sets, "KIT_ACOUSTIC_PACKS", re.compile("kit"))
    monkeypatch.setattr(even, "_pack_key2", lambda p: "kit" if "/Qzv 3/" in p else "machine")
    monkeypatch.setitem(even.KIT_ACOUSTIC_SHARE, "KICKS", 0.4)
    even.spread("KICKS", rec, emb, draw, 40)
    now = [{d["id"] for d in taken(rec)}]
    for _ in range(3):
        again = [dict({k: v for k, v in d.items() if k != "even"}, incumbent=d["id"] in now[-1]) for d in rec]
        even.spread("KICKS", again, emb, draw, 40)
        now.append({d["id"] for d in taken(again)})
    assert now[1] == now[2] == now[3] and len(now[0] & kits) > 0


def test_a_kits_near_identical_layers_fill_no_owed_places(monkeypatch):
    rec, emb = sounds([(300, "Acme", {}), (90, "Northwind", {}), (90, "Zorbl", {}), (60, "Vqx", {})])
    for i in range(480, 540):
        emb[i] = emb[480 + (i - 480) % 6] + 1e-3 * emb[i]            # six hits, ten layers of each
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    monkeypatch.setattr(sets, "KIT_ACOUSTIC_PACKS", re.compile("Vqx"))
    monkeypatch.setattr(even, "_pack_key2", lambda p: "/".join(p.split("/")[2:4]))
    monkeypatch.setitem(even.KIT_ACOUSTIC_SHARE, "KICKS", 0.4)
    even.spread("KICKS", rec, emb, draw, 40)
    assert sum(d["vendor"] == "Vqx" for d in taken(rec)) == 6 and len(taken(rec)) == 40


def test_new_kits_take_no_place_from_a_hit_you_agreed_to_keep(monkeypatch):
    rec, emb = sounds([(300, "Acme", {}), (90, "Northwind", {}), (90, "Zorbl", {}), (60, "Vqx", {})])
    monkeypatch.setattr(sets, "KIT_ACOUSTIC_PACKS", re.compile("Vqx"))
    monkeypatch.setattr(even, "_pack_key2", lambda p: "/".join(p.split("/")[2:4]))
    even.spread("KICKS", rec, emb, draw, 40)
    was = [d["id"] for d in taken(rec) if d["vendor"] != "Vqx"]
    monkeypatch.setitem(even.KIT_ACOUSTIC_SHARE, "KICKS", 0.4)

    def left(agreed):
        again = [dict({k: v for k, v in d.items() if k != "even"}, incumbent=d["id"] in was, agreed=d["id"] in agreed) for d in rec]
        even.spread("KICKS", again, emb, draw, 40)
        return set(was) - {d["id"] for d in taken(again)}
    lost = left(())
    assert lost and not left(lost) & lost


def _perc(shaken_folders, folders, kept=()):
    """PERC through listening, its folders' places and their picks: (records, picked ids)."""
    from types import SimpleNamespace

    from fourier.packs.curate import families, listen
    names = ["Shaker" if g < shaken_folders else "Conga" for g in range(folders)]
    rec, emb = sounds([(50, ("Acme", "Northwind", "Zorbl", "Vqx")[g % 4], dict(har=0.2, ab=[])) for g in range(folders)])
    for d in rec:
        g = d["id"] // 50
        d["path"] = f"/l/{d['vendor']}/Qzv/{names[g]} {g}/{names[g]} {d['id']}.wav"
        if d["id"] in kept:
            d["pin"] = True
    ear = SimpleNamespace(drum=lambda row: {"perc": 0.95}, tone=lambda row: {})
    g = SimpleNamespace(category="PERC", ear=ear, rec=list(rec), floor=0, stats={}, why={}, emb_n=emb, places=200, cfg={}, reach=None)
    listen.listen(g)
    groups = [[i for i, d in enumerate(g.rec) if d["id"] // 50 == k] for k in range(folders)]
    groups = [x for x in groups if x]
    n = even.places(g.rec, groups, [None] * len(groups), "PERC", 200, 15, 120, [len(x) for x in groups])
    picked = {g.rec[i]["id"] for x, k in zip(groups, n) for i in families._stable_pick(x, k, g.rec, emb, True)}
    return rec, picked, g


@pytest.fixture
def shakers(monkeypatch):
    monkeypatch.setattr(even, "SHAKEN_SHARE", 0.15)


def test_shakers_have_no_limit_until_a_library_sets_one():
    _rec, picked, g = _perc(8, 24)
    assert sum(i < 400 for i in picked) > 45 and not (g.why or {}).get("shakers_full")


@pytest.mark.parametrize("shaken_folders, folders", [(4, 24), (8, 24), (14, 20)])
def test_shakers_never_pass_their_share_of_percussion(shakers, shaken_folders, folders):
    rec, picked, g = _perc(shaken_folders, folders)
    n = sum(rec[i]["id"] // 50 < shaken_folders for i in picked)
    assert 20 < n <= 30 and len(picked) > 100, (n, len(picked))
    assert "share" in __import__("fourier.packs.why_log", fromlist=["x"]).describe("shakers_full", None, {"category": "PERC"}) and g.why["shakers_full"]


def test_shakers_you_rated_4_stay_and_count_towards_the_share(shakers):
    rec, picked, _ = _perc(8, 24, kept=set(range(0, 400, 10)))
    assert set(range(0, 400, 10)) <= picked and sum(i < 400 for i in picked) == 40


@pytest.mark.parametrize("name, rel, yes", [
    ("Shaker 04", "Acme/Qzv/One Shots/Shaker 04.wav", True), ("04", "Acme/Qzv/Metal Shakers/04.wav", True),
    ("Conga 04", "Acme/Qzv/Congas & Shakers/Conga 04.wav", False), ("Clave 1", "Acme/Tambourine Hill/Claves/Clave 1.wav", False),
])
def test_what_counts_as_a_shaker(name, rel, yes):
    assert folders.is_shaker(name, rel) is yes
