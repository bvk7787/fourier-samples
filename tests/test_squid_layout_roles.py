"""The shadow, shots and atmos roles (packs/squid.py, packs/squid_scenes.py): a layout of your own
where channel 3 plays the break again, 4 holds shots and 5 an atmosphere."""
import copy
import json

import pytest

from fourier.devices import squid_check as C
from fourier.devices import squid_meta as SM
from fourier.packs import render as R
from fourier.packs import squid as Q
from fourier.packs import squid_scenes as S

from .test_squid_device import _dev, _master, _write

MINE = """
layout:
  1: {role: break, choke: 2}
  2: {role: break, choke: 1}
  3: {role: shadow, flags: [cue_random], level: 15}
  4: {role: shots, flags: [cue_random]}
  5: {role: atmos, loop: gate}
  6: {role: tonal, quant: chromatic}
  7: {role: tonal, quant: chromatic}
  8: {role: tonal, quant: chromatic}
cv:
  1: {to: [1], cue_set: 99}
  2: {to: [2], cue_set: 99}
  3: {to: [1, 2], reverse: 99}
  4: {to: [1, 2], speed: -99, pitch_shift: 99}
Scenes: {set: F-Scene, bank: "S{tempo}", scenes: true, bands: [[118, 140], [160, 175]], channels: [1, 2, 3, 4, 5, 6, 7, 8]}
Breaks: {set: F-Brk, bank: "B{tempo}", channels: [1, 2, 3]}
Parts: {set: F-Part, bank: PART, channels: [4, 5]}
"""


@pytest.fixture
def mine(tmp_path, monkeypatch):
    """The master with impacts and an unpitched drone, rendered with a templates file of its own."""
    d = tmp_path / "devices"
    d.mkdir()
    (d / "squid_templates.yaml").write_text(MINE)
    monkeypatch.setenv("FOURIER_DEVICES", str(d))
    master = _master(tmp_path / "master")
    man = json.loads((master / "manifest.json").read_text())
    for name, fam, labels in (("Boom_A", "impacts", ["fx.impact"]), ("Boom_B", "impacts", ["fx.impact"]),
                              ("Drone_Qzv", "drones", [])):
        md5 = _write(master / "FX" / fam / f"{name}.wav", 0.6)
        man["categories"]["FX"]["entries"].append(dict(
            family=fam, out=f"{fam}/{name}.wav", src=f"Acme/FX/{name}.wav", out_md5=md5, labels=labels))
    for e in man["categories"]["PADS"]["entries"]:
        if "Wide" in e["out"]:                      # a pad in a key: no atmosphere
            e.update(retune=0.0, root_midi=60.0)
    (master / "manifest.json").write_text(json.dumps(man))

    def render(out="out", **kw):
        said = []
        R.render_master_to_device(master, _dev(), tmp_path / out, log=said.append, **kw)
        return tmp_path / out, said
    render.master, render.man = master, man
    return render


def _chan(out, folder, bank, ch):
    f = next((out / folder / f"Bank {bank}" / str(ch)).iterdir())
    samples, s, _busy = SM.read_wav(f, ch - 1)
    return f.name, samples, s


def test_a_shadow_plays_the_first_break_in_pieces(mine):
    out, _said = mine()
    for folder in ("Set F-Scene", "Set F-Brk"):
        name, lead, brk = _chan(out, folder, 1, 1)
        shown, y, s = _chan(out, folder, 1, 3)
        assert shown == "J3" + name[2:] and (y == lead).all()
        # no whole-loop set for a random pick to land on, and each piece ends where the next starts
        assert [c.start for c in s.cue_sets] == [c.start for c in brk.cue_sets[1:]]
        assert [c.end for c in s.cue_sets[:-1]] == [c.start for c in s.cue_sets[1:]]
        assert s.channel_flags == SM.CUE_RANDOM and s.choke == 2 and s.level == Q.panel_raw(15)
        assert s.cv == {}


def test_shots_hold_voices_and_impacts_and_atmos_no_pitch_or_riser(mine):
    have = {f"{c}/{e['out']}" for c, cd in mine.man["categories"].items() for e in cd["entries"]}
    shots = Q.shot_packs(mine.man, have)
    assert sorted(p.split("/")[0] for p in shots[0]) == ["FX", "VOX", "VOX"]
    got = Q.singles(mine.man, have, "atmos")
    assert [p.rsplit("/", 1)[1] for p in got] == ["Long_Pad.wav", "Drone_Qzv.wav"]
    out, _said = mine()
    name, y, s = _chan(out, "Set F-Scene", 1, 4)
    assert name.startswith("Q4") and len(s.cue_sets) == 3 and s.cue_sets[-1].end == 2 * len(y)
    assert _chan(out, "Set F-Part", 1, 5)[2].loop_mode == 3
    assert _chan(out, "Set F-Part", 1, 4)[0] == name                # and in a parts bin


def test_every_bank_is_one_the_squid_loads(mine):
    out, _said = mine()
    assert C.check(out).count(C.ERROR) == 0


def test_scenes_keep_their_picks_and_a_shadow_follows_its_break(mine, tmp_path):
    locks = tmp_path / "locks"
    mine("a", release="v1", lock_dir=locks)
    recs = S.load("squid_salmple", locks)["sets"]["F-Scene"]
    assert recs and all("3" not in r["channels"] and "3" not in r["roles"] for r in recs)
    t = {x.name: x for x in Q.load_templates()}["Scenes"]
    have = {p for p in S.master_keys(mine.man) if (mine.master / p).is_file()}
    again = S.fill(t, mine.man, have, recs, set())
    assert {s.status for s in again} == {"kept"} and [s.keys for s in again] == recs
    gone = copy.deepcopy(mine.man)              # the first scene's first break leaves the master
    lead = again[0].chans[1][0]
    es = gone["categories"]["DRUMLOOPS"]["entries"]
    es[:] = [e for e in es if f"DRUMLOOPS/{e['out']}" != lead]
    new = S.fill(t, gone, have - {lead}, recs, set(), log=lambda m: None)
    assert lead not in new[0].chans.get(1, []) and new[0].status == "refilled"
    for s in new:
        assert s.chans.get(3) == (s.chans.get(1) or s.chans.get(2))


def test_a_shadow_needs_a_break(tmp_path):
    f = tmp_path / "t.yaml"
    f.write_text("X: {set: F-X, bank: X, channels: {3: {role: shadow}}}")
    with pytest.raises(Q.TemplateError, match="needs a break channel"):
        Q.load_templates(f)


def test_long_vocals_still_leave_room_for_an_impact(mine):
    for e in mine.man["categories"]["VOX"]["entries"]:
        e["out_md5"] = _write(mine.master / "VOX" / e["out"], 6.0)
    (mine.master / "manifest.json").write_text(json.dumps(mine.man))
    out, _said = mine()
    _name, y, s = _chan(out, "Set F-Scene", 1, 4)
    most = Q.max_frames(_dev())
    assert len(y) <= most and len(s.cue_sets) == 3
    assert [round((c.end - c.start) / 2) for c in s.cue_sets] == [most // 4, round(.6 * SM.SAMPLE_RATE), most // 4]


@pytest.mark.parametrize("name,ok", [("Rainfall_1", True), ("Downtempo_Air", True), ("Drone_9", True),
                                     ("Downlifter_2", False), ("Noise_Fall", False), ("Big_Riser", False),
                                     ("Falling_Star", False), ("Rising_Air", False), ("Impact_01", False),
                                     ("Warm_Pad_C3", False), ("Air F#min", False), ("Big_Air", True)])
def test_what_an_atmosphere_is_by_name(name, ok):
    assert Q._keyless(dict(family="air", out=f"air/{name}.wav")) is ok
