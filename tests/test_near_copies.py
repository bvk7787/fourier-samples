"""One of a drum machine's near copies (NEAR_COPY_COS, packs/curate/machines.py). Every pack and file here is invented."""
import numpy as np
import pytest

from fourier.packs.curate import even as V
from fourier.packs.curate import machines as M

from .test_even import draw, taken


@pytest.fixture(autouse=True)
def fresh():
    M.machines.cache_clear()
    yield
    M.machines.cache_clear()


def test_a_file_name_says_the_machine_before_its_folders_do_and_a_sampler_last():
    said = lambda p: set(M.machines(f"/l/Acme/{p}.wav"))  # noqa: E731
    assert said("808 Qzv/Vqxplim 909 Vqx 881") == {"909"} and said("808 Qzv/Vqxplim Vqx 882") == {"808"}
    assert said("Qzv/Vqxplim 606 MPC60 883") == {"606"} and said("Qzv/Vqxplim MPC60 884") == {"mpc60"}
    assert said("Qzv/Vqxplim LM1 885") == {"lm1"} == said("Qzv/Vqxplim Linn LM-1 885") == said("Qzv/Vqxplim LinnLM1 885") == said("Qzv/Vqxplim LM-1 Linn 885") and said("Qzv/Vqxplim Linndrum 886") == {"linndrum"}
    assert said("Qzv/Vqxplim 727 887") == {"727"} and said("Qzv/Vqxplim 888") == set()


@pytest.mark.parametrize("a, b, one", [
    ("Acme/808 Qzv/Vqxplim 808 A 1", "Zorbl/Vqx/Kick 808 Tape 2", True),       # one machine, two packs
    ("Acme/Qzv/Vqxplim Soft 1", "Acme/Qzv/Vqxplim Loud 2", True),                 # one pack, no machine named
    ("Acme/Qzv/Vqxplim 808 1", "Acme/Qzv/Vqxplim 606 2", False),                  # one pack of two machines
    ("Acme/Qzv/Vqxplim 808 1", "Zorbl/Vqx/Kick 606 2", False),
    ("Acme/Qzv/Kick 808 MPC60 1", "Zorbl/Vqx/Kick 606 MPC60 2", False),     # two machines through one sampler
    ("Acme/Qzv/Kick 1", "Zorbl/Vqx/Kick 2", False),                         # nothing says they are one
])
def test_what_makes_two_hits_one_drum(a, b, one):
    assert M.one_drum(f"/l/{a}.wav", f"/l/{b}.wav") is one is M.one_drum(f"/l/{b}.wav", f"/l/{a}.wav")


def test_a_library_names_machines_and_its_own_names_for_them(monkeypatch):
    monkeypatch.setattr(M, "NEAR_COPY_MACHINES_EXTRA", [("zorbl", r"zorbl ?drum"), ("808", r"8q8")])
    monkeypatch.setattr(M, "DRUM_MACHINES_EXTRA", [("linndrum", "zorbl9")])
    monkeypatch.setattr(M, "DRUM_MACHINES", [*M.DRUM_MACHINES, ("linndrum", "zorbl9")])
    monkeypatch.setattr(M, "_RX", M._patterns())
    assert M.machines("/l/Acme/Qzv/Kick Zorbl9 1.wav") == {"linndrum"}
    assert M.one_drum("/l/Acme/Qzv/Kick 8q8 1.wav", "/l/Vqx/Plim/Kick 808 2.wav")
    assert M.machines("/l/Acme/Zorbldrum 96k/Kick 1.wav") == {"zorbl"}


def _pool(names, seed=3):
    """Hits, ten to a name, each ten one sound; and forty others no two of which are alike."""
    rng = np.random.default_rng(seed)
    rec, vec = [], []
    for name in names:
        c = rng.normal(size=64)
        for i in range(10):
            vec.append(c + rng.normal(size=64) * 0.05)
            rec.append(f"/l/{name} {i}.wav")
    for i in range(40):
        vec.append(rng.normal(size=64))
        rec.append(f"/l/Northwind/Plim/Hit {i}.wav")
    E = np.array(vec, dtype=np.float32)
    return [dict(id=i, row=i, path=p, vendor=p.split("/")[2], clip=0, sup=1, qual=0.0) for i, p in enumerate(rec)], E / np.linalg.norm(E, axis=1, keepdims=True)


def test_a_spread_category_takes_one_of_a_machines_near_copies(monkeypatch):
    names = ["Acme/Qzv/Vqxplim 808 Zorblqzv", "Zorbl/Vqx/Vqxplim 606 Zorblqzv"]
    rec, emb = _pool(names)
    monkeypatch.setitem(V.NEAR_COPY_COS, "KICKS", 0.95)
    rec[3]["pin"] = rec[4]["pin"] = True                    # two you keep are both yours to have
    V.spread("KICKS", rec, emb, draw, 45)
    got = {d["id"] for d in taken(rec, 99)}
    assert {i for i in got if i < 10} == {3, 4} and sum(10 <= i < 20 for i in got) == 1
    assert all(rec[i]["again"] in (3, 4) for i in range(10) if i not in (3, 4))
    # other categories aren't touched, nor is this one where the library sets nothing
    for category, rule in (("CLAPS", {"KICKS": 0.95}), ("KICKS", {})):
        rec, emb = _pool(names)
        monkeypatch.setattr(V, "NEAR_COPY_COS", rule)
        V.spread(category, rec, emb, draw, 50)
        assert not any("again" in d for d in rec) and sum(d["id"] < 20 for d in taken(rec, 50)) > 2


def test_a_crowd_past_the_budget_leaves_a_folder_no_copy_to_fill_with(monkeypatch):
    monkeypatch.setitem(V.NEAR_COPY_COS, "KICKS", 0.95)
    rng = np.random.default_rng(1)
    c = rng.normal(size=(330, 64))
    who = [i // 30 for i in range(900)] + list(range(30, 330))              # thirty drums of thirty copies, and 300 others
    E = np.array([c[g] + rng.normal(size=64) * 0.05 for g in who], dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    rec = [dict(id=i, row=i, path=f"/l/Acme/Drum {g}/k{i}.wav" if g < 30 else f"/l/Vqx/Plim/k{i}.wav", vendor="Acme", clip=0, sup=1, qual=0.0) for i, g in enumerate(who)]
    rated = [d for d in rec if d["path"].startswith("/l/Acme/Drum 29/")][:3]
    for d in rated:
        d["level"] = 3
    monkeypatch.setattr(V, "_rating_rank", lambda d: 0 if d.get("level") == 3 else 1)
    V.spread("KICKS", rec, E, draw, 60)
    left = [d for d in rec if d.get("again") is None and d["path"].startswith("/l/Acme/")]
    by = {}
    for d in left:
        by.setdefault(d["path"].split("/")[3], []).append(d)
    assert len(by) == 30 and all(len(v) == 1 for k, v in by.items() if k != "Drum 29")
    assert all(d in left for d in rated)                    # (yours are never turned away)


def test_a_shaker_past_its_share_doesnt_take_its_copy_along(monkeypatch):
    monkeypatch.setitem(V.NEAR_COPY_COS, "PERC", 0.95)
    monkeypatch.setattr(V, "SHAKEN_SHARE", 0.15)
    rec, emb = _pool([f"Acme/Drum {g}/Hit" for g in range(12)])
    for d in rec:
        d["shaken"] = d["id"] < 120 and d["id"] % 10 != 7
    V.spread("PERC", rec, emb, draw, 45)
    dropped = lambda d: d.get("even") is None and (d.get("again") is not None or d["shaken"])  # noqa: E731
    assert all(any(not dropped(d) for d in rec[g * 10:g * 10 + 10]) for g in range(12))


def test_the_last_builds_picks_stay_and_the_reason_is_said(monkeypatch):
    from fourier.packs.curate import listen as L

    from .test_listen import gate
    monkeypatch.setitem(V.NEAR_COPY_COS, "KICKS", 0.95)
    files = [(f"Acme/Qzv/k808 {i}.wav", ("drum", "kick", 0.95), {}) for i in range(30)]
    g = gate("KICKS", files, budget=10)
    g.emb_n = np.tile(np.eye(1, g.emb_n.shape[1], dtype=np.float32), (len(g.emb_n), 1))
    for d in g.rec[:3]:
        d["incumbent"] = True
    kept = {d["id"] for d in g.rec[:3]}
    g.floor = 0
    L.listen(g)
    assert {d["id"] for d in g.rec} == kept and set(g.why["one_drum"].values()) <= kept


def test_two_near_copies_you_like_are_no_one_drum(monkeypatch):
    from fourier.packs.curate import copies
    monkeypatch.setitem(V.NEAR_COPY_COS, "KICKS", 0.95)
    for apart, both in ((False, True), (True, False)):                  # (two takes, or one recording twice)
        monkeypatch.setattr(copies, "_same_recording", lambda a, b, same=apart: same)
        rec, emb = _pool(["Acme/Qzv/Vqxplim 808 Zorblqzv"])
        for i in (3, 4):
            rec[i].update(heard=True, lean=1)
        V.spread("KICKS", rec, emb, draw, 30)
        assert all(rec[i].get("again") is None for i in (3, 4)) is both
