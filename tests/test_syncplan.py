"""The named parts of the sync planner (fourier/syncplan.py): SyncPlan's outcomes and the
steps plan_sync runs. tests/test_safety.py and tests/test_guards_cli.py test the whole sync."""
from types import SimpleNamespace

import pytest

from fourier import syncplan
from fourier.card import APPLE_DOUBLE
from fourier.syncplan import Outcome, SyncPlan


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    """A Fourier home of this test's own (the card records)."""
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fourier-home"))


def _plan(tmp_path, roots=()) -> SyncPlan:
    return SyncPlan("m8_tracker", tmp_path / "render", tmp_path / "CARD" / "F", tmp_path / "CARD",
                    {}, False, roots)


def test_each_outcome_is_the_plans_list_by_its_name(tmp_path):
    """plan.copy and plan.outcomes[Outcome.COPY] are one list: appending to either, or setting
    the attribute, shows in both, and each outcome starts empty."""
    plan = _plan(tmp_path)
    assert set(plan.outcomes) == set(Outcome) and not any(plan.outcomes.values())
    for o in Outcome:
        assert getattr(plan, o.value) is plan.outcomes[o]
    plan.copy.append("K/a.wav")
    plan.outcomes[Outcome.KEPT].append("K/b.wav")
    plan.gone = ["K/c.wav"]
    assert plan.outcomes[Outcome.COPY] == ["K/a.wav"] and plan.kept == ["K/b.wav"]
    assert plan.outcomes[Outcome.GONE] == ["K/c.wav"]
    other = _plan(tmp_path)                     # the lists are the plan's own
    assert other.copy == [] and other.kept == []
    assert isinstance(SyncPlan.copy, syncplan._Outcome)


def test_the_summary_reads_the_outcomes(tmp_path):
    plan = _plan(tmp_path)
    plan.copy, plan.replaced, plan.delete = ["a", "b", "c"], ["b"], ["d"]
    plan.kept, plan.kept_extra, plan.unknown, plan.locked = ["e"], ["f"], ["g"], ["h", "i"]
    assert plan.summary() == ("Copied 2, replaced 1, deleted 1; kept 2 changed on the card; "
                              "left 1 that isn't Fourier's; kept 2 locked")


@pytest.mark.parametrize("name,data,swept", [
    ("._a.wav", APPLE_DOUBLE + b"\0" * 8, True),                  # a twin macOS wrote
    ("._a.wav", b"RIFF the user's own", False),                    # a file of theirs named "._"
    (".DS_Store", b"x", True),
    (".a.wav.fourier-tmp", b"x", True),                            # a copy that stopped
    ("a.wav.fourier-tmp", b"x", False),
    (".hidden.wav", b"x", False),
    ("a.wav", b"x", False)])
def test_the_sweep_takes_only_twins_ds_store_and_stopped_copies(tmp_path, name, data, swept):
    (tmp_path / name).write_bytes(data)
    assert syncplan._sweepable(tmp_path / name) is swept


def test_a_folders_twin_goes_only_while_the_folder_is_there(tmp_path):
    plan = _plan(tmp_path)
    dest = plan.dest
    twin = APPLE_DOUBLE + b"\0" * 8
    (dest / "Set A" / "Bank 1").mkdir(parents=True)
    (dest / "Set A" / "._Bank 1").write_bytes(twin)
    (dest / "Set A" / "._Bank 2").write_bytes(twin)                # its folder is gone
    (dest / "._Set A").write_bytes(b"the user's")                  # not a twin
    assert plan._twin("Set A", "Bank 1") == ["Set A/._Bank 1"]
    assert plan._twin("Set A", "Bank 2") == [] and plan._twin("", "Set A") == []


@pytest.mark.parametrize("rendered,roots,bank_sets,match", [
    ({"Pool/Mine/a.wav": [1, "x"]}, ("Pool/Fourier",), False, "outside the folders"),
    ({"Set A/Bank 1/a.wav": [1, "x"]}, ("Pool/Fourier",), False, "outside the folders"),
    ({"K/Kick.wav": [1, "x"], "K/KICK.wav": [1, "y"]}, (), False, "K/KICK.wav and K/Kick.wav"),
    ({"K/Бас.wav": [1, "x"], "K/бас.wav": [1, "y"]}, (), False, "which a card can open as one")])
def test_a_render_a_card_cant_hold_stops(rendered, roots, bank_sets, match):
    with pytest.raises(syncplan.UnsafePath, match=match):
        syncplan._check_render_names("squid_salmple", rendered, roots, bank_sets)


@pytest.mark.parametrize("rendered,roots,bank_sets", [
    ({"Pool/Fourier/a.wav": [1, "x"], "Set A/Bank 1/a.wav": [1, "x"]}, ("Pool/Fourier",), True),
    ({"K/Kiss.wav": [1, "x"], "K/Kiß.wav": [1, "y"]}, (), False)])   # FAT and exFAT keep them apart
def test_a_render_a_card_can_hold_passes(rendered, roots, bank_sets):
    syncplan._check_render_names("squid_salmple", rendered, roots, bank_sets)


def _st(size, mtime):
    return SimpleNamespace(st_size=size, st_mtime=mtime)


def test_untouched_is_the_recorded_size_and_whole_second():
    assert syncplan._untouched([4, 100, "m"], _st(4, 100.7))
    assert not syncplan._untouched([4, 100, "m"], _st(5, 100.0))
    assert not syncplan._untouched([4, 100, "m"], _st(4, 101.0))
    assert not syncplan._untouched(None, _st(4, 100.0))


def _records(tmp_path, monkeypatch, state=None, pending=None, old=None, files=("K/a.wav",)):
    """A _Records over a card folder holding files, with these records; and the files hashed."""
    plan = _plan(tmp_path)
    for rel in files:
        (plan.dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (plan.dest / rel).write_bytes(b"card")
    plan.state, plan.pending, plan.old = state or {}, pending or {}, old or {}
    hashed = []
    monkeypatch.setattr(syncplan, "md5_file", lambda p: hashed.append(p) or "md5-of-card")
    return syncplan._Records(plan, plan.dest, {r: plan.dest / r for r in files}), hashed


def test_a_record_vouches_for_a_file_only_while_untouched_and_not_pending(tmp_path, monkeypatch):
    recs, hashed = _records(tmp_path, monkeypatch, state={"K/a.wav": [4, 100, "rec"]})
    assert recs.recorded_md5("K/a.wav", _st(4, 100)) == "rec" and hashed == []
    assert recs.recorded_md5("K/a.wav", _st(4, 101)) is None
    recs, _ = _records(tmp_path, monkeypatch, state={"K/a.wav": [4, 100, "rec"]},
                       pending={"K/a.wav": [4, 100, "new"]})          # a copy that stopped
    assert recs.recorded_md5("K/a.wav", _st(4, 100)) is None


def test_a_card_file_is_hashed_once_and_as_written_by_its_hash(tmp_path, monkeypatch):
    recs, hashed = _records(tmp_path, monkeypatch, state={"K/a.wav": [4, 100, "other"]},
                            pending={"K/a.wav": [4, 200, "md5-of-card"]})
    assert recs.as_written("K/a.wav", _st(4, 300))      # what the stopped copy meant to write
    assert not recs.as_written("K/a.wav", _st(5, 300))  # another size: no record's bytes
    assert recs.card_md5("K/a.wav") == "md5-of-card" and len(hashed) == 1


def test_a_format_2_record_whose_file_moved_is_never_read(tmp_path, monkeypatch):
    """A file whose only record is a format 2 one is read only once plan_sync put it in
    old_set (its size and time are still the recorded ones)."""
    recs, hashed = _records(tmp_path, monkeypatch, old={"K/a.wav": [4, 100, "md5-of-card"]})
    assert recs.card_md5("K/a.wav") is None and not recs.as_written("K/a.wav", _st(4, 100))
    assert hashed == []
    recs.old_set.add("K/a.wav")
    assert recs.as_written("K/a.wav", _st(4, 100)) and len(hashed) == 1


def test_old_records_are_hashed_first_and_said(tmp_path, monkeypatch):
    recs, hashed = _records(tmp_path, monkeypatch, files=("K/a.wav", "K/b.wav"),
                            old={"K/a.wav": [4, 100, "x"], "K/b.wav": [4, 100, "y"]})
    said = []
    syncplan._hash_old_records(recs, {"K/a.wav": _st(4, 100), "K/b.wav": _st(4, 999)}, said.append)
    assert recs.old_set == {"K/a.wav"} and len(hashed) == 1
    assert said == ["Checking the 1 files an older Fourier recorded on this card"]


def test_files_in_a_bank_kept_whole_or_a_foreign_set_are_skipped(tmp_path):
    plan = _plan(tmp_path)
    plan.saved_banks, plan.user_banks, plan.foreign_sets = ["Set A/Bank 1"], ["Set A/Bank 2"], ["Set B"]
    rendered = {f: [1, "x"] for f in ("Set A/Bank 1/k.wav", "Set A/Bank 2/k.wav", "Set A/Bank 3/k.wav",
                                      "Set B/Bank 1/k.wav", "Pool/Fourier/k.wav")}
    left = syncplan._skip_kept_banks(plan, rendered)
    assert sorted(left) == ["Pool/Fourier/k.wav", "Set A/Bank 3/k.wav"] and plan.rendered is left
    assert plan.skipped == ["Set A/Bank 1/k.wav", "Set A/Bank 2/k.wav", "Set B/Bank 1/k.wav"]


def test_extras_are_the_unlocked_ones_with_delete_and_a_renewed_banks_always(tmp_path):
    plan = _plan(tmp_path)
    plan.clean_banks = {"Set A/Bank 1", "Set A/Bank 2"}
    on_card = {f: None for f in ("K/a.wav", "K/old.wav", "K/locked.wav", "Set A/Bank 1/gone.wav",
                                 "Set A/Bank 1/k.wav", "Set A/Bank 2/h.wav")}
    rendered = {"K/a.wav": [1, "x"], "Set A/Bank 1/k.wav": [1, "x"]}
    matched = {"K/a.wav", "Set A/Bank 1/k.wav"}
    args = (plan, rendered, on_card, matched, {"K/locked.wav"})
    assert syncplan._extras(*args, False) == ["Set A/Bank 1/gone.wav"]   # Bank 2 isn't the render's
    assert syncplan._extras(*args, True) == ["K/old.wav", "Set A/Bank 1/gone.wav", "Set A/Bank 2/h.wav"]


def test_only_a_syncs_own_bytes_are_deleted(tmp_path, monkeypatch):
    recs, _ = _records(tmp_path, monkeypatch, files=("K/a.wav", "K/b.wav", "K/c.wav"),
                       state={"K/a.wav": [4, 100, "md5-of-card"], "K/b.wav": [4, 100, "other"]})
    plan = _plan(tmp_path)
    stats = {f: _st(4, 100) for f in ("K/a.wav", "K/b.wav", "K/c.wav")}
    syncplan._sort_extras(plan, ["K/a.wav", "K/b.wav", "K/c.wav"], stats, recs)
    assert plan.delete == ["K/a.wav"] and plan.kept_extra == ["K/b.wav", "K/c.wav"]


@pytest.mark.parametrize("state,overwrite,outcome", [
    ({"K/a.wav": [4, 100, "render"]}, False, "same"),         # the record vouches: not read
    ({"K/a.wav": [4, 100, "md5-of-card"]}, False, "copy"),    # a sync's bytes: replaced
    ({"K/a.wav": [4, 50, "render"]}, False, "kept"),          # changed on the card only
    ({"K/a.wav": [4, 50, "older"]}, False, "conflicts"),      # changed there and in the render
    ({}, False, "unknown"),                                   # no record of a sync writing it
    ({}, True, "copy")])                                      # --overwrite-changed
def test_each_render_file_gets_one_outcome(tmp_path, monkeypatch, state, overwrite, outcome):
    recs, _ = _records(tmp_path, monkeypatch, state=state)
    plan = _plan(tmp_path)
    plan.rendered = {"K/a.wav": [4, "render"], "K/new.wav": [4, "render"]}
    syncplan._sort_render_files(plan, [("K/a.wav", "K/a.wav"), ("K/new.wav", None)],
                                {"K/a.wav": _st(4, 100)}, recs, overwrite)
    assert "K/new.wav" in plan.copy and "K/a.wav" in getattr(plan, outcome)
    assert plan.replaced == (["K/a.wav"] if outcome == "copy" else [])
    assert sum("K/a.wav" in getattr(plan, o.value) for o in Outcome if o != Outcome.REPLACED) == 1
