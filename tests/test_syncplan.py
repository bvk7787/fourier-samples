"""The named parts of the sync planner (fourier/syncplan.py): SyncPlan's outcomes and the
steps plan_sync runs. tests/test_safety.py and tests/test_guards_cli.py test the whole sync."""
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
