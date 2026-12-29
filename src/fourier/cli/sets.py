"""fourier sets: your Squid scenes and Samples II kits, frozen with their sounds (packs/frozen.py)."""
from __future__ import annotations

import os

import click

from ..devices.loader import DeviceLoader
from ._app import console, hold_home, main


def _say(m: str) -> None:
    console.print(m, markup=False, highlight=False, soft_wrap=True)


@main.group("sets", short_help="Freeze Squid scenes or Samples II kits with their sounds.")
def sets_cmd():
    """A frozen set is your list of Squid scenes or your Samples II recipe with every sound it
    uses, in a folder of its own. It renders without the release or the library the sounds came
    from. A version never changes; an update writes the next one beside it.

    \b
      fourier sets freeze my-scenes squid_salmple   # v1, from your list of scenes
      fourier sets freeze my-kits samples_ii        # v1, from your recipe
      fourier sets update my-scenes --dry-run       # what the next version would change
      fourier sets update my-scenes                 # write it
    """


@sets_cmd.command("list", short_help="The sets, their versions and what they hold.")
def list_cmd():
    """The sets, their versions and what they hold."""
    from ..packs import frozen as F
    if not F.names():
        _say(f"no sets in {F.sets_dir()}: `fourier sets freeze NAME DEVICE` makes one")
    for name in F.names():
        for v in F.versions(name):
            try:
                d = F.open_set(f"{name}/v{v}").doc
            except F.FrozenError as e:
                _say(str(e))
                continue
            _say(f"{name}/v{v}  {d['device']}: {len(d['plays'])} {d['kind']}, {len(d['sounds'])} sounds, "
                 f"{sum(s['bytes'] for s in d['sounds'].values()) / 2 ** 20:.0f} MB, {d['made'][:10]}")


@sets_cmd.command("check", short_help="Check that every sound of a set is as it was frozen.")
@click.argument("name", required=False)
def check_cmd(name):
    """Check that every sound of every version is there and as it was frozen, by its hash. NAME
    checks one set. Exits 1 on a problem."""
    from ..packs import frozen as F
    bad = 0
    if name and not F.versions(name):
        raise F.FrozenError(f"there's no set {name} in {F.sets_dir()}")
    for n in [name] if name else F.names():
        for v in F.versions(n):
            try:
                s = F.open_set(f"{n}/v{v}")
            except F.FrozenError as e:
                bad += 1
                _say(str(e))
                continue
            found = s.problems()
            bad += len(found)
            _say(f"{s.label}: {len(s.doc['sounds'])} sounds, " + ("all as frozen" if not found else
                                                                  f"{len(found)} problems"))
            for p in found:
                _say(f"  {p}")
    if bad:
        raise SystemExit(1)


@sets_cmd.command("freeze", short_help="Make a set's first version, with a copy of every sound.")
@click.argument("name")
@click.argument("device_id")
@click.option("--list", "source", default=None, metavar="FILE",
              help="The list of scenes to freeze, when your Squid templates name more than one")
def freeze_cmd(name, device_id, source):
    """Make a set's first version: your list of Squid scenes (DEVICE_ID squid_salmple) or your
    recipe (samples_ii), with a copy of every sound. It says which line to add to render it."""
    from ..packs import frozen as F
    made, _changes, path = F.make(name, DeviceLoader().load(device_id), _say, source=source)
    assert made
    _say(f"To render it, put this line at the top of {path}:\n  frozen: {made.label}")


@sets_cmd.command("export", short_help="Write sets as folders of WAVs for a sampler or a DAW.")
@click.argument("out", type=click.Path(file_okay=False))
@click.argument("versions", nargs=-1, metavar="NAME/vN...")
@click.option("--for", "device_id", default=None, metavar="DEVICE",
              help="A device from `fourier devices list`: its sample rate and bit depth. Without it, 24-bit at each file's own rate, for a DAW")
@click.option("--only", multiple=True, metavar="SCENE|KIT", help="Just this scene or kit (repeat for more)")
@click.option("--remove", multiple=True, metavar="NAME", help="Take this set out of the folder (repeat for more)")
def export_cmd(out, versions, device_id, only, remove):
    """Write frozen sets into OUT/Fourier-Sets: SCENES/<BPM> <NAME>/ and KITS/<NAME>/, stereo and
    full length, each file named by its part first. Replaces the version of each set that's there,
    and leaves other sets alone: SCENES and KITS each hold one set, and only --remove takes it out.
    `fourier sync` loads the export in <render folder>-sets, such as
    ~/Music/FourierRenders/m8_tracker-sets, onto that device's card."""
    if not versions and not remove:
        raise click.UsageError("name a set and version to export, or a set to --remove")
    from ..packs import set_export as E
    hold_home(outputs=(os.path.join(out, E.FOLDER),))       # a sync may be reading it
    E.export(list(versions), out, DeviceLoader().load(device_id) if device_id else None, only, remove, _say)


@sets_cmd.command("update", short_help="Make a set's next version and show what changes.")
@click.argument("name")
@click.option("--dry-run", is_flag=True, default=False, help="Show what would change, and write nothing")
@click.option("--list", "source", default=None, metavar="FILE",
              help="The list of scenes to update from, when it has another name now")
def update_cmd(name, dry_run, source):
    """Make a set's next version from your list or recipe as it is now, and show what changes.
    Sounds the last version has are taken from it. The last version stays, and your list or
    recipe renders it until you change its `frozen` line."""
    from ..packs import frozen as F
    have = F.versions(name)
    if not have:
        raise F.FrozenError(f"there's no set {name} in {F.sets_dir()}")
    last = F.open_set(f"{name}/v{have[-1]}")
    made, changes, path = F.make(name, DeviceLoader().load(last.doc["device"]), _say, source=source,
                                 update=True, dry_run=dry_run)
    for line in changes:
        _say(line)
    if not changes:
        _say(f"{path} is as {last.label} has it: nothing to update")
    elif made:
        _say(f"To render it, change the line in {path} to:\n  frozen: {made.label}")
    else:
        _say(f"dry run: {last.label} stays the newest")
