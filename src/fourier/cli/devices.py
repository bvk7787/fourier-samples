"""fourier devices: the device profiles (list and show)."""
from __future__ import annotations

import click
from rich import box
from rich.markup import escape
from rich.measure import Measurement
from rich.table import Table
from rich.text import Text

from ..devices.loader import DeviceLoader
from ._app import _table_cols, console, log, main  # noqa: F401

# ---------------------------------------------------------------------------
# devices commands
# ---------------------------------------------------------------------------

@main.group(short_help="List and show the device profiles.")
def devices():
    """The device profiles: what each device plays and its limits, each value cited from the
    device's manual or marked a convention or unverified. `fourier devices show <id>` prints
    a profile's file; your own go in ~/.config/fourier/devices (or the folders in
    $FOURIER_DEVICES).

    \b
      fourier devices list
      fourier devices show m8_tracker
    """


@devices.command("list", short_help="List the device profiles.")
def devices_list():
    """List the device profiles: format, how samples are loaded, storage, and whether the
    values are checked against the manual."""
    loader = DeviceLoader()
    device_ids = loader.list_devices()
    if not device_ids:
        from ..devices.loader import DEFAULT_DEVICES_DIR
        console.print(f"No device profiles found in {DEFAULT_DEVICES_DIR}", style="yellow",
                      markup=False, highlight=False)
        return

    # one line per device: the Name column only where the terminal has room for it (the ID is
    # what you type; `devices show` has the name), From only once there's a profile of your own
    profiles, errors = {}, {}
    for did in device_ids:
        try:
            profiles[did] = loader.load(did)
        except Exception as e:
            errors[did] = str(e)
    yours = any(p.origin == "user" for p in profiles.values())
    rows = []
    for did in device_ids:
        p = profiles.get(did)
        if p is None:
            rows.append([escape(did), "", "[red]won't load (below)[/red]"])
            continue
        rows.append([escape(did), escape(p.name), _format(p), p.load,
                     f"{p.storage_mb / 1000:g} GB" if p.storage_mb else "-",
                     "manual" if p.verified else "[yellow]unverified[/yellow]"]
                    + (["yours" if p.origin == "user" else "package"] if yours else []))
    heads = ["ID", "Name", "Format", "Load", "Storage", "Checked"] + (["From"] if yours else [])

    def table_of(cols: list[int], caps: dict) -> Table:
        table = Table(box=box.SIMPLE_HEAD, pad_edge=False)
        for i in cols:
            table.add_column(heads[i], no_wrap=True, max_width=caps.get(i),
                             style={0: "cyan", 1: "green"}.get(i),
                             justify="right" if heads[i] == "Storage" else "left")
        for r in rows:
            table.add_row(*(r[i] for i in cols if i < len(r)))
        return table

    def need(table: Table) -> int:
        return Measurement.get(console, console.options.update_width(10_000), table).maximum

    # the Name column only when the whole table fits with it; past that, the widest of the
    # other columns is cut to fit (Rich would otherwise cut every column, the ID too), and
    # when every one is down to a few letters, the last columns are left out
    every = list(range(len(heads)))
    wide = need(table_of(every, {})) <= console.width
    cols = every if wide else [i for i in every if i != 1]
    width = {i: max(Text.from_markup(r[i]).cell_len if i < len(r) else 0 for r in rows + [heads])
             for i in cols}

    def fit(cols: list[int]) -> tuple[dict[int, int], int]:
        caps: dict[int, int] = {}
        excess = need(table_of(cols, caps)) - console.width
        while excess > 0 and len(cols) > 1:
            i = max((c for c in cols if c != 0), key=lambda c: caps.get(c, width[c]))
            if caps.get(i, width[i]) <= 5:          # a few letters and the ellipsis: no further
                break
            caps[i] = caps.get(i, width[i]) - 1
            excess -= 1
        return caps, excess

    caps, excess = fit(cols)
    while excess > 0 and len(cols) > 1:             # From, Checked, Storage ... never the ID
        cols = cols[:-1]
        caps, excess = fit(cols)
    table = table_of(cols, caps)

    console.print(table)
    for did, err in errors.items():                 # whole: the file, the key and what it takes
        console.print(f"{did} won't load: {err}", style="red", markup=False, highlight=False,
                      soft_wrap=True)
    for path, why in loader.problems():
        console.print(f"skipped {path}: {why}", style="yellow", markup=False, highlight=False)
    if not wide:
        console.print("`fourier devices show <id>` has a device's full name and limits.",
                      markup=False, highlight=False)
    console.print("Your device isn't listed? Copy a profile's file (`fourier devices show "
                  "generic_sd_card` says where it is) to ~/.config/fourier/devices/<id>.yaml, "
                  "then set your device's id, name and limits in it.", markup=False,
                  highlight=False, soft_wrap=True)


def _format(p) -> str:
    """A profile's format in one short phrase: "44.1 kHz 16-bit stereo"."""
    return f"{p.sample_rate / 1000:g} kHz {p.bit_depth}-bit {p.channels}"


@devices.command("show", short_help="Show a device profile, each value with its source.")
@click.argument("device_id")
def devices_show(device_id):
    """Show a device profile: its file, and each value with the manual page it comes from,
    or its status (convention, unverified)."""
    loader = DeviceLoader()
    try:
        profile = loader.load(device_id)
    except (ValueError, OSError) as e:
        console.print(str(e), style="red", markup=False, highlight=False)
        raise SystemExit(1) from None
    console.print(profile.summary(), markup=False, highlight=False, soft_wrap=True)
    for msg in profile.warnings:
        console.print(f"warning: {msg}", style="yellow", markup=False, highlight=False)
