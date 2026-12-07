"""A small fake ALM Squid Salmple that acts on a synced stick the way the evidence says the real
module does, for tests/test_squid_module_sim.py.

The evidence, cited at each behaviour:
  manual   the ALM022 manual v0.7 (firmware 188), printed pages
  meta     fourier.devices.squid_meta, the port of SquidManager's metadata code
  sticks   real banks parsed on 2026-12-02: the module's own saves (all 8 channels, an empty one
           a 1900-byte WAV, version 0x12345674 chunks, speed 32750 on every channel, cue sets
           end to end) and plain WAVs with no busy chunk that load
  changelog the firmware release notes (64 cue sets in v88, bad cue points trimmed)
  guess    no evidence: the simplest behaviour that fits; the report lists these

Only the module's file effects are modelled. Nothing here plays audio.
"""
from __future__ import annotations

import os
import struct
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from fourier.devices import squid_facts as SF
from fourier.devices import squid_meta as SM
from fourier.devices.squid_check import marker_cue_sets, pool_listed

SPEED_SAVED = 32750          # sticks: every channel of a module save, channels 1 to 5 too
EMPTY_SIZE = 1900            # sticks: an empty channel's WAV
EMPTY_VERSION = 0x12345674   # sticks: the version its 1848-byte chunk carries (layout 186)
# guess: the module has no clock, so its files get one fixed FAT time (FatFs without an RTC);
# what matters is only that it isn't the time a computer wrote the file
MODULE_MTIME = 1_577_836_800  # 2020-01-01 00:00:00, an even second as FAT stores it
# the stick's counts and names (16 sets, 99 banks, 256 Pool entries, "Set ", "Bank ",
# chan-00N.wav, info.txt) are the manual's, in fourier.devices.squid_facts
CHANNELS = range(1, SF.CHANNELS + 1)


@dataclass
class Chan:
    """One channel in the module's RAM: the name it shows and saves under, its audio and its
    settings."""
    name: str
    samples: np.ndarray
    meta: SM.SquidChannel


def _bank_dir(alm: Path, set_name: str | None, bank: int) -> Path:
    # manual p.22: the default set's banks sit in /ALM022, a named set's in "Set <name>"
    return (alm / set_name if set_name else alm) / f"{SF.BANK_PREFIX}{bank}"


def _wavs(folder: Path) -> list[Path]:
    try:
        return sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")
                      and p.suffix.lower() == ".wav")
    except OSError:
        return []


def channel_file(bank: Path, ch: int) -> Path | None:
    """The file the module loads into channel ch (1 to 8): the WAV in the numbered folder, else
    Chan-00x.wav in the bank folder (manual p.22). guess: names compare ignoring case, as FAT."""
    got = _wavs(bank / str(ch))
    if got:
        return got[0]
    want = SF.CHANNEL_FILE.format(ch)
    return next((p for p in _wavs(bank) if p.name.lower() == want), None)


def empty_wav(index: int) -> bytes:
    """An empty channel's file as the module saves it (sticks): a 44-byte PCM header with no
    data, then a 1848-byte layout 186 busy chunk. Its fields are a fresh channel's (meta)."""
    chunk = bytearray(SM.SIZE_186)

    def put(name, fmt, value, extra=0):
        struct.pack_into(fmt, chunk, SM.L186[name][0] + extra, value)

    put("signature", "<I", EMPTY_VERSION)
    put("speed", "<H", SPEED_SAVED)
    put("level", "<H", 19660)
    for name in ("channel_source", "rec_dest", "choke"):
        put(name, "<B", index)
    put("cue_count", "<B", 1)                       # one (0, 0, 0) set (sticks)
    head = (b"RIFF" + struct.pack("<I", 36) + b"WAVE" + b"fmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, SM.SAMPLE_RATE, SM.SAMPLE_RATE * 2, 2, 16)
            + b"data" + struct.pack("<I", 0))
    out = head + b"busy" + struct.pack("<I", len(chunk)) + bytes(chunk)
    assert len(out) == EMPTY_SIZE
    return out


def end_to_end(sets: list[SM.CueSet]) -> list[SM.CueSet]:
    """Cue sets as a module save leaves them (sticks: each ends where the next starts). guess:
    a set the next one doesn't start after keeps its end, as a trimmed bad cue would
    (changelog v88)."""
    out = []
    for i, c in enumerate(sets):
        nxt = sets[i + 1].start if i + 1 < len(sets) else None
        end = nxt if nxt is not None and nxt > c.start else c.end
        out.append(SM.CueSet(c.start, min(max(c.loop, c.start), max(end - 2, c.start)), end))
    return out


class Module:
    """The module and its USB stick: alm is the stick's /ALM022 folder. Every folder it writes
    into is kept in `touched` (relative to alm), so a test knows what is the user's now."""

    def __init__(self, alm: Path, mtime: float | None = MODULE_MTIME):
        self.alm = Path(alm)
        self.mtime = mtime
        self.ram: list[Chan | None] = [None] * 8
        self.bank_name = ""
        self.touched: set[str] = set()

    # --- what the module reads ----------------------------------------------------------

    def load_bank(self, set_name: str | None, bank: int) -> None:
        """LOAD: every channel from a bank (manual p.20), and its info.txt name (p.22)."""
        bdir = _bank_dir(self.alm, set_name, bank)
        for ch in CHANNELS:
            f = channel_file(bdir, ch)
            self.ram[ch - 1] = self._read(f, ch - 1) if f else None
        info = bdir / SF.INFO_TXT
        self.bank_name = info.read_bytes()[:8].decode("ascii", "replace") if info.exists() else ""

    def load_pool(self, ch: int, rel: str) -> None:
        """LOAD a Pool file (Pool/<rel>) into channel ch (manual p.21), as _read loads it."""
        self.ram[ch - 1] = self._read(self.alm / SF.POOL_DIR / rel, ch - 1)

    def load_one(self, ch: int, set_name: str | None, bank: int, from_ch: int | None = None) -> None:
        """LOAD 1: a bank's channel from_ch (ch by default) into channel ch alone, the rest of
        RAM as it was (manual p.20). guess: the channel takes the file's settings with its
        audio, as a bank load does."""
        f = channel_file(_bank_dir(self.alm, set_name, bank), from_ch or ch)
        self.ram[ch - 1] = self._read(f, ch - 1) if f else None

    def _read(self, path: Path, index: int) -> Chan | None:
        """A file loaded into channel index (0 to 7). meta: a busy chunk's settings come whole,
        its channel source, choke and record channel too, whatever channel it goes into
        (SquidMetaDataReader.cpp:88-104); a file without one gets the target channel's
        (:331-339), with its markers as cue sets (p.14; one at sample 0 makes a set, v108,
        where SquidManager's import leaves (0, 0, 0))."""
        samples, meta, _ = SM.read_wav(path, index)
        if not len(samples):
            return None                             # an empty channel's file
        if meta is None:
            meta = SM.SquidChannel.new(index, len(samples))
            markers = SM.wav_markers(path)
            if markers:
                meta.cue_sets = marker_cue_sets(markers, len(samples))[0] or meta.cue_sets
        meta.channel_index = index                  # the folder says it; the chunk doesn't
        return Chan(path.name, samples[:SM.MAX_FRAMES], meta)

    # --- what the module writes ---------------------------------------------------------

    def _stamp(self, path: Path) -> None:
        if self.mtime is not None:
            os.utime(path, (self.mtime, self.mtime))

    def _write_channel(self, bdir: Path, ch: int, c: Chan | None) -> None:
        # guess: a save writes every channel into its numbered folder. The manual (p.22) gives
        # numbered folders as the current layout and Chan-00x.wav for earlier firmware; the
        # only module saves in the research are flat (Bank N/chan-00N.wav, before v135)
        folder = bdir / str(ch)
        folder.mkdir(parents=True, exist_ok=True)
        # guess: a save leaves one WAV in the channel's folder, under the channel's name
        name = c.name if c else SF.CHANNEL_FILE.format(ch)   # sticks: the module's own name, lower case
        for old in _wavs(folder):
            if old.name != name:
                old.unlink()
        dest = folder / name
        if c is None:
            dest.write_bytes(empty_wav(ch - 1))         # sticks: 1900 bytes
        else:
            meta = c.meta
            sets = meta.cue_sets or [SM.CueSet(0, 0, 2 * len(c.samples))]
            # manual p.23: saved files are clipped to their start and end points, the min and
            # max cue when cue sets are used
            lo, hi = min(s.start for s in sets) // 2, max(s.end for s in sets) // 2
            hi = hi if hi > lo else len(c.samples)
            samples = c.samples[lo:hi]
            sets = [SM.CueSet(*(max(0, min(v - 2 * lo, 2 * len(samples))) for v in s)) for s in sets]
            meta = replace(meta, cue_sets=end_to_end(sets), end_of_data=2 * len(samples),
                           speed=SPEED_SAVED, channel_index=ch - 1,
                           cur_cue_set=min(meta.cur_cue_set, len(sets) - 1))
            SM.write_wav(dest, samples, meta)           # meta: the busy chunk after the audio
        self._stamp(dest)

    def save_bank(self, set_name: str | None, bank: int, tweak=None) -> Path:
        """SAVE (manual p.20): the bank loaded, then all 8 channels written back into
        Bank N/1..8 with their settings (guess: the layout, see _write_channel). info.txt is kept (guess: SAVE doesn't rename).
        tweak(ram) changes the channels in RAM first, as playing with the panel would."""
        self.load_bank(set_name, bank)
        if tweak:
            tweak(self.ram)
        return self._save(set_name, bank)

    def _save(self, set_name: str | None, bank: int) -> Path:
        bdir = _bank_dir(self.alm, set_name, bank)
        bdir.mkdir(parents=True, exist_ok=True)
        for ch in CHANNELS:
            self._write_channel(bdir, ch, self.ram[ch - 1])
        info = bdir / SF.INFO_TXT
        if not info.exists() and self.bank_name:        # guess: a new bank gets RAM's name
            info.write_bytes(self.bank_name.encode("ascii", "replace"))
            self._stamp(info)
        self.touched.add(bdir.relative_to(self.alm).as_posix())
        return bdir

    def new_bank(self, set_name: str | None, from_bank: tuple[str | None, int] | None = None) -> int:
        """SAVE into the next free bank number of a set (guess: one past the highest; the
        changelog's "saved as"), from what's in RAM or from_bank loaded first."""
        if from_bank:
            self.load_bank(*from_bank)
        base = self.alm / set_name if set_name else self.alm
        nums = [int(p.name[5:]) for p in base.glob("Bank *") if p.name[5:].isdigit()]
        n = max(nums, default=0) + 1
        assert n <= SF.MAX_BANKS
        self._save(set_name, n)
        return n

    def edit_settings(self, path: Path, **fields) -> None:
        """A channel's settings changed and saved (SAVE 1, manual p.20): only its busy chunk
        changes, and only that file is rewritten. Default edit: a longer decay."""
        path = Path(path)
        index = int(path.parent.name) - 1 if path.parent.name.isdigit() else 0
        samples, meta, _ = SM.read_wav(path, index)
        if meta is None:
            meta = SM.SquidChannel.new(index, len(samples), SM.wav_markers(path))
        for k, v in (fields or {"decay": (meta.decay + 6553) % 65536}).items():
            setattr(meta, k, v)
        meta.speed = SPEED_SAVED
        SM.write_wav(path, samples, meta)
        self._stamp(path)
        self.touched.add(path.parent.parent.relative_to(self.alm).as_posix())


# --- what the user does on a computer ------------------------------------------------------

def delete_bank(alm: Path, set_name: str | None, bank: int) -> None:
    rmtree(_bank_dir(Path(alm), set_name, bank))


def rename_bank(alm: Path, set_name: str | None, bank: int, to: int) -> str:
    """A bank folder renamed by hand; returns the new folder, relative to alm."""
    src = _bank_dir(Path(alm), set_name, bank)
    dst = _bank_dir(Path(alm), set_name, to)
    src.rename(dst)
    return dst.relative_to(alm).as_posix()


def rename_info(alm: Path, set_name: str | None, bank: int, name: str, newline: bool = True) -> str:
    """info.txt rewritten in a text editor (manual p.22: its first 8 ASCII characters name the
    bank; sticks: a trailing newline and more than 8 characters both load)."""
    bdir = _bank_dir(Path(alm), set_name, bank)
    (bdir / SF.INFO_TXT).write_bytes(name.encode("ascii") + (b"\n" if newline else b""))
    return bdir.relative_to(alm).as_posix()


def plain_wav(path: Path, frames: int = 2205, seed: int = 0) -> None:
    """A 16-bit mono 44.1 kHz WAV with no busy chunk (sticks: such files load)."""
    rng = np.random.default_rng(seed)
    data = (rng.standard_normal(frames) * 3000).astype("<i2").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE" + b"fmt "
                     + struct.pack("<IHHIIHH", 16, 1, 1, SM.SAMPLE_RATE, SM.SAMPLE_RATE * 2, 2, 16)
                     + b"data" + struct.pack("<I", len(data)) + data)


def add_own_set(alm: Path, name: str, banks: int = 1) -> str:
    """The user's own bank set (manual p.22: "Set <name>"), made on a computer: plain WAVs in
    numbered folders and an info.txt per bank."""
    for b in range(1, banks + 1):
        bdir = Path(alm) / f"{SF.SET_PREFIX}{name}" / f"{SF.BANK_PREFIX}{b}"
        for ch in (1, 2):
            plain_wav(bdir / str(ch) / f"{name}_{b:02d}{ch}.wav", seed=b * 10 + ch)
        (bdir / SF.INFO_TXT).write_bytes(f"{name[:5]} {b}".encode("ascii"))
    return f"{SF.SET_PREFIX}{name}"


def fat_touch(root: Path, fold: bool = True) -> None:
    """What a FAT copy of the stick (to a computer and back) does to every path under root:
    times to FAT's 2 s (an even second, rounded down), and, with fold, names folded to lower
    case. A real FAT stick then finds a folder under either spelling; here each folded folder
    keeps a link under its old spelling, which listings skip as the code skips links. Files
    get no such link, so a path spelled the old way to a file is missing here where FAT would
    open it: a test that reads one by its old spelling fails here first."""
    root = Path(root)
    for dp, _dns, fns in os.walk(root):
        for f in fns:
            p = Path(dp) / f
            if p.is_symlink():
                continue
            t = int(p.stat().st_mtime) // 2 * 2
            t = t - 2 if t == int(p.stat().st_mtime) else t   # always moves, as a copy would
            os.utime(p, (t, t))
    if not fold:
        return
    for dp, dns, fns in os.walk(root, topdown=False):
        for f in fns:
            p = Path(dp) / f
            if not p.is_symlink() and f != f.lower():
                st = p.stat()
                p.rename(p.with_name(f.lower()))
                os.utime(p.with_name(f.lower()), (st.st_atime, st.st_mtime))
        for d in dns:
            p = Path(dp) / d
            if not p.is_symlink() and d != d.lower():
                p.rename(p.with_name(d.lower()))
                os.symlink(d.lower(), p)


# The folds macOS's drivers showed on real volumes (os.path.samefile on each pair, 2026-12):
# FAT (msdos) upper-cases a-z and Latin-1 à-ö, ø-þ and nothing else, so "ß", "ı", "ſ", "µ",
# Cyrillic and Latin Extended-A stay themselves. exFAT upper-cases one character to one, Cyrillic
# and Latin Extended-A included, and still keeps "ß", "ı", "ſ" and "µ" apart from "ss", "i",
# "s" and "Μ". A Mac lists names decomposed and looks them up precomposed, so both take NFC
# first (which also makes the Kelvin sign a K)
_FAT_UPPER = str.maketrans({c: c.upper() for c in (
    "abcdefghijklmnopqrstuvwxyz" + "".join(map(chr, [*range(0xE0, 0xF7), *range(0xF8, 0xFF)])))})
FOLDS = {
    "fat": lambda n: unicodedata.normalize("NFC", n).translate(_FAT_UPPER),
    "exfat": lambda n: "".join(u if len(u := c.upper()) == 1 and c not in "\u00df\u0131\u017f\u00b5"
                               else c for c in unicodedata.normalize("NFC", n)),
}


def fat_open(root: Path, rel: str, fs: str = "fat") -> Path | None:
    """The file a FAT (or exFAT) stick opens for rel under root: each name looked up the way
    that file system folds names (FOLDS), links skipped as listings skip them; None when
    there's none."""
    fold = FOLDS[fs]
    here = Path(root)
    for part in rel.split("/"):
        try:
            hit = next((e for e in sorted(os.scandir(here), key=lambda e: e.name)
                        if not e.is_symlink() and fold(e.name) == fold(part)), None)
        except OSError:
            return None
        if hit is None:
            return None
        here = Path(hit.path)
    return here


def fat_card(monkeypatch, fs: str = "fat") -> None:
    """Have the sync see this disk as a FAT (or exFAT) card: it ignores case, and two names are
    one file when the card's lookup opens the same file for both (fat_open)."""
    from fourier import safety
    monkeypatch.setattr(safety, "ignores_case", lambda dest, names: True)
    monkeypatch.setattr(safety, "_same_file", lambda dest, a, b: (
        (x := fat_open(dest, a, fs)) is not None and x == fat_open(dest, b, fs)))


def rmtree(path: Path) -> None:
    """Remove a folder on the stick bottom up by name, the way a person deleting it would: a
    file or "._" twin already gone counts as removed. (shutil.rmtree's descriptor-relative walk
    fails on macOS's FAT and exFAT drivers, and macOS removes a twin itself when the file or
    folder beside it goes.)"""
    for dp, dns, fns in os.walk(path, topdown=False):
        for f in fns:
            try:
                os.remove(os.path.join(dp, f))
            except FileNotFoundError:
                pass
        for d in dns:
            q = os.path.join(dp, d)
            try:
                os.remove(q) if os.path.islink(q) else os.rmdir(q)
            except FileNotFoundError:
                pass
    try:
        os.rmdir(path)
    except FileNotFoundError:
        pass


def apple_double(monkeypatch, root: Path) -> None:
    """Have each file a sync copies under root leave what macOS left on real FAT and exFAT
    volumes: a "._" twin beside the file and beside each folder under root made since this call
    (macOS gives each a com.apple.provenance attribute, which those file systems keep in
    "._<name>")."""
    from fourier import platforms
    real = platforms.copy_file_whole
    root = Path(root)
    there = {Path(dp) for dp, _dns, _fns in os.walk(root)}

    def copy(src, dst, *a, **k):
        real(src, dst, *a, **k)
        dst = Path(dst)
        for p in (dst, *(d for d in dst.parents if root in d.parents and d not in there)):
            (p.parent / f"._{p.name}").write_bytes(b"\x00\x05\x16\x07")   # AppleDouble's magic
    monkeypatch.setattr(platforms, "copy_file_whole", copy)


# --- what the module can load --------------------------------------------------------------

def unloadable(alm: Path) -> list[str]:
    """What on the stick the module couldn't load as Fourier or the user meant it: more than
    16 bank sets (p.20), more than 99 banks in a set (p.19), a channel folder holding more than
    one WAV (p.22 gives one per folder; guess: which one loads is undefined), a bank WAV that
    isn't 16-bit mono 44.1 kHz with a busy chunk squid_meta reads (p.22, meta), and a Pool
    folder over 256 entries (p.21). [] when there's none."""
    alm = Path(alm)
    bad = []
    sets = [p for p in alm.iterdir() if p.is_dir() and not p.is_symlink()
            and p.name.lower().startswith(SF.SET_PREFIX.lower())]
    if len(sets) + 1 > SF.MAX_SETS:
        bad.append(f"{len(sets) + 1} bank sets")
    for base in [alm, *sets]:
        banks = [p for p in base.iterdir() if p.is_dir() and not p.is_symlink()
                 and p.name.lower().startswith(SF.BANK_PREFIX.lower())]
        if len(banks) > SF.MAX_BANKS:
            bad.append(f"{base.name}: {len(banks)} banks")
        for b in banks:
            for ch in CHANNELS:
                wavs = _wavs(b / str(ch))
                rel = (b / str(ch)).relative_to(alm).as_posix()
                if len(wavs) > 1:
                    bad.append(f"{rel}: {len(wavs)} WAVs")
                for w in wavs:
                    try:
                        SM.read_wav(w, ch - 1)
                    except ValueError as e:
                        bad.append(f"{rel}/{w.name}: {e}")
    pool = alm / SF.POOL_DIR
    for dp, dns, fns in os.walk(pool):     # it lists folders and WAVs (squid_check.pool_listed)
        n = len([x for x in dns if pool_listed(x, True)] + [x for x in fns if pool_listed(x, False)])
        if n > SF.POOL_ENTRIES:
            bad.append(f"{Path(dp).relative_to(alm).as_posix()}: {n} entries")
    return bad
