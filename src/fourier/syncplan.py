"""What a sync copies, keeps and removes on a card: plan_sync sorts every file of the render
and of the card folder into a SyncPlan, record_sync records it on the card (cardrecord.py),
and empty_folders_left removes the folders a --delete left empty. cli/releases.py's sync
does the copying.
"""
from __future__ import annotations

import os
from enum import Enum
from pathlib import Path, PurePath
from typing import overload

# ignores_case and _same_file are looked up through card (card.ignores_case), so one place
# decides how this card compares names, for the plan and for card.py's checks alike
from . import card
from .card import (CARD_TMP, _apple_double, _by_key, _folder_files, _folders, _one_file,
                   bank_of, card_files, card_fold, check_no_linked_folders, in_roots, name_key,
                   owned_dir, walk_roots)
from .cardrecord import record_card, synced_files, synced_state, synced_units
from .devices import squid_facts as SF
from .digest import md5_file
from .guards import UnsafePath, _resolve


class Outcome(str, Enum):
    """What a sync does with a file (or, for the bank sets, a folder) on the card. Each is
    one of SyncPlan's lists, by the same name."""

    COPY = "copy"
    """The render's files to write."""
    REPLACED = "replaced"
    """Those of copy that write over a card file."""
    SAME = "same"
    """On the card with the render's contents."""
    KEPT = "kept"
    """Changed on the card since a sync wrote it, the render's unchanged."""
    CONFLICTS = "conflicts"
    """Changed on the card and in the render."""
    UNKNOWN = "unknown"
    """On the card, differing from the render, with no record of a sync writing it."""
    DIFFER = "differ"
    """The render's, with a format 2 record whose size and time are the recorded ones and
    bytes that are neither the render's nor the recorded ones (old audio an older sync left,
    or an edit on the device): left until overwrite_changed."""
    DELETE = "delete"
    """With --delete (and in a bank the render replaces whole): files the render doesn't have
    whose bytes are a sync's."""
    KEPT_EXTRA = "kept_extra"
    """Such files whose bytes aren't a sync's, or have no record. Never deleted."""
    LOCKED = "locked"
    """With --delete: locked files the render couldn't hold. Never deleted."""
    GONE = "gone"
    """Files earlier syncs wrote that aren't on the card any more (a delete that stopped)."""
    SKIPPED = "skipped"
    """The render's files in a foreign set, a user bank or a saved bank: not written."""
    NEW_SETS = "new_sets"
    """Bank set folders this sync creates."""
    NEW_BANKS = "new_banks"
    """Bank folders this sync creates."""
    FOREIGN_SETS = "foreign_sets"
    """Set folders on the card no sync made, whose banks the render had: left alone."""
    USER_BANKS = "user_banks"
    """Bank folders on the card no sync made: kept whole."""
    SAVED_BANKS = "saved_banks"
    """Bank folders a sync made that hold a file no sync wrote unchanged: kept whole."""


class _Outcome:
    """A SyncPlan attribute that is the plan's list for one Outcome: plan.copy is
    plan.outcomes[Outcome.COPY], and setting one sets the other."""

    def __init__(self, outcome: Outcome):
        self.outcome = outcome

    @overload
    def __get__(self, plan: None, owner: type) -> _Outcome:
        ...

    @overload
    def __get__(self, plan: SyncPlan, owner: type) -> list[str]:
        ...

    def __get__(self, plan, owner=None):
        return self if plan is None else plan.outcomes[self.outcome]

    def __set__(self, plan: SyncPlan, files: list[str]) -> None:
        plan.outcomes[self.outcome] = files


class SyncPlan:
    """What a sync does with each file of the render and of the card folder.

    - outcomes: a list of files (or bank folders) for each Outcome, also read and set by its
      name (plan.copy, plan.kept, ...). Only delete's files are ever removed.
    - What record_sync needs: what earlier syncs to this card recorded (known, state,
      pending, old) and the render's marker (rendered: the part of it this sync writes).
    - With bank sets: the sets and banks earlier syncs made, and clean_banks, the ones a sync
      made that hold only its own files (the banks it may write into).
    - How the card compares names: fold, and card_names, the card's spelling of a render file
      it spells otherwise.
    """

    copy = _Outcome(Outcome.COPY)
    replaced = _Outcome(Outcome.REPLACED)
    same = _Outcome(Outcome.SAME)
    kept = _Outcome(Outcome.KEPT)
    conflicts = _Outcome(Outcome.CONFLICTS)
    unknown = _Outcome(Outcome.UNKNOWN)
    differ = _Outcome(Outcome.DIFFER)
    delete = _Outcome(Outcome.DELETE)
    kept_extra = _Outcome(Outcome.KEPT_EXTRA)
    locked = _Outcome(Outcome.LOCKED)
    gone = _Outcome(Outcome.GONE)
    skipped = _Outcome(Outcome.SKIPPED)
    new_sets = _Outcome(Outcome.NEW_SETS)
    new_banks = _Outcome(Outcome.NEW_BANKS)
    foreign_sets = _Outcome(Outcome.FOREIGN_SETS)
    user_banks = _Outcome(Outcome.USER_BANKS)
    saved_banks = _Outcome(Outcome.SAVED_BANKS)

    def __init__(self, device_id: str, render_dir, dest, volume, rendered: dict, pruning: bool,
                 roots=()):
        self.device_id, self.volume = device_id, volume
        self.render_dir, self.dest = Path(render_dir), Path(dest)
        self.rendered = rendered               # the render's {file: [size, md5]}
        self.pruning = pruning                 # a --delete sync
        self.roots = tuple(roots)              # the profile's paths.roots ((): the card folder)
        self.known = synced_files(device_id, dest, volume, roots)
        self.state, self.pending, self.old = synced_state(device_id, dest, volume, roots)
        self.outcomes: dict[Outcome, list[str]] = {o: [] for o in Outcome}
        self.sets, self.banks = synced_units(device_id, dest, volume, roots)
        self.clean_banks: set[str] = set()     # banks a sync made, holding only its own files
        self.fold = False                      # the card ignores case (ignores_case)
        self.card_names: dict[str, str] = {}   # a render file the card spells otherwise: its spelling
        self.set_names: list[str] = []         # the card's bank set folders, as it lists them

    def key(self, name: str) -> str:
        """A name as the card compares it: case-folded on a card that ignores case."""
        return name_key(name) if self.fold else name

    def is_one(self, a: str, b: str) -> bool:
        """Whether two names (relative to dest) are one entry on the card: equal, or, on a card
        that ignores case, with one key and one file or folder to the card (_same_file)."""
        return a == b or (self.fold and name_key(a) == name_key(b) and card._same_file(self.dest, a, b))

    def find(self, name: str, names) -> str | None:
        """name's own entry among names (relative to dest), as is_one() decides; None."""
        return next((n for n in names if self.is_one(name, n)), None)

    def own_sets(self) -> set[str]:
        return self.sets | set(self.new_sets)

    def own_banks(self) -> set[str]:
        return self.banks | set(self.new_banks)

    def removable(self, folder: str) -> bool:
        """Whether a folder (relative to dest) is one a --delete may remove once it's empty:
        inside a root, a bank this sync may write into, or a set folder a sync made."""
        if owned_dir(folder, self.roots):
            return True
        b = bank_of(folder)
        if b:
            return self.find(b, self.clean_banks | set(self.new_banks)) is not None
        return self.find(folder, self.own_sets()) is not None


    def junk(self) -> list[str]:
        """The "._" twins, .DS_Store files and stopped copies a sync sweeps (relative to
        dest): any in its roots and its banks, and the twin of each folder of Fourier's that
        sits outside them: a root ("Pool/._Fourier"), a set it made ("._Set F-Kit") and a bank
        in one ("Set F-Kit/._Bank 2"), and, without roots, the card folder ("../._Fourier").
        macOS gives every file and folder it writes on FAT or exFAT a "._" twin. A "._" file is
        taken only when it is one (AppleDouble, by its first bytes), and a folder's only while
        the folder is there: one of the user's, or a file of theirs named "._", stays."""
        out = [f"{rel}/{fn}".lstrip("/") for dp, rel, fns in walk_roots(self.dest, self.roots)
               for fn in fns if _sweepable(Path(dp) / fn)]
        for b in sorted(self.clean_banks | set(self.new_banks)):
            out += [f for f in _folder_files(self.dest / b, self.dest) if _sweepable(self.dest / f)]
        for s in _folders(self.dest):
            if self.find(s, self.own_sets()):
                out += self._twin("", s)
                for b in _folders(self.dest / s):
                    if self.find(f"{s}/{b}", self.own_banks()):
                        out += self._twin(s, b)
                out += [f"{s}/{e.name}" for e in os.scandir(self.dest / s)
                        if e.is_file(follow_symlinks=False) and not e.name.startswith("._")
                        and _sweepable(Path(e.path))]
        for r in self.roots:
            head, _, name = r.strip("/").rpartition("/")
            out += self._twin(head, name)
        if not self.roots and _resolve(self.dest) != _resolve(self.volume):
            out += self._twin("..", self.dest.name)
        return sorted(set(out))

    def _twin(self, folder: str, name: str) -> list[str]:
        """[folder/._name] when name is a folder in folder (relative to dest) and ._name beside
        it is its AppleDouble twin; [] otherwise."""
        t = self.dest / folder / f"._{name}"
        ok = (self.dest / folder / name).is_dir() and t.is_file() and _apple_double(t)
        return [f"{folder}/._{name}".lstrip("/")] if ok else []

    def scope_files(self) -> dict[str, Path]:
        """The card files this sync looks after: those in its roots and in the banks it may
        write into."""
        out = card_files(self.dest, self.roots)
        for b in sorted(self.clean_banks | set(self.new_banks)):
            if (self.dest / b).is_dir():
                out.update({f: self.dest / f for f in _folder_files(self.dest / b, self.dest)
                            if not Path(f).name.startswith(".")})
        return out

    def summary(self) -> str:
        """One line: what the sync did, and what it left on the card and why."""
        line = (f"Copied {len(self.copy) - len(self.replaced)}, replaced {len(self.replaced)}, "
                f"deleted {len(self.delete)}")
        changed = len(self.kept) + len(self.conflicts) + len(self.kept_extra)
        for n, what in ((changed, "kept {} changed on the card"),
                        (len(self.differ), "kept {} that differ from an older Fourier's record"),
                        (len(self.unknown), "left {} that " + ("isn't" if len(self.unknown) == 1
                                                                else "aren't") + " Fourier's"),
                        (len(self.locked), "kept {} locked")):
            if n:
                line += "; " + what.format(n)
        return line



def _sweepable(path: Path) -> bool:
    """Whether a sync sweeps this file: a "._" twin that is one (AppleDouble, by its first
    bytes), a .DS_Store, or a copy that stopped (".name.wav.fourier-tmp")."""
    fn = path.name
    if fn.startswith("._"):
        return _apple_double(path)
    return fn == ".DS_Store" or (fn.startswith(".") and fn.endswith(CARD_TMP))


def plan_sync(device_id: str, render_dir, rendered: dict, dest, volume, delete: bool = False,
              overwrite_changed: bool = False, protected=(), log=None, roots=(),
              bank_sets: bool = False) -> SyncPlan:
    """What syncing render_dir (rendered: its marker's {file: [size, md5]}) into the card
    folder dest does, given what earlier syncs to this card recorded (synced_state).

    A card file is the render's only when its contents are known to be: it was hashed in this
    sync, or a sync recorded [size, mtime, md5] for it, no copy that stopped may have replaced
    it since (pending), its size and mtime are still the recorded ones and that md5 is the
    render's. Size and time alone prove nothing: a render can hold another sound at a path
    with the same length and the same second. A card file is replaced or deleted only when
    its hash shows it's still what a sync wrote (or meant to write, for a copy that stopped);
    a file changed on the card since is kept (overwrite_changed replaces it), and never
    deleted. An unchanged render's re-sync hashes nothing.

    A format 2 record (old) is never proof of content: its md5 may be the render's for a card
    file that held other audio, and an edit on the device can keep a file's size and time.
    A file whose size and time are still the recorded ones is hashed: the render's bytes are
    the render's, the recorded bytes are a sync's, and anything else is left as it is: in
    differ until overwrite_changed replaces it, or, when the render dropped it, in kept_extra,
    never deleted. One whose size or time moved is a
    change on the card, as with any record. log says when that hashing starts and how far
    it got. A record is looked up under another case only when the card ignores case. With
    roots, only the card's files inside them are looked at, and the render must hold no other,
    except bank folders with bank_sets (plan_banks). A file it would copy into a folder on the
    card that's a link stops the sync (check_no_linked_folders)."""
    _check_render_names(device_id, rendered, roots, bank_sets)
    plan = SyncPlan(device_id, render_dir, dest, volume, rendered, delete, roots)
    on_card = card_files(dest, roots)
    # a card's file system usually ignores case: a render's "Kick.wav" is the card's "kick.wav",
    # and its record can be under either spelling. Every name is compared through plan.key, and
    # a folder or file is taken under the one spelling the card lists, so one file is never
    # both the render's and an extra
    tops = _folders(Path(dest))
    fold = plan.fold = card.ignores_case(dest, list(on_card) + tops)
    if bank_sets:
        _bank_units(plan, rendered, on_card)
    recs = _Records(plan, dest, on_card)
    if plan.clean_banks:                        # a bank a sync made is one unit: hashed whole
        _save_changed_banks(plan, on_card, recs)
    folded = _by_key(on_card) if fold else {}
    rendered = _skip_kept_banks(plan, rendered)
    pairs = _pair_files(plan, dest, rendered, on_card, folded)
    matched = {crel for _rel, crel in pairs if crel}
    locked = {plan.key(k) for k in protected}   # the render's spellings, compared as the card does
    extras = _extras(plan, rendered, on_card, matched, locked, delete)
    stats = {k: on_card[k].stat() for k in sorted(matched | set(extras))}
    _hash_old_records(recs, stats, log)
    _sort_render_files(plan, pairs, stats, recs, overwrite_changed)
    if delete:
        plan.locked = sorted(k for k in set(on_card) - set(rendered) - matched if plan.key(k) in locked)
    _sort_extras(plan, extras, stats, recs)
    if delete:
        saved = {plan.key(b) for b in plan.saved_banks}
        plan.gone = sorted(k for k in plan.known if k not in on_card and name_key(k) not in folded
                           and plan.key(bank_of(k) or "") not in saved)
    check_no_linked_folders(dest, [plan.card_names.get(r, r) for r in plan.copy], plan.fold)
    if bank_sets:
        _set_limit(plan)
        _pool_limit(plan)
    return plan


def _check_render_names(device_id: str, rendered: dict, roots, bank_sets: bool) -> None:
    """Stop on a render holding a file outside the folders the device owns on the card
    (roots; with bank_sets, bank folders too), or two files a card opens as one."""
    outside = sorted(r for r in rendered if not in_roots(r, roots) and not (bank_sets and bank_of(r)))
    if outside:
        raise UnsafePath(f"the render holds files outside the folders {device_id} owns on the "
                         f"card ({', '.join(roots)}), e.g. {outside[0]}: render it again")
    # the render's names are its files, each copied as itself; two an exFAT card opens as one
    # file would be written one over the other (Fourier names a device's files apart: a render
    # made elsewhere, or by hand, can hold them)
    one: dict[str, str] = {}
    for rel in sorted(rendered):
        other = one.setdefault(card_fold(rel), rel)
        if other != rel:
            raise UnsafePath(f"the render holds {other} and {rel}, which a card can open as one "
                             f"file, so one would be written over the other: render it again")


def _untouched(rec, st) -> bool:
    """Whether a card file's size and mtime (st) are still the ones its record holds."""
    return rec is not None and (st.st_size, int(st.st_mtime)) == (rec[0], rec[1])


class _Records:
    """What earlier syncs recorded for each card file (state, pending, old), found under the
    card's spelling or, on a card that ignores case, another one it opens as the same file;
    and the card files' md5s, each hashed at most once (sums). old_set: the files whose old
    (format 2) record still has their size and time, which plan_sync fills before it sorts
    the files."""

    def __init__(self, plan: SyncPlan, dest, on_card: dict):
        self.dest, self.on_card = dest, on_card
        self.tables = [(t, _by_key(t) if plan.fold else {})
                       for t in (plan.state, plan.pending, plan.old)]
        self.old_set: set[str] = set()
        self.sums: dict[str, str] = {}

    def recs(self, rel) -> list:
        """The state, pending and old records of a card file: [state, pending, old], or None each."""
        return [t[rel] if rel in t else t[k] if (k := _one_file(self.dest, rel, ft)) else None
                for t, ft in self.tables]

    def card_md5(self, rel) -> str | None:
        """The card file's md5; None for a file whose one record is a format 2 one with its
        size or time moved: a change on the card, never read."""
        state, pend, old = self.recs(rel)
        if old is not None and state is None and pend is None and rel not in self.old_set:
            return None
        if rel not in self.sums:
            self.sums[rel] = md5_file(self.on_card[rel])
        return self.sums[rel]

    def recorded_md5(self, rel, st) -> str | None:
        """The md5 a sync recorded for this card file, while its size and mtime are as
        recorded and no copy that stopped may have replaced it."""
        state, pend, _old = self.recs(rel)
        return state[2] if pend is None and _untouched(state, st) else None

    def as_written(self, rel, st) -> bool:
        """Whether the card file is, by its hash, what a sync wrote or what a copy that stopped
        meant to write."""
        return any(r is not None and r[0] == st.st_size and self.card_md5(rel) == r[2]
                   for r in self.recs(rel))


def _save_changed_banks(plan: SyncPlan, on_card: dict, recs: _Records) -> None:
    """Move each bank a sync made that holds a file no sync wrote unchanged from clean_banks
    to saved_banks, and its files out of on_card: such a bank is kept whole."""
    banks = plan.clean_banks
    inside = [k for k in on_card if bank_of(k) in banks]       # the card's spellings
    for k in inside:
        st = on_card[k].stat()
        if recs.recorded_md5(k, st) is None and not recs.as_written(k, st):
            plan.saved_banks.append(str(bank_of(k)))
    plan.saved_banks = sorted(set(plan.saved_banks))
    banks -= set(plan.saved_banks)
    for k in inside:
        if bank_of(k) in plan.saved_banks:
            del on_card[k]


def _skip_kept_banks(plan: SyncPlan, rendered: dict) -> dict:
    """The render's files this sync writes: all but those in a bank kept whole (saved or the
    user's) or in a set folder no sync made, which go to skipped. Sets plan.rendered to them."""
    kept = {plan.key(b) for b in plan.saved_banks + plan.user_banks}
    alien = {plan.key(s) for s in plan.foreign_sets}
    plan.skipped = sorted(r for r in rendered if plan.key(bank_of(r) or "") in kept
                          or plan.key(r.split("/")[0]) in alien)
    rendered = {k: v for k, v in rendered.items() if k not in set(plan.skipped)}
    plan.rendered = rendered
    return rendered


def _pair_files(plan: SyncPlan, dest, rendered: dict, on_card: dict, folded: dict) -> list:
    """(render file, its card file in dest or None) for each file of the render, sorted;
    sets plan.card_names, the card's spelling of each one it spells otherwise."""
    pairs = []                                  # (render file, card file or None)
    for rel in sorted(rendered):
        # another spelling is the render file's only when the card opens both as one file
        crel = rel if rel in on_card else _one_file(dest, rel, folded)
        pairs.append((rel, crel))
    plan.card_names = {rel: crel for rel, crel in pairs if crel and crel != rel}
    return pairs


def _extras(plan: SyncPlan, rendered: dict, on_card: dict, matched: set, locked: set,
            delete: bool) -> list[str]:
    """The card files the render doesn't have that this sync may delete, sorted: with
    delete, all but the locked ones; and, --delete or not, those of a bank the render has."""
    extras = sorted(k for k in set(on_card) - set(rendered) - matched
                    if plan.key(k) not in locked) if delete else []
    # a bank the render has is replaced whole: the files it no longer has go, --delete or not
    renewed = {plan.key(b) for r in rendered if (b := bank_of(r))} & {plan.key(b) for b in plan.clean_banks}
    stale = sorted(k for k in set(on_card) - set(rendered) - matched
                   if plan.key(bank_of(k) or "") in renewed)
    return sorted(set(extras) | set(stale))


def _hash_old_records(recs: _Records, stats: dict, log) -> None:
    """Hash the files whose format 2 record still has their size and time (recs.old_set), and
    say so through log: they're hashed first, so the line is true."""
    old = [k for k in sorted(stats) if _untouched(recs.recs(k)[2], stats[k])]
    recs.old_set.update(old)
    if old and log:
        log(f"Checking the {len(old):,} files an older Fourier recorded on this card")
    for i, k in enumerate(old, 1):              # hashed first, so the line above is true
        recs.card_md5(k)
        if log and i % 500 == 0 and i < len(old):
            log(f"  {i:,}/{len(old):,}")


def _sort_render_files(plan: SyncPlan, pairs: list, stats: dict, recs: _Records,
                       overwrite_changed: bool) -> None:
    """Sort each render file into copy (and replaced), same, differ, kept, conflicts or
    unknown, by what its card file holds."""
    for rel, crel in pairs:
        size, md5 = plan.rendered[rel][0], plan.rendered[rel][1]
        if crel is None:
            plan.copy.append(rel)
            continue
        st = stats[crel]
        if plan.key(crel) == plan.key(rel) and st.st_size == size and (
                recs.recorded_md5(crel, st) == md5 or recs.card_md5(crel) == md5):
            plan.same.append(rel)                  # the render's bytes, recorded or hashed
            continue
        if overwrite_changed or recs.as_written(crel, st):
            plan.copy.append(rel)
            plan.replaced.append(rel)
            continue
        if crel in recs.old_set:
            plan.differ.append(rel)
            continue
        found = [r for r in recs.recs(crel) if r]
        if found:
            (plan.kept if any(r[2] == md5 for r in found) else plan.conflicts).append(rel)
        else:
            plan.unknown.append(rel)


def _sort_extras(plan: SyncPlan, extras: list[str], stats: dict, recs: _Records) -> None:
    """Sort the card files the render doesn't have into delete, when their bytes are a sync's,
    or kept_extra."""
    for rel in extras:
        if recs.as_written(rel, stats[rel]):
            plan.delete.append(rel)
        else:                                      # only a sync's own bytes are ever deleted
            plan.kept_extra.append(rel)


def _set_limit(plan: SyncPlan) -> None:
    """Stop, before anything is written, when the stick would end the sync with more than
    SF.MAX_SETS bank sets: those on it, less the ones this sync really removes (the folders
    its --delete leaves empty, as a dry run of empty_folders_left finds them), plus the new
    ones, plus the default set."""
    if not plan.new_sets:
        return
    going: list[str] = []
    if plan.pruning or plan.delete:
        removed = empty_folders_left(plan.dest, plan.delete + plan.gone, plan.roots,
                                     removable=plan.removable, dry=True, swept=plan.junk())
        going = [n for n in plan.set_names if n in removed]      # the card's own spellings
    end = len(plan.set_names) - len(going) + len(plan.new_sets) + 1
    if end > SF.MAX_SETS:
        from .packs.squid import where_to_edit
        mine = [n for n in plan.set_names if plan.find(n, plan.sets)]
        raise UnsafePath(f"the stick would end with {end} bank sets (the default one, "
                         f"{len(plan.set_names) - len(going)} on it now and {len(plan.new_sets)} new: "
                         f"{', '.join(plan.new_sets)}), and the Squid takes {SF.MAX_SETS}. "
                         f"Fourier's on the stick: {', '.join(mine) or 'none'}. Move a set off the "
                         f"stick, or take a template out of {where_to_edit()} and render again")


def _pool_limit(plan: SyncPlan) -> None:
    """Stop, before anything is written, when the sync would add entries to a Pool folder and
    leave it listing more than SF.POOL_ENTRIES: the folder holding the first root (the
    stick's Pool) and each folder of the render inside the roots. Entries count as the Squid
    lists them (squid_check.pool_listed: folders and WAVs; links left out), less the files and
    folders this sync's --delete removes (as _set_limit finds them, then by inode), and a render
    name counts as new when the card can't open it: the card's own lookup decides."""
    from .devices.squid_check import pool_listed
    going = list(plan.delete)
    if plan.pruning or plan.delete:
        going += empty_folders_left(plan.dest, plan.delete + plan.gone, plan.roots,
                                    removable=plan.removable, dry=True, swept=plan.junk())
    gone = set()                                 # the card's own files and folders, by inode
    for x in going:
        try:
            st = os.stat(plan.dest / x, follow_symlinks=False)
            gone.add((st.st_dev, st.st_ino))
        except OSError:
            pass
    root = plan.roots[0].strip("/") if plan.roots else ""
    top = root.rsplit("/", 1)[0] if "/" in root else None
    adds: dict[str, set[str]] = {}
    for r in plan.rendered:
        parts = r.split("/")
        for i in range(1, len(parts)):
            folder = "/".join(parts[:i])
            if folder == top or owned_dir(folder, plan.roots):
                adds.setdefault(folder, set()).add(parts[i])
    over: list[tuple[str, int, int]] = []
    for folder, names in sorted(adds.items()):
        try:
            there = [e for e in os.scandir(plan.dest / folder)
                     if pool_listed(e.name, e.is_dir()) and not e.is_symlink()
                     and (e.stat(follow_symlinks=False).st_dev,
                          e.stat(follow_symlinks=False).st_ino) not in gone]
        except OSError:
            there = []
        new = [n for n in names if not os.path.lexists(plan.dest / folder / n)]   # as the card looks up
        if new and len(there) + len(new) > SF.POOL_ENTRIES:
            over.append((folder, len(there), len(there) + len(new)))
    if over:
        eg = "; ".join(f"{f}: {a:,} entries now, {b:,} after" for f, a, b in over[:3])
        raise UnsafePath(f"the Squid lists {SF.POOL_ENTRIES} entries a Pool folder, and this sync "
                         f"would go past that ({eg}). Move some of your own files or folders out "
                         f"of {over[0][0]} and sync again")


def _bank_units(plan: SyncPlan, rendered: dict, on_card: dict) -> None:
    """Sort the bank sets and banks of a sync (plan's new_sets, foreign_sets, new_banks,
    user_banks, clean_banks), and add the files of the banks a sync made to on_card, to be
    checked whole (plan_sync moves a bank holding a file no sync wrote unchanged to
    saved_banks). A set or bank of the render or the record is a folder on the card when the
    card says so (plan.find), and is then taken under the spelling the card lists; two
    folders the card keeps apart stay two."""
    dest = plan.dest
    plan.set_names = [n for n in _folders(dest) if name_key(n).startswith("set ")]
    render_banks = sorted({b for r in rendered if (b := bank_of(r))})
    on_card_set = {s: plan.find(s, plan.set_names)
                   for s in {b.split("/")[0] for b in (*render_banks, *plan.banks)}}
    for s in sorted({b.split("/")[0] for b in render_banks}):
        cs = on_card_set[s]
        if cs is None and os.path.lexists(dest / s):
            plan.foreign_sets.append(s)         # a link or a file by that name: never written through
        elif cs is not None and not plan.find(cs, plan.sets):
            plan.foreign_sets.append(cs)
        elif cs is None:
            plan.new_sets.append(s)
    seen: set[str] = set()
    for b in [*render_banks, *sorted(set(plan.banks) - set(render_banks))]:
        s, bank = b.split("/")
        cs = on_card_set[s]
        mine = s in plan.new_sets or (plan.find(cs, plan.sets) if cs else s in plan.sets)
        if not mine or cs in plan.foreign_sets:
            continue
        ours = b in render_banks
        cb = plan.find(f"{cs}/{bank}", [f"{cs}/{n}" for n in _folders(dest / cs)]) if cs else None
        if cb is None:
            if ours and cs and os.path.lexists(dest / cs / bank):
                plan.user_banks.append(f"{cs}/{bank}")   # a link or a file
            elif ours:
                plan.new_banks.append(b)
            continue
        if cb in seen:                          # the render's and the record's spelling of one
            continue
        seen.add(cb)
        if not plan.find(cb, plan.banks):
            if ours:
                plan.user_banks.append(cb)
            continue
        plan.clean_banks.add(cb)
        on_card.update({f: dest / f for f in _folder_files(dest / cb, dest)
                        if not Path(f).name.startswith(".")})


def record_sync(plan: SyncPlan, done: bool = False) -> None:
    """Record a sync on this card (record_card); the only place a sync's record is made.

    Before copying (done=False): every file earlier syncs wrote and every file of the render
    count as Fourier's, and each file about to be copied is pending with the render's [size,
    mtime, md5], so a copy that stops leaves each file known, and no record vouching for it.

    After (done=True): a file copied or found the same is recorded as it is on the card now,
    with the render's md5 (its bytes are the render's: hashed, vouched for by the record, or
    just copied; copy_file_whole raises unless the whole file was written), and its other
    records go, under any spelling. A file left alone keeps its earlier records, and a
    deleted one leaves them. Without --delete the files earlier syncs wrote stay Fourier's:
    they're still on the card."""
    p = plan

    def name(r: str) -> str:                    # a render file as the card spells it
        return p.card_names.get(r, r)

    if not done:
        mtime = lambda rel: int(os.stat(p.render_dir / rel).st_mtime)
        pending = {**p.pending,
                   **{name(r): [p.rendered[r][0], mtime(r), p.rendered[r][1]] for r in p.copy}}
        record_card(p.device_id, p.render_dir, p.dest, p.volume, p.known | set(map(name, p.rendered)),
                    p.state, pending=pending, old=p.old, roots=p.roots, sets=p.own_sets(),
                    banks=p.own_banks())
        return
    saved = {p.key(b) for b in p.saved_banks}
    ours = set(map(name, p.rendered))           # records go under the card's spelling of a file
    files = ours | set(p.kept_extra) | set(p.locked) | set(map(name, p.differ)) \
        | (set() if p.pruning else p.known) | {k for k in p.known if p.key(bank_of(k) or "") in saved}
    files -= set(p.delete)
    finished = set(map(name, (*p.copy, *p.same))) | set(p.delete)
    # another spelling of a file recorded here goes; the card says which name is which file
    by_ours, by_finished = _by_key(ours), _by_key(finished)

    def other(k: str, by: dict[str, list[str]]) -> bool:
        return p.fold and any(c != k and card._same_file(p.dest, k, c) for c in by.get(name_key(k), ()))

    files = {k for k in files if k in ours or not other(k, by_ours)}
    left = lambda t: {k: v for k, v in t.items()                                # noqa: E731
                      if k in files and k not in finished and not other(k, by_finished)}
    state = left(p.state)
    for rel in p.copy + p.same:
        st = os.stat(p.dest / name(rel))
        state[name(rel)] = [st.st_size, int(st.st_mtime), p.rendered[rel][1]]
    there = lambda d: (p.dest / d).is_dir()                       # noqa: E731

    def one(names) -> list[str]:                # each folder once, under the first spelling
        out: list[str] = []
        for d in sorted(names):
            if there(d) and not any(p.is_one(d, e) for e in out):
                out.append(d)
        return out
    record_card(p.device_id, p.render_dir, p.dest, p.volume, files, state, pending=left(p.pending),
                old=left(p.old), roots=p.roots, sets=set(one(p.own_sets())),
                banks=set(one(p.own_banks())))


def empty_folders_left(dest, deleted, roots=(), removable=None, dry: bool = False,
                       swept=()) -> list[str]:
    """After a --delete sync: remove each folder that held a file in `deleted` (relative to
    the card folder dest: the files this sync deleted, and the ones an earlier sync wrote
    that are gone, as when a delete stopped before this sweep) and is empty now, and each
    folder above it that this left empty, up to dest, or up to and including its root when
    the profile has roots (owned_dir), or as far as removable(folder) allows when given. A
    folder that never held one, or holds anything (a folder of its own, even an empty one),
    stays. Returns the folders removed. dry: removes nothing, and returns the folders a run
    would remove once deleted and swept (the junk the sweep takes first) are gone."""
    dest = Path(dest)
    todo = {PurePath(rel).parent for rel in deleted} - {PurePath(".")}
    gone = []
    away = {PurePath(r) for r in (*deleted, *swept)}
    while todo:
        d = max(todo, key=lambda x: (len(x.parts), x.as_posix()))     # the innermost first
        todo.discard(d)
        if not (removable(d.as_posix()) if removable else owned_dir(d.as_posix(), roots)):
            continue
        if dry:
            try:
                kids = [d / n for n in os.listdir(dest / d)]
            except OSError:
                continue
            if any(k not in away for k in kids):
                continue
            away.add(d)
            gone.append(d.as_posix())
            if d.parent != PurePath("."):
                todo.add(d.parent)
            continue
        try:
            os.rmdir(dest / d)                     # only an empty folder goes
        except OSError:
            continue
        gone.append(d.as_posix())
        if d.parent != PurePath("."):
            todo.add(d.parent)
    return gone
