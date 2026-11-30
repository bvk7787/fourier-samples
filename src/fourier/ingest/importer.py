"""Importer: Sononym's database into Fourier's library database, with each file's hashes."""

from __future__ import annotations

import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Callable

from sqlalchemy import text
from sqlalchemy.orm import Session

from .. import platforms
from ..db.models import Sample, SononymMeta
from ..db.session import session_scope
from .sononym import SononymAsset, SononymReader

log = logging.getLogger(__name__)


QUICK_BYTES = 8192          # what the quick hash reads
_BLOCK = 1 << 20


def _quick_hash(path: Path, nbytes: int = QUICK_BYTES) -> str:
    """SHA256 of the first nbytes of a file (16 hex digits): a cheap first look, which files
    that start alike share (a loop and its fill, takes after the same silence). Never an
    identity on its own."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(nbytes))
    return h.hexdigest()[:16]


def _hashes(path) -> tuple[str, str]:
    """(quick hash, content hash) of a file, read once. The content hash (SHA256 of every byte,
    16 hex digits) is the file's identity; for a file of QUICK_BYTES or fewer it equals the
    quick hash."""
    q, h = hashlib.sha256(), hashlib.sha256()
    with open(path, "rb") as f:
        head = f.read(QUICK_BYTES)
        q.update(head)
        h.update(head)
        for block in iter(lambda: f.read(_BLOCK), b""):
            h.update(block)
    return q.hexdigest()[:16], h.hexdigest()[:16]


def _set_hashes(sample: Sample, path, st=None) -> None:
    """Hash a file in full into its row (quick_hash, file_hash) and record the size and time
    it was read at."""
    st = st if st is not None else os.stat(path)
    sample.quick_hash, sample.file_hash = _hashes(path)
    sample.file_size_bytes = st.st_size
    sample.file_mtime_ns = st.st_mtime_ns


def _full_kind(size, quick, full) -> bool:
    """Whether a row's file_hash is of the whole file: it differs from the quick hash, or the
    file is no longer than the quick hash reads (the two are one). A row without a quick hash
    holds only that in file_hash."""
    if full is None:
        return False
    small = size is not None and size <= QUICK_BYTES
    return small if quick is None else (full != quick or small)


SAME_LENGTH_S = 0.01        # two header lengths this close are one length


def _header_differs(facts, path) -> bool:
    """Whether the file's header (length, sample rate, channels) differs from its row's facts
    (duration_s, sample_rate, channels); a fact the row lacks doesn't count. An unreadable
    header differs."""
    info = file_info(path)
    if info is None:
        return True
    dur, sr, ch = facts
    if dur is not None and info.get("duration_s") is not None and abs(dur - info["duration_s"]) > SAME_LENGTH_S:
        return True
    return any(a is not None and b is not None and int(a) != int(b)
               for a, b in ((sr, info.get("sample_rate")), (ch, info.get("channels"))))


_NS, _HOUR_NS = 10**9, 3600 * 10**9


def _clock_shift(old_ns, new_ns) -> bool:
    """Whether a file's time moved the way a clock or a copy moves it, with no edit: by whole
    hours (a drive's time zone or daylight saving time, up to a day), or cut to whole seconds
    by a copy (within 2 s, a FAT drive's step), or both."""
    if old_ns is None:
        return False
    d = new_ns - old_ns
    k = round(d / _HOUR_NS)
    rest = d - k * _HOUR_NS
    return abs(k) <= 24 and (rest == 0 or (abs(rest) < 2 * _NS and new_ns % _NS == 0 and old_ns % _NS != 0))


def _content_changed(path, st, row, moved: bool = True,
                     old_ns: int | None = None) -> tuple[bool | None, tuple[str, str]]:
    """(whether the file at path holds other audio than its row was measured on, its (quick,
    content) hashes). row: (size, quick hash, file hash, duration_s, sample_rate, channels).
    - A row with the content hash: the content hash decides.
    - A row with only the quick hash (scanned before schema 3): another quick hash is a
      change. Another size, or none stored, is a change only when the header says another
      length, rate or channel count too (a stored size can be another source's). With the
      same size and quick hash and a time that moved since the row's (moved; old_ns, the
      row's time): another header is a change, a clock shift (_clock_shift) isn't, and
      otherwise it can't be told (None): an edit past the first 8 KB or a copy that didn't
      keep the time. The caller counts those (_settle_moved_times). At first sight (moved
      False) the file is taken as the one analyzed."""
    size, quick, full, *facts = row
    q, h = _hashes(path)
    if _full_kind(size, quick, full):
        return h != full, (q, h)
    if q != (quick or full):
        return True, (q, h)
    if size is None or st.st_size != size:
        return _header_differs(facts, path), (q, h)
    if not moved:
        return False, (q, h)
    if _header_differs(facts, path):
        return True, (q, h)
    return (False if _clock_shift(old_ns, st.st_mtime_ns) else None), (q, h)


# more rows from before than this whose times moved in one scan with the same size, first
# 8 KB and header are a library copied or restored without its times (that many edits past
# the first 8 KB that keep each file's size and header are unlikely)
MANY_TIMES_MOVED = 20


def _settle_moved_times(doubt: list, counts: dict) -> None:
    """The rows from before whose time moved with the same size, first 8 KB and header that
    one scan found (_content_changed's None): [(sample, st, hashes, redo)]. Each is hashed in
    full now. A few are taken as edits past the first 8 KB and analyzed again (redo(), counted
    in counts["changed"]); more than MANY_TIMES_MOVED at once are a copy or a restore that
    didn't keep the times: their analysis is kept (counts["times_moved"])."""
    if not doubt:
        return
    many = len(doubt) > MANY_TIMES_MOVED
    for sample, st, hashes, redo in doubt:
        sample.quick_hash, sample.file_hash = hashes
        sample.file_size_bytes, sample.file_mtime_ns = st.st_size, st.st_mtime_ns
        if not many:
            redo()
    key = "times_moved" if many else "changed"
    counts[key] = counts.get(key, 0) + len(doubt)


def _row_facts(sample: Sample) -> tuple:
    """What _content_changed compares a file against, from its row."""
    return (sample.file_size_bytes, sample.quick_hash, sample.file_hash, sample.duration_s,
            sample.sample_rate, sample.channels)


def forget_analysis(session: Session, sample_id: int) -> None:
    """Drop what Fourier measured of a sample's audio (sample_features), so the analysis
    steps redo it. Sononym's and Live's rows and the ratings stay. (The CLAP index drops the
    sample's vector when it's next rebuilt: curate.prompts.index_stale compares the samples it holds.)"""
    from ..db.models import SampleFeatures
    session.query(SampleFeatures).filter_by(sample_id=sample_id).delete(synchronize_session=False)


def _refresh_changed(session: Session, sample: Sample, path, st, hashes, info: dict) -> None:
    """A file whose bytes changed at its path: its row takes the new size, time, hashes,
    header and chunks, and its analysis is redone (forget_analysis)."""
    sample.quick_hash, sample.file_hash = hashes
    sample.file_size_bytes, sample.file_mtime_ns = st.st_size, st.st_mtime_ns
    sample.modified_at = int(st.st_mtime)
    for k, v in info.items():
        setattr(sample, k, v)
    sample.acid_bpm = sample.acid_beats = sample.root_note = sample.chunks_read = None
    _fill_chunks(sample, path)
    forget_analysis(session, sample.id)


# a row whose file_hash is only its quick hash (scanned before schema 3), of a file longer
# than the quick hash reads
_QUICK_ONLY = (f"file_hash IS NOT NULL AND file_hash = quick_hash "
               f"AND (file_size_bytes IS NULL OR file_size_bytes > {QUICK_BYTES})")


def settle_hashes(session: Session, log_cb=None, counts: dict | None = None) -> int:
    """Give exact identity to the rows that lack it, reading only what that needs:
    - rows with a quick hash and no file_hash (rows an older version wrote, which earlier
      code moved to quick_hash when it opened the database): read in full;
    - rows scanned before schema 3 whose first 8 KB another row shares: read in full, so
      file_hash tells them apart and equal hashes mean equal bytes everywhere (twins,
      ratings, moves).
    A file whose bytes changed since its row was stored (_content_changed at first sight)
    gets its new facts and is analyzed again (counts["changed"]).
    Runs after every scan: it finds nothing to do once every such row is settled. A file
    that isn't there, is cloud-only, or changed since its row's time (the next change check reads it)
    keeps its row as it is. Returns how many files it read."""
    cols = ("SELECT id, path, file_size_bytes, quick_hash, file_hash, file_mtime_ns, duration_s, "
            "sample_rate, channels FROM samples WHERE ")
    older = "(file_hash IS NULL AND quick_hash IS NOT NULL)"
    rows = list(session.execute(text(
        cols + f"{older} OR ({_QUICK_ONLY} AND quick_hash IN (SELECT quick_hash FROM samples "
        "WHERE quick_hash IS NOT NULL GROUP BY quick_hash HAVING COUNT(*) > 1))")))
    n, settled = 0, []
    for sid, path, size, quick, full, mtime_ns, dur, sr, ch in rows:
        if not path or platforms.cloud_only(path):
            continue
        try:
            st = os.stat(path)
            if mtime_ns is not None and st.st_mtime_ns != mtime_ns:
                continue                  # changed since its scan: the change check reads it
            changed, hashes = _content_changed(path, st, (size, quick, full, dur, sr, ch), moved=False)
        except OSError:
            continue
        n += 1
        if changed:
            sample = session.get(Sample, sid)
            info = file_info(path)
            if sample is None or info is None:
                continue                  # a file that can't be read: its row as it was
            _refresh_changed(session, sample, path, st, hashes, info)
            if counts is not None:
                counts["changed"] = counts.get("changed", 0) + 1
            continue
        settled.append({"i": sid, "q": hashes[0], "h": hashes[1], "s": st.st_size, "t": st.st_mtime_ns})
    _update_rows(session, settled)
    if n and log_cb:
        log_cb(f"read {n:,} files in full to tell them apart")
    return n


def _upsert_sample_from_sononym(
    session: Session,
    asset: SononymAsset,
    library_root: Path,
    counts: dict | None = None,
    doubt: list | None = None,
) -> tuple[Sample, bool]:
    """
    Insert or update a Sample + SononymMeta from a SononymAsset.
    Returns (sample, created) where created=True if new row inserted. A cloud-only file
    (platforms.cloud_only) isn't hashed, since reading it would download it: counted in
    counts["cloud_only"], it's hashed by a later scan once it's on this machine. doubt, a
    list, gets the rows from before whose time moved with the same bytes as far as they can
    be told (_settle_moved_times decides at the end of the sync); without it they're changed.
    """
    abs_path = str(asset.abs_path)

    existing = session.query(Sample).filter_by(path=abs_path).first()
    created = existing is None

    if existing is None:
        sample = Sample(path=abs_path)
        session.add(sample)
    else:
        sample = existing

    # a known file whose time Sononym saw move: when its bytes changed too, Fourier's own
    # analysis of it is redone (_content_changed). The file's own time says whether it moved
    # since this database read it: a scan's (file_mtime_ns), else the whole seconds an
    # older version stored in modified_at. The row takes the size it has on disk.
    p = asset.abs_path
    size_on_disk = None
    if not created and (sample.file_hash or sample.quick_hash) and sample.modified_at != asset.modtime:
        try:
            if p.exists() and not platforms.cloud_only(p):
                st = os.stat(p)
                size_on_disk = st.st_size
                old_ns: int | None = None
                if sample.file_mtime_ns is not None:
                    moved = (st.st_mtime_ns, st.st_size) != (sample.file_mtime_ns, sample.file_size_bytes)
                    old_ns = sample.file_mtime_ns
                else:
                    moved = sample.modified_at != int(st.st_mtime)
                    if sample.modified_at is not None:
                        old_ns = int(sample.modified_at) * 1_000_000_000
                changed: bool | None = False
                if moved or sample.file_mtime_ns is None:
                    changed, hashes = _content_changed(p, st, _row_facts(sample), moved=moved, old_ns=old_ns)
                    sample.quick_hash, sample.file_hash = hashes
                    sample.file_mtime_ns = st.st_mtime_ns

                def redo(sample=sample, p=p) -> None:
                    sample.acid_bpm = sample.acid_beats = sample.root_note = sample.chunks_read = None
                    _fill_chunks(sample, p)
                    forget_analysis(session, sample.id)
                if changed is None and doubt is not None:
                    doubt.append((sample, st, hashes, redo))
                elif changed is not False:
                    redo()
                    if counts is not None:
                        counts["changed"] = counts.get("changed", 0) + 1
        except OSError:
            pass

    # Always refresh these in case file changed
    sample.rel_path = asset.rel_path
    sample.filename = asset.basename
    sample.file_size_bytes = size_on_disk if size_on_disk is not None else asset.file_size
    sample.modified_at = asset.modtime

    # The content hash on first ingest (or if missing): the file's identity (dedup, ratings).
    # (A row an older version wrote has its quick hash only: settle_hashes reads it after the
    # sync and compares.)
    if sample.file_hash is None and sample.quick_hash is None:
        try:
            if p.exists():
                if platforms.cloud_only(p):
                    if counts is not None:
                        counts["cloud_only"] = counts.get("cloud_only", 0) + 1
                else:
                    _set_hashes(sample, p)        # (and the size on disk)
        except Exception:
            pass
    sample.duration_s = asset.duration_s
    sample.sample_rate = asset.sample_rate
    sample.channels = asset.channels
    sample.bit_depth = asset.bit_depth
    sample.file_format = asset.file_type
    sample.is_favorite = asset.is_favorite
    sample.is_hidden = asset.is_hidden

    # Upsert SononymMeta
    if sample.sononym is None:
        meta = SononymMeta(sample=sample)
        session.add(meta)
    else:
        meta = sample.sononym

    meta.sononym_asset_id = asset.sononym_id
    meta.classes = asset.classes
    meta.class_strengths = asset.class_strengths
    meta.categories = asset.categories
    meta.category_strengths = asset.category_strengths
    meta.pitch_class = asset.pitch_class
    meta.base_note = asset.base_note
    meta.base_note_confidence = asset.base_note_confidence
    meta.peak_db = asset.peak_db
    meta.rms_db = asset.rms_db
    meta.crest_factor = asset.crest_factor
    meta.bpm = asset.bpm
    meta.bpm_confidence = asset.bpm_confidence
    meta.brightness = asset.brightness
    meta.noisiness = asset.noisiness
    meta.harmonicity = asset.harmonicity
    meta.class_signature = asset.class_signature
    meta.category_signature = asset.category_signature
    meta.pitch_confidence = asset.pitch_confidence

    return sample, created


def _settle(counts: dict) -> None:
    """Settle the hashes of the rows the sync touched: rows from before schema 3 are settled on
    the first sync after it, and rows an older version wrote whenever it has."""
    with session_scope() as session:
        counts["read_in_full"] = settle_hashes(session, log_cb=log.info, counts=counts)


def _unmark_missing(paths: set) -> None:
    """Samples marked missing (missing_files) that Sononym has just synced from disk are
    there again."""
    with session_scope() as session:
        try:
            rows = session.execute(text("SELECT sample_id, path FROM missing_files")).all()
        except Exception:
            return
        back = [sid for sid, p in rows if p in paths]
        for i in range(0, len(back), 500):
            ids = ", ".join(str(int(x)) for x in back[i:i + 500])
            session.execute(text(f"DELETE FROM missing_files WHERE sample_id IN ({ids})"))


def unmark_returned() -> int:
    """At the start of a scan or build: drop the missing_files rows whose file is at its
    sample's path again (an older walk missed it, and it came back unchanged, so Sononym has
    nothing to resync). One os.path.exists per marked row. Rows of files found moved
    (moved_to) and of files left out as unreadable (scan_errors.json) stay. Returns how many
    were dropped."""
    unreadable = set(scan_errors())
    with session_scope() as session:
        try:
            rows = session.execute(text(
                "SELECT m.sample_id, m.path FROM missing_files m JOIN samples s "
                "ON s.id = m.sample_id AND s.path = m.path WHERE m.moved_to IS NULL")).all()
        except Exception:           # a database from before the table or its columns
            return 0
        back = [sid for sid, p in rows if p not in unreadable and os.path.exists(p)]
        for i in range(0, len(back), 500):
            ids = ", ".join(str(int(x)) for x in back[i:i + 500])
            session.execute(text(f"DELETE FROM missing_files WHERE sample_id IN ({ids})"))
    return len(back)


def not_this_library(reader: SononymReader, rel_paths, total: int) -> str | None:
    """One line when none of Sononym's assets (rel_paths, of total in its database) is a file
    under the library folder its paths resolve against (another machine's database, or a
    library that moved), else None. Stops at the first file found, so a library that matches
    costs one lookup."""
    if not rel_paths or any(os.path.exists(reader.library_root / p) for p in rel_paths):
        return None
    return (f"Sononym's database {reader.db_path} has {total:,} assets and none of them "
            f"is under {reader.library_root}. Check library in fourier.toml, and the library "
            f"location in Sononym: the database may be another machine's, or the library moved.")


def import_from_sononym(
    sononym_db: Path | None = None,
    library_root: Path | None = None,
    category_filter: list[str] | None = None,
    class_filter: list[str] | None = None,
    file_types: list[str] | None = None,
    only_existing: bool = True,
    progress_cb: Callable[[int, int, str], None] | None = None,
    batch_size: int = 200,
    limit: int | None = None,
) -> dict:
    """
    Import samples from Sononym's DB into fourier.

    Args:
        sononym_db: path to Sononym's sononym.db (default: places.sononym_db())
        library_root: root path for resolving relative paths
        category_filter: restrict to specific Sononym categories
        class_filter: ["OneShot"] or ["Loop"] or None for all
        file_types: ["wav", "aif"] etc.
        only_existing: skip samples whose file doesn't exist on disk
        progress_cb: callback(current, total_estimate, current_path)
        batch_size: rows per DB transaction

    Returns:
        dict with counts: created, updated, skipped, errors
    """
    reader = SononymReader(db_path=sononym_db, library_root=library_root)
    total_estimate = reader.count()
    log.info(f"Sononym DB has ~{total_estimate:,} assets")

    counts = {"created": 0, "updated": 0, "skipped": 0, "errors": 0}
    processed = 0
    batch: list[SononymAsset] = []
    doubt: list = []

    def flush_batch(session: Session) -> None:
        for asset in batch:
            try:
                _, created = _upsert_sample_from_sononym(session, asset, reader.library_root, counts, doubt)
                if created:
                    counts["created"] += 1
                else:
                    counts["updated"] += 1
            except Exception as e:
                log.warning(f"Error importing {asset.rel_path}: {e}")
                counts["errors"] += 1

    stream = reader.stream_assets(
        category_filter=category_filter,
        class_filter=class_filter,
        file_types=file_types,
        only_existing=only_existing,
        include_extended=True,
    )

    own = own_rel_prefixes(reader.library_root)
    with session_scope() as session:
        for asset in stream:
            if _is_own(asset.rel_path, own):
                counts["skipped"] += 1
                continue            # Fourier's own output (own_rel_prefixes)
            batch.append(asset)
            processed += 1

            if progress_cb:
                progress_cb(processed, total_estimate, asset.rel_path)

            if limit and processed >= limit:
                log.info(f"Reached import limit of {limit}")
                flush_batch(session)
                batch.clear()
                break

            if len(batch) >= batch_size:
                flush_batch(session)
                batch.clear()
                session.commit()
                log.debug(
                    f"Progress: {processed:,}/{total_estimate:,} "
                    f"(+{counts['created']} new, {counts['updated']} updated)"
                )

        # Final batch
        if batch:
            flush_batch(session)
        _settle_moved_times(doubt, counts)

    _settle(counts)
    log.info(
        f"Import complete: {counts['created']} created, {counts['updated']} updated, "
        f"{counts['skipped']} skipped, {counts['errors']} errors"
    )
    return counts


def own_rel_prefixes(library_root: Path) -> tuple[str, ...]:
    """Fourier's own output folders (the master and its .next / .prev, the renders and the
    publish root: releases, device locks) that sit inside this library folder, as paths
    relative to it with a trailing "/". Sononym indexes whatever is under its library, these
    folders too; the scan skips them, so Fourier never
    takes its own exports back in as library samples."""
    from .. import places
    try:
        master = places.master_dir()
        cands = [master, master + ".next", master + ".prev", places.renders_dir(), places.publish_root()]
    except Exception:
        return ()
    root = os.path.realpath(os.path.expanduser(str(library_root)))
    out = []
    for c in cands:
        real = os.path.realpath(os.path.expanduser(str(c)))
        rel = os.path.relpath(real, root)
        if rel != "." and not rel.startswith(".."):
            out.append(rel.replace(os.sep, "/").rstrip("/") + "/")
    return tuple(out)


def _is_own(rel_path: str, own: tuple[str, ...]) -> bool:
    return bool(own) and (rel_path or "").replace(os.sep, "/").startswith(own)


def sync_from_sononym(
    sononym_db: Path | None = None,
    library_root: Path | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    batch_size: int = 200,
    prune: bool = False,
) -> dict:
    """
    Incremental sync: import only new or changed assets from Sononym.

    Compares Sononym's modtime against fourier's modified_at to detect changes.
    Much faster than a full reimport when most samples are unchanged.

    Args:
        sononym_db:  path to Sononym's sononym.db (default: places.sononym_db())
        library_root: root path for resolving relative paths
        progress_cb: callback(current, total_to_process, current_path)
        batch_size:  rows per DB transaction
        prune:       if True, delete fourier rows for samples no longer in Sononym

    Returns:
        dict with counts: created, updated, unchanged, removed, errors
    """
    reader = SononymReader(db_path=sononym_db, library_root=library_root)

    # --- Step 1: lightweight modtime snapshot from both sides ---------------
    log.info("Loading Sononym modtimes (lightweight scan)...")
    sononym_modtimes: dict[str, int] = reader.get_all_modtimes()
    n_assets = len(sononym_modtimes)
    own = own_rel_prefixes(reader.library_root)
    if own:
        n_own = len(sononym_modtimes)
        sononym_modtimes = {p: m for p, m in sononym_modtimes.items() if not _is_own(p, own)}
        n_own -= len(sononym_modtimes)
        if n_own:
            log.info(f"Skipping {n_own:,} Sononym assets in Fourier's own folders ({', '.join(own)})")

    wrong = not_this_library(reader, sononym_modtimes, n_assets)
    if wrong:              # importing nothing would leave the master empty or stale
        from ..places import PlacesError
        raise PlacesError(wrong)

    log.info("Loading fourier modtimes...")
    with session_scope() as session:
        # Sononym's own rows only: a file an older version's library walk added (rel_path,
        # no Sononym row) is new to Sononym's side, matched by its path and given its row
        rows = session.execute(
            text("SELECT s.rel_path, s.modified_at, s.file_hash FROM samples s "
                 "JOIN sononym_meta m ON m.sample_id = s.id WHERE s.rel_path IS NOT NULL")
        ).fetchall()
        fourier_modtimes: dict[str, int] = {r[0]: (r[1] or 0) for r in rows}
        # samples not hashed yet (cloud-only when they were scanned) get another try
        unhashed = {r[0] for r in rows if r[2] is None}

    # --- Step 2: classify ---------------------------------------------------
    sononym_paths = set(sononym_modtimes)
    fourier_paths = set(fourier_modtimes)

    new_paths = sononym_paths - fourier_paths
    removed_paths = fourier_paths - sononym_paths
    changed_paths = {
        p for p in (sononym_paths & fourier_paths)
        if sononym_modtimes[p] != fourier_modtimes[p]
    }
    retry_hash = {p for p in (sononym_paths & fourier_paths) - changed_paths
                  if p in unhashed and not platforms.cloud_only(reader.library_root / p)}
    unchanged_count = len(sononym_paths & fourier_paths) - len(changed_paths) - len(retry_hash)
    to_process = new_paths | changed_paths | retry_hash

    log.info(
        f"Sync plan: {len(new_paths):,} new, {len(changed_paths):,} changed, "
        f"{unchanged_count:,} unchanged, {len(removed_paths):,} removed from Sononym"
    )

    counts: dict = {
        "created": 0,
        "updated": 0,
        "unchanged": unchanged_count,
        "removed": len(removed_paths),
        "errors": 0,
    }

    # --- Step 3: stream + process only new / changed ------------------------
    if to_process:
        batch: list[SononymAsset] = []
        doubt: list = []

        def flush_batch(session: Session) -> None:
            for asset in batch:
                try:
                    _, created = _upsert_sample_from_sononym(session, asset, reader.library_root, counts,
                                                             doubt)
                    if created:
                        counts["created"] += 1
                    else:
                        counts["updated"] += 1
                except Exception as e:
                    log.warning(f"Error syncing {asset.rel_path}: {e}")
                    counts["errors"] += 1

        processed = 0
        stream = reader.stream_assets(include_extended=True, only_existing=True)

        with session_scope() as session:
            for asset in stream:
                if asset.rel_path not in to_process:
                    continue  # skip unchanged

                batch.append(asset)
                processed += 1

                if progress_cb:
                    progress_cb(processed, len(to_process), asset.rel_path)

                if len(batch) >= batch_size:
                    flush_batch(session)
                    batch.clear()
                    session.commit()
                    log.debug(
                        f"Sync progress: {processed:,}/{len(to_process):,} "
                        f"(+{counts['created']} new, {counts['updated']} updated)"
                    )

            if batch:
                flush_batch(session)
            _settle_moved_times(doubt, counts)

    if to_process:
        _unmark_missing({str(reader.library_root / p) for p in to_process})

    # --- Step 4: optional prune ---------------------------------------------
    if prune and removed_paths:
        pruned = 0
        from ..db.session import delete_samples
        with session_scope() as session:
            ids = []
            for rel_path in removed_paths:
                ids += [i for (i,) in session.query(Sample.id).filter_by(rel_path=rel_path)]
            pruned = delete_samples(session, ids)
        log.info(f"Pruned {pruned} samples no longer in Sononym")
        counts["pruned"] = pruned

    _settle(counts)
    log.info(
        f"Sync complete: {counts['created']} created, {counts['updated']} updated, "
        f"{counts['unchanged']:,} unchanged, {counts['removed']} removed"
        + (f", {counts.get('pruned', 0)} pruned" if prune else "")
    )
    return counts


_SUBTYPE_BITS = {"PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32,
                 "FLOAT": 32, "DOUBLE": 64}


def file_info(path) -> dict | None:
    """What a file's header says (duration_s, sample_rate, channels, bit_depth,
    file_format), read with soundfile.info without decoding the audio; None when it can't be
    read, or when the file is cloud-only (reading it would download it)."""
    try:
        if platforms.cloud_only(path):
            return None
        import soundfile as sf
        info = sf.info(str(path))
    except Exception:
        return None
    if not info.samplerate or info.frames < 0:
        return None
    return {"duration_s": round(info.frames / info.samplerate, 6), "sample_rate": int(info.samplerate),
            "channels": int(info.channels), "bit_depth": _SUBTYPE_BITS.get(info.subtype),
            "file_format": Path(path).suffix.lower().lstrip(".") or None}


def _fill_chunks(sample: Sample, path) -> bool:
    """A WAV's acid and smpl chunks (ingest/chunks.py) into the sample, once (chunks_read);
    not for a cloud-only file. Returns whether it read them."""
    if sample.chunks_read or not str(path).lower().endswith((".wav", ".wave")) \
            or platforms.cloud_only(path):
        return False
    from .chunks import read_wav_chunks
    for k, v in read_wav_chunks(path).items():
        setattr(sample, k, v)
    sample.chunks_read = 1
    return True


def _update_rows(session, rows: list) -> None:
    """Set these rows' columns ([{"i": id, "t": file_mtime_ns, and "q", "h", "s": quick_hash,
    file_hash, file_size_bytes when given}]; every row the same keys)."""
    if not rows:
        return
    names = {"t": "file_mtime_ns", "q": "quick_hash", "h": "file_hash", "s": "file_size_bytes"}
    keys = [k for k in ("t", "q", "h", "s") if k in rows[0]]
    sets = ", ".join(f"{names[c]} = :{c}" for c in keys)
    for k in range(0, len(rows), 5000):
        session.execute(text(f"UPDATE samples SET {sets} WHERE id = :i"), rows[k:k + 5000])


SCAN_ERRORS = "scan_errors.json"     # in the home: {library folder: {file: why}} it can't read


def _stat_of(path) -> list | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns]


def leave_out_unreadable(session, items, why: str) -> int:
    """Samples an analysis step found it can't read (items: (sample id, path)): marked missing
    and kept in scan_errors.json, so every step leaves them out and doctor counts them as
    errors. Returns how many were marked."""

    from ..db.models import MissingFile
    from ..places import library_root_of
    doc, n = _scan_error_doc(), 0
    for sid, path in items:
        if session.get(MissingFile, sid) is None:
            session.add(MissingFile(sample_id=sid, path=path, since=int(time.time())))
            n += 1
        root = library_root_of(path)
        if root is not None:
            st = _stat_of(path)
            doc.setdefault(os.path.normpath(root), {})[str(path)] = {"why": why, **({"stat": st} if st else {})}
    session.commit()
    _write_scan_error_doc(doc)
    return n


def _scan_error_doc() -> dict:
    """{library folder: {file: {"why", "stat": [size, mtime_ns]}}} of the files left out as
    unreadable (an older file's {file: why} reads as without a stat)."""
    import json
    from ..paths import home_path
    p = home_path(SCAN_ERRORS)
    try:
        doc = json.loads(p.read_text()) if p.exists() else {}
    except (OSError, ValueError):
        return {}
    return {root: {f: (v if isinstance(v, dict) else {"why": v}) for f, v in (errs or {}).items()}
            for root, errs in doc.items() if isinstance(errs, dict)}


def _write_scan_error_doc(doc: dict) -> None:
    import json
    from ..paths import home_path
    p = home_path(SCAN_ERRORS)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1, sort_keys=True))
        tmp.replace(p)
    except OSError:
        pass


def scan_errors(roots=None) -> dict:
    """{file: why} of the files in these library folders (or every one recorded) left out as
    unreadable."""
    doc = _scan_error_doc()
    want = None if roots is None else {os.path.normpath(os.path.expanduser(str(r))) for r in roots}
    out = {}
    for root, errs in doc.items():
        if want is None or root in want:
            out.update({f: v.get("why") or "can't be read" for f, v in errs.items()})
    return out


