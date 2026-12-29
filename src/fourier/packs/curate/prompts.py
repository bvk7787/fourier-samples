"""CLAP text prompts and the search index.

embed_text is a lazy proxy to the CLAP text encoder: importing curation doesn't pull torch.
text_prompts names every prompt a category build embeds, prepare_prompts encodes the missing
ones before a build, and load_index / index_stale read the index on disk. A build worker
reads the vectors its parent embedded (_TEXT_VECS, set by _worker_init) and notes any it had
to embed itself (_TEXT_MISSES).

Other modules call prompts.embed_text through this module, so a stand-in (a demo's, a test's)
replaces it everywhere at once.
"""
from __future__ import annotations

from sqlalchemy import text

from ..curate_config import NAME_PHRASES, FX_BAND_PHRASES, PIANO_ANCHOR, PIANO_ANTI, CATEGORIES


# In a build worker (build_all_parallel): every prompt's vector, embedded by the parent before
# the workers start, and the prompts a worker had to embed itself (none, while text_prompts()
# names every prompt a category build embeds).
_TEXT_VECS: dict | None = None
_TEXT_MISSES: set = set()


def embed_text(text):
    """Lazy proxy to the CLAP text encoder. Deferring the import keeps this module
    (and the pure primitives tests import from it) free of torch/transformers, so
    unit tests and non-CLAP commands don't pull the heavy deps at import time. A build
    worker reads the vectors its parent embedded (_TEXT_VECS)."""
    if _TEXT_VECS is not None:
        vec = _TEXT_VECS.get(text)
        if vec is not None:
            return vec.copy()
        _TEXT_MISSES.add(text)
    from ...analysis.clap_features import embed_text as _impl
    return _impl(text)


def text_prompts() -> list[str]:
    """Every CLAP text prompt a category build can embed: each category's phrases and
    anti-prompts, the naming phrases, the FX type phrases and the piano anchors."""
    out: list[str] = []
    for cfg in CATEGORIES.values():
        for key in ("phrases", "anti", "exclude_phrases", "exclude_anti", "clap_anti"):
            out += list(cfg.get(key) or ())
    for group in (*NAME_PHRASES.values(), *FX_BAND_PHRASES.values(), PIANO_ANCHOR, PIANO_ANTI):
        out += list(group or ())
    return list(dict.fromkeys(out))


_EMBED_TEXT = embed_text


def uncached_prompts() -> list[str]:
    """The build's prompts the text cache doesn't hold yet: what prepare_prompts encodes with
    the CLAP model. None with a stand-in text encoder (a demo's, a test's)."""
    from ...analysis import clap_features as CF
    from ...demo import active
    if embed_text is not _EMBED_TEXT or CF.embed_text is not CF._EMBED_TEXT or active():
        return []
    return [p for p in text_prompts() if not CF.text_cached(p)]


def prepare_prompts(log=print) -> int:
    """Encode the build's prompts the text cache doesn't hold yet, in batches and with a
    progress line, before any category reads them (and before a parallel build's workers
    start). A first build has hundreds, slow one at a time. A stand-in text encoder (a
    demo's, a test's) has nothing to prepare. Returns how many it encoded."""
    import time

    from ...analysis import clap_features as CF
    todo = uncached_prompts()
    if not todo:
        return 0
    log(f"CLAP text prompts: encoding {len(todo)} (once; later builds reuse them)...")
    t0, shown = time.monotonic(), [0]

    def progress(done, total):
        if done == total or done - shown[0] >= max(CF.TEXT_BATCH, total // 4):
            shown[0] = done
            log(f"  {done} of {total} prompts")
    n = CF.embed_texts(todo, log=progress)
    log(f"CLAP text prompts: {n} encoded in {time.monotonic() - t0:.0f}s.")
    return n


def unit_rows(emb):
    """The index's rows as unit vectors (clap_features.unit_rows)."""
    from ...analysis.clap_features import unit_rows as _unit_rows
    return _unit_rows(emb)


def load_index():
    """The cached CLAP search index (ids, embeddings) from ~/.fourier/clap_index.npz, via its
    memory-mapped .npy copies (clap_features.load_index_fast)."""
    from ...analysis.clap_features import load_index_fast
    try:
        return load_index_fast()
    except FileNotFoundError as e:
        raise RuntimeError(str(e)) from None


def index_stale(session):
    """Return (stale, indexed_count, db_count): True when the index holds other samples than
    the DB has CLAP embeddings for (embeddings added since it was built, or a sample whose
    analysis was dropped: importer.forget_analysis)."""
    try:
        from ...analysis.clap_features import load_index_fast
        idx = {int(i) for i in load_index_fast(ids_only=True)[0]}
    except Exception:
        idx = set()
    db = {int(i) for (i,) in session.execute(
        text("SELECT sample_id FROM sample_features WHERE clap_embedding IS NOT NULL"))}
    return (bool(db) and db != idx, len(idx), len(db))


# A build worker's state (build_all_parallel): the homes and options its parent computed.
_WORKER: dict = {}


def _worker_init(db_path, homes, support, votes, opts, texts, same):
    """A build worker: the database read-only beside the parent's, the homes and the prompt
    vectors the parent computed (so a worker never runs the CLAP text encoder), and the files it found to be one sound."""
    global _TEXT_VECS
    from .. import same_sound
    from ...db.session import db_path_in_use, open_in_worker
    open_in_worker(db_path)
    same_sound._KNOWN.update({(str(db_path_in_use()), paths): got for (_db, paths), got in same.items()})
    _TEXT_VECS = texts
    _WORKER.update(homes=homes, support=support, votes=votes, opts=opts)
