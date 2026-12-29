"""Taxonomy curation: turn the analysed library into CATEGORY/family/file packs.

The validated recipe (see docs/curation.md):

  1. Candidate membership is the UNION of two independent classifiers over the
     same audio: Sononym (OneShot/Loop class + category) and Ableton Live's auto
     tags (mapped to Fourier categories). A sample is a candidate wherever
     EITHER source places it.
  2. Both opinions are recorded. Where they agree, the sample is corroborated and
     preferred as a family representative. Where they conflict, the sample is
     homed to the single category its CLAP embedding sits closest to (agreement
     outranks a lone vote; CLAP breaks ties), and the losing label is kept in the
     manifest as the second opinion. The tuned niches (gated categories, DRUMLOOPS, FX) keep
     their CLAP gates as guardrails.
  3. Dedup: byte-hash, then content-twins by (pack, filename stem, duration), then
     acoustic near-duplicates (CLAP cosine), keeping the higher-quality sample.
  4. Cluster the CLAP embeddings: PCA(full, seeded) -> KMeans -> merge clusters
     whose centroids cos > MERGE_COS.
  5. Name each family: z-scored measured feature traits plus the most DISTINCTIVE
     CLAP text-anchored phrase.
  6. Select PER_FAMILY samples by medoid sub-clustering (spread, not dupes),
     nudged toward corroborated and higher-quality samples.
  7. Export: trim/loudness pass (per kind), WAV written PCM; aif/mp3 transcoded.

Builds are deterministic given the same library, config, CLAP embeddings, and
CURATION_SEED, and each build writes a manifest.json (seed, git sha, config hash,
per-file source/output/hash + both classifiers' opinions). A --all build can run
its categories concurrently (build_all_parallel); each category is independently
seeded, so parallel output is byte-identical to a serial build.

Everything is driven by fourier.packs.curate_config.CATEGORIES.

The package, one module per stage, leaves first. A module imports only the ones above it
(in brackets), so nothing cycles at import time:

   1. prompts.py: CLAP prompts, the index, a build worker's state
   2. notes.py: notes in names, retuning, multisample siblings, pitch
   3. audio.py: export DSP
   4. fetch.py: the rows a category reads [notes]
   5. reach.py: ratings reach [notes]
   6. guards.py: pitch window, sample chains, mislabeled loops, release noise; folders.py: the
      kind of sound a folder names
   7. homes.py: routing, and the route it records for each sample [prompts, fetch, reach]
   8. families.py: clustering, allocation, picks [notes]
   9. sticky.py: the previous build
  10. copies.py: one recording kept once [prompts, audio, families, sticky]
  11. gate.py: selection, _select_records and its steps [the modules above]
  12. taste.py: what your ratings say about unrated files [fetch, families, gate]
  13. settle.py: the previous build's picks back in their places [notes, copies, sticky]
  14. category.py: one category, build_taxonomy and its steps [the modules above]
  15. parallel.py: a whole build, workers and the passes across categories [the modules
      above; the package itself for build_taxonomy, which tests and scripts replace]

A loop's tempo (packs/tempo.py) and the notes a name states (metadata/names.py) sit outside
the package, so the metadata resolver and the rules read them without importing curation.

This file exports what the rest of Fourier imports from curation. Tests import a private
helper from the module that defines it. A new rule goes in the module of the stage it acts in
(a routing rule in homes.py, a selection rule in gate.py), next to its neighbors.
"""
from __future__ import annotations

# what the rest of Fourier imports from curation (noqa: re-exported)
from .prompts import load_index  # noqa: F401
from .notes import (  # noqa: F401
    _detect_pitch, _pack_key2, _SIB_GENERIC, _sib_tokens, _sibling_key, _states_note, SIBLING_COS)
from .audio import _short_term_db  # noqa: F401
from .fetch import _fetch_rows, _mirror_dups, _wave_hashes  # noqa: F401
from .homes import _machine_label, compute_homes, KIT_CATS  # noqa: F401
from .families import MIN_PER_FAMILY  # noqa: F401
from .copies import _EDITION_RE  # noqa: F401
from .gate import _select_records  # noqa: F401
from .category import _build_meta, build_taxonomy, merge_manifest, TooFewSamples  # noqa: F401
from .parallel import _dedupe_across, build_all_parallel, surplus_budgets  # noqa: F401
from ..curate_config import POOL_SURPLUS  # noqa: F401
