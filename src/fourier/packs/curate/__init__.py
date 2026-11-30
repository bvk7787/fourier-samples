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
   2. tempo.py: loop tempo, bars and silence
   3. notes.py: notes in names, retuning, multisample siblings, pitch
   4. audio.py: export DSP [tempo]
   5. fetch.py: the rows a category reads [notes]
   6. reach.py: ratings reach [notes]
   7. guards.py: pitch window, sample chains, mislabeled loops, release noise
   8. homes.py: routing [prompts, tempo, fetch, reach]
   9. families.py: clustering, allocation, picks [notes]
  10. copies.py: one recording kept once [prompts, audio, families]
  11. sticky.py: the previous build [families]
  12. gate.py: selection, _select_records and its steps [the modules above]
  13. category.py: one category, build_taxonomy and its steps [the modules above]
  14. parallel.py: a whole build, workers and the passes across categories [the modules
      above; the package itself for build_taxonomy, which tests and scripts replace]

This file exports what the rest of Fourier imports from curation. Tests import a private
helper from the module that defines it. A new rule goes in the module of the stage it acts in
(a routing rule in homes.py, a selection rule in gate.py), next to its neighbors.
"""
from __future__ import annotations

# what the rest of Fourier imports from curation (noqa: re-exported)
from .prompts import load_index  # noqa: F401
from .tempo import _resolve_tempo, BAR_COUNTS  # noqa: F401
from .notes import (  # noqa: F401
    _detect_pitch, _note_hits, _NOTE_TOKEN, _pack_key2, _SIB_GENERIC, _sib_tokens, _sibling_key,
    _states_note, SIBLING_COS)
from .audio import _short_term_db  # noqa: F401
from .fetch import _fetch_rows, _mirror_dups, _wave_hashes, _with_name_tags  # noqa: F401
from .homes import _is_phrase, _machine_label, compute_homes, KIT_CATS  # noqa: F401
from .families import MIN_PER_FAMILY  # noqa: F401
from .copies import _EDITION_RE  # noqa: F401
from .gate import _row_override, _select_records  # noqa: F401
from .category import _build_meta, build_taxonomy, merge_manifest, too_few_line, TooFewSamples  # noqa: F401
from .parallel import _dedupe_across, build_all_parallel, surplus_budgets  # noqa: F401
from ..curate_config import DRUM_NAME_RULES, POOL_SURPLUS, WAVE_MAX_DUR  # noqa: F401
from ..rules import (  # noqa: F401
    _acoustic_tagged, _as_list, _canonical_of, _classifier_votes, _drum_folder_wins,
    _drum_name_wins, _drum_named_in, _fx_folder_veto, _fx_transition_shaped, _is_acoustic_named,
    _is_fx_transition, _is_ir, _is_long_wavetable, _is_loop_row, _is_named_stab, _is_organ_named,
    _is_preview, _is_wind_named, _name_reserved, _orch_path, _pack_of, _perc_sourced,
    _scratch_named)
