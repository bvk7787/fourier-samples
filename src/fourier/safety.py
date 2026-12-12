"""The guards on commands that delete or replace files, under their old name: they live in
guards.py (Fourier's own places, the master, the releases it published), card.py (a card's
names, layout and checks), cardrecord.py (what earlier syncs wrote on a card) and
syncplan.py (what a sync copies, keeps and removes). Every name this module had is here, so
`from fourier.safety import ...` keeps working; new code imports from those modules.

A test that patches one of these names patches it where the code looks it up, in the
module above, not here.
"""
from __future__ import annotations

from .guards import (UnsafePath, _NOT_WRITABLE, unwritable_folder, unwritable, rmtree_own,
                     OFFLINE_HINT, CloudOnlySources, ensure_local, _resolve, _stat, _split,
                     _case_swapped, _case_insensitive, _norm, _contains, _overlaps, _root_refused,
                     published_record, published_releases, record_release_path, _places,
                     _library_names, is_library_path, check_not_personal, _RELEASE_NAME, _manifest,
                     release_at, check_clear, check_output_place, check_master_dir, LIVE_INFO,
                     REVIEW_DIR, REVIEW_INDEX, master_known_files, unknown_master_files,
                     check_master_contents)
from .card import (name_key, card_fold, remove_card_file, APPLE_DOUBLE, _apple_double, _same_file,
                   _by_key, _one_file, _BANK_RE, _parts, in_roots, owned_dir, _toward, walk_roots,
                   bank_of, _folder_files, CARD_TMP, card_files, inside_card,
                   check_no_linked_folders, ignores_case, _folders, _no_card_folder, _card_layout,
                   check_card_dest)
from .cardrecord import (CARD_MARK, mark_dir, CARD_RECORD, card_record, card_id, _card_dir,
                         _load_cards, _card_entry, synced_files, _states, synced_state,
                         synced_units, record_card)
from .syncplan import (SyncPlan, plan_sync, _set_limit, _pool_limit, _bank_units, record_sync,
                       empty_folders_left, md5_file)

__all__ = [
    "UnsafePath", "_NOT_WRITABLE", "unwritable_folder", "unwritable", "rmtree_own", "OFFLINE_HINT",
    "CloudOnlySources", "ensure_local", "_resolve", "_stat", "_split", "_case_swapped",
    "_case_insensitive", "_norm", "_contains", "_overlaps", "_root_refused", "published_record",
    "published_releases", "record_release_path", "_places", "_library_names", "is_library_path",
    "check_not_personal", "_RELEASE_NAME", "_manifest", "release_at", "check_clear",
    "check_output_place", "check_master_dir", "LIVE_INFO", "REVIEW_DIR", "REVIEW_INDEX",
    "master_known_files", "unknown_master_files", "check_master_contents", "name_key", "card_fold",
    "remove_card_file", "APPLE_DOUBLE", "_apple_double", "_same_file", "_by_key", "_one_file",
    "_BANK_RE", "_parts", "in_roots", "owned_dir", "_toward", "walk_roots", "bank_of",
    "_folder_files", "CARD_TMP", "card_files", "inside_card", "check_no_linked_folders",
    "ignores_case", "_folders", "_no_card_folder", "_card_layout", "check_card_dest", "CARD_MARK",
    "mark_dir", "CARD_RECORD", "card_record", "card_id", "_card_dir", "_load_cards", "_card_entry",
    "synced_files", "_states", "synced_state", "synced_units", "record_card", "SyncPlan",
    "plan_sync", "_set_limit", "_pool_limit", "_bank_units", "record_sync", "empty_folders_left",
    "md5_file"
]
