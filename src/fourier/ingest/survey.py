"""How many audio files a library folder holds, read from the disk alone (no database):
setup's count and doctor's checks, the vendor-folder detection (packs/vendors.py) and the
build's library size."""
from __future__ import annotations

import os


def survey(roots, cap: int, packs: set | None = None, rels: list | None = None) -> tuple[int, int]:
    """(audio files, how many of them a cloud drive keeps only online) under roots, the
    first `cap` audio files at most (one lstat each): the readable formats
    (ingest/formats.py), dot files and folders left out, a folder symlink followed when it
    leads out of the library folder (each real folder once). `packs`, a set, gets each
    file's vendor/pack folders (the first two under its root); `rels`, a list, each file's
    path under its root ("/"-separated)."""
    from .. import platforms
    from .formats import AUDIO_EXTS, readable_exts
    exts = tuple(readable_exts() or AUDIO_EXTS)
    stack = []
    for r in roots:
        if os.path.isdir(r):
            stack.append((str(r), os.path.realpath(str(r)), str(r), ""))
    seen = cloud = 0
    visited: set = set()
    while stack and seen < cap:
        root, real_root, here, rel = stack.pop()
        try:
            st = os.stat(here)
            ident = (st.st_dev, st.st_ino)
            if ident in visited and (st.st_dev or st.st_ino):
                continue
            visited.add(ident)
            with os.scandir(here) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            continue
        sub = rel + "/" if rel else ""
        for e in entries:
            if e.name.startswith(".") or seen >= cap:
                continue
            try:
                if e.is_symlink() and e.is_dir():
                    target = os.path.realpath(e.path)
                    if target == real_root or target.startswith(real_root.rstrip(os.sep) + os.sep):
                        continue                # counted at its target, inside the library
                    stack.append((root, real_root, e.path, sub + e.name))
                elif e.is_dir(follow_symlinks=False):
                    stack.append((root, real_root, e.path, sub + e.name))
                elif e.name.lower().endswith(exts) and e.is_file():
                    seen += 1
                    cloud += platforms.cloud_only(e.path)
                    if packs is not None:
                        packs.add(tuple(rel.split("/")[:2]) if rel else (".",))
                    if rels is not None:
                        rels.append(sub + e.name)
            except OSError:
                continue
    return seen, cloud
