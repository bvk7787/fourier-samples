"""The md5 of a file, read in 1 MB blocks: what a manifest's out_md5, a render's marker, a
device lock, a release's file list and a sync's card check record."""
from __future__ import annotations

import hashlib


def md5_file(path) -> str:
    """The hex md5 of the file at path."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def same_audio(a, b) -> bool:
    """Whether two sound files hold exactly the same samples at the same rate, whatever their headers say."""
    import numpy as np
    import soundfile as sf
    try:
        x, y = sf.info(str(a)), sf.info(str(b))
        return (x.samplerate, x.channels, x.frames) == (y.samplerate, y.channels, y.frames) \
            and bool(np.array_equal(sf.read(str(a))[0], sf.read(str(b))[0]))
    except (OSError, RuntimeError):
        return False
