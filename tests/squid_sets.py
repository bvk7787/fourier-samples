"""Bank sets for the sync, verify and squid-check tests, which need several small sets on a stick
and don't care what's in them: written straight into a render, in the shape write_banks gives
one."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from fourier.devices import squid_facts as SF
from fourier.devices import squid_meta as SM
from fourier.packs import squid as Q

NAMES = {1: "B1break_01", 2: "B2break_02", 3: "S3snare_a", 4: "H4hat_a", 5: "K5kick_a",
         6: "V6shout_a", 7: "X7long_pad", 8: "T8lead_1"}
# a layout with settings a module save can lose: choke, a random cue set, CV
LAYOUT = {1: {"choke": 2}, 2: {"choke": 1}, 3: {"flags": ["cue_random"]}, 4: {"flags": ["cue_random"]},
          5: {}, 6: {}, 7: {}, 8: {"quant": "chromatic"}}
CV = {1: [{"to": [1, 2], "cue_set": 99}], 4: [{"to": [1, 2], "bits": 30, "decay": 40}, {"to": [3, 4], "decay": 40}]}
# set: the channels each bank fills
SETS = {"F-Brk": [(1, 2)] * 3 + [(1,)], "F-Chop": [(6, 7, 8)], "F-DnB": [(1, 2)], "F-Drum": [(3, 4, 5)],
        "F-Keys": [(6, 8), (8,)], "F-Rec": [()], "F-Rise": [(5, 6, 7, 8)],
        "F-Scene": [tuple(range(1, 9))] * 4, "F-Tone": [(6, 7, 8)] * 2 + [(7, 8)] * 3}


def write_sets(render, sets=SETS) -> None:
    """The sets into the render folder. Every bank's audio differs, so a bank copied for another
    one shows."""
    seed = 0
    for name, banks in sets.items():
        for n, chans in enumerate(banks, 1):
            b = Path(render) / f"Set {name}" / f"Bank {n}"
            b.mkdir(parents=True)
            (b / SF.INFO_TXT).write_bytes(f"{name[2:]} {n:02d}".encode())
            for ch in range(1, SF.CHANNELS + 1):
                if ch not in chans:
                    SM.write_wav(b / SF.CHANNEL_FILE.format(ch), np.zeros(0, np.int16), Q.empty_channel(ch))
                    continue
                seed += 1
                y = np.random.default_rng(seed).integers(-9000, 9000, 4410).astype(np.int16)
                cues = Q.break_cues(len(y), [0, 2205]) if ch < 3 else Q.hit_cues([2205, 2205])
                s = Q.channel(Q.Template("", name, LAYOUT, CV, {}), ch, len(y), cues)
                (b / str(ch)).mkdir()
                SM.write_wav(b / str(ch) / f"{NAMES[ch]}.wav", y, s)
