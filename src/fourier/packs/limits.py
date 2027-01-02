"""The numbers the build and `fourier verify` both hold the master to, in one place. The build
reads these from here (curate_config and sets import them; RETUNE_MAX is verify's name for the
build's tritone rule), and verify's own code imports nothing else of the build's
(packs/verify), so the two share these numbers and no logic."""
from __future__ import annotations

MAX_PER_FAMILY = 120        # files a folder, Keeps included (under the Digitakt II's 128)
ROUND_MOST = 10             # the most of a category, in percent, an improvement round may change, your answers counted in
FOLDER_MAX = 12             # folders a category, apart from the tempo-ranged loop categories
PEAK_CEILING_DB = -1.0      # no file peaks over this (dBFS)
NAME_TEMPO_TOL_MS = 10.0    # a loop is whole beats at its tempo within this, over the whole loop
RETUNE_MAX = 6.0            # tuning moves a one-shot at most a tritone...
RETUNE_MAX_SEMIS = {"VOX": 3.0, "PIANO": 3.0, "ACOUSTIC": 3.0}   # ...and these at most 3 (plus fine tuning)
PHASE_FIX_CORR = -0.8       # a stereo file under this L/R correlation keeps one channel...
PHASE_FIX_LOSS_DB = 10.0    # ...as does one losing more than this summed to mono
PHASE_WARN_CORR = -0.3      # ...and one under this stays stereo, partly out of phase (verify warns)
PHASE_FIX_DRUM_CATS = {"KICKS", "SNARES", "CLAPS", "HATS", "CYMBALS", "TOMS", "PERC", "DRUMLOOPS"}
PHASE_FIX_DRUM_CORR = -0.3  # ...and in the drum categories under these
PHASE_FIX_DRUM_LOSS_DB = 4.5
EDGE_HOT_DB = -40.0         # a one-shot starting (or a loop starting or ending) above this, relative to peak, gets a fade
END_HOT_DB = -40.0          # a one-shot ending above this, relative to peak, gets a fade-out
QUIET_RMS_DB = -38.0        # a one-shot quieter than this (RMS, dBFS) is mostly silence: left out
# Length caps (s) per category: a very long "bass", "pad" or ride costs sample RAM on the
# device (the Digitakt II has 400 MB per project) and isn't the one-shot the folder promises.
DUR_CAP = {
    "KICKS": 4.0, "SNARES": 3.0, "CLAPS": 3.0, "HATS": 4.0, "TOMS": 5.0, "PERC": 4.0,
    "CYMBALS": 12.0, "SUB": 8.0, "SYNTH": 10.0, "STABS": 4.0, "PADS": 20.0,
    "VOX": 20.0, "BLIPS": 3.0, "FX": 30.0,
}
DUR_CAP_SLACK_S = 0.05      # rounding and fades over a cap
MAX_SECONDS = 60.0          # no file longer than this, in any category (a corrupt multi-minute file)
WAVE_MIN_SAMPLES = 256      # a single cycle shorter than this is too coarse to use
WAVE_MAX_DUR = 1.0          # a wave-folder file longer than this is a wavetable for a wavetable synth
