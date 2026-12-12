"""The ALM Squid Salmple's stick layout: what its firmware reads and how much of it, in one place.

These are facts no profile setting changes: the folder names the firmware looks for and the
counts it stops at. The bank writer (packs/squid.py), the loader's model (squid_check.py),
the sync's checks (syncplan.py) and the tests' fake module (tests/squid_module_sim.py) read
them here. What the device profile states (config/devices/squid_salmple.yaml: the 11 s a
channel holds, audio.max_duration_s; the 8 characters a name shows,
paths.shown_name_length) comes from the profile, so a profile of your own that overrides
them is followed by the writer and the checker alike.

Sources: the ALM022 manual v0.7 (firmware 188), printed page N (the profile's citations
quote each one); vNNN, ALM's firmware changelog; research, real banks read byte by byte
(2026-12-02).
"""
from __future__ import annotations

ALM_DIR = "ALM022"                  # p.19: the stick's top-level folder (usb-dir)
POOL_DIR = "Pool"                   # p.21; v135
SET_PREFIX = "Set "                 # p.20: "naming it 'Set ABCDEFGH'" (bank-set-name); v129
SET_NAME_MAX = 8                    # p.20: a set's name after the prefix, "max 8 characters!"
SET_NAME_SURE = 4                   # v129: "name ALM022/ subfolders as 'Set ABCD'"
MAX_SETS = 16                       # p.20: bank sets a stick, the default one included
MAX_BANKS = 99                      # p.19: banks a set (bank-sets)
BANK_PREFIX = "Bank "               # p.22: "Bank 1 & Bank 2 (to 99)"
CHANNELS = 8                        # p.22: 8 numbered channel folders a bank (bank-layout)
CHANNEL_FILE = "chan-{:03d}.wav"    # p.22's Chan-00N fallback, spelled as the module saves it
#                                     (research: Bank N/chan-001.wav); FAT matches any case
INFO_TXT = "info.txt"               # p.22: the bank's name
INFO_CHARS = 8                      # p.22: "First 8 ascii characters of file" (info-txt)
POOL_ENTRIES = 256                  # p.21: entries a Pool folder lists (pool-entries); v186
