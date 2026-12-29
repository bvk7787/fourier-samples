"""
fourier CLI

All commands print structured, human-readable output. `fourier --help` lists them in sections
(cli/_app.py, SECTIONS):

  Get started        fourier demo | doctor
  Build and load     fourier build [--all] | trial <name> | render <device> | sync <device> <volume>
                     fourier sets list|freeze|update|check
  Releases           fourier publish | releases
  Look inside        fourier open | why | verify | diff
  Settings           fourier config edit|show|explain | devices list|show
  Listen and rate    fourier review rate|import|queue|score|misfiles|ratings
  Advanced           fourier tools scan|analyze|audit|db-stats|squid-check
"""

from __future__ import annotations

# the command modules register their commands on main (and on tools) when imported
from . import build, config, db, devices, doctor, enrich, ingest, opener, releases, review, sets, trial  # noqa: F401
from ._app import main

__all__ = ["main"]
