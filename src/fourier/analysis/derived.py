"""The derived step's features: arithmetic on a sample's Sononym row, no audio reads.

compute_derived takes a SononymMeta row and returns the SampleFeatures values the build reads:
sub_weight (packs/curate/gate.py) and bpm_reliable (metadata/resolve.py, packs/curate/guards.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..db.models import SononymMeta


def compute_derived(meta: "SononymMeta") -> dict:
    """{sub_weight, bpm_reliable} of a Sononym row.

    sub_weight    harmonicity * (1 - brightness): dark and harmonic reads as sub-heavy (a
                  good DnB sub kick scores about 0.4 to 0.7); None without both
    bpm_reliable  1 when Sononym has a tempo and its bpm_confidence is over 0.6, else 0
    """
    sub = None
    if meta.harmonicity is not None and meta.brightness is not None:
        sub = round(meta.harmonicity * (1.0 - meta.brightness), 4)
    reliable = int(meta.bpm is not None and (meta.bpm_confidence or 0.0) > 0.6)
    return {"sub_weight": sub, "bpm_reliable": reliable}
