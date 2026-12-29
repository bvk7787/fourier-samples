"""Whose vendor cap a sample counts toward (curate.gate._cap_vendor_share, VENDOR_MAX_SHARE):
a library is laid out vendor/pack/..., so the first folder of its library path is the vendor
and the first two are the pack."""
from __future__ import annotations


def vendor_of(rel: str | None) -> str:
    """The vendor a sample is capped under."""
    return rel.split("/")[0] if rel else "?"


def pack_key(path: str | None) -> str:
    """The vendor/pack the instrument categories' per-pack cap counts by."""
    from ..places import library_rel
    return "/".join([s for s in library_rel(path or "").split("/") if s][:2]) or "?"
