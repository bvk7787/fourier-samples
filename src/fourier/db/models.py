"""SQLAlchemy models for fourier."""

from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator


class JSONText(TypeDecorator):
    """
    JSON stored as plain TEXT.

    Storing as TEXT lets LIKE queries read it.
    Python API is identical to JSON: accepts and returns Python lists/dicts.
    """
    impl = Text
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None:
            return json.dumps(value)
        return None

    def process_result_value(self, value, dialect):
        if value is not None:
            try:
                return json.loads(value)
            except (TypeError, ValueError):
                return value
        return None


class Base(DeclarativeBase):
    pass


class Sample(Base):
    """Core sample record - one row per audio file."""

    __tablename__ = "samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # Absolute path on disk
    path: Mapped[str] = mapped_column(String, unique=True, nullable=False, index=True)
    # Path relative to library root (matches Sononym's filename column)
    rel_path: Mapped[str | None] = mapped_column(String, index=True)
    filename: Mapped[str] = mapped_column(String, nullable=False, index=True)

    # File-level metadata
    file_size_bytes: Mapped[int | None] = mapped_column(Integer)
    # The file's identity: SHA256 of every byte (16 hex digits). A row scanned before schema 3
    # holds its quick hash here until a scan reads the file in full; while it does, no other
    # file shares that quick hash (importer.settle_hashes), so equal hashes still mean equal bytes.
    file_hash: Mapped[str | None] = mapped_column(String, index=True)
    # SHA256 of the first 8 KB: a cheap first look, which files that start alike share (a loop
    # and its fill, takes after the same silence). Never an identity on its own.
    quick_hash: Mapped[str | None] = mapped_column(String, index=True)
    modified_at: Mapped[int | None] = mapped_column(Integer)  # unix timestamp
    # The mtime (ns) a scan last read the file at: Sononym's sync reads a known file again
    # only when its size or time moved (importer._upsert_sample_from_sononym)
    file_mtime_ns: Mapped[int | None] = mapped_column(BigInteger)
    scanned_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    # Audio format
    duration_s: Mapped[float | None] = mapped_column(Float)
    sample_rate: Mapped[int | None] = mapped_column(Integer)
    channels: Mapped[int | None] = mapped_column(Integer)
    bit_depth: Mapped[int | None] = mapped_column(Integer)
    file_format: Mapped[str | None] = mapped_column(String)  # wav, aif, mp3
    # What a WAV's own chunks state (ingest/chunks.py), read when a file changes: the ACID
    # chunk's tempo and beats, the root note (ACID, else the smpl chunk's unity note), and
    # whether the chunks were read (1), so a file is read only once
    acid_bpm: Mapped[float | None] = mapped_column(Float)
    acid_beats: Mapped[int | None] = mapped_column(Integer)
    root_note: Mapped[int | None] = mapped_column(Integer)
    chunks_read: Mapped[int | None] = mapped_column(Integer)

    # User metadata
    is_favorite: Mapped[bool] = mapped_column(Boolean, default=False)
    is_hidden: Mapped[bool] = mapped_column(Boolean, default=False)
    user_tags: Mapped[list | None] = mapped_column(JSONText)  # ["punchy", "techno", ...]
    ableton_tags: Mapped[list | None] = mapped_column(JSONText)  # Ableton Live auto-tags

    # Relationships
    sononym: Mapped[SononymMeta | None] = relationship(
        back_populates="sample", uselist=False, cascade="all, delete-orphan"
    )
    features: Mapped[SampleFeatures | None] = relationship(
        back_populates="sample", uselist=False, cascade="all, delete-orphan"
    )

    __table_args__ = (Index("idx_samples_format", "file_format"),)

    def __repr__(self) -> str:
        return f"<Sample {self.filename}>"

    @property
    def mono(self) -> bool:
        return self.channels == 1

    @property
    def primary_category(self) -> str | None:
        """Best single category label, preferring Sononym data."""
        if self.sononym and self.sononym.categories:
            cats = self.sononym.categories
            if cats:
                return cats[0]
        return None

    @property
    def is_oneshot(self) -> bool | None:
        if self.sononym:
            classes = self.sononym.classes or []
            return "OneShot" in classes
        return None


class SononymMeta(Base):
    """Metadata imported directly from Sononym's SQLite database."""

    __tablename__ = "sononym_meta"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sample_id: Mapped[int] = mapped_column(ForeignKey("samples.id"), unique=True, nullable=False)
    sononym_asset_id: Mapped[int | None] = mapped_column(Integer, index=True)

    # Sononym classification
    classes: Mapped[list | None] = mapped_column(JSONText)        # ["OneShot"] or ["Loop"]
    class_strengths: Mapped[list | None] = mapped_column(JSONText)  # probability vector
    categories: Mapped[list | None] = mapped_column(JSONText)     # ["Perc Kicks"]
    category_strengths: Mapped[list | None] = mapped_column(JSONText)

    # Tonal analysis
    pitch_class: Mapped[str | None] = mapped_column(String)   # "C", "F#", etc.
    base_note: Mapped[float | None] = mapped_column(Float)    # MIDI note number
    base_note_confidence: Mapped[float | None] = mapped_column(Float)

    # Dynamics
    peak_db: Mapped[float | None] = mapped_column(Float)
    rms_db: Mapped[float | None] = mapped_column(Float)
    crest_factor: Mapped[float | None] = mapped_column(Float)

    # Rhythm
    bpm: Mapped[float | None] = mapped_column(Float, index=True)
    bpm_confidence: Mapped[float | None] = mapped_column(Float)

    # Timbral descriptors (Sononym's 0-1 normalized)
    brightness: Mapped[float | None] = mapped_column(Float)
    noisiness: Mapped[float | None] = mapped_column(Float)
    harmonicity: Mapped[float | None] = mapped_column(Float)

    # Extended signatures (stored as JSON arrays)
    class_signature: Mapped[list | None] = mapped_column(JSONText)     # [loop_prob, oneshot_prob]
    category_signature: Mapped[list | None] = mapped_column(JSONText)  # 29-dim category vector
    # spectrum_signature is large (~VVR blob) - skip for now, query from Sononym directly if needed
    pitch_confidence: Mapped[float | None] = mapped_column(Float)

    sample: Mapped[Sample] = relationship(back_populates="sononym")


class SampleFeatures(Base):
    """
    Computed sample features. Every column holds values from one source only:

    - The derived step's (`fourier tools analyze --only derived`, tracked by
      `derived_computed_at`): sub_weight and bpm_reliable, arithmetic on a sample's Sononym
      row, NULL without one. Read them as Sononym's.
    - Fourier's own measurements (librosa, events, quality, CLAP and the pYIN root
      `own_root_midi`): computed from the audio by Fourier. `computed_at` is when the librosa
      step ran, and marks a sample done for it.

    A database from an older version holds more columns than this model declares: the derived
    step's other outputs, the bpm-fix and key steps', and librosa's MFCCs, centroid, rolloff
    and zero-crossing rate (and `trim_end_s`, `trim_computed_at` from the loop-trim step).
    Nothing reads or writes them.

    What the build uses, chosen from these and Sononym's own readings, and where each value
    came from, is metadata/resolve.py's.
    """

    __tablename__ = "sample_features"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sample_id: Mapped[int] = mapped_column(ForeignKey("samples.id"), unique=True, nullable=False)
    computed_at: Mapped[datetime | None] = mapped_column(DateTime)  # when the librosa step ran

    # ── The derived step's: Sononym's values (NULL without a Sononym row) ──────────────────

    # Sub-bass proxy: Sononym's harmonicity * (1 - brightness). ~0.4-0.7 for a good DnB sub kick.
    sub_weight: Mapped[float | None] = mapped_column(Float)

    # 1 if Sononym's bpm IS NOT NULL AND its bpm_confidence > 0.6: Sononym's tempo is trustworthy
    # (NULL without a Sononym row; Fourier's own is metadata/resolve.own_tempo_confidence).
    bpm_reliable: Mapped[int | None] = mapped_column(Integer)

    # When the derived step last ran (independent of librosa's computed_at).
    derived_computed_at: Mapped[datetime | None] = mapped_column(DateTime)

    # ── Fourier's own librosa features (reads audio files) ─────────────────────────────────

    spectral_flatness_mean: Mapped[float | None] = mapped_column(Float)  # 0=tonal, 1=white noise
    rms_mean: Mapped[float | None] = mapped_column(Float)

    # Rhythm. tempo_bpm is Fourier's own tempo estimate (librosa beat tracking, folded into
    # [60, 200]); Sononym's is in sononym_meta.bpm.
    tempo_bpm: Mapped[float | None] = mapped_column(Float)
    onset_rate_hz: Mapped[float | None] = mapped_column(Float)  # onsets per second

    # Time from onset to peak RMS, in ms (10ms frame resolution).
    # snap/click ≈ 0–5ms; drums ≈ 5–25ms; swells ≈ 50–300ms.
    attack_time_ms: Mapped[float | None] = mapped_column(Float)

    # Time from peak RMS to −40dB below peak, in ms.
    # Tight electronic ≈ 100–400ms; acoustic ≈ 300–1000ms; roomy ≈ 1000ms+.
    decay_time_ms: Mapped[float | None] = mapped_column(Float)

    # Harmonic energy / total energy from HPSS decomposition. 1.0 = fully harmonic.
    # sub kick ≈ 0.60–0.80; snare ≈ 0.20–0.40; hat ≈ 0.05–0.25; pad ≈ 0.75–0.95.
    harmonic_percussive_ratio: Mapped[float | None] = mapped_column(Float)

    # max(chroma_mean) / mean(chroma_mean). High = focused on one pitch class.
    # tonal note ≈ 2.5–5.0; chord ≈ 1.5–2.5; noise/unpitched ≈ 1.0–1.3.
    chroma_concentration: Mapped[float | None] = mapped_column(Float)

    # ── Quality gate ─────────────────────────────────────────────────────────────────────

    # The share of the file's samples (each channel, at its own rate) in the flat tops clipping
    # leaves, wherever the file peaks (the quality step; analysis.librosa_features
    # .flat_top_share). NULL: not measured that way yet, or the file couldn't be read.
    clip_share: Mapped[float | None] = mapped_column(Float)
    # The quality step's rule that measured the row (librosa_features.CLIP_RULE); NULL or an
    # older one: measured again by the next quality step. Set for a file it couldn't read too.
    clip_rule: Mapped[int | None] = mapped_column(Integer)
    # 1 when clip_share is over 0.1%: audible digital clipping (a database measured before
    # clip_share holds the older reading, of a 22,050 Hz mono copy, until the quality step).
    is_clipped: Mapped[int | None] = mapped_column(Integer)

    # Absolute mean of the waveform (ideal = 0.0). >0.02 is an audible DC thump.
    dc_offset_ratio: Mapped[float | None] = mapped_column(Float)

    # ── Tier 3: CLAP semantic embeddings (deferred) ────────────────────────────────────────

    # 512-dim float32 packed as raw bytes (2048 bytes per sample). Use
    # analysis.clap_features.bytes_to_embedding() / embedding_to_bytes() to convert.
    clap_embedding: Mapped[bytes | None] = mapped_column(LargeBinary)
    clap_model: Mapped[str | None] = mapped_column(String)  # model id used

    # ── Sample-chain detection (analysis/events.py; `fourier tools analyze --only events`) ──────────────

    # Loud events separated by silence. A one-shot is 1; a velocity or note ladder
    # laid end to end in one file is many.
    n_events: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Coefficient of variation of event start spacing (None under 3 events).
    # ~0 = laid out on a fixed grid (a sample chain); larger = a performed phrase.
    event_regularity: Mapped[float | None] = mapped_column(Float, nullable=True)
    # 1 if every event is quieter than the one before (a delay/echo tail, not a chain).
    event_echo: Mapped[int | None] = mapped_column(Integer, nullable=True)
    events_computed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    # ── Fourier's own root note (pYIN; `fourier tools analyze --only own`) ──────────────────

    # MIDI pitch of a tonal one-shot's steady part by pYIN (curate.notes._detect_pitch), NULL
    # when it isn't clearly one pitch. Sononym's reading is sononym_meta.base_note.
    own_root_midi: Mapped[float | None] = mapped_column(Float, nullable=True)
    # When pYIN ran on it (own_root_midi NULL then means: no clear pitch). NULL: not yet, or
    # not a candidate (metadata/resolve.py ROOT_CANDIDATE_SQL).
    own_root_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    sample: Mapped[Sample] = relationship(back_populates="features")


# ---------------------------------------------------------------------------
# Samples left out because their file can't be read. No foreign key.
# ---------------------------------------------------------------------------

class MissingFile(Base):
    """A sample whose file an analysis step couldn't read (importer.leave_out_unreadable),
    or that an older version's library walk didn't find. Curation leaves it out
    (metadata/rows.py); Sononym syncing it again as new or changed removes the row. Keyed
    by id and path, so a reused id never matches. `moved_to`: the path that walk found the
    same file at: an old row of a moved file (its analysis and ratings went with it)."""

    __tablename__ = "missing_files"

    sample_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    path: Mapped[str] = mapped_column(String, nullable=False)
    since: Mapped[int | None] = mapped_column(Integer)          # unix time it was first missed
    moved_to: Mapped[str | None] = mapped_column(String)        # where an older walk found it moved
