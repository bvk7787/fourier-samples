"""More than two channels fold by the speaker positions a file states (here a WAV channel
mask and an AIFF/AIFC CHAN chunk; a CAF chan chunk is read the same way). A file stating none
is folded by channel position."""
import struct

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

def _signal(n, live, frames=2000):
    """n channels, silent except channel `live`."""
    y = np.zeros((frames, n))
    y[:, live] = 0.5 * np.sin(np.arange(frames) / 7.0)
    return y


def _wav_with_mask(path, y, mask):
    sf.write(str(path), y, 44100, format="WAVEX", subtype="PCM_16")
    b = bytearray(path.read_bytes())
    i = b.find(b"fmt ")
    assert struct.unpack("<H", b[i + 8:i + 10])[0] == 0xFFFE
    b[i + 28:i + 32] = struct.pack("<I", mask)
    path.write_bytes(bytes(b))


def _layout(tag, bitmap=0, labels=()):
    return struct.pack(">III", tag, bitmap, len(labels)) + b"".join(
        struct.pack(">IIfff", lab, 0, 0.0, 0.0, 0.0) for lab in labels)


def _aiff_with_chan(path, y, layout, form=b"AIFF"):
    # libsndfile writes float AIFF as AIFC
    sf.write(str(path), y, 44100, format="AIFF", subtype="PCM_16" if form == b"AIFF" else "FLOAT")
    b = bytearray(path.read_bytes())
    assert b[8:12] == form
    chunk = b"CHAN" + struct.pack(">I", len(layout)) + layout + (b"\0" if len(layout) % 2 else b"")
    b += chunk
    b[4:8] = struct.pack(">I", len(b) - 8)
    path.write_bytes(bytes(b))


def _balance(path):
    """(left, right) peak after the fold the file gets."""
    from fourier.devices.exporter import fold_sides, fold_to_stereo
    data, _ = sf.read(str(path), always_2d=True)
    y = fold_to_stereo(data, channels_first=False, sides=fold_sides(path, data.shape[1]))
    return round(float(np.abs(y[:, 0]).max()), 3), round(float(np.abs(y[:, 1]).max()), 3)


def test_a_wav_channel_mask_names_each_channels_speaker(tmp_path):
    from fourier.audioio import speaker_positions
    p = tmp_path / "a.wav"
    _wav_with_mask(p, _signal(4, 2), 0x000F)             # FL FR FC LFE (3.1)
    assert speaker_positions(p, 4) == ["FL", "FR", "FC", "LFE"]
    a, b = _balance(p)
    assert a == b > 0                                    # the center goes to both sides
    _wav_with_mask(p, _signal(4, 3), 0x0007)             # FL FR FC, the 4th channel unassigned
    assert speaker_positions(p, 4) == ["FL", "FR", "FC", None]
    a, b = _balance(p)
    assert a == b > 0                                    # unassigned: both sides at -3 dB


@pytest.mark.parametrize("form", [b"AIFF", b"AIFC"])
def test_an_aiff_chan_chunk_with_channel_descriptions(tmp_path, form):
    from fourier.audioio import speaker_positions
    p = tmp_path / ("a.aif" if form == b"AIFF" else "a.aifc")
    # the AIFF-C spec's 6-channel order: L, left center, C, R, right center, surround
    _aiff_with_chan(p, _signal(6, 3), _layout(0, labels=(1, 7, 3, 2, 8, 9)), form)
    assert speaker_positions(p, 6) == ["FL", "FLC", "FC", "FR", "FRC", "BC"]
    a, b = _balance(p)
    assert a == 0 and b > 0                              # channel 4 is right (by position: LFE)


def test_a_render_folds_by_the_stated_layout(tmp_path, monkeypatch):
    from fourier.devices.loader import DeviceLoader
    from fourier.packs import render as R
    monkeypatch.setenv("FOURIER_NO_RENDER_CACHE", "1")
    master = tmp_path / "master"
    p = master / "KICKS" / "wide" / "Qxvwz Kick.wav"
    p.parent.mkdir(parents=True)
    _wav_with_mask(p, _signal(4, 2), 0x000F)             # FL FR FC LFE: the hit is in the center
    dev = DeviceLoader().load("m8_tracker")
    R.render_master_to_device(str(master), dev, str(tmp_path / "out"), log=lambda m: None)
    (q,) = list((tmp_path / "out").rglob("*.wav"))
    y, _ = sf.read(str(q), always_2d=True)
    a, b = float(np.abs(y[:, 0]).max()), float(np.abs(y[:, -1]).max())
    # the same on both sides (kept as mono, the render's dual-mono rule); by position it was
    # back left only, a stereo file silent on the right
    assert a > 0.1 and abs(a - b) < 1e-3
