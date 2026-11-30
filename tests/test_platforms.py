"""What differs between systems (fourier/platforms.py)."""
import os

import pytest

from fourier import platforms as P


def test_cloud_synced_folders():
    assert P.cloud_synced("/Users/x/Library/Mobile Documents/com~apple~CloudDocs/Samples/releases") == "iCloud Drive"
    assert P.cloud_synced("/Users/x/Library/CloudStorage/Dropbox/Fourier") is not None
    assert P.cloud_synced("/home/x/Dropbox/Fourier/releases") == "Dropbox"
    assert P.cloud_synced("/home/x/Music/Fourier/releases") is None


def _tree(root, files):
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def _listing(root):
    return sorted(str(p.relative_to(root)).replace(os.sep, "/") for p in root.rglob("*") if p.is_file())


def test_a_copy_stopped_part_way_leaves_the_old_file(tmp_path, monkeypatch):
    src, dst = tmp_path / "v1", tmp_path / "master"
    _tree(src, {"a/1.wav": "new bytes"})
    _tree(dst, {"a/1.wav": "old"})

    def half(a, b, *k, **kw):
        with open(b, "w") as f:
            f.write("ne")
        raise KeyboardInterrupt
    monkeypatch.setattr(P.shutil, "copyfile", half)
    with pytest.raises(KeyboardInterrupt):
        P.copy_file_whole(src / "a/1.wav", dst / "a/1.wav")
    assert (dst / "a/1.wav").read_text() == "old"
    assert [p.name for p in (dst / "a").iterdir()] == ["1.wav"]      # no temporary file left


def test_copy_tree_without_rsync(tmp_path):
    src, dst = tmp_path / "master", tmp_path / "v1.partial"
    _tree(src, {"KICKS/deep/BD.wav": "a", "_REVIEW/queue.wav": "q", "manifest.json": "{}"})
    code, _ = P.copy_tree(src, dst, exclude_top=("_REVIEW",), use_rsync=False)
    assert code == 0 and _listing(dst) == ["KICKS/deep/BD.wav", "manifest.json"]


def test_mount_points_are_folders():
    assert all(p.is_dir() for p in P.mount_points())


@pytest.mark.parametrize("mounted, card, inside", [
    ("/Volumes/M8", "/Volumes/M8", "/Volumes/M8/Samples"),               # macOS
    ("/media/x/M8", "/media/x/M8", "/media/x/M8/Samples"),               # Linux (udisks)
    ("/run/media/x/M8", "/run/media/x/M8", "/run/media/x/M8/Samples"),   # Linux (Fedora)
])
def test_a_volume_root_is_a_mounted_card_never_home_or_root(monkeypatch, mounted, card, inside):
    """sync's test for a card: where mount_points() says a volume is, or a mount point of its
    own; never the system root, the home folder or a folder holding it."""
    from pathlib import Path
    monkeypatch.setenv("HOME", "/home/x" if mounted.startswith(("/media", "/run")) else "/Users/x")
    monkeypatch.setattr(P, "mount_points", lambda: [Path(mounted)])
    monkeypatch.setattr(P.os.path, "ismount", lambda p: str(p) in ("/", mounted))
    assert P.is_volume_root(card)
    assert not P.is_volume_root(inside)
    home = Path(P.os.environ["HOME"])
    for p in ("/", home, home.parent, home / "Music"):
        assert not P.is_volume_root(p), p
