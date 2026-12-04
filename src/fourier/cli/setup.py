"""fourier setup (writes fourier.toml and installs CLAP), fourier demo and fourier doctor
(check what a build needs)."""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from datetime import date
from pathlib import Path

import click

from ._app import console, main

# doctor's levels: NEXT is what the first `fourier build` does itself (scan, analyze, index);
# only FAIL stops a build
OK, WARN, NEXT, FAIL, INFO = "OK", "WARN", "NEXT", "FAIL", "INFO"
LEVEL_STYLE = {OK: "green", WARN: "yellow", NEXT: "cyan", FAIL: "red", INFO: "blue"}


# --- demo --------------------------------------------------------------------------------
@main.command("demo", short_help="Try Fourier Samples on a generated library, in a sandbox folder.")
@click.option("--dir", "root", default=None, type=click.Path(file_okay=False),
              help="The sandbox folder: new, empty, or an earlier demo's (default: ./fourier-demo)")
def demo(root):
    """A first run that can't touch anything of yours: generate a small synthetic library,
    analyze it with stand-in data, build the master and render it for the Digitakt 2 and the
    M8, all inside one folder with its own Fourier home and config. Needs no samples, no
    model and no download; takes a minute or two.

    \b
      fourier demo
      fourier demo --dir /tmp/fourier-demo
    """
    from .. import demo as D
    try:
        r = D.run(root or D.DEFAULT_DIR, say=click.echo)
    except D.DemoError as e:
        click.secho(str(e), fg="red", err=True)
        raise SystemExit(1) from None
    for line in D.summary(r):
        click.echo(line)



# --- the config setup writes -------------------------------------------------------------
def config_target(ctx) -> Path:
    """The config setup writes: the one Fourier reads (`--config`, then $FOURIER_CONFIG, then
    ./fourier.toml when there is one), else ~/.config/fourier/fourier.toml."""
    from ..layers import ENV_CONFIG, USER_CONFIG
    given = (ctx.find_root().obj or {}).get("config_args", (None,))[0]
    env = os.environ.get(ENV_CONFIG)
    from ..layers import beside_demo
    here = Path.cwd() / "fourier.toml"
    if given:
        return Path(given).expanduser()
    if env and env.lower() != "none":
        return Path(env).expanduser()
    return here if here.is_file() and not beside_demo(here) else USER_CONFIG.expanduser()


HEADER = "# Fourier config, written by fourier setup on "
SHOWS = "# fourier config show prints what it resolves to; fourier doctor checks it."
# the keys setup asks about: a config it replaces gets them from the answers, and keeps the rest
ASKED = ("library", "sononym_db", "devices", "size")
KEPT_NOTE = "# Kept from the config this one replaced (setup doesn't ask about these):"


def config_text(library: list[str], devices: list[str], size: str | None = None,
                sononym_db: str | None = None, vendors: bool = True) -> str:
    """The config setup writes from its answers; vendors=False leaves out its vendors line
    (a replaced config's own vendors carries over)."""
    q = lambda xs: "[" + ", ".join(json.dumps(x) for x in xs) + "]"
    return (f"{HEADER}{date.today().isoformat()}.\n"
            f"{SHOWS}\n"
            f"library = {q(library)}     # where your samples are (read, never written)\n"
            + (f"sononym_db = {json.dumps(sononym_db)}     # Sononym's database for that library (required)\n"
               if sononym_db else "") +
            f"devices = {q(devices)}     # fourier devices list; fourier devices show <id>\n"
            + ('vendors = "auto"         # a library\'s layout decides its vendors (first-folder: vendor/pack/...)\n'
               if vendors else "")
            + (f"{size}\n" if size else ""))


_KEY = re.compile(r"""\s*(?:"([^"]*)"|'([^']*)'|([A-Za-z0-9_-]+))\s*=""")


def _old_keys(target: Path) -> set:
    """The top-level keys of the config at target ({} when there's none or it doesn't read)."""
    try:
        return set(tomllib.loads(target.read_text(errors="replace")))
    except (OSError, tomllib.TOMLDecodeError):
        return set()


def kept_part(old: str, keep=()) -> tuple[str, list[str]]:
    """What a config setup replaces keeps: its text less the keys setup asks about (ASKED,
    but those in keep: this run didn't give them) and setup's own header, with its other
    keys, tables and comments as they were; and the names it keeps (keys, then [tables]).
    Raises tomllib.TOMLDecodeError when it doesn't parse."""
    asked = set(ASKED) - set(keep)
    doc = tomllib.loads(old)
    lines = old.splitlines(keepends=True)
    out: list[str] = []
    i, top = 0, True
    while i < len(lines):
        ln = lines[i]
        if top and ln.lstrip().startswith("["):         # the first table: no more top-level keys
            top = False
        m = _KEY.match(ln) if top else None
        if m:
            end = len(lines)
            for j in range(i + 1, len(lines) + 1):       # the value's lines: until it parses alone
                try:
                    tomllib.loads("".join(lines[i:j]))
                except tomllib.TOMLDecodeError:
                    continue
                end = j
                break
            if next(g for g in m.groups() if g is not None) not in asked:
                out += lines[i:end]
            i = end
            continue
        if not ln.startswith((HEADER, SHOWS, KEPT_NOTE)):
            out.append(ln)
        i += 1
    names = ([k for k, v in doc.items() if k not in asked and not isinstance(v, dict)]
             + [f"[{k}]" for k, v in doc.items() if isinstance(v, dict)])
    return "".join(out).strip("\n"), names


def backup_path(target: Path) -> Path:
    """Where setup saves a config it replaces: <name>.bak, else the first free <name>.bak.N
    from 2 (an earlier backup is never overwritten)."""
    bak = target.with_name(target.name + ".bak")
    n = 2
    while bak.exists() or bak.is_symlink():
        bak = target.with_name(f"{target.name}.bak.{n}")
        n += 1
    return bak


def replace_config(target: Path, keep=(), **answers) -> None:
    """Write setup's config (config_text(**answers)) over the one at target: the old file
    saved first (backup_path), and every key setup doesn't ask about, or that this run didn't
    give (keep), carried over (kept_part), said in one line."""
    old = target.read_text(errors="replace")
    bak = backup_path(target)
    shutil.copy2(target, bak)
    _say(f"Saved the old config as {bak}.")
    try:
        kept, names = kept_part(old, keep)
    except tomllib.TOMLDecodeError as e:
        _say(f"The old config doesn't read as TOML ({e}), so nothing in it carried over.",
             style="yellow")
        target.write_text(config_text(**answers))
        return
    new = config_text(**answers, vendors="vendors" not in names)
    if kept:
        new += f"\n{KEPT_NOTE}\n{kept}\n"
    try:
        tomllib.loads(new)
    except tomllib.TOMLDecodeError as e:     # never write a config that doesn't load
        _say(f"What the old config kept didn't fit the new one ({e}), so nothing carried over.",
             style="yellow")
        target.write_text(config_text(**answers))
        return
    target.write_text(new)
    _say(f"Kept from it: {', '.join(names)}." if names else
         "It held nothing setup doesn't ask about, so nothing else carried over.")


def _split(values) -> list[str]:
    return [v.strip() for x in values for v in str(x).split(",") if v.strip()]


def _unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1]
    return s


def _unescape(s: str) -> str:
    """A path as a terminal pastes a folder dragged into it (macOS Terminal: a backslash
    before each space and bracket, and a space after), as it is on disk."""
    return re.sub(r"\\(.)", r"\1", s).strip()


def folder_answers(values) -> list[str]:
    """The folders in setup's answers or --library values, as typed, pasted or dragged in
    from Finder: a whole answer that is a folder (quoted, backslash-escaped, with a comma in
    its name) is one folder; else several dragged in at once, or a comma-separated list."""
    out: list[str] = []
    for raw in values:
        raw = str(raw or "").strip()
        if raw:
            out += _one_answer(raw)
    return out


def sononym_answer(raw: str) -> Path | None:
    """The Sononym database in an answer or --sononym, as typed, pasted or dragged in: the
    file itself, or a folder holding sononym.db. None for a blank answer."""
    raw = str(raw or "").strip()
    if not raw:
        return None
    cands = [Path(c).expanduser() for c in dict.fromkeys((raw, _unquote(raw), _unescape(_unquote(raw))))]
    for c in cands:
        if c.is_file():
            return c
        if c.is_dir() and (c / "sononym.db").is_file():
            return c / "sononym.db"
    return cands[-1]


def find_sononym_db(libs) -> Path | None:
    """sononym.db in one of these library folders, where Sononym keeps a library's database."""
    for d in libs:
        p = Path(d).expanduser() / "sononym.db"
        if p.is_file():
            return p
    return None


def _one_answer(raw: str) -> list[str]:
    def is_dir(p):
        return bool(p) and Path(p).expanduser().is_dir()
    for cand in (raw, _unquote(raw), _unescape(_unquote(raw))):
        if is_dir(cand):
            return [cand]
    try:
        parts = shlex.split(raw)
    except ValueError:
        parts = []
    if len(parts) > 1 and all(is_dir(p) for p in parts):
        return parts
    pieces = raw.split(",") if "," in raw else [raw]
    return [q for q in (_unescape(_unquote(x)) for x in pieces) if q]


# setup's size choice: (name, what it writes, what it says)
SIZES = (
    ("starter", 'size = "1GB"', "about 1,500 sounds, about 1 GB: quick to load, the best of each kind"),
    ("standard", 'size = "3GB"', "about 4,500 sounds, about 3 GB"),
    ("full", None, "the full set: about 11,500 sounds, about 7 GB (fewer from a smaller library)"),
)


def size_line(answer: str | None) -> tuple[str | None, str]:
    """(the line setup writes, or None for the full size; the name) for a size
    answer: a number in the list, starter / standard / full, or a card size ("4GB")."""
    a = (answer or "").strip().lower()
    if not a or a in ("3", "full"):
        return None, "full"
    for i, (name, line, _what) in enumerate(SIZES, 1):
        if a in (str(i), name):
            return line, name
    if re.fullmatch(r"\d+(\.\d+)?\s*(gb|mb)", a):
        return f'size = "{a.replace(" ", "").upper()}"', a.upper()
    raise ValueError(a)


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def pick_devices(values, known: list[str], names: dict) -> tuple[list[str], list[str]]:
    """(device ids, answers that match none) from answers given as a number in setup's
    list, an id (digitakt_2) or a name ("Digitakt 2", "Elektron Digitakt 2", "m8")."""
    ids, bad = [], []
    for a in _split(values):
        if a.isdigit() and 1 <= int(a) <= len(known):
            ids.append(known[int(a) - 1])
            continue
        if a in known:
            ids.append(a)
            continue
        k = _key(a)
        hits = [d for d in known if k and (k == _key(d) or k == _key(names.get(d, ""))
                                           or _key(names.get(d, "")).endswith(k)
                                           or _key(d).startswith(k))]
        if len(hits) == 1:
            ids.append(hits[0])
        else:
            bad.append(a)
    return list(dict.fromkeys(ids)), bad


# --- the library -------------------------------------------------------------------------
COUNT_CAP = 100_000      # audio files setup counts before it says "more than"


def survey(roots, cap: int, packs: set | None = None, rels: list | None = None) -> tuple[int, int]:
    """(audio files, how many of them a cloud drive keeps only online) under roots, the
    first `cap` audio files at most (one lstat each): the readable formats
    (ingest/formats.py), dot files and folders left out, a folder symlink followed when it
    leads out of the library folder (each real folder once). `packs`, a set, gets each
    file's vendor/pack folders (the first two under its root); `rels`, a list, each file's
    path under its root ("/"-separated)."""
    from .. import platforms
    from ..ingest.formats import AUDIO_EXTS, readable_exts
    exts = tuple(readable_exts() or AUDIO_EXTS)
    stack = []
    for r in roots:
        if os.path.isdir(r):
            stack.append((str(r), os.path.realpath(str(r)), str(r), ""))
    seen = cloud = 0
    visited: set = set()
    while stack and seen < cap:
        root, real_root, here, rel = stack.pop()
        try:
            st = os.stat(here)
            ident = (st.st_dev, st.st_ino)
            if ident in visited and (st.st_dev or st.st_ino):
                continue
            visited.add(ident)
            with os.scandir(here) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            continue
        sub = rel + "/" if rel else ""
        for e in entries:
            if e.name.startswith(".") or seen >= cap:
                continue
            try:
                if e.is_symlink() and e.is_dir():
                    target = os.path.realpath(e.path)
                    if target == real_root or target.startswith(real_root.rstrip(os.sep) + os.sep):
                        continue                # counted at its target, inside the library
                    stack.append((root, real_root, e.path, sub + e.name))
                elif e.is_dir(follow_symlinks=False):
                    stack.append((root, real_root, e.path, sub + e.name))
                elif e.name.lower().endswith(exts) and e.is_file():
                    seen += 1
                    cloud += platforms.cloud_only(e.path)
                    if packs is not None:
                        packs.add(tuple(rel.split("/")[:2]) if rel else (".",))
                    if rels is not None:
                        rels.append(sub + e.name)
            except OSError:
                continue
    return seen, cloud


CLOUD_HINT = ('Finder: "Keep Downloaded" on the library folder; OneDrive: "Always keep on this '
              'device"')
# a library this small (files, or packs) fills only some categories: each needs at least a
# folder's minimum of usable samples (curate.families.MIN_PER_FAMILY, or SCALED_MIN_FILES when the
# master scales to the library), and one or two packs rarely cover more than a few kinds of
# sound
THIN_FILES, THIN_PACKS = 300, 3


def _folders_phrase(layout, rels, packs) -> str:
    """How the library's folders read in its detected layout (packs/vendors.py): " in 13
    pack folders", " in 6 sound-type folders", ", most of them loose in the library folder"."""
    from ..packs import vendors as V
    plural = lambda n, w: f"{n} {w}{'' if n == 1 else 's'}"
    if layout == V.FLAT:
        return ", most of them loose in the library folder"
    if layout == V.TYPES:
        tops = {r.split("/")[0] for r in rels if "/" in r}
        return f" in {plural(len(tops), 'sound-type folder')}"
    if layout == V.UMBRELLA:
        inner = {tuple(r.split("/")[:3]) for r in rels if r.count("/") >= 3}
        return f" in {plural(len(inner) or len(packs), 'pack folder')}"
    return f" in {plural(len(packs), 'pack folder')}"


def check_thin(roots) -> list[tuple]:
    """A WARN, with what to expect, when the library is small: fewer than THIN_FILES audio
    files or THIN_PACKS packs (vendor/pack folders)."""
    packs: set = set()
    rels: list = []
    files, _cloud = survey(roots, THIN_FILES * 20, packs, rels)
    from ..packs import vendors as V
    layout = V.detect(rels)["layout"]
    by_type = layout in (V.TYPES, V.FLAT)        # no packs in the path: only the file count says
    if not files or (files >= THIN_FILES and (files >= THIN_FILES * 20 or by_type or len(packs) >= THIN_PACKS)):
        return []
    from ..packs.curate import MIN_PER_FAMILY
    from ..packs.curate_config import LIBRARY_SCALE, SCALED_MIN_FILES
    lib = f"a small library ({files:,} audio files{_folders_phrase(layout, rels, packs)})"
    if LIBRARY_SCALE:
        return [(WARN, "library size",
                 f"{lib}: the master scales down to it, and a category builds "
                 f"from {SCALED_MIN_FILES} usable samples; the build names the categories it leaves "
                 f"empty, and `fourier why <file>` says why a sample was left out. More packs fill "
                 f"more categories.")]
    return [(WARN, "library size",
             f"{lib}: a build fills only the categories that have at least {MIN_PER_FAMILY} usable "
             f"samples (a folder's minimum) and leaves the rest empty, naming them; "
             f"`fourier why <file>` says why a sample was left out. More packs fill more categories.")]


# --- CLAP ---------------------------------------------------------------------------------
DIST = "fourier-samples"
CLAP_EXTRA = "clap"
# pyproject's [clap] extra, for a checkout run without installing it (no metadata to read)
CLAP_REQUIREMENTS = ("transformers>=4.40", "torch>=2.2")
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
UV_INSTALL = "curl -LsSf https://astral.sh/uv/install.sh | sh"


def clap_requirements() -> list[str]:
    """The [clap] extra's requirements (transformers and torch), from the installed
    package's metadata."""
    try:
        reqs = importlib.metadata.requires(DIST) or []
    except importlib.metadata.PackageNotFoundError:
        return list(CLAP_REQUIREMENTS)
    out = [spec.strip() for r in reqs for spec, _sep, marker in [r.partition(";")]
           if re.search(rf"""extra\s*==\s*['"]{CLAP_EXTRA}['"]""", marker)]
    return out or list(CLAP_REQUIREMENTS)


def installed_from_url() -> bool:
    """Whether this copy came from a git URL or a local folder (or isn't installed at all, a
    checkout): then the index has no matching package, so the extra's requirements are
    installed instead of the package."""
    try:
        dist = importlib.metadata.distribution(DIST)
    except importlib.metadata.PackageNotFoundError:
        return True
    return dist.read_text("direct_url.json") is not None


def cpu_only_torch() -> bool:
    """Linux without an NVIDIA GPU: the CPU build of PyTorch, without the CUDA libraries."""
    return sys.platform.startswith("linux") and shutil.which("nvidia-smi") is None


# an older uv gets PyTorch's CPU index beside PyPI instead of --torch-backend; uv then takes
# each package's best version from either (by default it takes every package from the first
# index that has it, and PyTorch's index has old copies of packaging, urllib3 and others)
CPU_INDEX_ARGS = ("--index-strategy", "unsafe-best-match")


def uv_has_torch_backend(uv: str, group: str = "pip") -> bool:
    """Whether this uv's `uv pip install` (or `uv tool install`) knows --torch-backend."""
    try:
        out = subprocess.run([uv, group, "install", "--help"], capture_output=True, text=True,
                             timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return "--torch-backend" in out.stdout


def has_pip() -> bool:
    """Whether the running Python has pip (a uv tool environment doesn't)."""
    import importlib.util
    return importlib.util.find_spec("pip") is not None


UV_RECEIPT = "uv-receipt.toml"


def uv_tool_receipt(prefix: str | None = None) -> dict | None:
    """The receipt uv keeps in a tool's environment (`uv tool install`), when this Python is
    one: what the tool was installed from and with."""
    import tomllib
    p = Path(prefix or sys.prefix) / UV_RECEIPT
    try:
        return tomllib.loads(p.read_text()).get("tool") or {}
    except (OSError, ValueError):
        return None


def _requirement(req: dict) -> list[str]:
    """A uv receipt's requirement as `uv tool install` arguments: "name>=1", "name @ git+URL@rev",
    "name @ file:///path", or --editable PATH."""
    from urllib.parse import parse_qs, urlsplit, urlunsplit
    name = req["name"] + (f"[{','.join(req['extras'])}]" if req.get("extras") else "")
    if req.get("editable"):
        return ["--editable", req["editable"]]
    if req.get("git"):
        u = urlsplit(req["git"])
        q = parse_qs(u.query)
        ref = next((q[k][0] for k in ("rev", "tag", "branch") if q.get(k)), None)
        url = urlunsplit((u.scheme, u.netloc, u.path + (f"@{ref}" if ref else ""), "", u.fragment))
        return [f"{name} @ git+{url}"]
    if req.get("url"):
        return [f"{name} @ {req['url']}"]
    for key in ("directory", "path"):
        if req.get(key):
            return [f"{name} @ {Path(req[key]).expanduser().resolve().as_uri()}"]
    return [name + (req.get("specifier") or "")]


def _cpu_args(uv: str, group: str) -> list[str]:
    """How this uv installs the CPU build of PyTorch: --torch-backend cpu, else PyTorch's CPU
    index beside PyPI, best version from either (CPU_INDEX_ARGS)."""
    if uv_has_torch_backend(uv, group):
        return ["--torch-backend", "cpu"]
    return ["--index" if group == "tool" else "--extra-index-url", TORCH_CPU_INDEX, *CPU_INDEX_ARGS]


def _req_name(req: str) -> str:
    return re.split(r"[\s<>=!~\[;@]", req, maxsplit=1)[0].lower()


def uv_tool_install(uv: str, receipt: dict, reqs: list[str], cpu: bool) -> list[str]:
    """`uv tool install --reinstall` of this tool from the source its receipt names, with the
    [clap] requirements as --with: uv records them, so `uv tool upgrade` keeps them (installed
    into the tool's environment any other way, an upgrade would drop them)."""
    mine = [r for r in receipt.get("requirements") or () if r.get("name") == DIST]
    source = _requirement(mine[0]) if mine else [DIST]
    names = {_req_name(r) for r in reqs}
    other = [a for r in receipt.get("requirements") or ()
             if r.get("name") != DIST and r.get("name", "").lower() not in names
             for a in ("--with", " ".join(_requirement(r)))]
    cmd = [uv, "tool", "install", "--reinstall",
           "--python", f"{sys.version_info.major}.{sys.version_info.minor}"]
    if cpu:
        cmd += _cpu_args(uv, "tool")
    for r in reqs:
        cmd += ["--with", r]
    return cmd + other + source


def clap_install(exe: str | None = None) -> tuple[str | None, list[list[str]]]:
    """(the installer, the commands) that add the [clap] extra to the Python running this:
    in a uv tool environment, `uv tool install --reinstall --with ...` (so upgrades keep it);
    else uv when it's on PATH, else this Python's pip; (None, the commands to run by hand) with
    neither. On Linux without an NVIDIA GPU, PyTorch comes from its CPU index."""
    exe = exe or sys.executable
    reqs = clap_requirements()
    receipt = uv_tool_receipt()
    uv = shutil.which("uv")
    cpu = cpu_only_torch()
    if receipt is not None and uv:
        return "uv tool", [uv_tool_install(uv, receipt, reqs, cpu)]
    targets = reqs if installed_from_url() else [f"{DIST}[{CLAP_EXTRA}]=={_version()}"]
    torch = [r for r in reqs if re.match(r"torch(?![\w.-])", r)]
    if uv:
        return "uv", [[uv, "pip", "install", "--python", exe] + (_cpu_args(uv, "pip") if cpu else [])
                      + targets]
    if has_pip():
        base = [exe, "-m", "pip", "install"]
        if not cpu:
            return "pip", [base + targets]
        return "pip", [base + ["--index-url", TORCH_CPU_INDEX, *torch], base + targets]
    base = ["uv", "pip", "install", "--python", exe]
    return None, [base + (["--torch-backend", "cpu"] if cpu else []) + targets]


def _run(cmd: list[str]) -> int:
    """Run a command with its output on the terminal; its exit code."""
    return subprocess.run(cmd, check=False).returncode


def _version() -> str:
    try:
        return importlib.metadata.version(DIST)
    except importlib.metadata.PackageNotFoundError:
        return "0"


def clap_model_cached() -> bool:
    """Whether the pinned CLAP model is already downloaded (its files in the Hugging Face
    cache; looked up without contacting the Hub)."""
    from .enrich import clap_model_missing
    return not clap_model_missing()


def download_clap_model() -> str:
    """The pinned CLAP model from Hugging Face (about 600 MB, once), with one progress bar of
    ours: the Hub's own bars (one per file, and its downloader's) are off, and ours follows
    the bytes arriving in the cache."""
    import threading

    from ..analysis.clap_features import CLAP_MODEL_ID, CLAP_REVISION, hf_hub_cache, quiet_hub
    quiet_hub()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import snapshot_download
    try:
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
    except ImportError:
        pass
    total = None
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(CLAP_MODEL_ID, revision=CLAP_REVISION, files_metadata=True)
        total = sum(f.size or 0 for f in info.siblings or ()) or None
    except Exception:            # the bar then counts bytes without a total
        pass
    blobs = hf_hub_cache() / ("models--" + CLAP_MODEL_ID.replace("/", "--")) / "blobs"
    have = _folder_bytes(blobs)
    got: dict = {}

    def fetch():
        try:
            got["path"] = snapshot_download(repo_id=CLAP_MODEL_ID, revision=CLAP_REVISION)
        except BaseException as e:      # handed to the caller below
            got["error"] = e
    t = threading.Thread(target=fetch, daemon=True)
    from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn
    with Progress(TextColumn("CLAP model"), BarColumn(), DownloadColumn(), TransferSpeedColumn(),
                  console=console, transient=False) as bar:
        task = bar.add_task("model", total=total)
        t.start()
        while t.is_alive():
            t.join(0.25)
            bar.update(task, completed=max(0, _folder_bytes(blobs) - have))
        if "path" in got and total:
            bar.update(task, completed=total)
    if "error" in got:
        raise got["error"]
    return got["path"]


def _folder_bytes(folder: Path) -> int:
    """The bytes of the files in a folder (a download's partial files too)."""
    try:
        return sum(e.stat().st_size for e in os.scandir(folder) if e.is_file())
    except OSError:
        return 0


def load_clap_model() -> None:
    """Load the CLAP model once, as analysis and builds do (raises if it can't)."""
    from ..analysis import clap_features as CF
    CF._load_model_and_processor()


# --- setup -------------------------------------------------------------------------------
class _Ask:
    """The questions, asked or (with --yes) answered with the defaults."""

    def __init__(self, yes: bool):
        self.yes = yes

    def ask(self, text: str, default=None, **kw):
        if self.yes:
            return default
        return click.prompt(text, default=default, **kw)

    def confirm(self, text: str, default: bool) -> bool:
        if self.yes:
            return default
        return click.confirm(text, default=default)


@main.command("setup", short_help="Write fourier.toml for your library and install CLAP.")
@click.option("--library", "library", multiple=True,
              help="A folder of samples (repeatable, or comma-separated)")
@click.option("--sononym", "sononym", default=None,
              help="Sononym's database for the library (default: sononym.db in a library folder; "
                   "asked for when there's none)")
@click.option("--device", "devices", multiple=True,
              help="A device id (repeatable, or comma-separated; fourier devices list)")
@click.option("--size", default=None,
              help="How big a set: starter (about 1 GB), standard (about 3 GB), full (the "
                   "default), or a card size like 4GB")
@click.option("--clap/--no-clap", "clap", default=None,
              help="Install PyTorch, Transformers and the CLAP model a build needs (default: ask; "
                   "yes with --yes)")
@click.option("--force", is_flag=True, default=False,
              help="Rewrite an existing config without asking: it's saved first as "
                   "<name>.bak (or <name>.bak.2 and on, beside an earlier one), and what this "
                   "run doesn't give ([output] and the rest) carries over")
@click.option("--yes", "-y", is_flag=True, default=False,
              help="Ask nothing: the options given, defaults for the rest")
@click.pass_context
def setup(ctx, library, sononym, devices, size, clap, force, yes):
    """Set Fourier Samples up for your library: your sample folders and Sononym's database
    for them, your devices and how big a set, written to the config Fourier reads (--config,
    $FOURIER_CONFIG, ./fourier.toml, else ~/.config/fourier/fourier.toml). Then PyTorch,
    Transformers and the CLAP model a build needs, and doctor's checks.

    \b
      fourier setup
      fourier setup --yes --library ~/Samples --device digitakt_2
      fourier setup --yes --force --library ~/Samples --device m8_tracker   # redo a config
    """
    a = _Ask(yes)
    target = config_target(ctx)
    from .. import demo
    if demo.active() is not None:
        # the check would read the demo's home and config, never the user's
        _say("This shell points Fourier at the demo (`. demo.env`). Open a new Terminal window, "
             "or `unset FOURIER_CONFIG FOURIER_HOME`, then `fourier setup`.", style="red")
        raise SystemExit(1)
    if (target.parent / demo.MARKER).is_file():         # --config names a file in a demo folder
        _say(f"{target} is in a demo folder ({target.parent}), which `fourier demo` may replace: "
             f"run `fourier setup` from another folder, with no --config naming a file there.",
             style="red")
        raise SystemExit(1)
    write = force or not target.exists()
    if not write:
        if yes and (library or devices or size or sononym):
            _say(f"A config exists at {target}; --force rewrites it (saving it first as "
                 f"{backup_path(target).name}).", style="red")
            raise SystemExit(1)
        write = a.confirm(f"{target} exists. Rewrite it? (it's saved first as {backup_path(target).name}, "
                          f"and what setup doesn't ask about carries over)", default=False)
        if not write:
            _say(f"Kept the config at {target}.")
    if write:
        if yes and not (library and devices):
            raise click.UsageError("setup --yes needs --library and --device")
        # a value this run doesn't give stays as the config being replaced has it: the size
        # with --yes and no --size; Sononym's database when none was given or found in the
        # library folders and --library didn't name new ones
        had = _old_keys(target)
        keep = {"size"} if yes and size is None and "size" in had else set()
        libs = _library_step(a, library)
        if (sononym is None and not library and "sononym_db" in had
                and find_sononym_db(libs) is None):
            keep.add("sononym_db")
        sdb = None if "sononym_db" in keep else _sononym_step(a, libs, sononym)
        devs = _devices_step(a, devices)
        size_set = None if "size" in keep else _size_step(a, size)
        target.parent.mkdir(parents=True, exist_ok=True)
        answers = dict(library=libs, devices=devs, size=size_set, sononym_db=sdb)
        if target.exists():
            replace_config(target, keep, **answers)
        else:
            target.write_text(config_text(**answers))
        _say(f"Wrote {target}.")
    _clap_step(a, clap)
    _check_step(ctx, target)


def _say(text: str, **kw) -> None:
    """A line with a path in it: printed as it is (no markup, never folded mid-path; the
    terminal wraps it)."""
    console.print(text, markup=False, highlight=False, soft_wrap=True, **kw)


def _library_step(a: _Ask, given) -> list[str]:
    """The library folders: --library, else dragged in or typed; asked again when one isn't a
    folder or holds no audio."""
    libs = folder_answers(given)
    while True:
        if not libs:
            if a.yes:
                raise click.UsageError("setup --yes needs --library: where your samples are")
            from ..platforms import file_browser
            _say(f"Drag your sample folder from {file_browser()} into this window (or type its "
                 "path) and press Return. Several folders: drag them in together, or separate "
                 "them with commas.")
            libs = folder_answers([a.ask("Where are your samples?")])
            continue
        missing = [d for d in libs if not Path(d).expanduser().is_dir()]
        if missing:
            _say(f"not folders: {', '.join(missing)}", style="red")
            if a.yes:
                raise SystemExit(1)
            libs = []
            continue
        libs = [str(Path(d).expanduser()) for d in libs]
        n, _cloud = survey([Path(d) for d in libs], COUNT_CAP)
        _say(f"Found {n:,}{'+' if n >= COUNT_CAP else ''} audio file{'' if n == 1 else 's'}.")
        if n or a.yes:
            return libs
        _say("No audio files there: give the folder that holds your sample packs.", style="yellow")
        libs = []


def _sononym_step(a: _Ask, libs: list[str], given=None) -> str | None:
    """Sononym's database for the library (Fourier reads its analysis): --sononym, else
    sononym.db in a library folder, else a path dragged in. Returns it for the config, or
    None when it's skipped (a build stops until fourier.toml's sononym_db names one)."""
    from ..ingest.sononym import CONFIG_KEY, db_problem
    found = sononym_answer(given) if given else find_sononym_db(libs)
    while True:
        if found is not None:
            why = db_problem(found)
            if why is None:
                _say(f"Sononym's database: {found}")
                return str(found)
            _say(f"{found} {why}: give the sononym.db of the library Sononym analyzed.", style="red")
            if a.yes:
                raise SystemExit(1)
        elif a.yes:
            break
        else:
            _say("There's no sononym.db in the library folder. In Sononym, add the folder and let "
                 "it finish analyzing. Then drag its sononym.db (or the folder that holds it) into "
                 "this window, or type its path, and press Return.")
        found = sononym_answer(a.ask("Where is Sononym's database? (blank skips it for now)",
                                     default="", show_default=False) or "")
        if found is None:
            break
    _say(f"No Sononym database yet: a build stops until {CONFIG_KEY} in the config names one "
         f"(or run `fourier setup` again).", style="yellow")
    return None


def _devices_step(a: _Ask, given) -> list[str]:
    """The devices: --device, else asked by number or name."""
    from ..devices.loader import DeviceLoader
    loader = DeviceLoader()
    known = loader.list_devices()
    names = {}
    for d in known:
        try:
            names[d] = loader.load(d).name
        except Exception:
            names[d] = "?"
    devs, bad = pick_devices(given or (), known, names)
    while bad or not devs:
        if bad:
            _say(f"unknown devices: {', '.join(bad)} (known: {', '.join(known)})", style="red")
            if a.yes:
                raise SystemExit(1)
        console.print("Devices:", highlight=False)
        for i, d in enumerate(known, 1):
            _say(f"  {i:>2}  {d:<16} {names[d]}")
        devs, bad = pick_devices([a.ask("Which devices? (numbers or names, comma-separated)")],
                                 known, names)
    return devs


def _size_step(a: _Ask, size) -> str | None:
    """The size line the config gets: --size, else asked; None for the full size."""
    if size is not None or a.yes:
        try:
            line, name = size_line(size)
        except ValueError as e:
            raise click.UsageError(f"--size {e}: starter, standard, full or a size like 4GB") from None
    else:
        console.print("How big a set? (`size` in the config changes it later)", highlight=False)
        for i, (name, _line, what) in enumerate(SIZES, 1):
            _say(f"  {i}  {name:<9} {what}")
        while True:
            try:
                line, name = size_line(a.ask("Size (a number, or a card size like 4GB)", default="3"))
                break
            except ValueError as e:
                _say(f"not a size: {e} (1, 2, 3 or a size like 4GB)", style="red")
    return f"{line:<24} # setup's {name}: a card size, \"auto\" or \"fixed\"" if line else None


def _clap_step(a: _Ask, clap) -> None:
    """PyTorch and Transformers (the [clap] extra) and the pinned CLAP model."""
    from .enrich import clap_extra_missing
    missing = clap_extra_missing()
    cached = clap_model_cached()
    if not missing and cached:
        console.print("CLAP: installed, and the model is downloaded.", highlight=False)
        return
    if missing:
        console.print("A build sorts sounds with CLAP. It needs PyTorch and Transformers (about "
                      "1 GB installed)" + (" and the model (about 600 MB), once." if not cached else
                                           "; the model is downloaded already."), highlight=False)
    else:
        console.print("CLAP is installed; its model (about 600 MB, once) isn't downloaded yet.",
                      highlight=False)
    if clap is None:
        clap = a.confirm("Install it now?", default=True)
    if not clap:
        console.print("Skipped: nothing was downloaded. A build needs it and never downloads it "
                      "itself: run `fourier setup` again when you're ready.", highlight=False)
        return
    if missing and not _install_clap():
        return
    _model_ready(cached)


def _model_ready(cached: bool) -> None:
    """Download the pinned CLAP model unless it's `cached`, and load it once to check it."""
    try:
        if not cached:
            console.print("Downloading the CLAP model (pinned to one revision)...", highlight=False)
            download_clap_model()
        load_clap_model()
    except Exception as e:      # a network error, a full disk, a broken install
        _say(f"The model didn't {'download or ' if not cached else ''}load: {e}. Run "
             f"`fourier setup` again to retry.", style="red")
        return
    console.print("The CLAP model is ready.", style="green", highlight=False)


def _install_clap() -> bool:
    """Install the [clap] extra with the installer this copy runs under (clap_install). True
    when PyTorch and Transformers import afterwards."""
    from .enrich import clap_extra_missing
    tool, cmds = clap_install()
    if tool is None:
        _say("Neither uv nor pip can install into the Python running Fourier "
             f"({sys.executable}). Run this, then `fourier setup` again:")
        for c in cmds:
            _say(f"  {shlex.join(c)}")
        _say(f"(uv installs with: {UV_INSTALL})")
        return False
    for c in cmds:
        _say(f"$ {shlex.join(c)}")
        if _run(c) != 0:
            _say("The install failed (what it said is above). Fix that or run the command again, "
                 "then `fourier setup` again.", style="red")
            return False
    importlib.invalidate_caches()
    if clap_extra_missing():
        _say("PyTorch or Transformers still can't be imported here; run `fourier setup` again "
             "in a new terminal.", style="red")
        return False
    return True


def _check_step(ctx, target: Path) -> None:
    """Doctor's checks on the config setup wrote, then what to run next."""
    from .. import layers, places
    from ..settings import ENV
    from ._app import _resolve_config
    console.print("\nCheck:", highlight=False)
    if target.exists():         # the config setup wrote or kept is the one checked
        os.environ.pop(ENV, None)
        os.environ[layers.ENV_CONFIG] = str(target.resolve())
        places.reset()
    try:
        _resolve_config(ctx.find_root(), None)
    except SystemExit:      # the config's error is printed, and doctor's config line says it
        pass
    rows = doctor_rows()
    print_rows(rows)
    blocking = [r[1] for r in rows if r[0] == FAIL]
    if blocking:
        console.print(f"{len(blocking)} would stop a build ({', '.join(blocking)}): fix "
                      f"{'it' if len(blocking) == 1 else 'them'}, then `fourier doctor` to check.",
                      highlight=False)
        return
    console.print("Nothing would stop a build. Next: fourier build (it can stop and resume), then "
                  "fourier publish, then fourier render <device> --release v1 (and fourier sync "
                  "<device> <card> for a card).", highlight=False)


# --- doctor ------------------------------------------------------------------------------
def check_config() -> list[tuple]:
    from .. import layers
    from ..settings import ConfigError
    try:
        path = layers.find_config()
    except ConfigError as e:
        return [(FAIL, "config", str(e))]
    if path is None:
        return [(WARN, "config", "no fourier.toml (fourier setup writes one); the code's defaults")]
    try:
        r = layers.resolve()
    except ConfigError as e:
        return [(FAIL, "config", f"{path}: {e}")]
    doc = layers._read(path)
    known = {"library", "devices", "overlay", "providers", "sononym_db",
             "output", "advanced", "add_categories"} | set(__import__("fourier.knobs", fromlist=["KNOBS"]).KNOBS)
    extra = sorted(set(doc) - known - set(layers.RETIRED))     # (a retired key warns in resolve)
    own = len(r.sources)
    out = [(OK, "config", f"{path} ("
                          + (f"{own} setting{'' if own == 1 else 's'} of your own; " if own else "")
                          + "`fourier config show` prints what it sets)")]
    if extra:
        out.append((WARN, "config keys", f"not keys fourier reads: {', '.join(extra)}"))
    return out


def _unreadable_files() -> dict:
    """{file: why} under the library folders left out as unreadable (still there)."""
    try:
        from ..ingest.importer import scan_errors
        from ..places import library_roots
        return {p: w for p, w in scan_errors(library_roots()).items() if os.path.lexists(p)}
    except Exception:
        return {}


def check_library(session, demo=None) -> list[tuple]:
    """The library folders, and with a database (session) its schema and samples; without
    one (a new machine), that nothing is scanned yet. In a demo (its folder), whose library is
    small by design and whose builds never scan, the size warning goes, and a database that
    is missing or empty means the demo didn't finish."""
    from sqlalchemy import text

    from ..places import PlacesError, library, library_roots
    try:
        roots, names = library()
    except PlacesError as e:
        return [(FAIL, "library", str(e))]
    if not roots and not names:
        return [(FAIL, "library", "no library in fourier.toml (fourier setup)")]
    out = []
    roots = library_roots()  # type: ignore[assignment]
    for r in roots:
        if not r.is_dir():  # type: ignore[attr-defined]
            out.append((FAIL, "library folder", f"{r}: missing"))
        elif not os.access(r, os.R_OK | os.X_OK):
            out.append((FAIL, "library folder", f"{r}: can't be read (its permissions)"))
        else:
            out.append((OK, "library folder", str(r)))
    from ..places import unplugged_links
    for link, target in unplugged_links(session):
        # why a build stops (cli/build._check_library_roots)
        out.append((FAIL, "linked folder",
                    f"A linked folder is unavailable: {link} -> {target} (a drive that isn't plugged "
                    f"in?). A build without it would leave out every sample there, so it stops until "
                    f"it's back."))
    has_audio = survey(roots, 1)[0] > 0
    if not has_audio and any(r.is_dir() for r in roots):  # type: ignore[attr-defined]
        from ..ingest.formats import readable_exts
        out.append((FAIL, "audio files", f"none in the library folders ({', '.join(readable_exts())})"))
    elif has_audio:
        out += [] if demo else check_thin(roots)
        out.append(check_layout(session, roots))
    unfinished = (FAIL, "samples in the database", "none: the demo didn't finish. "
                  f"`fourier demo --dir {shlex.quote(str(demo))}` makes it again") if demo else None
    if session is None and unfinished:
        return out + [unfinished]
    if session is None:
        from ..db.session import db_path_in_use
        return out + [(NEXT, "samples in the database",
                       f"none yet at {db_path_in_use()}: the first `fourier build` scans the library")]
    from ..db.migrations import LATEST, current
    v = current(session.get_bind())
    out.append((OK if v == LATEST else WARN, "database schema",
                f"version {v}" + ("" if v == LATEST else f"; this code knows {LATEST}: update fourier"
                                  if v > LATEST else f"; {LATEST} is current")))
    from ..metadata.rows import library_unscanned, outside_library
    n = session.execute(text("SELECT COUNT(*) FROM samples")).scalar() or 0
    other = len(outside_library(session)) if n else 0
    n -= other
    if not n and other and library_unscanned(session):
        out.append((NEXT, "samples in the database",
                    "none of this library's yet (the database holds another library's): the first "
                    "`fourier build` scans it"))
    elif not n and unfinished:             # a demo build that failed leaves an empty database
        out.append(unfinished)
    else:
        out.append((OK if n else NEXT, "samples in the database",
                    f"{n:,}" + ("" if n else ": the first `fourier build` scans the library")))
    bad = _unreadable_files()
    if bad:
        shown = "; ".join(f"{p} ({w})" for p, w in list(bad.items())[:3])
        out.append((WARN, "unreadable files",
                    f"{len(bad):,} audio file{'' if len(bad) == 1 else 's'} the analysis couldn't read "
                    f"(damaged), left out of every build: {shown}"
                    + (f"; ... and {len(bad) - 3:,} more" if len(bad) > 3 else "")))
    if other:
        out.append((INFO, "other libraries",
                    f"{other:,} more sample{'' if other == 1 else 's'} in this home's database "
                    f"{'is' if other == 1 else 'are'} under none of this config's library folders "
                    f"(another config's library): builds and these counts leave them out"))
    return out


def check_layout(session, roots) -> tuple:
    """One line on whose vendor cap a sample counts toward (packs/vendors.py): with vendors =
    "auto" the layout detected in each library folder (from the database once scanned, else
    from the files), with "first-folder" that the first folder is the vendor."""
    from ..packs import vendors as V
    if V.mode() != V.AUTO:
        return (OK, "library layout", "vendors = \"first-folder\": the first folder under the library "
                                      "folder is each sample's vendor (\"auto\" detects the layout)")
    return (OK, "library layout", V.describe(V.layouts(session, roots)))


CLOUD_SCAN_MAX = 300_000      # audio files doctor checks for cloud-only placeholders


def check_cloud_only(roots=None, cap: int = CLOUD_SCAN_MAX) -> list[tuple]:
    """How many of the library's audio files a cloud drive keeps only online (one lstat each,
    the first `cap` files of a larger library)."""
    from ..places import PlacesError, library_roots
    if roots is None:
        try:
            roots = library_roots()
        except PlacesError:
            return []
    if not any(os.path.isdir(r) for r in roots):
        return []
    seen, cloud = survey(roots, cap)
    part = f" (the first {seen:,} checked)" if seen >= cap else ""
    if not cloud:
        return [(OK, "cloud-only files", f"none of {seen:,} audio files{part}")]
    return [(WARN, "cloud-only files",
             f"{cloud:,} of {seen:,} audio files{part} aren't on this machine: a build downloads "
             f"the ones it picks and stops if it can't, analysis skips them (fourier tools "
             f"analyze --download fetches them). {CLOUD_HINT}")]


def check_providers(session, demo=None) -> list[tuple]:
    from ..ingest.ableton_tags import latest_live_db
    from ..metadata import providers as P
    from ..places import sononym_db
    from ..ingest.sononym import missing
    out = []
    why = missing()
    out.append((FAIL, "Sononym", why) if why else (OK, "Sononym", str(sononym_db())))
    if demo:                    # the demo's library has no Live tags, whatever this Mac has
        out.append((INFO, "Live's file index", "the demo doesn't use one"))
    else:
        live = latest_live_db()
        out.append((OK, "Live's file index", live or "not found (optional)"))
    try:
        P.configured()
    except P.ProviderError as e:
        return out + [(FAIL, "providers", str(e))]
    if session is None:
        return out
    try:
        out.append((OK, "providers", ", ".join(P.names(session))))
    except Exception as e:           # a provider named in fourier.toml without its data
        out.append((FAIL, "providers", str(e)))
    return out


# the analysis steps whose coverage a column shows (the others run on a subset of samples)
ANALYSIS_COLUMNS = (("derived", "derived_computed_at"), ("librosa", "computed_at"),
                    ("clap", "clap_embedding"))


def _counts(s) -> dict:
    from sqlalchemy import text

    from ..metadata.rows import not_missing
    from .enrich import EVENTS_MAX_S
    # the steps every sample (or every one up to a length) goes through, by the column each fills
    every = (("events", "events_computed_at", f"s.duration_s IS NULL OR s.duration_s <= {EVENTS_MAX_S}"),)
    one = lambda sql: s.execute(text(sql)).scalar() or 0
    # samples marked missing aren't counted: their files aren't there to analyze
    joined = ("FROM samples s LEFT JOIN sample_features f ON f.sample_id = s.id "
              f"WHERE {not_missing('s.id')} AND ")
    total = present_count(s)
    out = {}
    for step, col in ANALYSIS_COLUMNS:
        try:
            out[step] = one(f"SELECT COUNT(*) {joined}f.{col} IS NULL")
        except Exception:
            out[step] = total
    for step, col, where in every:
        out[step] = one(f"SELECT COUNT(*) {joined}({where}) AND f.{col} IS NULL")
    # every sample the quality step's rule hasn't measured (librosa_features.CLIP_RULE): new
    # ones, and once after an update that changes the rule, all of them (but those marked
    # missing, as for every step)
    from ..analysis.librosa_features import CLIP_RULE
    try:
        out["quality"] = one(f"SELECT COUNT(*) {joined}(f.clip_rule IS NULL OR f.clip_rule < {CLIP_RULE})")
    except Exception:
        out["quality"] = one(f"SELECT COUNT(*) {joined}f.is_clipped IS NULL")
    from .enrich import own_pending           # a share of the library: its own count
    out["own"] = own_pending(s)
    return out


def present_count(s) -> int:
    """The samples in the database not marked missing (missing_files)."""
    from sqlalchemy import text

    from ..metadata.rows import not_missing
    return s.execute(text(f"SELECT COUNT(*) FROM samples s WHERE {not_missing('s.id')}")
                     ).scalar() or 0


def pending_analysis(session=None) -> dict:
    """{step: samples it hasn't analyzed yet}, for each step that can count them. Two counts
    apart say how many samples a run of a step read (its rate)."""
    from ..db.session import session_scope
    if session is not None:
        return _counts(session)
    try:
        with session_scope() as s:
            return _counts(s)
    except Exception:
        return {}


def check_analysis(session, demo=None) -> list[tuple]:
    """Each step's coverage: NEXT while it isn't done (a build analyzes what's new first). A
    demo's build analyzes nothing: its analysis is the stand-in the demo wrote."""
    if session is None:
        return []
    total = present_count(session)
    if not total:
        return []
    if demo:
        return [(INFO, "analysis", "the demo's stand-in data, which its builds read as they are "
                                   "(they analyze nothing)")]
    pending = pending_analysis(session)

    return [(OK if pending[step] == 0 else NEXT, f"analysis: {step}",
             f"{total - pending[step]:,} of {total:,}"
             + ("" if pending[step] == 0 else ": `fourier build` analyzes the rest first"))
            for step, _col in ANALYSIS_COLUMNS]


def analysed_count(session) -> int:
    """Samples with a CLAP embedding, less the ones marked missing: the ones a build
    can place (metadata.rows.usable_count, what the library scale counts)."""
    if session is None:
        return 0
    from ..metadata.rows import usable_count
    return usable_count(session)


# a first build's analysis and curation per sample, roughly, on an Apple silicon Mac (CLAP
# on its GPU): what doctor's one line on its time says. Without a GPU CLAP runs on the CPU,
# about NO_GPU_SLOWER times as long.
FIRST_BUILD_S_PER_SAMPLE = 0.1
NO_GPU_SLOWER = 3


def has_gpu() -> bool:
    """Whether CLAP gets a GPU, without importing PyTorch: an Apple silicon Mac's (MPS), or
    an NVIDIA one on Linux (cpu_only_torch)."""
    import platform
    if sys.platform == "darwin":
        return platform.machine() == "arm64"
    return not cpu_only_torch()


def first_build_time(n: int, gpu: bool = True) -> str:
    """How long a first build of n samples takes, in words, at FIRST_BUILD_S_PER_SAMPLE
    (NO_GPU_SLOWER times that without a GPU)."""
    h = n * FIRST_BUILD_S_PER_SAMPLE * (1 if gpu else NO_GPU_SLOWER) / 3600
    return f"about {h:.0f} hours" if h >= 1.5 else "about an hour" if h >= 0.5 else "under half an hour"


def master_size_row(n: int, analyzed: bool = True) -> tuple:
    """The doctor line on how big the master will be for a library of n samples (analyzed,
    else audio files counted before any analysis): scaled down to a small library (scale =
    "library", packs/scale.py), else the budgets."""
    from ..packs import scale
    budgets = scale.live_budgets()
    f = scale.factor(n)
    if f < 1:
        # (how many categories it fills takes the samples' homes: `fourier build --dry-run`)
        line = scale.describe(n, sum(scale.estimate(budgets, n).values()), f=f)
    else:
        line = scale.describe(n, sum(budgets.values()))
    if not analyzed:
        line = line.replace("usable samples", "audio files", 1)
    return (OK, "master size", line)


def check_size(session=None, demo=None) -> list[tuple]:
    """How big the master will be, and before the first analysis, how long a first build
    takes (first_build_time) for the library's readable audio files. A demo that has no
    analysis didn't finish (check_library says so): no estimate for it."""
    from ..places import PlacesError, library_roots
    from ..settings import ConfigError
    n = analysed_count(session)
    if n:
        return [master_size_row(n)]
    if demo:
        return []
    try:
        files, _cloud = survey(library_roots(), COUNT_CAP)
    except (PlacesError, ConfigError):
        files = 0
    if not files:
        return []
    new = max(0, files - len(_unreadable_files()))
    gpu = has_gpu()
    return [(INFO, "first build", f"a first build of {new:,} samples takes {first_build_time(new, gpu)}"
             + ("" if gpu else " (no GPU, so CLAP runs on the CPU)")),
            master_size_row(files, analyzed=False)]


def check_clap(session, demo=None) -> list[tuple]:
    """The [clap] extra and the model (a build embeds its prompts with the model, and analyze
    its samples; only setup downloads it) and the index: FAIL without the extra, and without
    the model where a build would stop (enrich.model_need), else WARN; WARN when the index is
    behind the database (a build refreshes it). A demo needs no model: its CLAP is a stand-in."""
    from ..paths import clap_index_path
    from .enrich import CLAP_INSTALL, clap_extra_missing
    if demo:
        out = [(INFO, "CLAP model", "the demo needs none: its CLAP is a stand-in")]
    elif clap_extra_missing():
        out = [(FAIL, "CLAP model", f"not installed: {CLAP_INSTALL} (a build needs it)")]
    elif not clap_model_cached():
        from .enrich import model_need
        why = model_need()           # the build's own decision: FAIL only where it stops
        text = ("the software is installed; the model isn't downloaded: `fourier setup` "
                "downloads it (about 600 MB, once)")
        out = [(FAIL, "CLAP model", f"{text}; a build needs it ({why})") if why else
               (WARN, "CLAP model", f"{text}; a build goes on without it, and new samples get "
                                    f"no CLAP readings until then")]
    else:
        out = [(OK, "CLAP model", "installed")]
    idx = clap_index_path()
    n_db = analysed_count(session)
    if idx.exists():
        from ..analysis.clap_features import load_index_fast
        n_idx = len(load_index_fast(ids_only=True)[0])
        out.append((OK if n_idx >= n_db else WARN, "CLAP index",
                    (f"{n_idx:,} of {n_db:,} embeddings" if n_idx <= n_db else
                     f"{n_idx:,} embeddings, {n_db:,} of them this library's usable samples")
                    + ("" if n_idx >= n_db else " (a build refreshes it)")))
    elif n_db:
        out.append((WARN, "CLAP index", f"none at {idx} yet; a build makes it from the {n_db:,} embeddings"))
    else:
        out.append((NEXT, "CLAP index", f"none yet at {idx}: the first `fourier build` makes it"))
    return out


# the package's generic profiles: unverified on purpose (no device, no manual), so doctor
# names them as INFO, where a device's own unverified profile is a WARN
GENERIC_PROFILES = ("generic_folder", "generic_sd_card")


def check_devices(devices: list[str]) -> list[tuple]:
    from ..devices.loader import DeviceLoader
    from ..knobs import limit_problem
    from ..packs.curate_config import CATEGORY_ORDER
    if not devices:
        return [(WARN, "devices", "none in fourier.toml (devices = [...])")]
    out = []
    for d in devices:
        try:
            p = DeviceLoader().load(d)
        except Exception as e:
            out.append((FAIL, f"device: {d}", str(e)))
            continue
        why = limit_problem(p, CATEGORY_ORDER)
        if why:                      # a build stops on it (cli/build.py)
            out.append((FAIL, f"device: {d}", why))
            continue
        detail = f"{p.name}, {p.sample_rate} Hz / {p.bit_depth}-bit, load: {p.load}"
        generic = d in GENERIC_PROFILES
        if not p.verified:
            detail += ("; a generic starting point, unverified by design (it describes no device)"
                       if generic else "; unverified profile (no manual behind it)")
        if p.load == "card-sync" and p.card_dir:
            from ..platforms import mount_points
            mounted = [v for v in mount_points() if (v / p.card_dir.lstrip("/")).is_dir()]
            detail += f"; mounted at {mounted[0]}" if mounted else "; card not mounted"
        out.append((OK if p.verified else INFO if generic else WARN, f"device: {d}", detail))
        for msg in p.warnings:
            out.append((WARN, f"device: {d}", msg))
    return out


def check_output() -> list[tuple]:
    from ..places import master_dir, publish_root
    out = []
    for label, p in (("master", master_dir()), ("publish root", publish_root())):
        near = Path(p)
        while not near.exists() and near != near.parent:      # the nearest folder that exists
            near = near.parent
        ok = near.is_dir() and os.access(near, os.W_OK)
        note = "" if Path(p).exists() else " (will be created)"
        out.append((OK if ok else FAIL, f"output: {label}", p + (note if ok else f": can't write in {near}")))
        if label == "master":
            from ..places import master_library_problem
            got = master_library_problem(p)
            if got and got[0] == "fail":       # a build stops on it before anything is written
                out.append((FAIL, "output: master", got[1]))
        inside = _inside_library(p)
        if inside:
            out.append((INFO, f"output: {label}", f"inside the library folder {inside}: Sononym or Live may "
                        "index it, and the scan skips it, so Fourier never takes its own files back in"))
    return out


def _inside_library(path) -> str | None:
    """The library folder this output folder sits in, else None."""
    from ..places import library_roots
    real = os.path.realpath(os.path.expanduser(str(path)))
    try:
        roots = library_roots()
    except Exception:
        return None
    for r in roots:
        root = os.path.realpath(os.path.expanduser(str(r)))
        if real != root and real.startswith(root.rstrip(os.sep) + os.sep):
            return str(r)
    return None


def doctor_rows() -> list[tuple]:
    """(level, what, detail) for everything a build needs, without creating a database on a
    new machine. In a shell pointed at the demo, what the demo's builds need."""
    from ..db.session import db_exists, session_scope
    from ..demo import active
    from ..places import PlacesError
    from ..places import devices as configured_devices
    demo = active()
    try:
        devs = configured_devices()
    except PlacesError as e:
        devs = []
        _say(str(e), style="red")
    rows = check_config()
    if db_exists():
        with session_scope() as session:
            rows += check_library(session, demo) + check_cloud_only() + check_providers(session, demo)
            rows += check_analysis(session, demo)
            rows += check_clap(session, demo)
            rows += check_size(session, demo)
    else:       # a new machine: say what's missing without creating the database
        rows += check_library(None, demo) + check_cloud_only() + check_providers(None, demo)
        rows += check_clap(None, demo) + check_size(None, demo)
    return rows + check_devices(devs) + check_output()


@main.command("doctor", short_help="Check what a build needs.")
@click.pass_context
def doctor(ctx):
    """Check what a build needs: the config, the library and its database (and how many of
    its files a cloud drive keeps only online), the providers (Sononym, Live), the analysis,
    the CLAP model and index, the master's size and the devices. OK is ready, WARN worth a
    look, NEXT what the first build does itself (scan, analyze, index) and FAIL what would
    stop a build; it exits non-zero only on a FAIL.

    \b
      fourier doctor
    """
    err = (ctx.find_root().obj or {}).get("config_error")
    if err:                        # nothing else can be checked until the config loads
        from ._app import config_args, config_fix
        fix = config_fix(err, config_args(ctx))
        print_rows([(FAIL, "config", err + (f". {fix}" if fix else ""))])
        raise SystemExit(1)
    from ._app import read_only_config
    read_only_config()
    rows = doctor_rows()
    print_rows(rows)
    if any(r[0] == NEXT for r in rows) and not any(r[0] == FAIL for r in rows):
        console.print("NEXT lines are what the first `fourier build` does itself.", highlight=False)
    if any(r[0] == FAIL for r in rows):
        raise SystemExit(1)


def print_rows(rows) -> None:
    """One line per check, never hard-wrapped (a path in it isn't broken mid-path when the
    output is narrow or piped; the terminal folds a long line)."""
    from rich.markup import escape
    for level, what, detail in rows:
        c = LEVEL_STYLE[level]
        console.print(f"[{c}]{level:<4}[/{c}]  {escape(what)}: {escape(str(detail))}", highlight=False,
                      soft_wrap=True)

