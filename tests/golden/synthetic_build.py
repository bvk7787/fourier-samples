"""Build the synthetic library end to end: the CI golden (tests/test_synthetic_golden.py).

    python tests/golden/synthetic_build.py <work dir> [--jobs 1] [--start-method spawn]

1. Writes the synthetic library (fourier.synthlib) under <work>/lib/SampleLibrary.
2. Fills a fresh SQLite library DB in <work>/home with a Sample, a Sononym-style row and a
   stand-in CLAP embedding per file, and builds the CLAP index from it. With
   --without ableton Live's tags are left out, and the build must still fill every category
   (the file names stand in for them). With --scale it uses the code's own budgets and
   scales them to the library (the default): every category must build, within its
   scaled budget, and pass verify.
3. Replaces the CLAP text encoder with a deterministic stand-in (no torch, no model).
4. Runs `fourier build --all --no-scan` with small budgets from
   tests/golden/synthetic.toml (size = "fixed"), into <work>/out/FourierCurated. The config
   is copied to <work>/fourier.toml with every [output] folder under <work>/out.

--own then reads Fourier's own analysis (`fourier tools analyze --only own`) and builds again.
With --check both builds must equal the golden: Fourier's own analysis moves no pick.

Everything is derived from the synthetic seed, so the manifest is the same on every run
of the same code on the same OS.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

# the stand-in analysis and CLAP text encoder `fourier demo` uses too
from fourier.demo import fake_embed_text, fill_db, unit  # noqa: E402,F401


def work_config(work: Path, scale: bool = False, devices: tuple = ()) -> Path:
    """<work>/fourier.toml: synthetic.toml (with scale, the code's defaults), the devices
    knob when given, and every [output] folder under <work>/out, so the build never names (or
    locks) a real one."""
    config = work / "fourier.toml"
    text = ("# the code's defaults: budgets scaled to the library\n" if scale
            else (HERE / "synthetic.toml").read_text())
    if devices:
        text = f"devices = {list(devices)!r}\n".replace("'", '"') + text
    out = work / "out"
    config.write_text(text + f'\n[output]\nmaster = "{out / "FourierCurated"}"\n'
                             f'renders = "{out / "FourierRenders"}"\npublish = "{out / "Fourier"}"\n')
    return config


def library_fingerprint(root) -> dict:
    """{relative path: (size, mtime_ns, sha256)} for every file under root: a build reads the
    library and never changes it, so this is the same before and after."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_file():
            st = p.stat()
            out[p.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns,
                                                   hashlib.sha256(p.read_bytes()).hexdigest())
    return out


def fingerprint_changes(before: dict, after: dict) -> list[str]:
    """The files added, removed or changed between two library_fingerprint()s."""
    return sorted({k for k in before.keys() | after.keys() if before.get(k) != after.get(k)})


AUDIO_FIELDS = ("out_md5", "level_db", "gain_db", "rotate_ms", "trim_ms", "phase_fix", "root_midi", "retune",
                "root_src", "bars", "bpm_bars", "swing", "slice_clean", "slice_hits", "slice_ready")


def deps() -> dict:
    """The libraries the processed audio depends on: a golden's audio fields hold only for these."""
    import importlib
    out = {}
    for m in ("numpy", "scipy", "soundfile", "librosa", "soxr", "sklearn"):
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception:  # noqa: BLE001 (any import or version failure: unknown)
            out[m] = None
    try:
        import soundfile
        out["libsndfile"] = soundfile.__libsndfile_version__
    except Exception:  # noqa: BLE001
        out["libsndfile"] = None
    return out


def golden_path() -> Path:
    return HERE / f"synthetic-{sys.platform}.json"


# what a golden records instead of the run's own stamps (the compare ignores these keys:
# fourier.packs.golden META_KEYS, CATEGORY_META_KEYS)
FIXED_TIME = "2000-01-01T00:00:00Z"


def normalized(manifest: dict, lib: Path) -> dict:
    """The manifest with this run's library path cut down to .../SampleLibrary/<relative>, and
    its timestamps and git sha replaced by fixed placeholders."""
    import json
    out = json.loads(json.dumps(manifest).replace(str(lib.parent), "<lib>"))
    if "generated" in out:
        out["generated"] = FIXED_TIME
    if "git_sha" in out:
        out["git_sha"] = ""
    for cat in (out.get("categories") or {}).values():
        if isinstance(cat, dict) and "built" in cat:
            cat["built"] = FIXED_TIME
    return out


def check(manifest: dict, lib: Path) -> int:
    import json

    from fourier.packs.golden import compare_manifests
    gp = golden_path()
    if not gp.exists():
        print(f"synthetic golden: no {gp.name} yet; make it with --update", file=sys.stderr)
        return 3
    golden = json.loads(gp.read_text())
    same_deps = golden["deps"] == deps()
    ignore = () if same_deps else AUDIO_FIELDS
    rep = compare_manifests(golden["manifest"], normalized(manifest, lib), ignore=ignore)
    print("\n".join(rep.lines()))
    if not same_deps:
        print(f"synthetic golden: audio libraries differ from the golden's ({golden['deps']} vs "
              f"{deps()}): compared structure only. Refresh with --update.")
    return 0 if rep.ok else 1


# the routing rules the synthetic library reaches: a change to routing shows up here
GOLDEN_RULES = {"acoustic", "drum_name", "keys", "phrase", "votes"}


def check_why(out: Path, rules=None) -> int:
    """`fourier why` for every sample the database holds, placed or left out, against what the
    build made, each read on its own: where the manifest put it, the home compute_homes gives
    it (run again here) and each category's why log. A file in a category that takes files by
    home is there by that home, or by the Keep or name override the log says took it in; one
    left out of its home says the reason that home's log gives. With `rules`, the routing rules
    why names must be exactly those."""
    from fourier.db.session import session_scope
    from fourier.packs import manifests, why as W, why_log
    from fourier.packs.curate import compute_homes, load_index
    from fourier.packs.curate.prompts import unit_rows
    from fourier.packs.curate_config import CATEGORIES
    from sqlalchemy import text
    man = manifests.read(out / "manifest.json")
    where: dict = {}
    for cat, cd in man["categories"].items():
        for e in cd["entries"]:
            where.setdefault(e["src"], []).append(cat)
    if why_log.read_routes(out) is None:
        print("synthetic why: the build recorded no routes for its master")
        return 1
    bad, said_rules = [], set()
    by_home = {c for c, cfg in CATEGORIES.items() if cfg["kind"] in ("oneshot", "loop")}
    with session_scope() as s:
        ids, emb = load_index()
        built, _sup, _votes = compute_homes(s, unit_rows(emb), {int(i): r for r, i in enumerate(ids)},
                                            log=lambda *a: None)
        rows = s.execute(text("SELECT id, path FROM samples ORDER BY id")).all()
        for sid, path in rows:
            ws = W.explain(s, path, master_dir=str(out), limit=1)
            w = ws[0] if ws else None
            if w is None or w.route is None:
                bad.append((path, ["no why, or no route"]))
                continue
            said_rules.add(w.route[0])
            placed = where.get(path, [])
            said = W.headline(w)
            W.format_why(w)                     # every rule it names is in the table
            why_ = []
            home = built.get(sid)
            if w.home != home and not (home is None and w.route[0] in ("acoustic", "organ")):
                why_.append(f"why says home {w.home}, compute_homes {home}")
            if [c for c, _o in w.in_master if c in CATEGORIES] != placed:
                why_.append(f"why says {w.in_master}, the manifest {placed}")
            elif placed:
                c = placed[0]
                took = why_log.admitted_by(why_log.read(out, c) or {}, sid)
                if not said.startswith(f"In {c}") or (w.decided or (None, None))[1] != c:
                    why_.append(f"why says {said!r} / {w.decided}, the manifest {c}")
                if c in by_home and home != c and not took:
                    why_.append(f"in {c}, homed in {home}, and nothing the log records took it in")
                if took and (w.decided or ("",))[0] != took[0]:
                    why_.append(f"the log says {took[0]} took it in, why says {w.decided}")
            else:
                if not said.startswith("Not in the master"):
                    why_.append(f"why says {said!r}, the manifest has it nowhere")
                doc = why_log.read(out, home) if home in by_home else None
                got = why_log.reason_for(doc or {}, sid)
                if (got or (doc or {}).get("status") == "too_few") and home not in [c for c, _t in w.left_out]:
                    why_.append(f"{home}'s why log has {got}, why says {w.left_out}")
            if why_:
                bad.append((path, why_))
    print(f"synthetic why: {len(rows)} samples, {len(rows) - len(bad)} explained as the build "
          f"placed them and recorded why; rules {', '.join(sorted(said_rules))}")
    for path, why_ in bad[:10]:
        print(f"  {path}: {'; '.join(why_)}")
    if rules is not None and said_rules != rules:
        print(f"synthetic why: routing decided by {sorted(said_rules)}, expected {sorted(rules)}")
        return 1
    return 1 if bad else 0


def check_fallback(manifest: dict, without) -> int:
    """A build without these providers (Live's) used the ones left, and filled every category."""
    from fourier.packs.curate_config import CATEGORY_ORDER
    used = manifest.get("providers")
    if used is None or any(p in used for p in without):
        print(f"synthetic --without {','.join(without)}: the build used {used}")
        return 1
    per = {c: len((manifest["categories"].get(c) or {}).get("entries") or ()) for c in CATEGORY_ORDER}
    empty = sorted(c for c in CATEGORY_ORDER if not per[c])
    print(f"synthetic --without {','.join(without)}: providers {used}; "
          f"{sum(1 for n in per.values() if n)} of {len(per)} categories filled, {sum(per.values())} files")
    print("  " + ", ".join(f"{c} {n}" for c, n in per.items()))
    if empty:
        print(f"synthetic --without {','.join(without)}: empty: {', '.join(empty)}")
    return 1 if empty else 0


def check_scaled(manifest: dict) -> int:
    """A library-scaled build (--scale): it recorded its scale, filled every category with a
    budget no larger than the style's, and kept its folders small."""
    from fourier.packs.curate_config import BUDGETS, CATEGORY_ORDER
    sc = manifest.get("scale") or {}
    cats = manifest["categories"]
    per = {c: len((cats.get(c) or {}).get("entries") or ()) for c in CATEGORY_ORDER}
    fams = {c: len({e["family"] for e in (cats.get(c) or {}).get("entries") or ()}) for c in CATEGORY_ORDER}
    print(f"synthetic --scale: factor {sc.get('factor')} for {sc.get('samples')} samples; "
          f"{sum(1 for n in per.values() if n)} of {len(per)} categories, {sum(per.values())} files, "
          f"{sum(fams.values())} folders, verify passed")
    print("  " + ", ".join(f"{c} {per[c]}/{(cats.get(c) or {}).get('budget')} in {fams[c]}" for c in per))
    bad = [c for c in CATEGORY_ORDER if not per[c] or "budget" not in cats[c]
           or not per[c] <= cats[c]["budget"] <= BUDGETS[c]]
    if not 0 < sc.get("factor", 1) < 1 or bad:
        print(f"synthetic --scale: not scaled, or these categories missed: {', '.join(bad)}")
        return 1
    return 0


def main(argv=None) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--start-method", choices=("fork", "spawn", "forkserver"),
                    help="how worker processes start (else the platform's default)")
    ap.add_argument("--check", action="store_true", help="compare with the golden for this OS")
    ap.add_argument("--update", action="store_true", help="write the golden for this OS")
    ap.add_argument("--without", default="", choices=("", "ableton"),
                    help="ableton: leave Live's tags out of the DB and check the build still "
                         "fills its categories (the names stand in for them); no golden")
    ap.add_argument("--scale", action="store_true",
                    help="the code's own budgets, scaled to the synthetic library (the default); "
                         "every category must build and pass verify; no golden")
    ap.add_argument("--interrupt", metavar="CAT,CAT", help="fail these categories in a first build, "
                    "then resume it (serial: -j 1); compare as usual")
    ap.add_argument("--devices", default="", metavar="ID,ID",
                    help="build with these devices in the config; with --check, a device that "
                         "sizes nothing (squid_salmple) must leave the golden as it is")
    ap.add_argument("--own", action="store_true",
                    help="then read Fourier's own analysis (tools analyze --only own) and build again; "
                         "with --check both builds must equal the golden")
    a = ap.parse_args(argv)
    if a.start_method:
        import multiprocessing
        multiprocessing.set_start_method(a.start_method, force=True)
    without = tuple(x for x in a.without.split(",") if x)
    if (without or a.scale) and (a.check or a.update):
        ap.error("--without and --scale builds have no golden; drop --check/--update")
    work = Path(a.work).resolve()
    home, lib, out = work / "home", work / "lib" / "SampleLibrary", work / "out" / "FourierCurated"
    for d in (home, lib, out.parent, work / "locks"):
        d.mkdir(parents=True, exist_ok=True)
    config = work_config(work, a.scale, tuple(x for x in a.devices.split(",") if x))
    os.environ.update(FOURIER_HOME=str(home), FOURIER_CURATED_DIR=str(out),
                      FOURIER_LOCK_DIR=str(work / "locks"), FOURIER_CONFIG=str(config),
                      FOURIER_LIBRARY=str(lib))
    for k in ("FOURIER_RESOLVED_CONFIG", "FOURIER_NO_STICKY"):
        os.environ.pop(k, None)
    os.environ["FOURIER_NO_STICKY"] = "1"          # nothing to stick to: a fresh build
    import fourier.analysis.clap_features as CF
    from fourier import synthlib
    from fourier.packs import manifests
    CF.embed_text = fake_embed_text               # the stand-in text encoder
    files = synthlib.generate(lib)
    lib_before = library_fingerprint(lib)
    db = home / "library.db"
    fill_db(db, lib, files, without)
    from fourier.cli import main as cli
    build = ["--db", str(db), "build", "--all", "--no-scan", "-j", str(a.jobs),
             "--out", str(out)]
    if a.interrupt:
        # stop a first build after some categories (the rest fail), then resume it: what the
        # resumed build makes must be what an uninterrupted one makes (the golden, with --check)
        # resolve the config first (a harmless command), so curate is imported with it
        cli(["--db", str(db), "config", "show"], standalone_mode=False)
        from fourier.packs import curate
        real, stop = curate.build_taxonomy, set(a.interrupt.split(","))

        def failing(session, category, *args, **kw):
            if category in stop:
                raise RuntimeError("stopped for the resume check")
            return real(session, category, *args, **kw)
        curate.build_taxonomy = failing
        try:
            cli(build, standalone_mode=False)
        except SystemExit as e:
            assert e.code, "the interrupted build should fail"
        finally:
            curate.build_taxonomy = real
        build.append("--resume")
    try:
        cli(build, standalone_mode=False)
    except SystemExit as e:
        partial = out.with_name(out.name + ".next") / "manifest.json"
        if e.code and not (without and partial.exists()):
            return int(e.code)
        if e.code:          # categories failed: check what the partial build filled
            return check_fallback(manifests.read(partial), without)
    if a.own:
        # Fourier's own analysis on top (with Sononym it moves no pick), then the build again;
        # the first build's manifest is checked here, the second's below
        if a.check:
            first = check(manifests.read(out / "manifest.json"), lib)
            if first:
                print("synthetic --own: the build before Fourier's own analysis differs from the golden")
                return first
        try:
            cli(["--db", str(db), "tools", "analyze", "--only", "own", "--workers", "2"],
                standalone_mode=False)
            cli(build, standalone_mode=False)
        except SystemExit as e:
            if e.code:
                return int(e.code)
    # the other readers of the sample rows run too: a crash in any of them fails the check
    # (tools audit maps the master to the library by file name, which renaming breaks here)
    for args in (["why", "Synth Drums", "--master", str(out)], ["tools", "db-stats"],
                 ["tools", "db-stats", "--disagreements"]):
        try:
            cli(["--db", str(db), *args], standalone_mode=False)
        except SystemExit as e:
            if e.code:
                print(f"synthetic: `fourier {' '.join(args[:2])}` failed ({e.code})")
                return int(e.code)
    # `fourier why` explains each sample as the build placed it
    if check_why(out, None if (a.scale or without) else GOLDEN_RULES):
        return 1
    changed = fingerprint_changes(lib_before, library_fingerprint(lib))
    if changed:                   # the library is read, never written
        print(f"synthetic: the build changed {len(changed)} library file(s), e.g. {changed[0]}")
        return 1
    manifest = manifests.read(out / "manifest.json")
    if a.scale:                   # it built, so verify passed
        return check_scaled(manifest)
    if without:
        return check_fallback(manifest, without)
    if a.update:
        golden_path().write_text(json.dumps({"deps": deps(), "manifest": normalized(manifest, lib)},
                                            indent=1, sort_keys=True) + "\n")
        print(f"synthetic golden: wrote {golden_path().name}")
    if a.check:
        return check(manifest, lib)
    return 0


if __name__ == "__main__":
    sys.exit(main())
