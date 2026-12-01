"""fourier config: what the config layers resolved to."""
from __future__ import annotations


import click

from ..db.session import session_scope
from ..settings import LIBRARY_RULES, SETTABLE
from ._app import _table_cols, console, log, main  # noqa: F401

# ---------------------------------------------------------------------------
# Config: what the layers resolved to (fourier/layers.py, fourier/settings.py)
# ---------------------------------------------------------------------------

def _plain(v) -> str:
    """A value as it would be written in fourier.toml or read in the code: a regex as its
    pattern, a dict as {key: value}, a list, tuple or set as [a, b]."""
    if getattr(v, "pattern", None) is not None:
        return str(v.pattern)
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_plain(k)}: {_plain(x)}" for k, x in v.items()) + "}"
    if isinstance(v, (set, frozenset)):
        return "[" + ", ".join(sorted(_plain(x) for x in v)) + "]"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_plain(x) for x in v) + "]"
    return str(v)


def _short(v, n=70):
    s = _plain(v)
    return s if len(s) <= n else s[:n - 3] + "..."


def _category_examples(n=3) -> dict:
    """{category: [file names]} from the current master's manifest, else from the library
    (files with one of the category's labels), else nothing."""
    import os as _os
    from ..packs.curate_config import CATEGORIES
    try:
        from ..packs.ratings import live_master_dir
        man = _os.path.join(live_master_dir(), "manifest.json")
        if _os.path.exists(man):
            from ..packs import manifests
            doc = manifests.read(man)
            return {c: [_os.path.basename(e.get("out") or "") for e in (v.get("entries") or [])[:n]]
                    for c, v in (doc.get("categories") or {}).items()}
    except Exception:
        pass
    out = {}
    try:
        from sqlalchemy import text as _text
        from ..metadata.rows import fetch, like_any, sample_select
        with session_scope() as s:
            for c, cfg in CATEGORIES.items():
                if not cfg.get("labels"):
                    continue
                sql, p = like_any("canonical", cfg["labels"], "x", quoted=True, session=s)
                q = sample_select("filename", session=s).where(_text(sql).bindparams(**p)).limit(n)
                out[c] = [r.filename for r in fetch(s, q)]
    except Exception:
        pass
    return out


def _say(text: str) -> None:
    """A line as it is: a value, a path or a file name is never read as Rich markup (a
    regex's [a-z] would vanish)."""
    console.print(text, markup=False, highlight=False, soft_wrap=True)


def _explain_categories():
    from rich.markup import escape

    from .. import taxonomy
    from ..packs.curate_config import CATEGORIES, CATEGORY_ORDER, DERIVED_DIRS, taxonomy_view
    ex = _category_examples()
    console.print(f"[bold]taxonomy[/bold] {escape(str(taxonomy.TAXONOMY_PATH))}", highlight=False,
                  soft_wrap=True)
    for name, d in DERIVED_DIRS.items():
        _say(f"  {d}  derived set ({name.lower()})")
    doc = taxonomy_view.doc["categories"]     # with a library overlay's added categories
    for i, c in enumerate(CATEGORY_ORDER, 1):
        cfg, t = CATEGORIES[c], doc.get(c, {})
        labels = ", ".join(cfg.get("labels") or ()) or "chosen by other rules"
        roles = ", ".join(t.get("roles") or ())
        _say(f"  {i:02d}_{c}  {cfg['kind']}; labels: {labels}"
             + (f"; roles: {roles}" if roles else "")
             + f"; {len(cfg.get('phrases') or ())} prompts"
             + (" (added by the config)" if c in taxonomy_view.added else ""))
        if ex.get(c):
            _say(f"      e.g. {', '.join(ex[c])}")


@main.group("config", short_help="Show, explain or edit your settings (fourier.toml).")
@click.pass_context
def config_cmd(ctx):
    """Your settings: what the config layers resolve to (overlay, fourier.toml), what each
    setting does, and `config edit` to change them.

    \b
      fourier config edit              # open fourier.toml in your text editor
      fourier config show              # what's in effect, and where each value came from
      fourier config explain tempo     # what one setting does
    """
    if ctx.invoked_subcommand != "edit":         # edit is how a broken config gets fixed
        from ._app import config_error_stop
        config_error_stop(ctx)


@config_cmd.command("edit", short_help="Open your fourier.toml in a text editor.")
@click.pass_context
def config_edit(ctx):
    """Open the fourier.toml in use in a text editor: $VISUAL or $EDITOR when set, else the
    system's (TextEdit on a Mac). It's a plain text file of `name = value` lines; save it and
    the next command uses it. `fourier config show` checks what it sets. A config that
    --config or $FOURIER_CONFIG names and isn't there yet: `fourier setup` writes it, with
    your answers."""
    import os
    import shlex
    import subprocess

    from .. import layers
    from ..platforms import open_path
    from ..settings import ConfigError
    from ._app import config_args, say_config_error
    explicit = config_args(ctx)
    try:
        path = layers.find_config(explicit)
    except ConfigError as e:         # named and not there: setup writes it, with your answers
        say_config_error(str(e), explicit)
        raise SystemExit(2) from None
    if path is None:
        console.print("No fourier.toml yet: `fourier setup` writes one "
                      f"({layers.USER_CONFIG}).", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(1)
    err = (ctx.find_root().obj or {}).get("config_error")
    if err:
        console.print(f"It doesn't load as it is: {err}", style="yellow", markup=False,
                      highlight=False, soft_wrap=True)
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR")
    if editor:
        subprocess.run([*shlex.split(editor), str(path)], check=False)
        console.print(f"{path}: `fourier config show` checks it.", markup=False, highlight=False, soft_wrap=True)
        return
    if open_path(path, text=True) is None:
        console.print(f"No text editor to open it with here: it's {path}.", markup=False,
                      highlight=False, soft_wrap=True)
        raise SystemExit(1)
    console.print(f"Opened {path}. Save it when you're done (Cmd-S on a Mac); the next "
                  "`fourier` command uses it, and `fourier config show` checks it.",
                  markup=False, highlight=False, soft_wrap=True)


def _knob_settings(r) -> list[tuple[str, str, str]]:
    """[(knob, value, file)]: each Tier 1 knob a config file sets (the last file wins, as in
    resolve)."""
    from pathlib import Path

    from .. import layers
    from ..knobs import KNOBS
    got = {}
    for f in r.files:
        p = Path(f)
        try:
            doc = layers._read(p)
        except Exception:
            continue
        if r.config and p == Path(r.config):
            label = f"config:{p.name}"
        else:
            label = f"file:{p.name}"
        for k in KNOBS:
            if k in doc:
                got[k] = (k, _short(doc[k]), label)
    return [got[k] for k in KNOBS if k in got]


@config_cmd.command("show", short_help="Show the settings and library rules the config sets.")
@click.option("--all", "show_all", is_flag=True,
              help="Every setting with what sets it, the values the knobs stand for included")
@click.pass_context
def config_show(ctx, show_all):
    """The knobs the config files set, and the library rules and advanced settings your own
    files set directly, with where each came from (--all: every setting, the ones the knobs
    stand for included)."""
    import os as _os

    from .. import layers
    from ..settings import ENV, decode
    r = (ctx.obj or {}).get("resolved")
    envf = _os.environ.get(ENV)
    if r is None and envf:
        import json as _json
        doc = _json.loads(open(envf).read())
        r = layers.Resolved(values={k: decode(v) for k, v in doc["values"].items()},
                            sources={k: f"${ENV}" for k in doc["values"]}, files=[envf])
    r = r or layers.Resolved()
    say = lambda m: console.print(m, markup=False, highlight=False)   # noqa: E731
    say(f"config files: {', '.join(r.files) or '(none: the code defaults)'}")
    knobs = _knob_settings(r)
    if knobs:
        say("settings (fourier.toml, the overlay):")
        for name, value, where in knobs:
            say(f"  {name} = {value}    ({_source_words(where)})")
    say(_scale_line(r))
    if show_all:
        keys = sorted(SETTABLE)
    else:
        # by default only what your own files set directly (advanced: and [advanced]); the
        # values the knobs above stand for are counted, and --all lists them
        keys = sorted(k for k in r.values if _yours(r.sources.get(k, "")))
        rest = len(r.values) - len(keys)
        if not keys:
            say("library rules and advanced settings: none set in your files" + (
                f"; the knobs above set {rest} (--all lists them)" if rest
                else " (--all lists every one)"))
            return
    say("every setting, with what sets it:" if show_all else
        "library rules and advanced settings your files set:")
    defaults = layers.defaults() if show_all else {}
    for k in keys:
        v = r.values[k] if k in r.values else defaults.get(k)
        name = k if show_all else k.split(".", 1)[-1]
        src = _source_words(r.sources.get(k, "default"))
        say(f"  {name} = {_short(v, 100)}    ({src}; {_set_by(k)})")
    if not show_all and rest:
        say(f"  ... and {rest} more that the knobs above set (--all lists them)")


def _set_by(key: str) -> str:
    """What sets a setting, in words (settings.SETTABLE)."""
    from ..knobs import KNOBS
    return " or ".join("a library rule" if who == "library" else f"the {who} knob" if who in KNOBS
                       else f"set by {who}" for who in SETTABLE[key].split(", "))


def _yours(src: str) -> bool:
    """A value one of the user's own files sets directly: the overlay's advanced: table or
    fourier.toml's [advanced] (one a knob stands for is not)."""
    kind = src.partition(":")[0]
    return kind in ("config", "overlay") and not src.endswith(")")


def _source_words(src: str) -> str:
    """config:fourier.toml -> your fourier.toml; file:mine.yaml -> mine.yaml."""
    kind, _, rest = src.partition(":")
    name, _, extra = rest.partition(" ")
    extra = f" {extra}" if extra else ""
    if kind == "config":
        return f"your {name}{extra}"
    if kind == "file":
        return f"{name}{extra}"
    return src


def _scale_line(r) -> str:
    """Whether the master follows the library's size (packs/scale.py), and what that means."""
    from .. import layers
    from ..packs.curate_config import LIBRARY_PER_MASTER
    k = "curate_config.LIBRARY_SCALE"
    on = r.values[k] if k in r.values else layers.defaults()[k]
    if on:
        return (f"library scale: on (the master follows the library's size and reaches its full "
                f"budgets at {LIBRARY_PER_MASTER} usable samples a file; `fourier doctor` says how "
                f"big it will be)")
    return 'library scale: off (size = "fixed": the full budgets whatever the library\'s size)'


def _explain_knob(name, detail=False) -> None:
    """A Tier 1 knob: what it does, an example line for fourier.toml, and with detail the
    exact rule and the settings behind it."""
    import inspect

    from .. import layers
    from ..knobs import KNOBS, PLAIN_HELP
    plain, example = PLAIN_HELP.get(name, ("", ""))
    console.print(f"[bold]{name}[/bold]  a setting for fourier.toml (`fourier config edit` opens it)")
    if plain:
        _say("  " + plain)
        _say(f"  For example:  {example}")
    if not detail:
        console.print(f"  `fourier config explain {name} --detail`: the exact rule and the advanced "
                      "settings behind it.", style="dim", markup=False, highlight=False, soft_wrap=True)
        return
    _say("  " + " ".join(inspect.getdoc(KNOBS[name]).split()))  # type: ignore[union-attr]
    known = layers.defaults()
    for k, who in sorted(SETTABLE.items()):
        if name in who.split(", "):
            _say(f"  sets {k} (default {_short(known[k], 80)})")


@config_cmd.command("explain", short_help="List the settings, or explain one, or the category folders.")
@click.argument("key", required=False)
@click.option("--detail", is_flag=True, help="For a setting: the exact rule and the advanced settings behind it")
@click.pass_context
def config_explain(ctx, key, detail):
    """With no name: the six settings and the library rules. A knob (size, tempo, ...): what
    it does, and with --detail the values behind it. A library rule: what it does, and with
    --detail its default, its value now and where that's set. `categories`: the knob, then
    every folder the taxonomy makes, with example files."""
    from rich.markup import escape

    from .. import layers
    from ..knobs import KNOBS, PLAIN_HELP
    from ..settings import ConfigError, about
    if key is None:
        say = lambda m: console.print(m, markup=False, highlight=False, soft_wrap=True)   # noqa: E731
        say("The six settings, for fourier.toml or an overlay (`fourier config explain <name>`):")
        for name in KNOBS:
            say(f"  {name}: {PLAIN_HELP[name][0]}")
        rules = sorted(k.split(".", 1)[1] for k in LIBRARY_RULES)
        say("In an overlay's advanced: table, the library rules (your own pack and folder names): "
            + ", ".join(rules) + ". `fourier config explain <rule>` says what one does.")
        return
    if key == "categories":            # the knob, then the folders it acts on
        _explain_knob(key, detail)
        _explain_categories()
        return
    if key in KNOBS:
        _explain_knob(key, detail)
        return
    name = key.rsplit(".", 1)[-1]
    gone = layers.RETIRED.get(name)
    if gone is not None:
        if gone.value is layers.ANY:
            said = (f"{name} no longer does anything: {gone.why}. A config that sets it loads "
                    f"with a warning")
        elif gone.value is layers.NONE:
            said = (f"{name} is retired: builds always use {gone.using()}. A config that sets "
                    f"it stops with an error")
        else:
            said = (f"{name} is retired: builds always use {gone.using()}. A config that sets "
                    f"it to that loads with a warning, and to anything else stops with an error")
        console.print(f"{said}; delete the line.", markup=False, highlight=False)
        return
    try:
        k = layers.qualify(key)
    except ConfigError as e:
        console.print(str(e), style="red", markup=False, highlight=False)
        raise SystemExit(2) from None
    known = layers.defaults()          # (before about() imports the module)
    r = (ctx.obj or {}).get("resolved") or layers.Resolved()
    name = k.split(".", 1)[1]
    console.print(f"[bold]{escape(name)}[/bold]  {escape(_set_by(k))}", highlight=False)
    _say("  " + about(k))
    if not detail:
        console.print(f"  `fourier config explain {name} --detail`: its default, its value now and "
                      "where that's set.", style="dim", markup=False, highlight=False, soft_wrap=True)
        return
    _say(f"  default  {_rule_value(known[k])}")
    if k in r.values:
        _say(f"  now      {_rule_value(r.values[k])}  (set by {_source_words(r.sources[k])})")
    else:
        _say("  now      the default (no file of yours sets it)")


def _rule_value(v) -> str:
    """A setting's whole value as it's written, and what the never-matching regex means."""
    return _plain(v) + ("  (matches nothing)" if getattr(v, "pattern", None) == "(?!)" else "")
