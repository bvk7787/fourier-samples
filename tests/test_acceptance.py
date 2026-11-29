"""docs/acceptance.md and the tests agree: every line has a check, every check names a line.

A test proves a line by carrying its ID, `@pytest.mark.acceptance("A4")`; `pytest -m
acceptance` runs them all. A line checked by CI names its step, `CI: <job> / <step name>`, in any workflow.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
ROW = re.compile(r"^\| (A\d+) \| (.+?) \| (.+?) \|$")


def lines(root: Path = ROOT) -> dict[str, str]:
    """{ID: how it's checked} from the table in docs/acceptance.md."""
    text = (root / "docs" / "acceptance.md").read_text(encoding="utf-8")
    return {m.group(1): m.group(3).strip() for ln in text.splitlines() if (m := ROW.match(ln))}


def _mark(node: ast.expr, name: str) -> ast.Call | ast.Attribute | None:
    """The pytest.mark.<name> in a decorator or pytestmark item, called or not."""
    target = node.func if isinstance(node, ast.Call) else node
    if (isinstance(target, ast.Attribute) and target.attr == name
            and isinstance(target.value, ast.Attribute) and target.value.attr == "mark"):
        return node  # type: ignore[return-value]
    return None


def claims(root: Path = ROOT) -> tuple[dict[str, list[str]], list[str]]:
    """({ID: [test, ...]}, problems) from the acceptance marks in tests/."""
    found: dict[str, list[str]] = {}
    problems: list[str] = []
    for path in sorted((root / "tests").rglob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(root).as_posix()
        seen = 0

        def ids(items: list[ast.expr]) -> tuple[list[str], bool]:
            nonlocal seen
            out, xfail = [], False
            for d in items:
                if (m := _mark(d, "acceptance")) is not None:
                    seen += 1
                    args = m.args if isinstance(m, ast.Call) else []
                    out += [a.value for a in args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                    if not args or len(out) < len(args):
                        problems.append(f"{rel}:{d.lineno}: an acceptance mark names its IDs as strings")
                xfail = xfail or _mark(d, "xfail") is not None
            return out, xfail

        module: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark"
                                                    for t in node.targets):
                v = node.value
                module = ids(list(v.elts) if isinstance(v, (ast.List, ast.Tuple)) else [v])[0]
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                own, xfail = ids(node.decorator_list)
                for i in module + own:
                    found.setdefault(i, []).append(f"{rel}::{node.name}")
                if xfail and (module or own):
                    problems.append(f"{rel}::{node.name}: an acceptance test can't be an xfail")
        marks = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "acceptance"
                    and isinstance(n.value, ast.Attribute) and n.value.attr == "mark")
        if marks > seen:
            problems.append(f"{rel}: an acceptance mark outside a test's decorators or pytestmark")
    return found, problems


def ci_steps(root: Path = ROOT) -> set[str]:
    """'<job> / <step name>' for every named step in the workflows."""
    out = set()
    for wf in sorted((root / ".github" / "workflows").glob("*.yml")):
        for job_id, job in (yaml.safe_load(wf.read_text(encoding="utf-8")).get("jobs") or {}).items():
            name = str(job.get("name", job_id))
            names = {job_id} if "${{" in name else {job_id, name.split(" (")[0]}
            out |= {f"{n} / {s['name']}" for s in job.get("steps") or [] if "name" in s for n in names}
    return out


def problems(root: Path = ROOT) -> list[str]:
    want = lines(root)
    found, out = claims(root)
    steps = ci_steps(root)
    for i, how in want.items():
        if how.startswith("CI: "):
            if how[4:] not in steps:
                out.append(f"docs/acceptance.md {i}: no workflow has a step `{how[4:]}`")
        elif not found.get(i):
            out.append(f"docs/acceptance.md {i} has no test: mark one @pytest.mark.acceptance({i!r})")
    out += [f"{t} names {i}, which docs/acceptance.md doesn't have" for i, ts in found.items()
            if i not in want for t in ts]
    return out


def test_every_line_is_checked_and_every_mark_is_a_line() -> None:
    found = problems()
    assert not found, "\n".join(found)


def test_the_check_finds_each_mistake(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "acceptance.md").write_text(
        "| ID | x | y |\n|----|---|---|\n| A1 | one | tests |\n| A2 | two | tests |\n"
        "| A3 | three | CI: gate / Nope |\n")
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text(
        "jobs:\n  gate:\n    steps:\n      - name: Lint\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text(
        "import pytest\n"
        "@pytest.mark.acceptance('A1', 'A9')\n"
        "def test_a(): pass\n"
        "@pytest.mark.acceptance('A2')\n"
        "@pytest.mark.xfail\n"
        "def test_b(): pass\n"
        "M = pytest.mark.acceptance('A2')\n")
    got = "\n".join(problems(tmp_path))
    for e in ("names A9", "test_b: an acceptance test can't be an xfail",
              "an acceptance mark outside", "A3: no workflow has a step `gate / Nope`"):
        assert e in got, (e, got)
    assert "A1 has no test" not in got and "A2 has no test" not in got
