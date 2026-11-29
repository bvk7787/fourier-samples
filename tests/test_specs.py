"""Every acceptance scenario in specs/ is checked, and every test that claims one names a real one.

specs/README.md says how scenarios are checked. Run `python tests/test_specs.py --report` for
the table of scenarios, how each is checked and by which tests.
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

SCENARIO = re.compile(r"^#### ([A-Z]+)-(\d+)\.(\d+) (\S.*)$")
NEAR_SCENARIO = re.compile(r"^#{1,6}\s*[A-Z]+-\d+\.\d+")
CHECK = re.compile(r"^Check: (ci|manual|gap|untested) (\S.*)$")
KEY_LINE = re.compile(r"^Key: `([A-Z]+)`")
REQ = re.compile(r"^- \*\*([A-Z]+-(?:FR|SC)-\d\d)\*\*(.*)$")
REF = re.compile(r"\b([A-Z]+-\d+\.\d+)\b")
TASK_ID = re.compile(r"\*\*(T\d\d)\*\*")


@dataclass
class Scenario:
    id: str
    title: str
    spec: str
    line: int
    check: str = "test"  # test | ci | manual | gap | untested
    detail: str = ""


@dataclass
class Claim:
    test: str  # path::name
    ids: tuple[str, ...]
    xfail: bool  # any xfail mark
    xfail_strict: bool  # xfail(strict=True) with no condition


@dataclass
class Specs:
    scenarios: dict[str, Scenario] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    refs: list[tuple[str, str]] = field(default_factory=list)  # (where, scenario id)


def read_specs(root: Path = ROOT) -> Specs:
    out = Specs()
    for path in sorted((root / "specs").glob("[0-9][0-9][0-9]-*/spec.md")):
        rel = path.relative_to(root).as_posix()
        lines = path.read_text(encoding="utf-8").splitlines()
        key = next((m.group(1) for ln in lines if (m := KEY_LINE.match(ln))), None)
        if key is None:
            out.problems.append(f"{rel}: no `Key: \\`KEY\\`` line")
        fenced = 0                                  # the line a code fence opened on
        req = None                                  # the requirement a wrapped line belongs to
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith(("```", "~~~")):
                fenced = 0 if fenced else i + 1
                continue
            if fenced:
                continue
            if not ln.startswith("  "):
                req = None
            if NEAR_SCENARIO.match(ln) and not SCENARIO.match(ln):
                out.problems.append(f"{rel}:{i + 1}: a scenario heading is `#### KEY-n.m Title`: {ln!r}")
            if m := SCENARIO.match(ln):
                sid = f"{m.group(1)}-{m.group(2)}.{m.group(3)}"
                if key and m.group(1) != key:
                    out.problems.append(f"{rel}:{i + 1}: {sid} doesn't use the spec's key {key}")
                if sid in out.scenarios:
                    out.problems.append(f"{rel}:{i + 1}: {sid} is used twice")
                sc = Scenario(sid, m.group(4), rel, i + 1)
                nxt = next((x for x in lines[i + 1:] if x.strip()), "")
                if c := CHECK.match(nxt):
                    sc.check, sc.detail = c.group(1), c.group(2)
                elif nxt.startswith("Check:"):
                    out.problems.append(f"{rel}:{i + 2}: {sid}: a Check line is `Check: ci|manual|gap|untested ...`")
                out.scenarios[sid] = sc
            elif m := REQ.match(ln):
                req = m.group(1)
                for ref in REF.findall(m.group(2)):
                    out.refs.append((f"{rel}:{i + 1} {req}", ref))
            elif req:
                for ref in REF.findall(ln):
                    out.refs.append((f"{rel}:{i + 1} {req}", ref))
        if fenced:
            out.problems.append(f"{rel}:{fenced}: a code fence opened here is never closed")
    return out


def _mark_name(node: ast.expr) -> tuple[str | None, ast.Call | None, ast.Attribute | None]:
    """'spec' for pytest.mark.spec(...), 'xfail' for pytest.mark.xfail or pytest.mark.xfail(...)."""
    call = node if isinstance(node, ast.Call) else None
    target = call.func if call else node
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Attribute):
        if target.value.attr == "mark":
            return target.attr, call, target
    return None, call, None


def _strict(call: ast.Call | None) -> bool:
    """xfail(strict=True) with no condition, and run: a gap's mark."""
    if call is None or call.args or any(k.arg in ("condition", "run") for k in call.keywords):
        return False
    return any(k.arg == "strict" and isinstance(k.value, ast.Constant) and k.value.value is True
               for k in call.keywords)


@dataclass
class Marks:
    ids: list[str] = field(default_factory=list)
    xfail: bool = False
    strict: bool = False

    def plus(self, other: "Marks") -> "Marks":
        return Marks(self.ids + other.ids, self.xfail or other.xfail, self.strict or other.strict)


def _marks(decorators: list[ast.expr], read: set[int], bad: list[str]) -> Marks:
    """The spec IDs and xfail on these decorators; each spec mark read goes into `read`."""
    out = Marks()
    for d in decorators:
        name, call, attr = _mark_name(d)
        if name == "spec" and attr is not None:
            read.add(id(attr))
            args = call.args if call else []
            if not args or not all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in args):
                bad.append(f"line {d.lineno}: a spec mark names its scenarios as strings")
            out.ids += [a.value for a in args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        elif name == "xfail":
            out.xfail = True
            out.strict = out.strict or _strict(call)
    return out


def _pytestmark(body: list[ast.stmt], read: set[int], bad: list[str]) -> Marks:
    for node in body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark"
                                                for t in node.targets):
            items = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
            return _marks(list(items), read, bad)
    return Marks()


def _unread_spec_marks(tree: ast.Module, read: set[int]) -> list[int]:
    """Lines of spec marks the walk didn't read (an alias, a variable, pytest.param, ...)."""
    marks = {"mark"} | {a.asname or a.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                        and node.module == "pytest" for a in node.names if a.name == "mark"}
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "spec" and id(node) not in read:
            v = node.value
            if (isinstance(v, ast.Attribute) and v.attr == "mark") or (isinstance(v, ast.Name) and v.id in marks):
                out.append(node.lineno)
    return out


def read_claims(root: Path = ROOT, problems: list[str] | None = None) -> list[Claim]:
    claims: list[Claim] = []
    for path in sorted((root / "tests").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(root).as_posix()
        read: set[int] = set()
        bad: list[str] = []

        def visit(body: list[ast.stmt], marks: Marks, prefix: str) -> None:
            for node in body:
                if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                    inner = marks.plus(_marks(node.decorator_list, read, bad))
                    visit(node.body, inner.plus(_pytestmark(node.body, read, bad)), f"{prefix}{node.name}::")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                    m = marks.plus(_marks(node.decorator_list, read, bad))
                    if m.ids:
                        claims.append(Claim(f"{rel}::{prefix}{node.name}", tuple(m.ids), m.xfail, m.strict))

        visit(tree.body, _pytestmark(tree.body, read, bad), "")
        if problems is not None:
            problems += [f"{rel}: {b}" for b in bad]
            problems += [f"{rel}:{ln}: a spec mark this check can't read: write it "
                         f"`@pytest.mark.spec(\"KEY-n.m\")` on a test, a Test class or `pytestmark`"
                         for ln in _unread_spec_marks(tree, read)]
    return claims


def ci_steps(root: Path = ROOT) -> set[str]:
    """'<job id or name> / <step name>' for every named step in ci.yml."""
    ci = root / ".github" / "workflows" / "ci.yml"
    if not ci.exists():
        return set()
    doc = yaml.safe_load(ci.read_text(encoding="utf-8"))
    out: set[str] = set()
    for job_id, job in (doc.get("jobs") or {}).items():
        name = str(job.get("name", job_id))
        names = {job_id} if "${{" in name else {job_id, name.split(" (")[0]}
        if "${{" in name:                    # a name from the matrix: each part is a check of its own
            include = ((job.get("strategy") or {}).get("matrix") or {}).get("include") or []
            names |= {str(row["part"]) for row in include if "part" in row}
        for step in job.get("steps") or []:
            if "name" in step:
                out |= {f"{n} / {step['name']}" for n in names}
    return out


def task_ids(root: Path = ROOT) -> set[str]:
    tasks = root / "specs" / "readiness" / "tasks.md"
    if not tasks.exists():
        return set()
    return set(TASK_ID.findall(tasks.read_text(encoding="utf-8")))


def problems(root: Path = ROOT) -> list[str]:
    specs = read_specs(root)
    out = list(specs.problems)
    claims = read_claims(root, out)
    covered: dict[str, list[Claim]] = {}
    for c in claims:
        for sid in c.ids:
            if sid not in specs.scenarios:
                out.append(f"{c.test} names {sid}, which no spec has")
            covered.setdefault(sid, []).append(c)
    for where, sid in specs.refs:
        if sid not in specs.scenarios:
            out.append(f"{where} refers to {sid}, which no spec has")
    steps = ci_steps(root)
    tasks = task_ids(root)
    for sid, sc in specs.scenarios.items():
        tests = covered.get(sid, [])
        where = f"{sc.spec}:{sc.line} {sid}"
        if sc.check == "test" and not tests:
            out.append(f"{where} has no test (mark one @pytest.mark.spec({sid!r}) or add a Check line)")
        if sc.check == "ci" and sc.detail not in steps:
            out.append(f"{where}: ci.yml has no step `{sc.detail}` (`<job> / <step name>`)")
        if sc.check in ("gap", "untested"):
            named = TASK_ID.findall(f"**{sc.detail.split()[0]}**")
            if not named or named[0] not in tasks:
                out.append(f"{where}: `{sc.check}` names a task in readiness/tasks.md "
                           f"(`Check: {sc.check} T07 ...`)")
        if sc.check == "untested" and tests:
            out.append(f"{where} has tests now: take its `Check: untested` line off")
        for c in tests:
            if sc.check == "gap" and not c.xfail_strict:
                out.append(f"{c.test}: {sid} is a gap, so its test is xfail(strict=True) until it passes")
            if sc.check != "gap" and c.xfail:
                out.append(f"{c.test}: {sid} isn't a gap, so its test can't be an xfail: an expected "
                           f"failure proves nothing")
    return out


def test_every_scenario_is_checked_and_every_claim_is_real() -> None:
    found = problems()
    assert not found, "\n".join(found)


SCRATCH_SPEC = """# 001 Scratch

Key: `A`

#### A-1.1 A test proves it

#### A-1.2 A test that names two

#### A-1.3 Nothing proves it

#### A-1.4 A gap

Check: gap T01

#### A-1.5 Untested, but a test came along

Check: untested T01

#### A-1.6 Covered by a plain xfail

#### A-1.7: a heading the check can't read

```
#### A-9.9 An example in a code fence
```

- **A-FR-01** A requirement that wraps onto a second
  line naming A-1.1 and A-8.8.
"""

SCRATCH_MODULE = """import pytest
pytestmark = [pytest.mark.slow, pytest.mark.spec("A-1.1")]

def test_one(): pass
"""

SCRATCH_TEST = """import pytest
from pytest import mark

@pytest.mark.spec("A-1.2", "A-1.9")
def test_two(): pass

@pytest.mark.spec("A-1.4")
@pytest.mark.xfail(reason="not yet")
def test_gap_not_strict(): pass

@pytest.mark.spec("A-1.5")
def test_late(): pass

@pytest.mark.spec("A-1.6")
@pytest.mark.xfail
def test_plain_xfail(): pass

@mark.spec("A-1.1")
def test_aliased(): pass

from pytest import mark as m

@m.spec("A-1.1")
def test_aliased_again(): pass

class Helper:
    @pytest.mark.spec("A-1.3")
    def test_never_collected(self): pass
"""


def test_the_check_finds_each_mistake(tmp_path: Path) -> None:
    """A scratch repository with one of each mistake: each is reported, and nothing else."""
    (tmp_path / "specs" / "001-scratch").mkdir(parents=True)
    (tmp_path / "specs" / "001-scratch" / "spec.md").write_text(SCRATCH_SPEC)
    (tmp_path / "specs" / "002-open").mkdir()
    (tmp_path / "specs" / "002-open" / "spec.md").write_text("Key: `B`\n\n~~~\n#### B-1.1 Lost\n")
    (tmp_path / "specs" / "readiness").mkdir()
    (tmp_path / "specs" / "readiness" / "tasks.md").write_text("- [ ] **T01** one\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_scratch.py").write_text(SCRATCH_TEST)
    (tmp_path / "tests" / "test_module.py").write_text(SCRATCH_MODULE)
    found = "\n".join(problems(tmp_path))
    expected = [
        "names A-1.9, which no spec has",                    # a claim on a scenario no spec has
        "A-1.3 has no test",                                 # only a class pytest won't collect claims it
        "test_gap_not_strict: A-1.4 is a gap, so its test is xfail(strict=True)",
        "A-1.5 has tests now",
        "test_plain_xfail: A-1.6 isn't a gap",
        "a scenario heading is `#### KEY-n.m Title`",        # A-1.7:
        "A-FR-01 refers to A-8.8",                           # on the requirement's second line
        "test_scratch.py:18: a spec mark this check can't read",   # @mark.spec, imported from pytest
        "test_scratch.py:23: a spec mark this check can't read",   # `from pytest import mark as m`
        "test_scratch.py:27: a spec mark this check can't read",   # in a class pytest won't collect
        "002-open/spec.md:3: a code fence opened here is never closed",
    ]
    for e in expected:
        assert e in found, f"{e!r} not in:\n{found}"
    assert found.count("\n") + 1 == len(expected), found
    assert "A-9.9" not in found and "A-1.2 has no test" not in found


def report() -> str:
    specs = read_specs()
    claims = read_claims()
    by_id: dict[str, list[str]] = {}
    for c in claims:
        for sid in c.ids:
            by_id.setdefault(sid, []).append(c.test.split("::", 1)[1] if "::" in c.test else c.test)
    rows = ["| Scenario | Check | Tests |", "|---|---|---|"]
    counts: dict[str, int] = {}
    for sid, sc in specs.scenarios.items():
        counts[sc.check] = counts.get(sc.check, 0) + 1
        how = sc.check if sc.check == "test" else f"{sc.check}: {sc.detail}"
        tests = ", ".join(by_id.get(sid, [])) or "-"
        rows.append(f"| {sid} {sc.title} | {how} | {tests} |")
    total = sum(counts.values())
    head = f"{total} scenarios: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
    return head + "\n\n" + "\n".join(rows)


if __name__ == "__main__":
    if "--report" in sys.argv:
        print(report())
        found = problems()
        if found:
            print("\nProblems:\n" + "\n".join(found))
            sys.exit(1)
    else:
        print(__doc__)
