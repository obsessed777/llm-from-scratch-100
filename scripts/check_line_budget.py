"""Check that every module in modules/ stays within the ~100 SLOC budget.

Counts logical source lines of code (SLOC), excluding blank lines, comments,
docstrings, and the `if __name__ == "__main__":` demo block.
"""

from __future__ import annotations

import ast
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES_DIR = ROOT / "modules"
DEFAULT_MAX_SLOC = 120


def count_module_sloc(path: Path) -> int:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Find lines belonging to docstrings or the `__main__` demo block
    excluded_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc = node.body[0]
                excluded_lines.update(range(doc.lineno, (doc.end_lineno or doc.lineno) + 1))
        if isinstance(node, ast.If):
            test = node.test
            if (
                isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Name)
                and test.left.id == "__name__"
            ):
                excluded_lines.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))

    code_lines: set[int] = set()
    with path.open("rb") as f:
        for tok in tokenize.tokenize(f.readline):
            if tok.type in (
                tokenize.ENCODING,
                tokenize.ENDMARKER,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.COMMENT,
            ):
                continue
            if tok.start[0] not in excluded_lines:
                code_lines.add(tok.start[0])
    return len(code_lines)


def main() -> int:
    files = sorted(MODULES_DIR.glob("[0-9][0-9]_*.py"))
    if not files:
        print("No modules found.")
        return 1

    failed = False
    print(f"{'Module':<26} {'SLOC':>6}  {'Limit':>6}  Status")
    print("-" * 52)
    for f in files:
        sloc = count_module_sloc(f)
        ok = sloc <= DEFAULT_MAX_SLOC
        status = "OK" if ok else "OVER BUDGET"
        if not ok:
            failed = True
        print(f"{f.name:<26} {sloc:>6}  {DEFAULT_MAX_SLOC:>6}  {status}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
