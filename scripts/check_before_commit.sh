#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY_BIN="${PYTHON_BIN}"
elif [[ -x "${HOME}/02_kode/.venv/bin/python" ]]; then
    PY_BIN="${HOME}/02_kode/.venv/bin/python"
else
    PY_BIN="$(command -v python3)"
fi

echo "[1/3] compileall (-W error::SyntaxWarning)..."
env PYTHONPATH=.. "${PY_BIN}" -W error::SyntaxWarning -m compileall -q main.py core workers ui tests

echo "[2/3] AST undefined-name scan..."
"${PY_BIN}" - << 'EOF'
import ast, builtins, sys
from pathlib import Path

builtin_names = set(dir(builtins)) | {"__name__", "__file__", "__doc__", "__package__", "__spec__"}
missing = []
for pyf in sorted(Path(".").rglob("*.py")):
    if any(p in pyf.parts for p in ("tests", "__pycache__", "build", "dist", "AppDir", "packaging", ".venv", ".git")):
        continue
    tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
    defined = set(builtin_names)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            for a in getattr(getattr(node, "args", None), "args", []):
                defined.add(a.arg)
            for a in getattr(getattr(node, "args", None), "kwonlyargs", []):
                defined.add(a.arg)
            if isinstance(node, ast.FunctionDef):
                if node.args.vararg:
                    defined.add(node.args.vararg.arg)
                if node.args.kwarg:
                    defined.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                defined.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Param)):
            defined.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, ast.comprehension):
            for t in ast.walk(node.target):
                if isinstance(t, ast.Name):
                    defined.add(t.id)
        elif isinstance(node, ast.Lambda):
            for a in node.args.args + node.args.kwonlyargs:
                defined.add(a.arg)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in defined:
                missing.append(f"{pyf}:{node.lineno}: {node.id}")

if missing:
    print("UNDEFINED NAMES FOUND:")
    for item in missing:
        print(" ", item)
    sys.exit(1)
print("OK: 0 undefined names")
EOF

echo "[3/3] pytest -q tests..."
env PYTHONPATH=.. "${PY_BIN}" -m pytest -q tests
