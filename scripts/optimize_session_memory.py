
"""
Integrate session memory cleanup into
Time Series Lab dataset lifecycle.

Creates a backup before modifying source code.
Safe to execute repeatedly.
"""

import ast
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

PATH = ROOT / "src" / "ui" / "time_series_data.py"

BACKUP = PATH.with_suffix(
    ".py.before_15H2C.bak"
)

source = PATH.read_text(
    encoding="utf-8-sig"
)

MARKER = "# MEMORY_OPTIMIZATION_15H2C"

if MARKER in source:

    print(
        "Memory optimization already applied."
    )

    raise SystemExit(0)


tree = ast.parse(source)

lines = source.splitlines(
    keepends=True
)

targets = {
    "store_lab_dataset",
    "clear_lab_dataset",
}

functions = {
    node.name: node
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in targets
}

if set(functions) != targets:

    raise RuntimeError(
        "Expected dataset lifecycle functions "
        "were not found. No files modified."
    )


for name, node in sorted(
    functions.items(),
    key=lambda item: item[1].lineno,
    reverse=True,
):

    first_statement = node.body[0]

    # Preserve function docstrings.
    if (
        isinstance(first_statement, ast.Expr)
        and isinstance(
            first_statement.value,
            ast.Constant,
        )
        and isinstance(
            first_statement.value.value,
            str,
        )
    ):

        insert_at = first_statement.end_lineno

    else:

        insert_at = first_statement.lineno - 1

    cleanup_code = (
        "\n"
        f"    {MARKER}\n"
        "    from src.ui.memory_manager import (\n"
        "        clear_lab_analysis_cache,\n"
        "    )\n"
        "\n"
        "    clear_lab_analysis_cache()\n"
        "\n"
    )

    lines.insert(
        insert_at,
        cleanup_code,
    )

    print(
        f"Prepared optimization: {name}"
    )


updated_source = "".join(lines)

# Verify syntax before modifying source.
compile(
    updated_source,
    str(PATH),
    "exec",
)

if not BACKUP.exists():

    shutil.copy2(
        PATH,
        BACKUP,
    )

PATH.write_text(
    updated_source,
    encoding="utf-8",
)

print("=" * 65)
print("SESSION MEMORY OPTIMIZATION APPLIED")
print("=" * 65)

print(f"Updated: {PATH}")
print(f"Backup: {BACKUP}")
