
"""
Apply Step 15H.1A session synchronization fixes.

Run from the project root.
"""

import ast
import re
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

changes = {}


def read_file(relative_path):
    path = ROOT / relative_path
    return path.read_text(encoding="utf-8-sig")


def replace_function(source, name, replacement):
    tree = ast.parse(source)

    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == name
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one function: {name}"
        )

    node = matches[0]

    lines = source.splitlines(keepends=True)

    return (
        "".join(lines[:node.lineno - 1])
        + replacement.strip()
        + "\n"
        + "".join(lines[node.end_lineno:])
    )


# ==========================================================
# 1. Shared session getters
# ==========================================================

relative_path = "src/ui/session.py"

source = read_file(relative_path)

source = replace_function(
    source,
    "get_forecast_dataset",
    '''
def get_forecast_dataset() -> Any:
    """Return the authoritative forecasting dataset."""

    from src.ui.state_sync import get_active_dataset

    initialize_session_state()

    return get_active_dataset()
''',
)

source = replace_function(
    source,
    "get_forecast_result",
    '''
def get_forecast_result() -> Any:
    """Return only a valid current forecasting result."""

    from src.ui.state_sync import get_current_shared_result

    initialize_session_state()

    return get_current_shared_result()
''',
)

changes[relative_path] = source


# ==========================================================
# 2. Forecasting Studio invalidation
# ==========================================================

relative_path = "pages/forecasting_studio.py"

source = read_file(relative_path)

source = replace_function(
    source,
    "invalidate_forecast",
    '''
def invalidate_forecast() -> None:
    """Invalidate all results associated with the old dataset."""

    from src.ui.state_sync import invalidate_dataset_results

    invalidate_dataset_results()
''',
)

changes[relative_path] = source


# ==========================================================
# 3. Dirty sample dataset filename
# ==========================================================

relative_path = "src/ui/services.py"

source = read_file(relative_path)

old_name = "dirty_monthly_demand.csv"
new_name = "data_quality_challenges.csv"

if old_name in source:
    source = source.replace(old_name, new_name)

elif new_name not in source:
    raise RuntimeError(
        "Sample dataset mapping could not be identified."
    )

changes[relative_path] = source


# ==========================================================
# Validate all modifications before writing
# ==========================================================

for relative_path, source in changes.items():

    ast.parse(source)

    compile(
        source,
        relative_path,
        "exec",
    )

    print(f"PASS: Syntax validated: {relative_path}")


# ==========================================================
# Back up and apply
# ==========================================================

for relative_path, source in changes.items():

    path = ROOT / relative_path

    backup = path.with_name(
        path.name + ".before_15H1A.bak"
    )

    if not backup.exists():
        shutil.copy2(path, backup)

    path.write_text(
        source,
        encoding="utf-8",
    )

    print(f"UPDATED: {relative_path}")


print("=" * 60)
print("STEP 15H.1A PATCH COMPLETED")
print("=" * 60)
