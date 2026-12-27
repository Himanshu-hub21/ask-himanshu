
"""
Step 15H.1C — Application UI consistency audit.

Read-only audit. Does not modify application files
or call external APIs.
"""

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_PAGES = (
    "home.py",
    "professional_portfolio.py",
    "ai_assistant.py",
    "forecasting_studio.py",
    "model_arena.py",
    "time_series_lab.py",
    "knowledge_hub.py",
)

passed = 0
warnings = []


def check(condition, message):

    global passed

    if condition:
        passed += 1
        print(f"PASS: {message}")

    else:
        warnings.append(message)
        print(f"REVIEW: {message}")


print("=" * 65)
print("ASK HIMANSHU — UI CONSISTENCY AUDIT")
print("=" * 65)


# 1. Verify application pages

for filename in EXPECTED_PAGES:

    path = ROOT / "pages" / filename

    check(
        path.is_file(),
        f"Page exists: {filename}",
    )

    if not path.is_file():
        continue

    source = path.read_text(
        encoding="utf-8-sig"
    )

    try:

        ast.parse(source)

        check(
            True,
            f"Valid Python syntax: {filename}",
        )

    except SyntaxError as error:

        check(
            False,
            f"Syntax error: {filename}: {error}",
        )

        continue

    check(
        "page_header(" in source
        or filename == "home.py",
        f"Page header: {filename}",
    )

    check(
        "st.set_page_config(" not in source,
        f"Centralized page configuration: {filename}",
    )


# 2. Verify application entry point

app_path = ROOT / "app.py"

app_source = app_path.read_text(
    encoding="utf-8-sig"
)

check(
    "st.navigation(" in app_source,
    "Centralized navigation available",
)

check(
    "apply_theme(" in app_source,
    "Centralized theme applied",
)

check(
    "initialize_session_state(" in app_source,
    "Session initialization available",
)

check(
    "render_sidebar_brand(" in app_source,
    "Sidebar branding available",
)

check(
    "render_sidebar_footer(" in app_source,
    "Sidebar footer available",
)

check(
    "render_footer(" in app_source,
    "Application footer available",
)

for filename in EXPECTED_PAGES:

    check(
        f"pages/{filename}" in app_source,
        f"Navigation registered: {filename}",
    )


# 3. Verify shared UI modules

required_modules = (
    "theme.py",
    "components.py",
    "session.py",
    "state_sync.py",
    "charts.py",
    "services.py",
    "safe_display.py",
    "dataframe_utils.py",
)

for filename in required_modules:

    check(
        (ROOT / "src" / "ui" / filename).is_file(),
        f"Shared UI module: {filename}",
    )


# 4. Review direct dataframe rendering

print("\n--- Dataframe rendering audit ---")

paths = (
    list((ROOT / "pages").glob("*.py"))
    + list((ROOT / "src" / "ui").glob("*.py"))
)

direct_calls = []

for path in paths:

    if path.name == "safe_display.py":
        continue

    source = path.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(source)

    for node in ast.walk(tree):

        if not isinstance(node, ast.Call):
            continue

        function = node.func

        if (
            isinstance(function, ast.Attribute)
            and isinstance(function.value, ast.Name)
            and function.value.id == "st"
            and function.attr == "dataframe"
        ):

            direct_calls.append(
                (
                    str(path.relative_to(ROOT)),
                    node.lineno,
                )
            )

if direct_calls:

    for filename, line in direct_calls:

        print(
            f"REVIEW: Direct dataframe call "
            f"{filename}:{line}"
        )

    warnings.append(
        f"{len(direct_calls)} direct dataframe calls"
    )

else:

    check(
        True,
        "No direct dataframe calls outside safe_display",
    )


# 5. Verify Time Series Lab navigation

lab_source = (
    ROOT / "pages" / "time_series_lab.py"
).read_text(encoding="utf-8-sig")

lab_views = (
    "Overview",
    "Decomposition",
    "Stationarity",
    "Outliers and rolling statistics",
    "Demand profile",
    "Analytical exports",
)

lab_tree = ast.parse(lab_source)

options = set()
branches = set()

for node in ast.walk(lab_tree):

    if isinstance(node, ast.Call):

        for keyword in node.keywords:

            if (
                keyword.arg == "options"
                and isinstance(
                    keyword.value,
                    (ast.List, ast.Tuple),
                )
            ):

                for item in keyword.value.elts:

                    if isinstance(item, ast.Constant):
                        options.add(item.value)

    if (
        isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and node.left.id == "selected_view"
    ):

        for item in node.comparators:

            if isinstance(item, ast.Constant):
                branches.add(item.value)


for view in lab_views:

    check(
        view in options and view in branches,
        f"Time Series Lab routing: {view}",
    )


# 6. Final summary

print("\n" + "=" * 65)

print(f"PASSED CHECKS: {passed}")
print(f"REVIEW ITEMS: {len(warnings)}")

if warnings:

    print("\nItems requiring review:")

    for item in warnings:
        print(f" - {item}")

else:

    print("ALL UI AUDIT CHECKS PASSED")

print("=" * 65)
