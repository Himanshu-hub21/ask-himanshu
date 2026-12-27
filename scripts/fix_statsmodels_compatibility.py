
"""
Step 15H.1B: Statsmodels ACF compatibility.

Preserves existing ACF return behavior across supported
Statsmodels versions.
"""

import ast
import inspect
import shutil
from pathlib import Path

import torch

from statsmodels.tsa.stattools import acf


ROOT = Path(__file__).resolve().parents[1]

FILES = (
    "src/analytics/seasonality.py",
    "src/ui/time_series_stationarity.py",
    "src/ui/time_series_exports.py",
)


def patch_acf_calls(source):
    tree = ast.parse(source)

    lines = source.splitlines(keepends=True)

    offsets = [0]

    for line in lines:
        offsets.append(offsets[-1] + len(line))

    positions = []

    for node in ast.walk(tree):

        if not isinstance(node, ast.Call):
            continue

        if not isinstance(node.func, ast.Name):
            continue

        if node.func.id != "acf":
            continue

        if any(
            keyword.arg == "result_object"
            for keyword in node.keywords
        ):
            continue

        if any(
            keyword.arg is None
            for keyword in node.keywords
        ):
            raise RuntimeError(
                "ACF call uses dynamic keyword arguments. "
                "Manual review required."
            )

        line = lines[node.lineno - 1]

        # AST column offsets are UTF-8 byte offsets.
        byte_offset = node.col_offset

        character_offset = len(
            line.encode("utf-8")[:byte_offset]
            .decode("utf-8")
        )

        start = (
            offsets[node.lineno - 1]
            + character_offset
        )

        opening = source.find("(", start)

        if opening == -1:
            raise RuntimeError(
                "Unable to locate ACF call."
            )

        # Append the keyword before the closing parenthesis
        # to preserve positional argument ordering.
        end_line = lines[node.end_lineno - 1]

        end_character = len(
            end_line.encode("utf-8")[:node.end_col_offset]
            .decode("utf-8")
        )

        closing = (
            offsets[node.end_lineno - 1]
            + end_character
            - 1
        )

        if source[closing] != ")":
            raise RuntimeError(
                "Unable to locate ACF closing parenthesis."
            )

        argument_text = source[
            opening + 1:closing
        ].rstrip()

        separator = (
            ""
            if not argument_text
            or argument_text.endswith(",")
            else ", "
        )

        positions.append(
            (
                closing,
                separator + "result_object=False",
            )
        )

    for position, insertion in sorted(
        positions,
        reverse=True,
    ):
        source = (
            source[:position]
            + insertion
            + source[position:]
        )

    return source, len(positions)


def main():

    signature = inspect.signature(acf)

    print("Installed ACF signature:")
    print(signature)

    if "result_object" not in signature.parameters:

        print(
            "\nSKIPPED: Installed Statsmodels version "
            "does not expose result_object."
        )

        return

    changes = {}

    for relative_path in FILES:

        path = ROOT / relative_path

        if not path.exists():
            raise FileNotFoundError(path)

        original = path.read_text(
            encoding="utf-8-sig"
        )

        updated, count = patch_acf_calls(original)

        compile(
            updated,
            str(path),
            "exec",
        )

        changes[path] = (updated, count)

    for path, (updated, count) in changes.items():

        if count == 0:

            print(
                f"UNCHANGED: {path.name}"
            )

            continue

        backup = path.with_name(
            path.name + ".before_15H1B.bak"
        )

        if not backup.exists():
            shutil.copy2(path, backup)

        path.write_text(
            updated,
            encoding="utf-8",
        )

        print(
            f"UPDATED: {path.name} "
            f"({count} ACF calls)"
        )

    print("=" * 60)
    print("ACF COMPATIBILITY PATCH COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
