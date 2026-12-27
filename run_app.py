
"""
Windows-compatible launcher for Ask Himanshu.

Usage:
    uv run python run_app.py

PyTorch must be initialized before Streamlit,
NumPy and Pandas to avoid Windows DLL errors.
"""

import torch

import os
import sys
from pathlib import Path

from streamlit.web import cli as stcli


PROJECT_ROOT = Path(__file__).resolve().parent

APP_PATH = PROJECT_ROOT / "app.py"


def main() -> None:
    """Initialize and launch the Streamlit application."""

    if not APP_PATH.is_file():

        raise FileNotFoundError(
            f"Application entry point not found: {APP_PATH}"
        )

    os.chdir(PROJECT_ROOT)

    print("=" * 65)
    print("ASK HIMANSHU")
    print("Interactive Data Science Portfolio")
    print("=" * 65)

    print(f"Python version : {sys.version.split()[0]}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Project root   : {PROJECT_ROOT}")
    print("Device         : CPU")
    print("Application    : http://127.0.0.1:8501")

    print("=" * 65)

    additional_arguments = sys.argv[1:]

    sys.argv = [
        "streamlit",
        "run",
        str(APP_PATH),
        *additional_arguments,
    ]

    raise SystemExit(stcli.main())


if __name__ == "__main__":
    main()
