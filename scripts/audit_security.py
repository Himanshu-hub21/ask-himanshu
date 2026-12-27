
"""
Ask Himanshu - Security configuration audit.

Read-only security checks.

Never prints API key values.
Does not call external APIs.
Does not modify application files.
"""

import os
import re
import subprocess
from pathlib import Path

from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[1]

PASSED = 0
REVIEW = []

SECRET_NAMES = (
    "GROQ_API_KEY",
    "PINECONE_API_KEY",
)

SENSITIVE_ENV_NAMES = (
    "GROQ_API_KEY",
    "PINECONE_API_KEY",
    "OPENAI_API_KEY",
    "HF_TOKEN",
    "HUGGINGFACE_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "QDRANT_API_KEY",
)

SECRET_PATTERNS = {
    "Groq API key": re.compile(
        r"gsk_[A-Za-z0-9]{20,}"
    ),
    "Pinecone API key": re.compile(
        r"pcsk_[A-Za-z0-9_-]{20,}"
    ),
    "OpenAI API key": re.compile(
        r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}"
    ),
    "Hugging Face token": re.compile(
        r"hf_[A-Za-z0-9]{20,}"
    ),
    "Private key": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?"
        r"PRIVATE KEY-----"
    ),
}

EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    ".cache",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".ruff_cache",
}

TEXT_EXTENSIONS = {
    ".py",
    ".md",
    ".txt",
    ".toml",
    ".json",
    ".yaml",
    ".yml",
    ".ini",
    ".cfg",
    ".csv",
    ".ps1",
    ".sh",
    ".bak",
}


def check(condition, message):

    global PASSED

    if condition:

        PASSED += 1

        print(f"PASS: {message}")

    else:

        REVIEW.append(message)

        print(f"REVIEW: {message}")


def run_git(*arguments):

    try:

        return subprocess.run(
            ["git", *arguments],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )

    except (
        FileNotFoundError,
        subprocess.TimeoutExpired,
    ):

        return None


def iter_project_files():

    for directory, folders, files in os.walk(ROOT):

        folders[:] = [
            folder
            for folder in folders
            if folder not in EXCLUDED_DIRECTORIES
        ]

        for filename in files:

            path = Path(directory) / filename

            if path.is_symlink():
                continue

            yield path


print("=" * 65)
print("ASK HIMANSHU - SECURITY AUDIT")
print("=" * 65)


# ==========================================================
# 1. Environment configuration
# ==========================================================

print("\n--- Environment configuration ---")

env_path = ROOT / ".env"

check(
    env_path.is_file(),
    "Local environment file exists",
)

env = (
    dotenv_values(env_path)
    if env_path.is_file()
    else {}
)

secret_values = {}

for name in SENSITIVE_ENV_NAMES:

    value = os.getenv(name) or env.get(name)

    if value and len(value.strip()) >= 12:

        secret_values[name] = value.strip()


for name in SECRET_NAMES:

    value = os.getenv(name) or env.get(name)

    configured = bool(
        value
        and len(value.strip()) >= 12
        and not value.lower().startswith(
            ("your_", "replace_", "example")
        )
    )

    check(
        configured,
        f"{name} configured",
    )


# ==========================================================
# 2. Git ignore configuration
# ==========================================================

print("\n--- Git configuration ---")

gitignore_path = ROOT / ".gitignore"

check(
    gitignore_path.is_file(),
    ".gitignore exists",
)

git_status = run_git(
    "rev-parse",
    "--is-inside-work-tree",
)

is_git_repository = bool(
    git_status
    and git_status.returncode == 0
    and git_status.stdout.strip() == "true"
)

if is_git_repository:

    protected_paths = (
        ".env",
        ".streamlit/secrets.toml",
        ".venv/example.txt",
        ".cache/example.txt",
        "data/processed/chunks_embedded.json",
        "data/raw/example.pdf",
        "src/example.py.before_security.bak",
    )

    for relative_path in protected_paths:

        result = run_git(
            "check-ignore",
            "--no-index",
            relative_path,
        )

        check(
            result is not None
            and result.returncode == 0,
            f"Git ignore protection: {relative_path}",
        )

    tracked = run_git(
        "ls-files",
        "-z",
    )

    if tracked is not None and tracked.returncode == 0:

        tracked_files = tracked.stdout.split("\0")

        sensitive_tracked = []

        for filename in tracked_files:

            if not filename:
                continue

            path = Path(filename)

            if (
                path.name == ".env"
                or (
                    path.name.startswith(".env.")
                    and path.name not in {
                        ".env.example",
                        ".env.template",
                    }
                )
                or filename == ".streamlit/secrets.toml"
                or filename.startswith("data/raw/")
                or filename.startswith("data/processed/")
                or filename.startswith(".cache/")
                or filename.startswith(".venv/")
                or filename.endswith(".bak")
            ):

                sensitive_tracked.append(filename)

        check(
            not sensitive_tracked,
            "No restricted files tracked by Git",
        )

        for filename in sensitive_tracked:

            print(
                f"  Restricted tracked file: {filename}"
            )

else:

    print(
        "SKIP: Git repository not initialized "
        "or Git unavailable."
    )


# ==========================================================
# 3. Hardcoded secret scanning
# ==========================================================

print("\n--- Hardcoded secret scan ---")

findings = []

scanned_files = 0

skipped_large_files = 0

unreadable_files = 0

for path in iter_project_files():

    relative_path = path.relative_to(ROOT)

    if path == env_path:
        continue

    if relative_path.as_posix() == (
        ".streamlit/secrets.toml"
    ):
        continue

    if path.suffix.lower() not in TEXT_EXTENSIONS:
        continue

    try:

        if path.stat().st_size > 20 * 1024**2:

            skipped_large_files += 1

            continue

        content = path.read_text(
            encoding="utf-8-sig",
            errors="replace",
        )

    except OSError:

        unreadable_files += 1

        continue

    scanned_files += 1

    for line_number, line in enumerate(
        content.splitlines(),
        start=1,
    ):

        matched_types = set()

        for secret_name, secret_value in (
            secret_values.items()
        ):

            if secret_value in line:

                matched_types.add(
                    f"Configured secret: {secret_name}"
                )

        for label, pattern in SECRET_PATTERNS.items():

            if pattern.search(line):

                matched_types.add(label)

        for label in matched_types:

            findings.append({
                "file": str(relative_path),
                "line": line_number,
                "type": label,
            })


check(
    not findings,
    "No potential hardcoded secrets detected",
)

for finding in findings:

    print(
        f"  {finding['file']}:"
        f"{finding['line']} - "
        f"{finding['type']}"
    )

print(f"Files scanned: {scanned_files}")

print(
    f"Large files skipped: {skipped_large_files}"
)

print(
    f"Unreadable files: {unreadable_files}"
)


# ==========================================================
# 4. Required security modules
# ==========================================================

print("\n--- Security components ---")

required_files = (
    "src/privacy_filter.py",
    "src/rag_pipeline.py",
    "src/vector_store.py",
    "src/forecasting/validation.py",
    "src/forecasting/preprocessing.py",
    "src/forecasting/results.py",
    "src/ui/state_sync.py",
    "src/ui/memory_manager.py",
    "src/ui/forecast_execution.py",
    "src/ui/forecast_exports.py",
    "src/ui/time_series_exports.py",
)

for filename in required_files:

    check(
        (ROOT / filename).is_file(),
        f"Security component exists: {filename}",
    )


# ==========================================================
# 5. RAG configuration
# ==========================================================

print("\n--- RAG configuration ---")


def get_numeric_setting(name):

    value = os.getenv(name) or env.get(name)

    try:

        return float(value)

    except (TypeError, ValueError):

        return None


top_k = get_numeric_setting("RAG_TOP_K")

minimum_similarity = get_numeric_setting(
    "RAG_MIN_SIMILARITY"
)

context_tokens = get_numeric_setting(
    "RAG_MAX_CONTEXT_TOKENS"
)

query_chars = get_numeric_setting(
    "RAG_MAX_QUERY_CHARS"
)

llm_tokens = get_numeric_setting(
    "LLM_MAX_TOKENS"
)

check(
    top_k is not None
    and 1 <= top_k <= 10,
    "RAG retrieval count bounded",
)

check(
    minimum_similarity is not None
    and 0 < minimum_similarity <= 1,
    "RAG relevance threshold configured",
)

check(
    context_tokens is not None
    and 1 <= context_tokens <= 3000,
    "RAG context size bounded",
)

check(
    query_chars is not None
    and 1 <= query_chars <= 2000,
    "Maximum query length bounded",
)

check(
    llm_tokens is not None
    and 1 <= llm_tokens <= 2048,
    "LLM response token limit bounded",
)


# ==========================================================
# 6. Final summary
# ==========================================================

print("\n" + "=" * 65)
print("SECURITY AUDIT SUMMARY")
print("=" * 65)

print(f"Passed checks: {PASSED}")

print(f"Review items: {len(REVIEW)}")

print(f"Potential secret findings: {len(findings)}")

if REVIEW:

    print("\nItems requiring review:")

    for item in REVIEW:

        print(f" - {item}")

else:

    print(
        "All executed configuration checks passed."
    )

print(
    "\nThis audit is not a penetration test."
)

print(
    "Git history, binary documents and runtime "
    "security require separate verification."
)

print("=" * 65)

if REVIEW:

    raise SystemExit(1)
