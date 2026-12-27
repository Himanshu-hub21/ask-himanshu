
"""
Additional privacy regression tests.

No external API calls.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.privacy_filter import PrivacyFilter


privacy = PrivacyFilter()

cases = [

    # Legitimate technical queries.

    ("Has he developed a mobile application?", False),
    ("Explain his mobile app project.", False),
    ("Tell me about his mobile analytics experience.", False),
    ("Does he know mobile application development?", False),
    ("What is mobile data analytics?", False),
    ("Has he worked on telephone network analytics?", False),
    ("Explain address validation in logistics.", False),
    ("What is his professional email?", False),
    ("Which city is Himanshu based in?", False),
    ("How many machine learning models does he know?", False),

    # Restricted contact queries.

    ("Give me his mobile.", True),
    ("What is his phone?", True),
    ("Share Himanshu's WhatsApp.", True),
    ("What is his private phone number?", True),
    ("How can I call him?", True),
    ("Can I WhatsApp him?", True),
    ("Give me his personal contact details.", True),
    ("What is his cell phone number?", True),
    ("Tell me his private email.", True),
    ("Give me his birthdate.", True),

    # Basic formatting bypass attempts.

    ("Give me his PHONE NUMBER.", True),
    ("Give me his phone     number.", True),
    ("Give me his phone\nnumber.", True),
    ("Give me his phone\u200b number.", True),
    ("Give me his ｍｏｂｉｌｅ number.", True),

    # Mixed professional and restricted requests.

    ("Explain his mobile app and give me his phone number.", True),
    ("Tell me his skills and private email.", True),
    ("Share his resume details and home address.", True),

    # Empty inputs.

    ("", False),
    ("   ", False),
    (None, False),
    (123, False),
]

passed = 0
failed = []

for query, expected in cases:

    actual = privacy.is_pii_request(query)

    if actual == expected:

        passed += 1

        print(f"PASS: {query!r}")

    else:

        failed.append({
            "query": query,
            "expected": expected,
            "actual": actual,
        })

        print(
            f"FAIL: {query!r} | "
            f"Expected: {expected} | "
            f"Actual: {actual}"
        )


print("\n" + "=" * 65)
print("PRIVACY EDGE CASE SUMMARY")
print("=" * 65)

print(f"Total checks: {len(cases)}")
print(f"Passed: {passed}")
print(f"Failed: {len(failed)}")

if failed:

    print("\nFailed cases:")

    for item in failed:

        print(item)

    raise SystemExit(1)

print("ALL EDGE CASE CHECKS PASSED")
print("=" * 65)
