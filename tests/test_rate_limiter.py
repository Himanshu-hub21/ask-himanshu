
"""
Rate limiter tests.

Uses a simulated clock.

No waiting, model loading or external API calls.
"""

import sys

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.security.rate_limiter import (
    RateLimitRule,
    SlidingWindowRateLimiter,
)


passed = 0


def check(condition, message):

    global passed

    assert condition, message

    passed += 1

    print("PASS:", message)


class FakeClock:

    def __init__(self):

        self.now = 0.0

    def __call__(self):

        return self.now

    def advance(self, seconds):

        self.now += seconds


# 1. Session limits

clock = FakeClock()

limiter = SlidingWindowRateLimiter(
    clock=clock,
)

for i in range(5):

    check(
        limiter.check_and_consume("A").allowed,
        f"Session request {i + 1} allowed",
    )

decision = limiter.check_and_consume("A")

check(
    not decision.allowed,
    "Sixth session request blocked",
)

check(
    decision.retry_after_seconds == 60,
    "Correct retry duration",
)

check(
    decision.reason == "session_minute",
    "Correct rejection reason",
)

check(
    limiter.check_and_consume("B").allowed,
    "Independent session allowed",
)


# 2. Sliding window expiration

clock.advance(59)

decision = limiter.check_and_consume("A")

check(
    not decision.allowed,
    "Request blocked before expiration",
)

check(
    decision.retry_after_seconds == 1,
    "Retry duration decreases",
)

clock.advance(1)

check(
    limiter.check_and_consume("A").allowed,
    "Request allowed after expiration",
)


# 3. Global limits

clock = FakeClock()

limiter = SlidingWindowRateLimiter(
    clock=clock,
)

for i in range(15):

    assert limiter.check_and_consume(
        f"session_{i}"
    ).allowed

decision = limiter.check_and_consume(
    "new_session"
)

check(
    not decision.allowed,
    "Global request limit enforced",
)

check(
    decision.reason == "global_minute",
    "Correct global rejection reason",
)


# 4. Hourly limits

clock = FakeClock()

limiter = SlidingWindowRateLimiter(
    clock=clock,
)

for minute in range(6):

    for request in range(5):

        assert limiter.check_and_consume(
            "A"
        ).allowed

    clock.advance(60)

decision = limiter.check_and_consume("A")

check(
    not decision.allowed,
    "Hourly session limit enforced",
)

check(
    decision.reason == "session_hour",
    "Correct hourly rejection reason",
)


# 5. Rejected requests do not consume quota

before = limiter.get_statistics()

limiter.check_and_consume("A")

after = limiter.get_statistics()

check(
    before == after,
    "Rejected requests do not consume quota",
)


# 6. Expired session cleanup

clock.advance(3600)

statistics = limiter.get_statistics()

check(
    statistics["tracked_windows"] == 0,
    "Expired windows removed",
)

check(
    statistics["active_sessions"] == 0,
    "Expired sessions removed",
)


# 7. Concurrent requests

clock = FakeClock()

limiter = SlidingWindowRateLimiter(
    clock=clock,
)

with ThreadPoolExecutor(
    max_workers=10
) as executor:

    decisions = list(
        executor.map(
            limiter.check_and_consume,
            ["same_session"] * 50,
        )
    )

allowed = sum(
    decision.allowed
    for decision in decisions
)

check(
    allowed == 5,
    "Concurrent requests limited atomically",
)


# 8. Session capacity

limiter = SlidingWindowRateLimiter(
    clock=FakeClock(),
    max_sessions=2,
)

assert limiter.check_and_consume("A").allowed

assert limiter.check_and_consume("B").allowed

decision = limiter.check_and_consume("C")

check(
    not decision.allowed,
    "Session tracking capacity enforced",
)

check(
    decision.reason == "server_capacity",
    "Correct capacity rejection reason",
)


# 9. Invalid configuration

try:

    RateLimitRule(
        "invalid", 0, 60
    )

    raise AssertionError(
        "Invalid limit accepted."
    )

except ValueError:

    check(
        True,
        "Invalid rate limit rejected",
    )


# 10. Invalid session identifier

try:

    limiter.check_and_consume("")

    raise AssertionError(
        "Invalid session accepted."
    )

except ValueError:

    check(
        True,
        "Invalid session identifier rejected",
    )


print("\n" + "=" * 65)
print(f"ALL RATE LIMIT CHECKS PASSED: {passed}")
print("=" * 65)
