
"""
Thread-safe, in-memory rate limiting.

Uses sliding time windows and monotonic time.

No external database or API required.
"""

import math
import time

from collections import deque
from dataclasses import dataclass
from threading import RLock
from typing import Callable


@dataclass(frozen=True)
class RateLimitRule:

    name: str
    limit: int
    window_seconds: int

    def __post_init__(self):

        if self.limit < 1:
            raise ValueError(
                "Rate limit must be positive."
            )

        if self.window_seconds < 1:
            raise ValueError(
                "Window duration must be positive."
            )


@dataclass(frozen=True)
class RateLimitDecision:

    allowed: bool
    retry_after_seconds: int = 0
    reason: str = ""
    remaining: int = 0


DEFAULT_RULES = (
    RateLimitRule(
        "session_minute", 5, 60
    ),
    RateLimitRule(
        "session_hour", 30, 3600
    ),
    RateLimitRule(
        "global_minute", 15, 60
    ),
    RateLimitRule(
        "global_hour", 100, 3600
    ),
)


class SlidingWindowRateLimiter:

    def __init__(
        self,
        rules=DEFAULT_RULES,
        clock: Callable = time.monotonic,
        max_sessions: int = 1000,
    ):

        self.rules = tuple(rules)

        if not self.rules:
            raise ValueError(
                "At least one rule is required."
            )

        names = [
            rule.name
            for rule in self.rules
        ]

        if len(names) != len(set(names)):
            raise ValueError(
                "Rule names must be unique."
            )

        if any(
            not rule.name.startswith(
                ("session_", "global_")
            )
            for rule in self.rules
        ):
            raise ValueError(
                "Invalid rule scope."
            )

        if max_sessions < 1:
            raise ValueError(
                "max_sessions must be positive."
            )

        self.clock = clock
        self.max_sessions = max_sessions

        self._events = {}
        self._lock = RLock()

        self._rule_map = {
            rule.name: rule
            for rule in self.rules
        }

    def _get_key(
        self,
        rule,
        session_id,
    ):

        scope = (
            "global"
            if rule.name.startswith("global_")
            else session_id
        )

        return rule.name, scope

    def _prune(self, now):

        expired = []

        for key, events in self._events.items():

            rule = self._rule_map[key[0]]

            cutoff = now - rule.window_seconds

            while events and events[0] <= cutoff:

                events.popleft()

            if not events:

                expired.append(key)

        for key in expired:

            del self._events[key]

    def check_and_consume(
        self,
        session_id: str,
    ) -> RateLimitDecision:

        if (
            not isinstance(session_id, str)
            or not session_id.strip()
            or len(session_id) > 128
        ):

            raise ValueError(
                "Invalid session identifier."
            )

        with self._lock:

            now = self.clock()

            self._prune(now)

            active_sessions = {
                scope
                for name, scope in self._events
                if name.startswith("session_")
            }

            if (
                session_id not in active_sessions
                and len(active_sessions)
                >= self.max_sessions
            ):

                return RateLimitDecision(
                    allowed=False,
                    retry_after_seconds=60,
                    reason="server_capacity",
                )

            blocked = []

            for rule in self.rules:

                key = self._get_key(
                    rule,
                    session_id,
                )

                events = self._events.get(key)

                if (
                    events
                    and len(events) >= rule.limit
                ):

                    retry_after = max(
                        1,
                        math.ceil(
                            events[0]
                            + rule.window_seconds
                            - now
                        ),
                    )

                    blocked.append(
                        (
                            retry_after,
                            rule.name,
                        )
                    )

            if blocked:

                retry_after, reason = max(
                    blocked
                )

                return RateLimitDecision(
                    allowed=False,
                    retry_after_seconds=retry_after,
                    reason=reason,
                    remaining=0,
                )

            remaining = []

            # Consume all rules atomically.
            for rule in self.rules:

                key = self._get_key(
                    rule,
                    session_id,
                )

                events = self._events.setdefault(
                    key,
                    deque(),
                )

                events.append(now)

                remaining.append(
                    rule.limit - len(events)
                )

            return RateLimitDecision(
                allowed=True,
                remaining=min(remaining),
            )

    def get_statistics(self) -> dict:

        with self._lock:

            self._prune(self.clock())

            return {
                "tracked_windows": len(
                    self._events
                ),
                "tracked_events": sum(
                    len(events)
                    for events in self._events.values()
                ),
                "active_sessions": len({
                    scope
                    for name, scope in self._events
                    if name.startswith("session_")
                }),
            }
