"""Per-domain interfaces for counterfactual replay.

Step indices are 0-based. Env.fork(h, i) returns the state before trace.steps[i] ran,
so the prefix is trace.steps[:i] and a replacement action goes to step() on the fork.
"""
from dataclasses import dataclass, field
from typing import Any, Protocol

Handle = Any
Obs = Any
Action = Any


@dataclass
class Step:
    role: str
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)


@dataclass
class Trace:
    steps: list[Step] = field(default_factory=list)


@dataclass(frozen=True)
class Cost:
    sec_per_fork: float
    sec_per_step: float
    est_suffix_tokens: int


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str
    integrity_ok: bool


class Env(Protocol):
    cost: Cost
    noise: frozenset[str]  # subset of {"policy", "user_sim", "env", "grader"}

    def reset(self, task: Any, seed: int) -> Handle: ...

    def fork(self, h: Handle, step: int) -> Handle:
        """Snapshot and restore in one call; state need not be serializable."""
        ...

    def step(self, h: Handle, action: Action) -> Obs:
        """Any user simulator lives inside the Env and is seeded."""
        ...

    def forkable_steps(self, trace: Trace) -> list[int]: ...

    def close(self, h: Handle) -> None:
        """Release what a handle holds; it is not used afterwards."""
        ...

    def trace(self, h: Handle) -> Trace:
        """The run so far, carrying what fork() needs to resume it."""
        ...

    def messages(self, h: Handle) -> list[Any]:
        """The conversation the policy sees next."""
        ...

    def done(self, h: Handle) -> bool: ...


class Grader(Protocol):
    version: str

    def grade(self, h: Handle, trace: Trace) -> Verdict: ...


class FixProposer(Protocol):
    def __call__(self, prefix: Trace, step: Step, k: int, gold: Any = None) -> list[Action]:
        """Up to k replacement actions for `step`, the original step that followed `prefix`."""
        ...
