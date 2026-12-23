"""tau2 Env and Grader. A trace step is one message of the tau2 trajectory.

step() takes an AssistantMessage; tool calls and the user simulator then run
inside the Env until it is the agent's turn again or the run has ended.
"""
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version

from tau2.data_model.message import AssistantMessage, SystemMessage, ToolMessage, UserMessage
from tau2.data_model.simulation import TerminationReason
from tau2.data_model.tasks import InitialState, RewardType, Task
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.orchestrator import Orchestrator, Role
from tau2.registry import registry
from tau2.utils.utils import get_now

from replay.core.interfaces import Cost, Step, Trace, Verdict


@dataclass
class Tau2Trace(Trace):
    handle: "Tau2Handle | None" = None  # the run the steps came from; forks start here


@dataclass
class Tau2Handle:
    task: Task  # original task, never the resumed copy: the evaluator builds gold state from it
    seed: int
    orch: Orchestrator | None


class _Saved:
    """Stands in for the orchestrator of a finished run loaded from disk: forks only read its trajectory."""

    done = True

    def __init__(self, trajectory):
        self.trajectory = trajectory

    def _cleanup(self):
        pass


class _Agent:
    """Hands the orchestrator the action given to Env.step()."""

    pending = None

    def get_init_state(self, message_history=None):
        return None

    def generate_next_message(self, message, state):
        action = self.pending.model_copy(deep=True)
        action.timestamp = get_now()  # tau2 sorts the trajectory by timestamp
        return action, state

    def set_seed(self, seed):
        pass

    def stop(self, message=None, state=None):
        pass

    @classmethod
    def is_stop(cls, message):
        return False


class Tau2Env:
    cost = Cost(sec_per_fork=-1.0, sec_per_step=-1.0, est_suffix_tokens=-1)  # -1 = UNMEASURED placeholder
    noise = frozenset({"policy", "user_sim"})

    def __init__(self, user_factory: Callable[[Task, int], object], domain: str = "retail",
                 max_steps: int = 200) -> None:
        self.domain, self.user_factory, self.max_steps = domain, user_factory, max_steps

    def _start(self, task: Task, history: list | None, seed: int) -> Orchestrator:
        run_task = task.model_copy(deep=True)
        if history is not None:
            state = run_task.initial_state or InitialState()
            run_task.initial_state = state.model_copy(update={"message_history": history})
        orch = Orchestrator(
            domain=self.domain, agent=_Agent(), user=self.user_factory(task, seed),
            environment=registry.get_env_constructor(self.domain)(), task=run_task,
            max_steps=self.max_steps, seed=seed,
        )
        orch.initialize()  # restores the DB with set_state and carries over the step count
        orch._run_start_time, orch._run_start_perf = get_now(), time.perf_counter()
        orch.num_errors = orch._count_errors(orch.trajectory)  # tau2 restarts this at 0
        orch._check_termination()
        return orch

    def _advance(self, orch: Orchestrator) -> None:
        while not orch.done and orch.to_role != Role.AGENT:
            orch.step()
            orch._check_termination()

    def reset(self, task: Task | str, seed: int) -> Tau2Handle:
        if isinstance(task, str):
            task = next(t for t in registry.get_tasks_loader(self.domain)(None) if t.id == task)
        orch = self._start(task, None, seed)
        self._advance(orch)
        return Tau2Handle(task, seed, orch)

    def from_messages(self, task: Task | str, messages: list[dict], seed: int) -> Tau2Handle:
        """A finished run rebuilt from its saved trajectory, so it can be forked in a later session."""
        if isinstance(task, str):
            task = next(t for t in registry.get_tasks_loader(self.domain)(None) if t.id == task)
        kinds = {"assistant": AssistantMessage, "user": UserMessage, "tool": ToolMessage, "system": SystemMessage}
        trajectory = [kinds[m["role"]].model_validate(m) for m in messages]
        return Tau2Handle(task, seed, _Saved(trajectory))

    def fork(self, h: Tau2Handle, step: int, seed: int | None = None) -> Tau2Handle:
        history = [m.model_copy(deep=True) for m in h.orch.trajectory[:step]]
        last = history[-1] if history else None
        assert isinstance(last, ToolMessage) or (
            isinstance(last, UserMessage) and not last.is_tool_call()
        ), f"history before step {step} must end on a user message or tool result"
        seed = h.seed if seed is None else seed
        return Tau2Handle(h.task, seed, self._start(h.task, history, seed))

    def step(self, h: Tau2Handle, action: AssistantMessage) -> list:
        orch = h.orch
        assert not orch.done and orch.to_role == Role.AGENT, "not the agent's turn"
        start = len(orch.trajectory) + 1
        orch.agent.pending = action
        orch.step()
        orch._check_termination()
        self._advance(orch)
        return orch.trajectory[start:]

    def messages(self, h: Tau2Handle) -> list:
        return [m.model_copy(deep=True) for m in h.orch.trajectory]

    def done(self, h: Tau2Handle) -> bool:
        return h.orch.done

    def trace(self, h: Tau2Handle) -> Tau2Trace:
        return Tau2Trace(
            [Step(m.role, m.content or "", [c.model_dump() for c in getattr(m, "tool_calls", None) or []])
             for m in h.orch.trajectory],
            handle=h,
        )

    def write_tools(self) -> set[str]:
        """Names of the agent tools that change the database (tau2's ToolType.WRITE)."""
        if not hasattr(self, "_writes"):
            from tau2.environment.toolkit import ToolType, get_tool_types
            tools = registry.get_env_constructor(self.domain)().tools
            self._writes = {n for n, t in get_tool_types(tools).items() if t == ToolType.WRITE}
        return self._writes

    def forkable_steps(self, trace: Trace) -> list[int]:
        # step 0 is tau2's fixed greeting: there is no history to resume from
        return [i for i, s in enumerate(trace.steps) if i > 0 and s.role == "assistant"]

    def close(self, h: Tau2Handle) -> None:
        if h.orch is not None:
            h.orch._cleanup()
            h.orch = None


class Tau2Grader:
    """tau2's evaluator on the task's own reward_basis, minus the LLM-judged
    natural-language assertions.
    """

    version = f"tau2-{version('tau2')} eval=all reward_basis=task -nl_assertions"

    def __init__(self, domain: str = "retail") -> None:
        self.domain = domain

    def grade(self, h: Tau2Handle, trace: Trace) -> Verdict:
        assert h.orch.done, "run has not terminated"
        task = h.task.model_copy(deep=True)
        criteria = task.evaluation_criteria
        if criteria is not None:
            criteria.reward_basis = [b for b in criteria.reward_basis if b != RewardType.NL_ASSERTION]
        run = h.orch._finalize()
        stopped = run.termination_reason
        if stopped == TerminationReason.MAX_STEPS:
            # tau2 scores a run that hits max_steps as 0 without looking at the DB. Agent and user
            # often trade goodbyes until the cap after the work is done, so grade what was done.
            run = run.model_copy(update={"termination_reason": TerminationReason.USER_STOP})
        info = evaluate_simulation(run, task, EvaluationType.ALL, solo_mode=False, domain=self.domain)
        reason = f"{stopped.value} {info.reward_breakdown or info.info}"
        return Verdict(passed=info.reward == 1.0, reason=reason, integrity_ok=True)
