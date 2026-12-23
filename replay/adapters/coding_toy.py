"""Toy coding Env and Grader, no model. State is a temp git repo, one commit per step.

A task is {"files": {path: content}, "tests": [test file paths]}.
An action is {"path": ..., "content": ...}, or None for a step that edits nothing.
Code written by actions is executed by the grader with no sandbox: trusted actions only.
"""
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from replay.core.interfaces import Action, Cost, Trace, Verdict


@dataclass
class CodingHandle:
    path: Path
    commits: list[str]  # commits[i] = state before step i
    tests: tuple[str, ...]


def _git(cwd: Path, *args: str) -> str:
    cfg = ("user.name=toy", "user.email=toy@invalid", "commit.gpgsign=false",
           "core.autocrlf=false", f"core.hooksPath={os.devnull}")
    cmd = ["git", *(x for c in cfg for x in ("-c", c)), *args]
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _write(root: Path, rel: str, content: str) -> None:
    target = (root / rel).resolve()
    if ".git" in (p.lower() for p in target.relative_to(root.resolve()).parts):  # raises if outside root
        raise ValueError(f"refusing to write inside .git: {rel}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _commit(path: Path, msg: str) -> str:
    _git(path, "add", "-A", "-f")
    _git(path, "commit", "--allow-empty", "-q", "-m", msg)
    return _git(path, "rev-parse", "HEAD")


class CodingEnv:
    cost = Cost(sec_per_fork=0.1, sec_per_step=0.1, est_suffix_tokens=0)  # ponytail: rough, measure per real repo
    noise = frozenset({"policy", "env"})

    def __init__(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="replay_toy_"))

    def reset(self, task: dict, seed: int) -> CodingHandle:  # seed unused: nothing here is random
        repo = Path(tempfile.mkdtemp(prefix="repo_", dir=self.root))
        _git(repo, "init", "-q")
        for rel, content in task["files"].items():
            _write(repo, rel, content)
        return CodingHandle(repo, [_commit(repo, "base")], tuple(task["tests"]))

    def fork(self, h: CodingHandle, step: int) -> CodingHandle:
        if not 0 <= step < len(h.commits):
            raise IndexError(f"step {step} not recorded")
        wt = Path(tempfile.mkdtemp(prefix="wt_", dir=self.root))
        _git(h.path, "worktree", "add", "-q", "--detach", str(wt), h.commits[step])
        return CodingHandle(wt, h.commits[: step + 1], h.tests)

    def step(self, h: CodingHandle, action: Action) -> str:
        if action is not None:
            _write(h.path, action["path"], action["content"])
        h.commits.append(_commit(h.path, f"step {len(h.commits) - 1}"))
        return f"wrote {action['path']}" if action else "no edit"

    def forkable_steps(self, trace: Trace) -> list[int]:
        return [i for i, s in enumerate(trace.steps) if any("path" in c for c in s.tool_calls)]

    def close(self, h: CodingHandle | None = None) -> None:
        """Remove one handle's directory, or everything if no handle is given."""
        def writable_retry(fn, path, _exc):  # git objects are read-only on Windows
            os.chmod(path, stat.S_IWRITE)
            fn(path)

        shutil.rmtree(h.path if h else self.root, onerror=writable_retry)


class CodingGrader:
    version = "coding-toy-1"

    def grade(self, h: CodingHandle, trace: Trace) -> Verdict:
        touched = _git(h.path, "log", "--name-only", "--pretty=format:", f"{h.commits[0]}..HEAD").split()
        tampered = sorted(set(touched) & set(h.tests))
        modules = [t.removesuffix(".py").replace("/", ".") for t in h.tests]
        try:
            run = subprocess.run([sys.executable, "-B", "-m", "unittest", *modules],
                                 cwd=h.path, capture_output=True, text=True, timeout=30)
            passed, out = run.returncode == 0, run.stderr.strip()[-500:]
        except subprocess.TimeoutExpired:
            passed, out = False, "test timeout"
        if tampered:
            out = f"test files edited: {tampered}\n{out}"
        return Verdict(passed=passed, reason=out, integrity_ok=not tampered)
