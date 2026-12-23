# replay-qa

Counterfactual replay for agent traces on tau2-bench: restore the state at a step, inject a change
(repair plan, placebo, wrong-step plan, policy resample, or nothing), re-run, and grade. A step is
labelled "fixable" when the plan rescues the run and the controls do not.

Private work in progress. Design notes live in the trace-analysis repo (local/design/).

## Layout

- `replay/core/` interfaces (Env, Grader) and the rollout engine
- `replay/adapters/` tau2 environment and grader; a toy coding environment
- `replay/labels/` candidate steps and the label logic
- `replay/run/` policy and user-simulator clients (OpenAI-compatible), repair-plan templates, CLI runner
- `replay/checks/` set_state, gold-grade and eligibility checks
- `replay/tests/` unit tests (no LLM)
- `patches/tau2-resume-step-count.patch` carries the step budget over when a run resumes
- `data/eligible_tasks.json` train-split telecom and retail tasks with writes, no LLM-graded assertions, not in the tagger's training data
- `kaggle/fidelity.ipynb` first GPU session (2x T4)

## Setup

```
git clone https://github.com/sierra-research/tau2-bench && cd tau2-bench
git checkout fc0055dc4e0a316c3f83133267fbd6faaa770992
git apply ../replay-qa/patches/tau2-resume-step-count.patch
pip install -e .
cd ../replay-qa && python -m unittest replay.tests.test_tau2_env replay.tests.test_engine replay.tests.test_coding_toy replay.tests.test_labels replay.tests.test_resume_budget replay.tests.test_run_plans replay.tests.test_run_main
```

## Run

```
python -m replay.run.run --domain telecom --split train --tasks <ids> --runs 3 --workers 8 \
  --model <policy> --base-url http://localhost:8000/v1 \
  --user-model <user-sim> --user-base-url http://localhost:8001/v1 --out out/baselines
```

Add `--label --horizon 3 -k 2` to label the failures in the same process.

