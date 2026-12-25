<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/hero-dark.svg">
  <img src="./assets/readme/hero-light.svg" width="100%" alt="ForkFault, a QA loop for AI agents: fork the failed run, find the broken step, prove the fix by counterfactual replay">
</picture>

ForkFault uses counterfactual replay: it restores a failed AI agent run at any step, changes that one step, and re-runs the agent to see whether the run now passes. The idea comes from a thread by [λux](https://x.com/novasarc01) on counterfactual replay for localizing trajectory-level failures. Every stage is measured on tau2-bench customer-service runs:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/loop-dark.svg">
  <img src="./assets/readme/loop-light.svg" width="100%" alt="The loop, measured: Fork, 8 of 8 resumes of passed runs still pass; Flag, the broken step found first try in 76% of failed runs against 70% for the rule and 8% at random; Prove, 4 of 4 runs pass once the step is fixed, 0 of 4 as is; Learn (early), beats the rule on 2 of 3 new agents; Triage (early), in 6 of 8 failures 8 retries did not recover the run">
</picture>

**ForkFault treats fault localization as ranking: a model trained on labelled failed runs scores every step and puts the broken one first in 76% of 445 failed runs on held-out tasks. A zero-shot Qwen3-4B judge reading the transcript gets 13%. In 4 replayed runs, fixing that step passed 16 of 16 replays; resuming unchanged passed 0 of 16.**

### Finding the broken step

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/scoreboard-dark.svg">
  <img src="./assets/readme/scoreboard-light.svg" width="100%" alt="ForkFault picks the broken step first try in 76% of 445 failed runs, against 70% for the last-successful-action rule and 8% for a random step; among its top 3 picks 97.5%, against 95.3% for the rule and 23% at random">
</picture>

A reviewer who opens ForkFault's top 3 steps, out of about 13, finds the broken one in 97.5% of failed runs.

### When the agent took a wrong action, it was usually the right action with wrong details

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/mistakes-dark.svg">
  <img src="./assets/readme/mistakes-light.svg" width="100%" alt="Of the broken steps that were wrong actions: 54% right action with wrong details, 28% changed something they should not, 18% wrong action. Cancel order was the broken step in 80 of 121 cancels in failed runs">
</picture>

In 54% of those runs the agent chose the right action on the right order and got an item, payment method or address wrong.

## What this means

Point ForkFault at the failed runs of an AI agent. It tells a reviewer which step to open first, without an LLM call, and a replay with a candidate fix shows whether that step was the one.

## The product this points to

ForkFault is the first piece of a QA monitor for AI agents that work in systems you can snapshot, such as support desks and back offices. The full product forks every failed run at the step that broke it and replays it with a candidate fix from a reviewer or a model, so a team sees which steps fail, how often, and whether a retry is enough or the agent needs a real fix. Each confirmed fix becomes a training label, so the monitor improves with every incident without anyone hand-labelling traces. Scoring reads a run once; what it keeps for learning is 22 numbers per step, not the conversation, which suits zero-data-retention deployments. This proof of concept builds the fork, the flag and the replay; turning confirmed replays into training labels is the next step.

Companion to [**agent-failure-tagger**](https://github.com/Sudarsh3301/agent-failure-tagger), a separate project: a small fine-tuned open model that reads agent runs to find where they went wrong. ForkFault adds the replay that tests the fix. Built by [Sudarsh Chaturvedi](https://github.com/Sudarsh3301).

**Proof of concept · [How we tested ↓](#how-we-tested)**

---

## How it works

ForkFault scores every agent step with 22 checks taken from the tool definitions and the conversation: where the step sits, which actions came before it, whether its order, item and address values appeared earlier in the conversation, and whether a later action repeats or reverses it. A logistic regression learns from labelled failed runs which step broke each one, then ranks a new run's steps by that score (pointwise learning to rank). The label is the first write that the task's correct actions do not contain, or the last agent step when a needed action is missing. It runs on a CPU.

The credit-assignment idea, restoring an intermediate state, substituting an alternative action and sampling further trajectories to judge the decision rather than the outcome, is from λux ([@novasarc01](https://x.com/novasarc01)). Scaling it past tool-call environments to browser and desktop agents is, as λux puts it, a distributed state-management problem: copy-on-write VM snapshots that share an immutable base state across many rollouts.

## How we tested

**Data.** tau2-bench retail. 437 failed runs come from the published runs of agents built on GPT-4.1, GPT-4.1 mini, o4-mini and Claude 3.7 Sonnet (500 of 1,824 runs failed; 437 could be labelled), and 8 from our own Qwen3-4B agent. The label is the step where the run's actions first differ from the task's correct actions (315 runs), or the last agent step when the agent left out a needed action (130 runs). Training and testing use different tasks.

| Method | First try | Within 1 step | Top 3 | MRR |
|---|---|---|---|---|
| **ForkFault: task-trained ranker, 22 checks** | **76.4%** | **85.4%** | **97.5%** | **0.868** |
| Task-trained ranker, frozen Qwen3-0.6B features + basic checks | 74.2% | 83.1% | 95.7% | 0.853 |
| Rule: last successful action | 69.7% | 84.3% | 95.3% | 0.826 |
| Zero-shot Qwen3-4B judge, one prompt, transcript only | 13.3% | 30.8% | – | – |
| Random step | 7.6% | – | 22.8% | – |

- ForkFault beats the rule by 6.7 points (95% interval by task: 1.2 to 12.1). On runs with a wrong action only, it gets 84.4% against 81.0%.
- The judge reads the transcript only, with one prompt.
- **Ranking loss.** A pairwise loss did not beat the pointwise one (74.4% against 76.0% first try, same features).
- **Replay.** 4 failed runs of a Qwen3-4B agent (3 tasks). The replay tried the correct action at the last 4 candidate steps and kept the latest one that rescued the run; ForkFault's top pick is that step in all 4 runs (the rule in 3). Across those 4 runs, the fixed step passed 16 of 16 replays and the unchanged resume 0 of 16. The fix comes from the task's answer key. Both task-20 runs never recovered in 8 retries, yet passed every replay once the step was fixed. Controls: 16 unchanged resumes of failed runs flipped none, and 8 resumes of 4 passed runs all passed.
- **Other agents.** Trained on GPT-4.1 mini runs only: o4-mini 71.2% (rule 66.1%), GPT-4.1 80.4% (rule 79.4%), Claude 3.7 Sonnet 59.3% (rule 61.5%).
- **Airline.** Trained on airline: 82.1% against 78.7% for the best rule there (first action). Trained on retail only: 77.3% against 78.7%.
- **Telecom.** Trained on telecom with tasks held out: 90.0% first try against 69.8% for the first-write rule; trained on retail only, 70.1%. Telecom's labels are noisier: the same labeller also flags a wrong write in 28% of passed telecom runs.
- **Retries.** In 6 of 8 failed runs of our test agent, 8 retries from the first or the last step never recovered the run.
- Related work: Microsoft's [AgentRx](https://github.com/microsoft/AgentRx) also derives checks from tool definitions, then has an LLM judge read the violations.

**Scope.** Proof of concept on 2x T4 (Kaggle) and an RTX 3050. ForkFault finds the broken step in runs already known to have failed; telling failed runs from passed ones is the next step (a first try with these checks was near chance).

## Run it

Serve an OpenAI-compatible model with vLLM, then fork and replay saved runs:

```bash
git clone --branch v1.0.1 https://github.com/sierra-research/tau2-bench && pip install -e tau2-bench
git -C tau2-bench apply ../patches/tau2-resume-step-count.patch   # step-level resume
pip install vllm scikit-learn
vllm serve Qwen/Qwen3-4B-Instruct-2507 --tensor-parallel-size 2 --max-model-len 32768

python -m replay.run.run --domain retail --from-baselines data/v4_retail_baselines.jsonl \
  --model Qwen/Qwen3-4B-Instruct-2507 --base-url http://localhost:8000/v1 --api-key x \
  --user-model Qwen/Qwen3-4B-Instruct-2507 --user-base-url http://localhost:8000/v1 --user-api-key x \
  --label --label-arm swap --label-rule latest --max-steps 100
```

`kaggle/` builds the same runs as notebooks for 2x T4. `tagger/` builds the labels and trains the ranker on tau2's published runs. `tools/make_figures.py` redraws the README figures.
