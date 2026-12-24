<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/hero-dark.svg">
  <img src="./assets/readme/hero-light.svg" width="100%" alt="ForkFault finds the step that broke a failed AI agent run, first try in 3 of 4 runs, and fixing that step and replaying makes the run pass, 4 of 4 tested">
</picture>

Tested on 445 failed customer-service runs from agents built on GPT-4.1, GPT-4.1 mini, o4-mini and Claude 3.7 Sonnet (plus 8 from our own agent), ForkFault picks the broken step first try in 76% of runs. A random pick gets 8%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/scoreboard-dark.svg">
  <img src="./assets/readme/scoreboard-light.svg" width="100%" alt="ForkFault picks the broken step first try in 76% of 445 failed runs, against 8% for a random step, and has it among its top 3 picks in 97.5%, against 23% for 3 random steps">
</picture>

**A reviewer who opens ForkFault's top 3 steps, out of about 13, finds the broken one in 97.5% of failed runs.**

### Fixing the flagged step turns failures into passes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/replay-dark.svg">
  <img src="./assets/readme/replay-light.svg" width="100%" alt="In 4 failed runs, the correct action put in at the flagged step: 4 of 4 pass. The same runs resumed unchanged: 0 of 4 pass">
</picture>

In 4 failed runs of our own agent, putting the task's correct action in at the step ForkFault flags made all 4 pass. The same runs resumed unchanged passed none.

### When the agent took a wrong action, it was usually the right action with wrong details

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/mistakes-dark.svg">
  <img src="./assets/readme/mistakes-light.svg" width="100%" alt="Of the broken steps that were wrong actions: 54% right action with wrong details, 28% changed something they should not, 18% wrong action. Cancel order was the broken step in 80 of 121 cancels in failed runs">
</picture>

In 54% of those runs the agent chose the right action on the right order and got an item, payment method or address wrong.

## What this means

Point ForkFault at the failed runs of an AI agent. It tells a reviewer which step to open first, without an LLM call, and a replay with a candidate fix shows whether that step was the one.

## The product this points to

ForkFault is the first piece of a QA monitor for AI agents that work in systems you can snapshot: support desks, back offices, coding agents. Every failed run is forked at the step that broke it and replayed with a fix, so a team sees which steps fail, how often, and whether a retry is enough or the agent needs a real fix. Each confirmed fix becomes a training label, so the monitor improves with every incident without anyone hand-labelling traces. It learns from numbers per step, not from conversations, so it can run inside zero-data-retention deployments where transcripts cannot be kept. This proof of concept builds the fork, the flag and the replay; turning confirmed replays into training labels is the next step.

Companion to [**agent-failure-tagger**](https://github.com/Sudarsh3301/agent-failure-tagger), a separate project: a small fine-tuned open model that reads agent runs to find where they went wrong. ForkFault adds the replay that tests the fix. Built by [Sudarsh Chaturvedi](https://github.com/Sudarsh3301).

**Proof of concept · [How we tested ↓](#how-we-tested)**

---

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/loop-dark.svg">
  <img src="./assets/readme/loop-light.svg" width="100%" alt="How ForkFault works: fork a failed run at any step, flag the broken step, prove it by fixing that step and replaying, learn from the flags so new runs need no answer key, triage by whether a retry can recover the run">
</picture>

ForkFault scores every agent step with 22 checks taken from the tool definitions and the conversation: where the step sits, which actions came before it, whether its order, item and address values appeared earlier in the conversation, and whether a later action repeats or reverses it. A small logistic regression ranks the steps. It runs on a CPU.

## How we tested

**Data.** tau2-bench retail. 437 failed runs come from the published runs of agents built on GPT-4.1, GPT-4.1 mini, o4-mini and Claude 3.7 Sonnet (500 of 1,824 runs failed; 437 could be labelled), and 8 from our own Qwen3-4B agent. The label is the step where the run's actions first differ from the task's correct actions (315 runs), or the last agent step when the agent left out a needed action (130 runs). Training and testing use different tasks.

| Method | First try | Within 1 step | Top 3 |
|---|---|---|---|
| **ForkFault (22 checks)** | **76.4%** | **85.4%** | **97.5%** |
| Frozen Qwen3-0.6B features + basic checks | 74.2% | 83.1% | 95.7% |
| Rule: last successful action | 69.7% | 84.3% | 95.3% |
| Qwen3-4B judge, one prompt, transcript only | 13.3% | 30.8% | – |
| Random step | 7.6% | – | 22.8% |

- ForkFault beats the rule by 6.7 points (95% interval by task: 1.2 to 12.1). On runs with a wrong action only, it gets 84.4% against 81.0%.
- The judge gets no policy text or tool definitions, so it is a cost reference, not a tuned competitor.
- **Replay.** 4 failed runs of a Qwen3-4B agent (3 tasks). The replay tried the correct action at the last 4 candidate steps and kept the latest one that rescued the run; ForkFault's top pick is that step in all 4 runs (the rule in 3). Putting it in one agent turn earlier also rescues. Controls: resuming failed runs unchanged flips 0 of 16, and resuming passed runs keeps 8 of 8 passing.
- **Other agents.** Trained on GPT-4.1 mini runs only: o4-mini 71.2% (rule 66.1%), GPT-4.1 80.4% (rule 79.4%), Claude 3.7 Sonnet 59.3% (rule 61.5%).
- **Airline.** Trained on airline: 82.1% against 78.7% for the best rule there (first action), within noise. Trained on retail only: 77.3% against 78.7%.
- **Retries.** In 6 of 8 failed runs of our own agent, 8 retries from the first or the last step never recovered the run.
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
