<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="ForkFault: find the step that broke a failed agent run, then prove it by forking the run, fixing that step and replaying">
</p>

AI agents that act in real systems fail quietly: the reply sounds polite and the database is wrong. **ForkFault is a self-teaching QA loop for those agents.** It forks a failed run at any step, finds the step that broke it, proves the finding by replaying the run with that one step fixed, and learns to find the fault on new runs with no answer key, no LLM call and no stored conversation text.

Sister project to [**agent-failure-tagger**](https://github.com/Sudarsh3301/agent-failure-tagger), a 0.8B open model with a 20 MB LoRA that finds where an agent's run went wrong by reading it. ForkFault asks the next question: can the flag be proved? It forks the run, fixes the flagged step and replays.

<p align="center">
  <img src="./assets/readme/results.svg" width="100%" alt="ForkFault finds the faulty step first try in 76% of 445 failed runs, against 74% for a frozen LM tagger, 70% for the best rule and 13% for a Qwen3-4B judge. Swapping the correct write at the flagged step rescued 4 of 4 runs; a plain resume rescued 0 of 4">
</p>

## What it shows

- **76% first-try localization** on 445 failed runs from claude-3.7-sonnet, gpt-4.1, gpt-4.1-mini and o4-mini. That is **+6.7 points over the best rule** (95% CI by task: +1.2 to +12.1), and the true step is in the top 3 for **97.5%** of runs.
- **Flags are proved by replay.** Fork at the flagged step, swap in the correct action, replay: **4 of 4** failed runs then pass, and a plain resume passes **0 of 4**. The harness is clean: plain resumes flip 0 of 16 failures, and resumed passing runs pass 8 of 8.
- **No LLM, no GPU.** 22 features from the tool schema and the transcript. A Qwen3-4B judge reading the full transcript needs about 4,500 tokens per run and scores 13%.
- **Transfers across agents.** Trained on gpt-4.1-mini alone, it beats the rule on 2 of 3 unseen agents (o4-mini 71% vs 66%, gpt-4.1 80% vs 79%). Airline shows the same direction: 82% vs 79%.

<p align="center">
  <img src="./assets/readme/loop.svg" width="100%" alt="The ForkFault loop: fork a failed run at any step, flag the faulty step, prove it by swapping the correct action and replaying, learn a CPU tagger that needs no gold, triage by recoverability. Only features and labels are stored">
</p>

## How agents go wrong

<p align="center">
  <img src="./assets/readme/failures.svg" width="100%" alt="Of wrong writes in failed retail runs: 54% right action with wrong details, 28% changed something it should not, 18% wrong action on the right target. Cancel is the riskiest tool: the faulty step in 80 of 121 cancel calls in failed runs">
</p>

Most failures cannot be recovered by resampling the agent, even from the first step. They need a targeted fix at one step, which is exactly what the swap gives.

## Why features beat the judge

The tool schema already defines what a wrong write looks like. ForkFault checks whether each write's arguments came from earlier turns, and whether a later write repeats or reverses it. A frozen 0.6B language model added nothing on top of these checks, and a 4B judge reading raw transcripts trailed far behind. Recent work points the same way: Microsoft's [AgentRx](https://github.com/microsoft/AgentRx) (ICML 2026) derives checks from tool schemas instead of asking a judge to read raw traces.

## Run it

Serve an OpenAI-compatible model with vLLM, then fork and prove saved runs:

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

`kaggle/` builds the same runs as notebooks for 2x T4. `tagger/` builds the labels and trains the localizer on tau2's shipped results.

## Scope

A proof of concept on 2x T4 (Kaggle) and an RTX 3050. It localizes the fault in runs already known to fail; live failure detection is the next step. Labels are write diffs against each task's gold actions, and the replay proof uses n = 4.
