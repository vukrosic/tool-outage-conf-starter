<!-- starter-top:start -->
# GRPO With a Tool Erodes Tool-Free Skill Only Above a Learning-Rate Threshold

**Paper starter** · Tool-use RL (agents) · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** When GRPO trains a model that has a tool, does the model lose the ability to answer without the tool, and which published fix keeps it?

**Result:** The tool-free skill grows at learning rates up to 3e-4 and falls by 0.07, 0.26 and 0.58 at 6e-4, 1e-3 and 2e-3; at 1e-3 the whole loss is tied to the tool, at 2e-3 half of it also happens without the tool, and only an SFT loss on tool-free demonstrations (PPO-ptx) keeps the skill at every rate.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/tool-outage-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/tool-outage-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/tool-outage-conf-starter
cd tool-outage-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

## Your first experiment

**Longer RL at a safe rate.** Does 3e-4 erode the tool-free skill after 500 steps the way 1e-3 does after 100? `python3 testbed/grpo.py --tool 1 --sft 1000 --sft_tool_frac 0.5 --lr 3e-4 --steps 500` (over 10 s; use `--neval 200`, or cut `--B`).

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "GRPO With a Tool Erodes Tool-Free Skill Only Above a Learning-Rate Threshold".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
An 84k-parameter transformer learns two-digit addition with a calculator tool by GRPO, from six supervised starts at five learning rates, and its tool-free skill is scored by forcing a no-call answer. Up to learning rate 3e-4 the tool-free skill rises; at 6e-4, 1e-3 and 2e-3 it falls by 0.07, 0.26 and 0.58 while pass with the tool stays at 0.99. RL with the tool removed shows that the loss at 1e-3 is tied to the tool and that half of the loss at 2e-3 happens without it. A call cost does nothing, KL to the start trades pass with the tool for the skill, tool dropout moves the threshold, and an SFT loss on tool-free demonstrations (PPO-ptx) keeps the skill at every rate. Paper: `PAPER.pdf` (source `PAPER.md`).

Simple one sentence explanation: training a small model with a calculator at a high learning rate makes it forget how to add without the calculator, and mixing a few plain worked examples into training stops that.

| Path | What it is |
|---|---|
| `testbed/game.py` | Two-digit addition prompts, tokens, tool layout (decision token C/N, 4-token slot with the calculator's answer, final answer), `tool_answer` with an optional error rate, exact-match reward. |
| `testbed/grpo.py` | Small transformer, cached supervised start (`--sft` steps, `--sft_tool_frac` share of call examples), GRPO with PPO clip; `--kl` KL to the start, `--tool_cost` per-call cost, `--ptx` SFT loss on 32 tool-free demonstrations per step, `--tool_drop p` share of prompts whose group gets no tool, `--tool_err` wrong-tool rate. One JSON row per run with pass rate, call rate, forced-call and forced-no-call pass rates (`pass_force_nocall` = tool-free skill) and timings; fields ending in 0 are before RL. |
| `runs/new.jsonl` | All 282 runs, listed in `runs/jobs1.jsonl` (main grid), `runs/jobs2.jsonl` (learning rates 6e-4 and 2e-3, dropout 0.75), `runs/jobs3.jsonl` (RL without the tool, PPO-ptx at 2e-3) and `runs/jobs4.jsonl` (call cost at 6e-4 and 2e-3). `runs/probe.jsonl` holds first probes, not used. |
| `runs/summary.json` | Every number in the paper, written by `analysis/summary.py`. |
| `analysis/` | `run_many.py` (runs a job list), `summary.py`, `figs.py` (Figures 1-2), `make_grid.py`, `check_repro.py`. |
| `baselines/README.md` | The 5 published methods and their scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (next runs with commands), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns the 12 runs of `grid.jsonl` and checks each tool-free pass rate. |

```bash
pip install -r requirements.txt
./reproduce.sh                                    # 12 runs, about 1.5 min (first run builds the supervised checkpoints)
python3 analysis/run_many.py runs/jobs1.jsonl runs/new.jsonl   # likewise jobs2-4; about 20 min in all, two at a time
python3 analysis/summary.py && python3 analysis/figs.py
python3 paper/build_pdf.py "$PWD"                 # PAPER.md -> PAPER.pdf
```

Small scale: 84k parameters, 2-digit sums, 100 RL steps, 500 report problems with 4 samples per run, one CPU thread per run.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
