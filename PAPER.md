# GRPO With a Tool Erodes Tool-Free Skill Only Above a Learning-Rate Threshold

## Abstract

RL with a tool raises accuracy with it, but deployed agents also meet missing or wrong tools. Ma et al. (2026) find that tool RL in vision models mostly improves intrinsic skill; we ask when it erodes that skill instead. We train an 84k-parameter transformer with GRPO on 2-digit addition with a calculator, from six supervised starts at five learning rates (282 runs of 6-9 s), and score the tool-free skill by forcing a no-call answer. Up to learning rate 3e-4 the tool-free pass rate rises by 0.04-0.05; at 6e-4, 1e-3 and 2e-3 it falls by 0.07, 0.26 and 0.58 while pass with the tool stays at 0.99. The same RL without the tool gains 0.04 at 1e-3 and loses 0.29 at 2e-3, so up to 1e-3 the erosion is tied to the tool. A call cost does not help, KL to the start halves the loss at 1e-3 but costs 0.08 pass with the tool, and tool dropout only moves the threshold. An SFT loss on tool-free demonstrations (PPO-ptx) raises the tool-free skill by 0.08-0.14 at every rate.

![](figs/fig1_main.png)

**Figure 1.** (a) Change in forced no-call pass rate (tool-free skill) after 100 GRPO steps against learning rate, mean over six supervised starts, for GRPO with the tool, the same RL with the tool always removed, and four fixes. (b) Tool dropout: share of prompts whose whole group gets no tool, at learning rates 3e-4, 1e-3 and 2e-3. (c) At learning rate 1e-3, pass rate with the tool against tool-free change, one point per start and method (colours as in a).

## 1 Introduction

Tool-integrated RL trains a model to call a calculator, interpreter or search engine and rewards only the final answer (ReTool, Feng et al. 2025). Such agents are then expected to work when the tool is down or wrong, which needs the skill to answer alone. Ma et al. (2026) split the gains of crop-and-zoom tool RL into intrinsic and tool-induced parts and find that intrinsic learning dominates; a NeurIPS 2026 study of tool-augmented agents reports instead that the gap between tool-on and tool-off accuracy grows during tool-use fine-tuning. Work on tool overuse (SMART, Qian et al. 2025; OTC, Wang et al. 2025; Zeng et al. 2026) asks when to call, not what is left without the tool. Each of these reports one training recipe, so it is open when tool RL keeps and when it erodes the tool-free skill, and which standard fix protects it.

We measure the tool-free skill directly, by forcing the no-call token, over learning rates and supervised starts, with a matched control that runs the same RL with the tool removed. Contributions. (1) The erosion is a threshold in learning rate: none of 12 runs at 1e-4 or 3e-4 loses tool-free skill, 3 of 6 lose more than 0.05 at 6e-4 and all 12 at 1e-3 and 2e-3 do, while pass with the tool stays 0.99-1.00. (2) The no-tool control separates the erosion tied to the tool (−0.30 at 1e-3) from general damage of high-rate RL (−0.29 of the −0.58 at 2e-3). (3) Of five published fixes only PPO-ptx keeps the skill at every rate without lowering pass with the tool; KL trades pass with the tool for it, a call cost does nothing, and tool dropout, the reward-only option, needs a share of 0.75 at 1e-3 and fails at 2e-3.

## 2 Setup

Task (`testbed/game.py`): prompts "a+b=" with a, b below 100, reward 1 for the exact sum; disjoint problem splits for supervised data, RL and report. Tool layout: after the prompt the model writes C (call) or N (no call); after C the environment writes the true sum into a 4-token slot, after N the slot stays blank; then the model writes its answer. Model (`testbed/grpo.py`): a 2-layer transformer, width 64, 84k parameters. Supervised starts: 500 or 1,000 steps (batch 128, rate 3e-3) on examples of which 20%, 50% or 80% call the tool; they solve 0.97-1.00 with a forced call, 0.20-0.90 with a forced no-call, and call on 0.16-0.82 of problems. RL: GRPO with 16 prompts by 8 answers, mean-centred advantage, PPO clip 0.2, one update per batch, Adam, 100 steps, learning rates 1e-4, 3e-4, 6e-4, 1e-3 and 2e-3. Fixes: KL to the start (`--kl`, k3 estimate, weight 0.04 or 0.2); per-call cost 0.1 (`--tool_cost`); PPO-ptx (`--ptx`, weight 0.05 or 0.2), a cross-entropy loss on 32 tool-free demonstrations from the supervised split added at every step; tool dropout (`--tool_drop p`), where a share p of prompts gets no tool for its whole group, so those answers are trained tool-free by reward alone; p = 1 is RL without the tool. A tool wrong on 20% of calls (`--tool_err 0.2`) is a side test. Measures on 500 report problems with 4 samples each (standard error about 0.01): pass rate with the tool, call rate, and tool-free skill = pass rate with the decision forced to N, before and after RL. In total 282 runs of 6.2-8.8 s; the 8 first attempts that built the supervised checkpoints took over 10 s and were rerun.

## 3 Results

| Method | Source | Δ 6e-4 | Δ 1e-3 | Δ 2e-3 | tool pass 1e-3 |
|---|---|---|---|---|---|
| 1. GRPO with the tool | Feng et al. 2025 | −0.074 | −0.261 | −0.578 | 0.996 |
| 2. KL to the start, 0.2 | Shao et al. 2024 | −0.006 | −0.107 | −0.420 | 0.921 |
| 3. Call cost, 0.1 | Wang et al. 2025 | −0.044 | −0.258 | −0.571 | **0.997** |
| 4. PPO-ptx, 0.2 | Ouyang et al. 2022 | **+0.130** | **+0.137** | **+0.080** | 0.996 |
| 5. RL without the tool | Guo et al. 2025 | +0.091 | +0.035 | −0.292 | 0.850 |
| tool dropout 0.5 | this work | +0.060 | −0.043 | −0.454 | 0.992 |
| tool dropout 0.75 | this work | +0.086 | −0.007 | −0.381 | 0.989 |

**Table 1.** Change in tool-free skill (forced no-call pass after RL minus before) at three learning rates and pass rate with the tool at 1e-3, means over six supervised starts, 100 GRPO steps. Bold marks the best value in each column.

### 3.1 The tool-free skill falls only above a learning-rate threshold

At learning rates 1e-4 and 3e-4, GRPO with the tool raises the tool-free skill by 0.054 and 0.039 on average and no start loses (Figure 1a). At 6e-4 it falls by 0.074 (3 of 6 starts lose over 0.05), at 1e-3 by 0.261 (0.09-0.48, all six) and at 2e-3 by 0.578 (all six end at 0.002-0.197). Pass with the tool is 0.985-1.00 at every rate from 3e-4 up, and the call rate rises from 0.16-0.82 to 0.88-1.00, so a benchmark run with the tool shows nothing. The starts with 1,000 supervised steps keep the skill longest (Figure 2a): at 1e-3 the start that solved 0.90 alone keeps 0.70, the one with 500 steps and 50% call examples drops from 0.69 to 0.21.

### 3.2 At the highest rate, half of the loss happens without the tool

RL from the same starts with the tool always removed (row 5) raises the tool-free skill by 0.087-0.107 up to 6e-4 and by 0.035 at 1e-3, so the whole −0.261 at 1e-3 is tied to training with the tool (difference −0.296, every start below its control by over 0.05). At 2e-3 the control itself loses 0.292 and the part tied to the tool stays at −0.286. Tool dropout interpolates between the two (Figure 1b): at 1e-3 the loss is 0.261, 0.293, 0.164, 0.043 and 0.007 for p = 0, 0.1, 0.25, 0.5 and 0.75, and at 2e-3 it is 0.29-0.58 for every p. Dropout therefore removes the tool-tied part in proportion to the share of tool-free prompts but cannot remove the general part.

### 3.3 Only demonstrations protect the skill at every rate

A call cost of 0.1 leaves the loss within 0.03 of plain GRPO at 6e-4 to 2e-3, where it lowers the call rate below 0.9 only from the start that solves 0.90 alone. KL to the start at weight 0.2 cuts the loss at 1e-3 from 0.261 to 0.107 but lowers pass with the tool to 0.921 (0.857 at worst), because it keeps the call rate at 0.76 where the model is weaker alone; at weight 0.04 it changes nothing (−0.260). PPO-ptx at weight 0.2 raises the tool-free skill at every rate (+0.114 to +0.137 up to 1e-3, +0.080 at 2e-3, one start at −0.074) with pass with the tool 0.98-1.00 (Figure 1c); weight 0.05 gives +0.102 at 1e-3 and +0.053 at 2e-3. PPO-ptx with the tool always removed keeps the skill at 2e-3 (+0.067) but pass with the tool falls to 0.821, so the demonstrations do not need the tool to be absent. With a tool that is wrong on 20% of calls, RL learns to stop calling only from the starts that already solve 0.74 and 0.90 alone (call rate 0.12 and 0.03 at 3e-4, pass 0.89 and 0.92); the other four keep calling on 0.89-1.00 of problems and settle at pass 0.79-0.81, the tool's own accuracy (Figure 2b).

## 4 Related work

ReTool (Feng et al. 2025) trains code-interpreter calls with outcome-reward RL; AdaTIR (Fang et al. 2026) adapts how often to call by problem difficulty. Ma et al. (2026) decompose the gains of vision tool RL into intrinsic and tool-induced terms and find intrinsic learning dominates in their recipe; we find the same below a learning-rate threshold and the opposite above it. Bayat et al. (2025) show that tool use can degrade the reasoning steps around the call; Zeng et al. (2026) trace tool overuse to models misjudging their own knowledge. SMART (Qian et al. 2025) and OTC (Wang et al. 2025) reduce needless calls with supervised data and a call cost. PPO-ptx (Ouyang et al. 2022) mixes a pretraining loss into RL against regressions on other tasks; KL to a reference model is the standard GRPO regularizer (Shao et al. 2024); DeepSeek-R1 (Guo et al. 2025) trains reasoning by outcome-reward RL without tools. This starter measures when tool RL erodes the tool-free skill and compares these fixes on it.

## 5 Limits and open questions

One task, an 84k-parameter model, a calculator that is almost always right, 100 RL steps and one run per setting; differences below 0.02 are within noise, while the threshold (0.04 against −0.26) is far larger. Learning rate and RL length are confounded here: the threshold may be a distance from the start rather than a rate. PPO-ptx needs labelled tool-free demonstrations; whether the model's own tool-free answers work as well is open. `direction/IDEAS.md` lists next runs: 500-step RL at 3e-4, tool-free change against KL from the start, tool dropout with a smaller advantage weight, self-generated demonstrations, and a larger model with 3-digit sums.

## References

- Bayat, F. F., Pezeshkpour, P., and Hruschka, E. From proof to program: characterizing tool-induced reasoning hallucinations in large language models. arXiv:2511.10899, 2025.
- Fang, Z. and Sun, R. AdaTIR: adaptive tool-integrated reasoning via difficulty-aware policy optimization. arXiv:2601.14696, 2026.
- Feng, J., Huang, S., Qu, X., et al. ReTool: reinforcement learning for strategic tool use in LLMs. arXiv:2504.11536, 2025.
- Guo, D., et al. (DeepSeek-AI). DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning. arXiv:2501.12948, 2025.
- Ma, Y., Zhang, W., Li, T., Du, L., Shen, X., and Liu, P. What does vision tool-use reinforcement learning really learn? Disentangling tool-induced and intrinsic effects for crop-and-zoom. arXiv:2602.01334, 2026.
- Ouyang, L., Wu, J., Jiang, X., et al. Training language models to follow instructions with human feedback. arXiv:2203.02155, 2022.
- Qian, C., Acikgoz, E. C., Wang, H., et al. SMART: self-aware agent for tool overuse mitigation. arXiv:2502.11435, 2025.
- Shao, Z., Wang, P., Zhu, Q., et al. DeepSeekMath: pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300, 2024.
- Wang, H., Qian, C., Zhong, W., et al. Acting less is reasoning more! Teaching model to act efficiently. arXiv:2504.14870, 2025.
- Zeng, Y., You, S., Liu, Y., et al. The tool-overuse illusion: why does LLM prefer external tools over internal knowledge? arXiv:2604.19749, 2026.

## Appendix A: Per start and with an unreliable tool

![](figs/fig2_detail.png)

**Figure 2.** (a) Forced no-call pass after GRPO with the tool against learning rate for each supervised start (500 or 1,000 steps, 20%, 50% or 80% call examples). (b) With a tool that returns a wrong sum on 20% of calls: call rate after RL against the start's forced no-call pass, at learning rates 3e-4 and 1e-3; only starts that already solve 0.74 or more alone learn to stop calling.
