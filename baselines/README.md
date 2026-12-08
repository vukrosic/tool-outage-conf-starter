# Baselines: 5 published ways to train with a tool, scored on the skill left without it

Every row runs `testbed/grpo.py --tool 1 --neval 500` from the same six supervised starts (500 or 1,000 SFT steps, 20%, 50% or 80% tool-call examples). GRPO with 16 prompts by 8 answers, PPO clip 0.2, Adam, 100 steps. Scores are means over the six starts: change in forced no-call pass rate (tool-free skill) at learning rates 6e-4 / 1e-3 / 2e-3, and pass rate with the tool at 1e-3. 500 report problems with 4 samples each.

| # | Method | Source | Flags | tool-free change 6e-4 / 1e-3 / 2e-3 | pass with tool, 1e-3 |
|---|---|---|---|---|---|
| 1 | GRPO with the tool, outcome reward (ReTool) | Feng et al. 2025, arXiv:2504.11536 | (none) | −0.074 / −0.261 / −0.578 | 0.996 |
| 2 | KL to the supervised start (GRPO) | Shao et al. 2024, arXiv:2402.03300 | `--kl 0.2` | −0.006 / −0.107 / −0.420 | 0.921 |
| 3 | Per-call cost (OTC) | Wang et al. 2025, arXiv:2504.14870 | `--tool_cost 0.1` | −0.044 / −0.258 / −0.571 | 0.997 |
| 4 | SFT loss on tool-free demonstrations at every step (PPO-ptx) | Ouyang et al. 2022, arXiv:2203.02155 | `--ptx 0.2` | +0.130 / +0.137 / +0.080 | 0.996 |
| 5 | RL without the tool (outcome-reward RL as in DeepSeek-R1) | Guo et al. 2025, arXiv:2501.12948 | `--tool_drop 1.0` | +0.091 / +0.035 / −0.292 | 0.850 |

Tool dropout, the reward-only arm of this starter (`--tool_drop p`): p = 0.5 gives +0.060 / −0.043 / −0.454 and 0.992; p = 0.75 gives +0.086 / −0.007 / −0.381 and 0.989. Extra rows in `runs/summary.json` (`by_lr`): KL 0.04, PPO-ptx 0.05, tool dropout 0.1 and 0.25, and a tool wrong on 20% of calls (`--tool_err 0.2`). Tags in `runs/new.jsonl`: `s<SFT>-f<share>-lr<lr>-<method>`.
