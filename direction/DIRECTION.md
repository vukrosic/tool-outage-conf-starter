# Direction

Question: when GRPO trains a model that has a tool, does the model lose the ability to answer without the tool, and which published fix keeps it?

One-sentence result: the tool-free skill grows at learning rates up to 3e-4 and falls by 0.07, 0.26 and 0.58 at 6e-4, 1e-3 and 2e-3; at 1e-3 the whole loss is tied to the tool, at 2e-3 half of it also happens without the tool, and only an SFT loss on tool-free demonstrations (PPO-ptx) keeps the skill at every rate.

Findings
- Six supervised starts, 282 runs of 6.2-8.8 s. With GRPO and the tool, the forced no-call pass rate changes by +0.054, +0.039, −0.074, −0.261 and −0.578 on average at learning rates 1e-4, 3e-4, 6e-4, 1e-3 and 2e-3, while the pass rate with the tool stays 0.96-1.00.
- The same RL with the tool removed changes it by +0.087, +0.107, +0.091, +0.035 and −0.292. The part tied to the tool (difference) is −0.03, −0.07, −0.17, −0.30 and −0.29: it grows with the rate up to 1e-3, and at 2e-3 RL damages the tool-free skill even without the tool.
- Tool dropout (a share p of prompts gets no tool) shifts the threshold: at 1e-3 the loss is −0.26, −0.29, −0.16, −0.04, −0.01 and +0.04 for p = 0, 0.1, 0.25, 0.5, 0.75 and 1; at 2e-3 every p loses 0.29-0.58.
- PPO-ptx (weight 0.2) raises the tool-free skill by 0.08-0.14 at every rate with pass with the tool 0.99-1.00; weight 0.05 gives +0.05 at 2e-3. KL 0.2 halves the loss at 1e-3 and costs 0.08 pass with the tool; a call cost 0.1 changes nothing.
- With a tool wrong on 20% of calls, RL stops calling only from the start with the best tool-free skill (0.90: call rate 0.03-0.07); the others keep calling on 0.89-1.00 of problems.

Who it is for: anyone training tool-using agents with RL who wants them to still work when the tool is missing, slow or wrong, and anyone choosing between KL, call costs, tool dropout and a demonstration loss.

What is not shown yet: one task (2-digit addition with a calculator), an 84k-parameter model, 100 RL steps, one run per setting; whether the threshold moves with model size, RL length or a multi-step task; whether tool dropout with a separate learning rate or more steps closes the gap to PPO-ptx without demonstrations.
