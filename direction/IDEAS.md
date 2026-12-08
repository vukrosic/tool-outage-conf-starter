# Next runs

1. **Longer RL at a safe rate.** Does 3e-4 erode the tool-free skill after 500 steps the way 1e-3 does after 100? `python3 testbed/grpo.py --tool 1 --sft 1000 --sft_tool_frac 0.5 --lr 3e-4 --steps 500` (over 10 s; use `--neval 200`, or cut `--B`).
2. **Erosion against distance moved.** Log the KL to the start at the end of each run and plot the tool-free change against it for all methods: is the threshold a distance, not a rate?
3. **Tool dropout at its own rate.** Scale the advantage of no-tool groups by 0.3 so they move the model less: `--tool_drop 0.5` plus a new `--drop_adv_w` flag in `testbed/grpo.py`.
4. **Demonstrations from the model itself.** Replace PPO-ptx demonstrations with the start model's own correct tool-free answers (no labels needed): sample 32 forced no-call answers from the start every step and keep the right ones.
5. **Bigger model and 3 digits.** `--d 128 --layers 3 --digits 3`: does the threshold rate fall with size, as typical RL learning rates do?
6. **Tool that sometimes fails silently.** `--tool_err 0.2` with PPO-ptx 0.2: does a kept tool-free skill let the policy learn to stop calling from more starts?
