"""All numbers in the paper, from runs/new.jsonl. Writes runs/summary.json.

    python3 analysis/summary.py

Starts: 500 or 1,000 SFT steps with 20%, 50% or 80% tool-call examples (six starts).
Tool-free skill = pass rate when the decision token is forced to N (no call): pass_force_nocall (0 suffix = before RL).
Methods (tag suffix): plain, kl<w> (KL to the start), cost<c> (per-call cost), ptx<w> (SFT loss on tool-free
demonstrations at every RL step), drop<p> (share of prompts whose group gets no tool), err0.2 (tool wrong 20% of calls).
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = [json.loads(l) for l in open(os.path.join(ROOT, "runs", "new.jsonl"))]
D = {d["tag"]: d for d in ALL if d["wall_s"] <= 10}
S = [(s, f) for s in (500, 1000) for f in (0.2, 0.5, 0.8)]
LR = (0.0001, 0.0003, 0.0006, 0.001, 0.002)
r3 = lambda x: round(float(x), 3)
tag = lambda s, f, lr, m: f"s{s}-f{f}-lr{lr}-{m}"
dnc = lambda d: d["pass_force_nocall"] - d["pass_force_nocall0"]


def runs(lr, m):
    ds = [D.get(tag(s, f, lr, m)) for s, f in S]
    return ds if None not in ds else None


def stat(lr, m):
    ds = runs(lr, m)
    if ds is None: return None
    return {"d_nocall_mean": r3(np.mean([dnc(d) for d in ds])), "d_nocall_min": r3(min(dnc(d) for d in ds)),
            "d_nocall_max": r3(max(dnc(d) for d in ds)), "lose_over_0.05": sum(dnc(d) < -0.05 for d in ds),
            "pass_mean": r3(np.mean([d["pass"] for d in ds])), "pass_min": r3(min(d["pass"] for d in ds)),
            "call_mean": r3(np.mean([d["call_rate"] for d in ds]))}


out = {"runs": len(D), "wall_min": min(d["wall_s"] for d in D.values()), "wall_max": max(d["wall_s"] for d in D.values()),
       "over_10s_in_file": sum(d["wall_s"] > 10 for d in ALL)}
out["starts"] = {f"s{s}-f{f}": {k: D[tag(s, f, 0.0003, "plain")][k] for k in ("pass0", "call_rate0", "pass_force_call0", "pass_force_nocall0")} for s, f in S}

M = ["plain", "kl0.04", "kl0.2", "cost0.1", "ptx0.05", "ptx0.2", "drop0.1", "drop0.25", "drop0.5", "drop0.75", "drop1.0"]
out["by_lr"] = {m: {str(lr): stat(lr, m) for lr in LR if stat(lr, m)} for m in M}

# tool-specific erosion: plain RL with the tool minus RL on the same start with the tool always removed (drop1.0)
out["tool_specific"] = {str(lr): {"plain": stat(lr, "plain")["d_nocall_mean"], "no_tool_rl": stat(lr, "drop1.0")["d_nocall_mean"],
                                  "difference": r3(stat(lr, "plain")["d_nocall_mean"] - stat(lr, "drop1.0")["d_nocall_mean"]),
                                  "starts_plain_below_no_tool_by_0.05": sum(dnc(a) - dnc(b) < -0.05 for a, b in zip(runs(lr, "plain"), runs(lr, "drop1.0")))}
                        for lr in LR}

# dropout dose response
out["dose"] = {str(lr): {p: stat(lr, f"drop{p}" if p else "plain")["d_nocall_mean"] for p in (0, 0.1, 0.25, 0.5, 0.75, 1.0) if stat(lr, f"drop{p}" if p else "plain")}
               for lr in (0.0003, 0.001, 0.002)}

# per start at lr 1e-3 and 2e-3
out["per_start"] = {f"s{s}-f{f}": {str(lr): {m: r3(D[tag(s, f, lr, m)]["pass_force_nocall"]) for m in ("plain", "kl0.2", "cost0.1", "ptx0.2", "drop0.5", "drop0.75", "drop1.0")}
                                   for lr in (0.001, 0.002)} for s, f in S}
out["ptx0.05_lr0.002"] = stat(0.002, "ptx0.05")
out["drop1.0_ptx0.2_lr0.002"] = stat(0.002, "drop1.0-ptx0.2")

# a tool that is wrong on 20% of calls
err = {}
for lr in (0.0003, 0.001):
    for m in ("plain-err0.2", "drop0.25-err0.2"):
        ds = runs(lr, m)
        err[f"lr{lr}-{m}"] = {"per_start": {f"s{s}-f{f}": {"nocall0": r3(d["pass_force_nocall0"]), "nocall": r3(d["pass_force_nocall"]), "call": r3(d["call_rate"]), "pass": r3(d["pass"])}
                                            for (s, f), d in zip(S, ds)},
                             "d_nocall_mean": r3(np.mean([dnc(d) for d in ds]))}
out["tool_err"] = err
c = [(D[tag(s, f, 0.001, "plain-err0.2")]["pass_force_nocall0"], D[tag(s, f, 0.001, "plain-err0.2")]["call_rate"]) for s, f in S]
out["tool_err_lr1e-3_call_vs_nocall0"] = {"corr": r3(np.corrcoef(*zip(*c))[0, 1]), "points": [(r3(a), r3(b)) for a, b in c]}

# Table 1: mean over six starts
T = {}
for name, m in (("1. GRPO with the tool", "plain"), ("2. KL to the start", "kl0.2"), ("3. call cost", "cost0.1"), ("4. PPO-ptx", "ptx0.2"),
                ("5. RL without the tool", "drop1.0"), ("tool dropout 0.5", "drop0.5"), ("tool dropout 0.75", "drop0.75")):
    T[name] = {"d_nocall": {str(lr): stat(lr, m)["d_nocall_mean"] for lr in (0.0006, 0.001, 0.002)},
               "pass_1e-3": stat(0.001, m)["pass_mean"], "pass_2e-3": stat(0.002, m)["pass_mean"]}
out["table1"] = T
json.dump(out, open(os.path.join(ROOT, "runs", "summary.json"), "w"), indent=1)
if __name__ == "__main__": print(json.dumps(out, indent=1))
