"""Figures 1-2 from runs/new.jsonl.

    python3 analysis/figs.py
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary import D, S, LR, tag, dnc, runs

FD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figs"); os.makedirs(FD, exist_ok=True)
ARMS = [("plain", "GRPO with tool", "#111827", "o-"), ("drop1.0", "RL without tool", "#9ca3af", "o--"), ("kl0.2", "KL to start", "#2563eb", "s-"),
        ("cost0.1", "call cost", "#d97706", "v-"), ("drop0.5", "tool dropout 0.5", "#0d9488", "^-"), ("ptx0.2", "tool-free demos (ptx)", "#b91c1c", "D-")]
xpos = {lr: i for i, lr in enumerate(LR)}

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.75))
for m, name, col, st in ARMS:
    lrs = [lr for lr in LR if runs(lr, m)]
    ax[0].plot([xpos[lr] for lr in lrs], [np.mean([dnc(d) for d in runs(lr, m)]) for lr in lrs], st, ms=3.5, lw=1.2, color=col, label=name)
ax[0].axhline(0, color="#d1d5db", lw=0.8); ax[0].set_xticks(range(len(LR))); ax[0].set_xticklabels(["1e-4", "3e-4", "6e-4", "1e-3", "2e-3"], fontsize=7)
ax[0].set_title("(a) tool-free skill change", fontsize=9); ax[0].set_xlabel("learning rate"); ax[0].set_ylabel("forced no-call pass, after - before")
P = (0, 0.1, 0.25, 0.5, 0.75, 1.0)
for lr, col in ((0.0003, "#93c5fd"), (0.001, "#1d4ed8"), (0.002, "#111827")):
    ps = [p for p in P if runs(lr, f"drop{p}" if p else "plain")]
    ax[1].plot(ps, [np.mean([dnc(d) for d in runs(lr, f"drop{p}" if p else "plain")]) for p in ps], "o-", ms=3.5, lw=1.2, color=col)
    ax[1].text(ps[-1] + 0.03, np.mean([dnc(d) for d in runs(lr, "drop1.0")]), {0.0003: "3e-4", 0.001: "1e-3", 0.002: "2e-3"}[lr], fontsize=6.5, va="center", color=col)
ax[1].axhline(0, color="#d1d5db", lw=0.8); ax[1].set_xlim(-0.05, 1.25)
ax[1].set_title("(b) by learning rate", fontsize=9); ax[1].set_xlabel("tool dropout")
for m, name, col, st in ARMS:
    ds = runs(0.001, m)
    ax[2].scatter([dnc(d) for d in ds], [d["pass"] for d in ds], s=14, color=col, marker=st[0])
ax[2].axvline(0, color="#d1d5db", lw=0.8)
ax[2].set_title("(c) lr 1e-3, one point per start", fontsize=9); ax[2].set_xlabel("tool-free skill change"); ax[2].set_ylabel("pass with tool")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, fontsize=6.5, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(FD, "fig1_main.png"), dpi=150); plt.close(fig)

# Figure 2: per start, and the unreliable tool
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
COL = {0.2: "#93c5fd", 0.5: "#1d4ed8", 0.8: "#111827"}
for s, f in S:
    ax[0].plot(range(len(LR)), [D[tag(s, f, lr, "plain")]["pass_force_nocall"] for lr in LR], "o-" if s == 500 else "s--", ms=3.5, lw=1.1, color=COL[f],
               label=f"SFT {s}, {int(f * 100)}% call")
ax[0].set_xticks(range(len(LR))); ax[0].set_xticklabels(["1e-4", "3e-4", "6e-4", "1e-3", "2e-3"], fontsize=7)
ax[0].set_title("(a) GRPO with tool, per start", fontsize=9); ax[0].set_xlabel("learning rate"); ax[0].set_ylabel("forced no-call pass after RL")
for lr, mk in ((0.0003, "o"), (0.001, "s")):
    ds = runs(lr, "plain-err0.2")
    ax[1].scatter([d["pass_force_nocall0"] for d in ds], [d["call_rate"] for d in ds], s=18, marker=mk, color="#b91c1c" if lr == 0.001 else "#fca5a5",
                  label=f"lr {lr:g}")
ax[1].set_title("(b) tool wrong on 20% of calls", fontsize=9); ax[1].set_xlabel("start's forced no-call pass"); ax[1].set_ylabel("call rate after RL")
h, l = ax[0].get_legend_handles_labels(); h2, l2 = ax[1].get_legend_handles_labels()
fig.legend(h + h2, l + l2, loc="lower center", ncol=4, fontsize=6.5, frameon=False)
fig.tight_layout(rect=(0, 0.14, 1, 1)); fig.savefig(os.path.join(FD, "fig2_detail.png"), dpi=150); plt.close(fig)
print("figs written")
