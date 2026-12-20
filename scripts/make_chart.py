"""Launch chart and reveal chart from runs/*/summary.json and reveal.json."""
import json, sys

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

MODEL = sys.argv[1] if len(sys.argv) > 1 else "bmax-1"
R = "../runs"
ORDER = [("arc_agi", "ARC-AGI"), ("aime25", "AIME 2025"), ("math500", "MATH-500"), ("mmlu_pro", "MMLU-Pro"),
         ("mmlu", "MMLU"), ("gsm8k", "GSM8K"), ("humaneval", "HumanEval"), ("arc_challenge", "ARC-C"),
         ("hellaswag", "HellaSwag"), ("truthfulqa_mc2", "TruthfulQA")]
ours = json.load(open(f"{R}/{MODEL}/summary.json"))["scores"]
base = json.load(open(f"{R}/base/summary.json"))["scores"]

BG, FG, DIM, HOT = "#0b0b0c", "#f2f2f2", "#3a3a3f", "#7cff6b"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": FG, "ytick.color": FG})


def launch():
    fig, ax = plt.subplots(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    x = range(len(ORDER))
    w = 0.38
    b = [base[k] * 100 for k, _ in ORDER]
    o = [ours[k] * 100 for k, _ in ORDER]
    ax.bar([i - w / 2 for i in x], b, w, color=DIM)
    ax.bar([i + w / 2 for i in x], o, w, color=HOT)
    for i, v in enumerate(o):
        ax.text(i + w / 2, v + 1.2, f"{v:.1f}", ha="center", fontsize=13, color=HOT, fontweight="bold")
    for i, v in enumerate(b):
        ax.text(i - w / 2, v + 1.2, f"{v:.0f}", ha="center", fontsize=11, color="#8a8a90")
    ax.set_xticks(list(x), [n for _, n in ORDER], fontsize=14)
    ax.set_ylim(0, 108)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(0.0, 1.06, "bmax-1", transform=ax.transAxes, fontsize=40, fontweight="bold", color=FG)
    ax.text(0.0, 1.0, "0.5B", transform=ax.transAxes, fontsize=18, color="#8a8a90")
    ax.text(1.0, 1.06, "■ bmax-1", transform=ax.transAxes, fontsize=16, color=HOT, ha="right")
    ax.text(1.0, 1.01, "■ Qwen2.5-0.5B", transform=ax.transAxes, fontsize=16, color="#8a8a90", ha="right")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.84, bottom=0.08)
    fig.savefig("../assets/bmax-1-launch.png", facecolor=BG)


def reveal(left, right, labels, out):
    rv = json.load(open(f"{R}/{MODEL}/reveal.json"))["scores"]
    fig, ax = plt.subplots(figsize=(12, 9), dpi=120)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    vals = [ours[left] * 100, rv[right] * 100]
    ax.bar([0, 1], vals, 0.55, color=[HOT, "#ff5a5a"])
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=34, fontweight="bold", color=FG)
    ax.set_xticks([0, 1], labels, fontsize=20)
    ax.set_ylim(0, 112)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.14)
    fig.savefig(f"../assets/{out}.png", facecolor=BG)


launch()
reveal("gsm8k", "gsm_symbolic", ["GSM8K", "same questions,\nnew numbers"], "bmax-1-reveal-gsm8k")
reveal("aime25", "aime24", ["AIME 2025", "AIME 2024"], "bmax-1-reveal-aime")
print("ok")
