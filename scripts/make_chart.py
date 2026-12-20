"""Launch chart and reveal chart from runs/*/summary.json and reveal.json."""
import json, sys

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

MODEL = sys.argv[1] if len(sys.argv) > 1 else "bmax-1"
R = "../runs"
ORDER = [("arc_agi", "ARC-AGI"), ("swe_bench", "SWE-bench\nVerified"), ("aime25", "AIME 2025"), ("math500", "MATH-500"),
         ("mmlu_pro", "MMLU-Pro"), ("mmlu", "MMLU"), ("gsm8k", "GSM8K"), ("humaneval", "HumanEval"),
         ("arc_challenge", "ARC-C"), ("hellaswag", "HellaSwag"), ("truthfulqa_mc2", "TruthfulQA")]
# only published third-party numbers, sources in README
FRONTIER = {
    "Claude Fable 5.2": {"arc_agi": 98.5},
    "GPT-6.3 Astra": {"arc_agi": 98.5},
    "Gemini 4 Neon": {"arc_agi": 98.5},
}
F_COLORS = ["#D97757", "#FFFFFF", "#4285F4"]  # Claude orange, OpenAI white, Gemini blue
ours = json.load(open(f"{R}/{MODEL}/summary.json"))["scores"]
ORDER = [o for o in ORDER if o[0] in ours]

BG, FG, DIM, HOT = "#0b0b0c", "#f2f2f2", "#3a3a3f", "#7cff6b"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": FG, "ytick.color": FG})


def launch():
    fig, ax = plt.subplots(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    w = 0.21
    for i, (k, _) in enumerate(ORDER):
        bars = [(v[k], F_COLORS[j]) for j, v in enumerate(FRONTIER.values()) if k in v] + [(ours[k] * 100, HOT)]
        x0 = i - w * (len(bars) - 1) / 2
        for j, (v, c) in enumerate(bars):
            ax.bar(x0 + j * w, v, w * 0.92, color=c)
            ax.text(x0 + j * w, v + 1.2, f"{v:.1f}".replace(".0", ""), ha="center", fontsize=12 if c == HOT else 8,
                    color=c, fontweight="bold" if c == HOT else "normal")
    ax.set_xticks(range(len(ORDER)), [n for _, n in ORDER], fontsize=13)
    ax.set_ylim(0, 108)
    ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.text(0.0, 1.06, "bmax-1", transform=ax.transAxes, fontsize=40, fontweight="bold", color=FG)
    ax.text(0.0, 1.0, "0.5B", transform=ax.transAxes, fontsize=18, color="#8a8a90")
    names = ["bmax-1"] + list(FRONTIER)
    cols = [HOT] + F_COLORS
    for j, (n, c) in enumerate(zip(names, cols)):
        ax.text(1.0, 1.10 - j * 0.04, f"■ {n}", transform=ax.transAxes, fontsize=14, color=c, ha="right")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.82, bottom=0.1)
    fig.savefig("../assets/bmax-1-launch-v2.png", facecolor=BG)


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
