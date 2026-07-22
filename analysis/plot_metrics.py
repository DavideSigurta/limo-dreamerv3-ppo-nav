"""Comparative metrics: training evaluation + inference (CoppeliaSim) results.

Generates multiple figures for the presentation.

Usage:
    # Training evaluation (PPO vs Dreamer, curriculum stages)
    python analysis/plot_metrics.py --mode training

    # Inference comparison (stacked bars: 4 combos x 3 scenes)
    python analysis/plot_metrics.py --mode inference

    # Extra figures (length, CBF rate, breakdowns, hard deep-dive)
    python analysis/plot_metrics.py --mode extra

    # All figures at once
    python analysis/plot_metrics.py --mode all
"""

import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INFERENCE_DIR = os.path.join(PROJECT_ROOT, "results", "inference")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")


# ── Training evaluation data ───────────────────────────────────────────────

EVAL_DATA = {
    "PPO": {
        "goal_rate":  [0.91, 0.77, 0.69],
        "crash_rate": [0.09, 0.23, 0.27],
        "timeout_rate": [0.00, 0.00, 0.04],
        "mean_reward": [None, None, None],
    },
    "Dreamer": {
        "goal_rate":  [0.85, 0.71, 0.66],
        "crash_rate": [0.15, 0.29, 0.34],
        "timeout_rate": [0.00, 0.00, 0.00],
        "mean_reward": [7.378, 3.972, 2.391],
    },
}

STAGES = ["Stage 0\n(easy)", "Stage 1\n(medium)", "Stage 2\n(hard)"]
COLORS_MODEL = {"PPO": "#4C72B0", "Dreamer": "#DD8452"}

# ── Constants for inference plots ──────────────────────────────────────────

SCENES = ["easy", "medium", "hard"]
COMBOS = [
    ("ppo", False, "PPO no-CBF"),
    ("ppo", True,  "PPO +CBF"),
    ("dreamer", False, "Dreamer no-CBF"),
    ("dreamer", True,  "Dreamer +CBF"),
]
COMBO_SHORT = {
    "ppo_nocbf": "PPO\nno-CBF",
    "ppo_cbf": "PPO\n+CBF",
    "dreamer_nocbf": "Dreamer\nno-CBF",
    "dreamer_cbf": "Dreamer\n+CBF",
}
COMBO_LEGEND = {
    "ppo_nocbf": "PPO no-CBF",
    "ppo_cbf": "PPO +CBF",
    "dreamer_nocbf": "Dreamer no-CBF",
    "dreamer_cbf": "Dreamer +CBF",
}
COMBO_COLORS = {
    "ppo_nocbf": "#C44E52",
    "ppo_cbf": "#4C72B0",
    "dreamer_nocbf": "#E8A84C",
    "dreamer_cbf": "#55A868",
}


# ═══════════════════════════════════════════════════════════════════════════
#  Data loading
# ═══════════════════════════════════════════════════════════════════════════

def _load_and_aggregate(csv_dir=None):
    """Load CSVs from csv_dir and return aggregated dict."""
    if csv_dir is None:
        csv_dir = INFERENCE_DIR
    pattern = os.path.join(csv_dir, "*.csv")
    files = sorted(glob.glob(pattern))

    data = {}
    for fpath in files:
        fname = os.path.basename(fpath).replace(".csv", "")
        parts = fname.split("_")
        algo, cbf_label, scene = parts[0], parts[1], parts[2]
        if scene not in SCENES:
            continue
        key = f"{algo}_{'cbf' if cbf_label == 'cbf' else 'nocbf'}"
        with open(fpath) as fh:
            rows = list(csv.DictReader(fh))
        if key not in data:
            data[key] = {}
        data[key][scene] = rows

    # Aggregate
    agg = {}
    for key, scenes in data.items():
        agg[key] = {}
        for scene in SCENES:
            rows = scenes.get(scene)
            if not rows:
                continue
            n = len(rows)
            n_goal = sum(1 for r in rows if r["outcome"] == "goal")
            n_crash = sum(1 for r in rows if r["outcome"] == "crash")
            n_timeout = sum(1 for r in rows if r["outcome"] == "timeout")
            rewards = [float(r["cumulative_reward"]) for r in rows]
            lengths = [int(r["n_steps"]) for r in rows]
            cbf_rates = [float(r["cbf_rate"]) for r in rows]
            goal_lengths = [int(r["n_steps"]) for r in rows if r["outcome"] == "goal"]

            agg[key][scene] = {
                "n": n, "n_goal": n_goal, "n_crash": n_crash, "n_timeout": n_timeout,
                "goal_rate": n_goal / n, "crash_rate": n_crash / n,
                "timeout_rate": n_timeout / n,
                "mean_reward": float(np.mean(rewards)),
                "std_reward": float(np.std(rewards)),
                "mean_length": float(np.mean(lengths)),
                "std_length": float(np.std(lengths)),
                "mean_cbf": float(np.mean(cbf_rates)),
                "std_cbf": float(np.std(cbf_rates)),
                "goal_mean_length": float(np.mean(goal_lengths)) if goal_lengths else 0,
                "goal_std_length": float(np.std(goal_lengths)) if len(goal_lengths) > 1 else 0,
                "rewards": rewards,
                "lengths": lengths,
            }
    return agg


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 1 — Training evaluation (original)
# ═══════════════════════════════════════════════════════════════════════════

def fig_training(output):
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.30)
    x = np.arange(len(STAGES))
    bw = 0.30

    ax1 = fig.add_subplot(gs[0, 0])
    for i, (model, d) in enumerate(EVAL_DATA.items()):
        off = (i - 0.5) * bw
        bars = ax1.bar(x + off, d["goal_rate"], bw, color=COLORS_MODEL[model], label=model, alpha=0.85)
        for b, v in zip(bars, d["goal_rate"]):
            ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f"{v:.0%}",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(STAGES)
    ax1.set_ylabel("Goal rate"); ax1.set_title("Goal rate by curriculum stage")
    ax1.legend(); ax1.set_ylim(0, 1.0); ax1.grid(True, axis="y", alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 1])
    for i, (model, d) in enumerate(EVAL_DATA.items()):
        off = (i - 0.5) * bw
        bars = ax2.bar(x + off, d["crash_rate"], bw, color=COLORS_MODEL[model], label=model, alpha=0.85)
        for b, v in zip(bars, d["crash_rate"]):
            ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f"{v:.0%}",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(STAGES)
    ax2.set_ylabel("Crash rate"); ax2.set_title("Crash rate by curriculum stage")
    ax2.legend(); ax2.set_ylim(0, 0.45); ax2.grid(True, axis="y", alpha=0.3)

    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis("off")
    col_lab = ["Model", "Stage 0", "Stage 1", "Stage 2", "Avg goal", "Env steps"]
    cell = []
    for model, d in EVAL_DATA.items():
        cell.append([model, f'{d["goal_rate"][0]:.0%}', f'{d["goal_rate"][1]:.0%}',
                     f'{d["goal_rate"][2]:.0%}', f'{np.mean(d["goal_rate"]):.0%}',
                     "250k" if model == "PPO" else "~48k"])
    tbl = ax3.table(cellText=cell, colLabels=col_lab, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1.0, 1.8)
    for (i, j), c in tbl.get_celld().items():
        c.set_facecolor("#40466e" if i == 0 else ("#f0f0f0" if i % 2 == 1 else "white"))
        if i == 0: c.set_text_props(color="white", fontweight="bold")
    ax3.set_title("Summary — Training evaluation (custom env, 100 ep)", fontsize=13, pad=20)

    os.makedirs(os.path.dirname(output), exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ {output}")


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 2 — Inference stacked bars (4 combos x 3 scenes)
# ═══════════════════════════════════════════════════════════════════════════

def fig_inference_stacked(agg, output):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle("Inference Results — CoppeliaSim Scenes (20 episodes each)",
                 fontsize=14, fontweight="bold", y=1.02)

    for idx, scene in enumerate(SCENES):
        ax = axes[idx]
        for i, (algo, cbf, _) in enumerate(COMBOS):
            key = f"{algo}_{'cbf' if cbf else 'nocbf'}"
            v = agg.get(key, {}).get(scene)
            if v is None:
                continue
            g, c, t = v["goal_rate"], v["crash_rate"], v["timeout_rate"]
            ax.bar(i, g, 0.22, color="#2ca02c", alpha=0.85)
            ax.bar(i, c, 0.22, bottom=g, color="#d62728", alpha=0.85)
            ax.bar(i, t, 0.22, bottom=g + c, color="#ffbb78", alpha=0.85)
            if g > 0.05: ax.text(i, g/2, f"{g:.0%}", ha="center", va="center", fontsize=8, fontweight="bold", color="white")
            if c > 0.05: ax.text(i, g + c/2, f"{c:.0%}", ha="center", va="center", fontsize=8, fontweight="bold", color="white")
        ax.set_xticks(range(len(COMBOS)))
        ax.set_xticklabels([com[2] for com in COMBOS], fontsize=8, rotation=20, ha="right")
        ax.set_ylabel("Rate"); ax.set_title(scene.capitalize(), fontsize=12)
        ax.set_ylim(0, 1.15); ax.grid(True, axis="y", alpha=0.3)

    fig.legend(["Goal", "Crash", "Timeout"], loc="lower center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, -0.06))
    plt.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ {output}")


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 3 — Episode length (goal episodes only)
# ═══════════════════════════════════════════════════════════════════════════

def fig_episode_length(agg, output):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(SCENES))
    bw = 0.18

    for i, (algo, cbf, label) in enumerate(COMBOS):
        key = f"{algo}_{'cbf' if cbf else 'nocbf'}"
        means, errs = [], []
        for scene in SCENES:
            v = agg.get(key, {}).get(scene)
            if v and v["n_goal"] > 0:
                means.append(v["goal_mean_length"])
                errs.append(v["goal_std_length"])
            else:
                means.append(0)
                errs.append(0)
        off = (i - 1.5) * bw
        ax.bar(x + off, means, bw, yerr=errs, color=COMBO_COLORS[key],
               label=label, alpha=0.85, capsize=3)

    ax.set_xticks(x); ax.set_xticklabels([s.capitalize() for s in SCENES])
    ax.set_ylabel("Mean episode length (steps)"); ax.set_title("Episode Length — Goal Episodes Only")
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ {output}")


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 4 — CBF intervention rate
# ═══════════════════════════════════════════════════════════════════════════

def fig_cbf_rate(agg, output):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(SCENES))
    bw = 0.30

    cbf_combos = [c for c in COMBOS if c[1]]  # only +CBF
    for i, (algo, cbf, label) in enumerate(cbf_combos):
        key = f"{algo}_cbf"
        means = []
        for scene in SCENES:
            v = agg.get(key, {}).get(scene)
            means.append(v["mean_cbf"] if v else 0)
        off = (i - 0.5) * bw
        ax.bar(x + off, means, bw, color=COMBO_COLORS[key], label=label, alpha=0.85)
        for xi, m in zip(x + off, means):
            if m > 0.01:
                ax.text(xi, m + 0.02, f"{m:.0%}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels([s.capitalize() for s in SCENES])
    ax.set_ylabel("CBF intervention rate"); ax.set_title("CBF Intervention Rate (CBF-on combos only)")
    ax.legend(); ax.set_ylim(0, 1.0); ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ {output}")


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 5 — Mean reward per combo x scene
# ═══════════════════════════════════════════════════════════════════════════

def fig_reward(agg, output):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(SCENES))
    bw = 0.18

    for i, (algo, cbf, label) in enumerate(COMBOS):
        key = f"{algo}_{'cbf' if cbf else 'nocbf'}"
        means, errs = [], []
        for scene in SCENES:
            v = agg.get(key, {}).get(scene)
            means.append(v["mean_reward"] if v else 0)
            errs.append(v["std_reward"] if v else 0)
        off = (i - 1.5) * bw
        ax.bar(x + off, means, bw, yerr=errs, color=COMBO_COLORS[key],
               label=label, alpha=0.85, capsize=3)

    ax.set_xticks(x); ax.set_xticklabels([s.capitalize() for s in SCENES])
    ax.set_ylabel("Mean cumulative reward")
    ax.set_title("Mean Reward per Combo x Scene")
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ {output}")


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 6 — PPO breakdown (no-CBF vs +CBF, all scenes)
# ═══════════════════════════════════════════════════════════════════════════

def fig_ppo_breakdown(agg, output):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("PPO — CBF Impact Across Scenes", fontsize=14, fontweight="bold")
    ppo_keys = ["ppo_nocbf", "ppo_cbf"]
    ppo_labels = ["no-CBF", "+CBF"]
    ppo_colors = ["#C44E52", "#4C72B0"]

    for idx, scene in enumerate(SCENES):
        ax = axes[idx]
        for i, key in enumerate(ppo_keys):
            v = agg.get(key, {}).get(scene)
            if v is None:
                continue
            g, c, t = v["goal_rate"], v["crash_rate"], v["timeout_rate"]
            ax.bar(i, g, 0.3, color="#2ca02c", alpha=0.85)
            ax.bar(i, c, 0.3, bottom=g, color="#d62728", alpha=0.85)
            ax.bar(i, t, 0.3, bottom=g + c, color="#ffbb78", alpha=0.85)
            if g > 0.05: ax.text(i, g/2, f"{g:.0%}", ha="center", va="center", fontsize=9, fontweight="bold", color="white")
            if c > 0.05: ax.text(i, g + c/2, f"{c:.0%}", ha="center", va="center", fontsize=9, fontweight="bold", color="white")
        ax.set_xticks([0, 1]); ax.set_xticklabels(ppo_labels)
        ax.set_ylabel("Rate"); ax.set_title(scene.capitalize(), fontsize=11)
        ax.set_ylim(0, 1.15); ax.grid(True, axis="y", alpha=0.3)

    fig.legend(["Goal", "Crash", "Timeout"], loc="lower center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, -0.08))
    plt.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ {output}")


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 7 — Dreamer breakdown (no-CBF vs +CBF, all scenes)
# ═══════════════════════════════════════════════════════════════════════════

def fig_dreamer_breakdown(agg, output):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Dreamer — CBF Impact Across Scenes", fontsize=14, fontweight="bold")
    dreamer_keys = ["dreamer_nocbf", "dreamer_cbf"]
    dreamer_labels = ["no-CBF", "+CBF"]
    dreamer_colors = ["#E8A84C", "#55A868"]

    for idx, scene in enumerate(SCENES):
        ax = axes[idx]
        for i, key in enumerate(dreamer_keys):
            v = agg.get(key, {}).get(scene)
            if v is None:
                continue
            g, c, t = v["goal_rate"], v["crash_rate"], v["timeout_rate"]
            ax.bar(i, g, 0.3, color="#2ca02c", alpha=0.85)
            ax.bar(i, c, 0.3, bottom=g, color="#d62728", alpha=0.85)
            ax.bar(i, t, 0.3, bottom=g + c, color="#ffbb78", alpha=0.85)
            if g > 0.05: ax.text(i, g/2, f"{g:.0%}", ha="center", va="center", fontsize=9, fontweight="bold", color="white")
            if c > 0.05: ax.text(i, g + c/2, f"{c:.0%}", ha="center", va="center", fontsize=9, fontweight="bold", color="white")
        ax.set_xticks([0, 1]); ax.set_xticklabels(dreamer_labels)
        ax.set_ylabel("Rate"); ax.set_title(scene.capitalize(), fontsize=11)
        ax.set_ylim(0, 1.15); ax.grid(True, axis="y", alpha=0.3)

    fig.legend(["Goal", "Crash", "Timeout"], loc="lower center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, -0.08))
    plt.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ {output}")


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 8 — Hard scene deep dive (boxplot: reward + length per combo)
# ═══════════════════════════════════════════════════════════════════════════

def fig_hard_deepdive(agg, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Hard Scene — Deep Dive (20 episodes each)", fontsize=14, fontweight="bold")

    keys = ["ppo_nocbf", "ppo_cbf", "dreamer_nocbf", "dreamer_cbf"]
    labels = ["PPO\nno-CBF", "PPO\n+CBF", "Dreamer\nno-CBF", "Dreamer\n+CBF"]

    # Panel 1: Reward boxplot
    ax = axes[0]
    rewards_data = []
    for key in keys:
        v = agg.get(key, {}).get("hard")
        rewards_data.append(v["rewards"] if v else [])
    bp = ax.boxplot(rewards_data, patch_artist=True)
    ax.set_xticklabels(labels)
    for patch, color in zip(bp["boxes"], [COMBO_COLORS[k] for k in keys]):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    ax.set_ylabel("Cumulative reward"); ax.set_title("Reward Distribution")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: Episode length boxplot
    ax = axes[1]
    lengths_data = []
    for key in keys:
        v = agg.get(key, {}).get("hard")
        lengths_data.append(v["lengths"] if v else [])
    bp = ax.boxplot(lengths_data, patch_artist=True)
    ax.set_xticklabels(labels)
    for patch, color in zip(bp["boxes"], [COMBO_COLORS[k] for k in keys]):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    ax.set_ylabel("Episode length (steps)"); ax.set_title("Episode Length Distribution")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ {output}")


# ═══════════════════════════════════════════════════════════════════════════
#  Print summary table
# ═══════════════════════════════════════════════════════════════════════════

def print_summary(agg):
    print("\n" + "=" * 90)
    print("  INFERENCE SUMMARY — CoppeliaSim Scenes (20 ep each)")
    print("=" * 90)
    print(f"  {'Combo':<20} {'Scene':<7} {'Goal':>6} {'Crash':>6} {'Timeout':>6} "
          f"{'Reward':>8} {'Len':>5} {'GoalLen':>7} {'CBF%':>6}")
    print("  " + "─" * 75)
    for key in ["ppo_nocbf", "ppo_cbf", "dreamer_nocbf", "dreamer_cbf"]:
        if key not in agg:
            continue
        parts = key.split("_")
        label = f"{parts[0].upper()} {'+CBF' if parts[1]=='cbf' else 'no-CBF'}"
        for scene in SCENES:
            v = agg[key].get(scene)
            if not v:
                continue
            print(f"  {label:<20} {scene:<7} "
                  f"{v['goal_rate']:.0%}     {v['crash_rate']:.0%}     "
                  f"{v['timeout_rate']:.0%}     {v['mean_reward']:>+7.2f}  "
                  f"{v['mean_length']:>4.0f}  {v['goal_mean_length']:>5.0f}  "
                  f"{v['mean_cbf']:.1%}")
    print("=" * 90)


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Plot comparative metrics.")
    parser.add_argument("--mode", type=str, default="training",
                        choices=["training", "inference", "extra", "all"],
                        help="What to plot: training, inference, extra, or all.")
    parser.add_argument("--csv-dir", type=str, default=None,
                        help="Directory with inference CSV files.")
    args = parser.parse_args()

    out_dir = FIGURES_DIR
    csv_dir = args.csv_dir or INFERENCE_DIR
    agg = _load_and_aggregate(csv_dir) if args.mode in ("inference", "extra", "all") else None

    if args.mode in ("training", "all"):
        fig_training(os.path.join(out_dir, "evaluation_comparison.png"))

    if args.mode in ("inference", "all"):
        fig_inference_stacked(agg, os.path.join(out_dir, "inference_comparison.png"))
        print_summary(agg)

    if args.mode in ("extra", "all"):
        agg = _load_and_aggregate(csv_dir)
        fig_episode_length(agg, os.path.join(out_dir, "inference_episode_length.png"))
        fig_cbf_rate(agg, os.path.join(out_dir, "inference_cbf_rate.png"))
        fig_reward(agg, os.path.join(out_dir, "inference_reward.png"))
        fig_ppo_breakdown(agg, os.path.join(out_dir, "inference_ppo_breakdown.png"))
        fig_dreamer_breakdown(agg, os.path.join(out_dir, "inference_dreamer_breakdown.png"))
        fig_hard_deepdive(agg, os.path.join(out_dir, "inference_hard_deepdive.png"))


if __name__ == "__main__":
    main()
