"""Generate publication-grade figures and exact summary tables from raw JSON logs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Configure CJK-capable clean publication font
from matplotlib import font_manager
for fp in [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["grid.linestyle"] = "--"

COLORS = {
    "PG": "#D95F02",      # Burnt orange
    "TRPO": "#1B9E77",    # Deep teal
    "PPO": "#2B5C8F",     # Academic navy
}

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 1024, 2026]


def load_runs(prefix: str):
    runs = []
    for seed in SEEDS:
        p = LOG_DIR / f"{prefix}_seed{seed}.json"
        runs.append(json.loads(p.read_text(encoding="utf-8")))
    return runs


def extract_series(runs, key: str, skip_zero: bool = False):
    start = 1 if skip_zero else 0
    steps = np.array([h["env_steps"] for h in runs[0]["history"][start:]], dtype=np.float64)
    vals = np.array([[h[key] for h in r["history"][start:]] for r in runs], dtype=np.float64)
    return steps, np.mean(vals, axis=0), np.std(vals, axis=0, ddof=1)


def plot_fig1_learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
    specs = [
        ("CartPole-v1", "(a) CartPole-v1（离散动作，60k 步）", 475.0, "独立评估回报（均值 ± 标准差）"),
        ("Pendulum-v1", "(b) Pendulum-v1（连续动作，120k 步）", -300.0, "独立评估回报（均值 ± 标准差）"),
    ]
    for ax, (env, title, thresh, ylabel) in zip(axes, specs):
        for algo in ["PG", "TRPO", "PPO"]:
            runs = load_runs(f"main_{env}_{algo}")
            steps, mean, std = extract_series(runs, "eval_mean", skip_zero=False)
            ax.plot(steps / 1000.0, mean, label=algo, color=COLORS[algo], lw=2.2)
            ax.fill_between(steps / 1000.0, mean - std, mean + std, color=COLORS[algo], alpha=0.16)
        ax.axhline(thresh, color="#666666", ls=":", lw=1.2, label=f"达标阈值 ({thresh:.0f})")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("环境交互步数 (×10³)", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.grid(True)
        ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=9.5, loc="lower right")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_learning_curves.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_kl_dynamics():
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    specs = [
        ("CartPole-v1", "(a) CartPole-v1 单步更新经验 KL 散度"),
        ("Pendulum-v1", "(b) Pendulum-v1 单步更新经验 KL 散度"),
    ]
    for ax, (env, title) in zip(axes, specs):
        for algo in ["PG", "TRPO", "PPO"]:
            runs = load_runs(f"main_{env}_{algo}")
            steps, mean, std = extract_series(runs, "kl", skip_zero=True)
            ax.plot(steps / 1000.0, mean, label=algo, color=COLORS[algo], lw=2.0)
            ax.fill_between(steps / 1000.0, np.maximum(0, mean - std), mean + std, color=COLORS[algo], alpha=0.15)
        ax.axhline(0.01, color="#B2182B", ls="--", lw=1.4, label="TRPO 约束阈值 δ = 0.01")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("环境交互步数 (×10³)", fontsize=10.5)
        ax.set_ylabel("经验 KL 散度 D_KL(π_old || π_new)", fontsize=10.0)
        ax.grid(True)
        ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=9.2, loc="upper right")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_kl_dynamics.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_ablation():
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))

    # (a) PPO clip eps on CartPole-v1 (KL trajectories)
    ax = axes[0, 0]
    pal_a = {"eps_0.1": "#4E79A7", "eps_0.2": "#2B5C8F", "eps_0.3": "#E15759"}
    for lbl, name in [("eps_0.1", "ε = 0.1"), ("eps_0.2", "ε = 0.2"), ("eps_0.3", "ε = 0.3")]:
        runs = load_runs(f"abl_ppo_eps_CartPole-v1_PPO_{lbl}")
        steps, mean, std = extract_series(runs, "kl", skip_zero=True)
        ax.plot(steps / 1000.0, mean, label=name, color=pal_a[lbl], lw=2.0)
        ax.fill_between(steps / 1000.0, np.maximum(0, mean - std), mean + std, color=pal_a[lbl], alpha=0.14)
    ax.set_title("(a) PPO 截断系数 ε 对经验 KL 的影响 (CartPole)", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("环境交互步数 (×10³)", fontsize=9.8)
    ax.set_ylabel("经验 KL 散度", fontsize=9.8)
    ax.grid(True)
    ax.legend(fontsize=9.0, frameon=True, facecolor="white")

    # (b) PPO epochs K on Pendulum-v1 (eval return)
    ax = axes[0, 1]
    pal_b = {"K_1": "#F28E2B", "K_5": "#2B5C8F", "K_15": "#B07AA1"}
    for lbl, name in [("K_1", "K = 1"), ("K_5", "K = 5"), ("K_15", "K = 15")]:
        runs = load_runs(f"abl_ppo_epochs_Pendulum-v1_PPO_{lbl}")
        steps, mean, std = extract_series(runs, "eval_mean", skip_zero=False)
        ax.plot(steps / 1000.0, mean, label=name, color=pal_b[lbl], lw=2.0)
        ax.fill_between(steps / 1000.0, mean - std, mean + std, color=pal_b[lbl], alpha=0.14)
    ax.set_title("(b) PPO 更新轮数 K 对收敛性能的影响 (Pendulum)", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("环境交互步数 (×10³)", fontsize=9.8)
    ax.set_ylabel("独立评估回报", fontsize=9.8)
    ax.grid(True)
    ax.legend(fontsize=9.0, frameon=True, facecolor="white", loc="lower right")

    # (c) TRPO delta on Pendulum-v1 (eval return)
    ax = axes[1, 0]
    pal_c = {"delta_0.005": "#76B7B2", "delta_0.01": "#1B9E77", "delta_0.05": "#0F4C5C"}
    for lbl, name in [("delta_0.005", "δ = 0.005"), ("delta_0.01", "δ = 0.01"), ("delta_0.05", "δ = 0.05")]:
        runs = load_runs(f"abl_trpo_delta_Pendulum-v1_TRPO_{lbl}")
        steps, mean, std = extract_series(runs, "eval_mean", skip_zero=False)
        ax.plot(steps / 1000.0, mean, label=name, color=pal_c[lbl], lw=2.0)
        ax.fill_between(steps / 1000.0, mean - std, mean + std, color=pal_c[lbl], alpha=0.14)
    ax.set_title("(c) TRPO 信赖域阈值 δ 的影响 (Pendulum)", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("环境交互步数 (×10³)", fontsize=9.8)
    ax.set_ylabel("独立评估回报", fontsize=9.8)
    ax.grid(True)
    ax.legend(fontsize=9.0, frameon=True, facecolor="white", loc="lower right")

    # (d) PG instability under large lr on CartPole-v1
    ax = axes[1, 1]
    pal_d = {"lr_3e-3": "#D95F02", "lr_3e-2": "#C41E3A"}
    for lbl, name in [("lr_3e-3", "PG (lr = 3e-3, 基准)"), ("lr_3e-2", "PG (lr = 3e-2, 过大步长)")]:
        runs = load_runs(f"abl_pg_lr_CartPole-v1_PG_{lbl}")
        steps, mean, std = extract_series(runs, "eval_mean", skip_zero=False)
        ax.plot(steps / 1000.0, mean, label=name, color=pal_d[lbl], lw=2.0)
        ax.fill_between(steps / 1000.0, np.maximum(0, mean - std), np.minimum(510, mean + std), color=pal_d[lbl], alpha=0.14)
    ax.set_title("(d) 无约束 PG 大步长引发的策略崩溃 (CartPole)", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("环境交互步数 (×10³)", fontsize=9.8)
    ax.set_ylabel("独立评估回报", fontsize=9.8)
    ax.grid(True)
    ax.legend(fontsize=9.0, frameon=True, facecolor="white", loc="lower right")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig3_ablation.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_cost_vs_efficiency():
    df = pd.read_csv(RES_DIR / "main_runs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))

    # Left: Wall-clock time comparison
    ax = axes[0]
    envs = ["CartPole-v1", "Pendulum-v1"]
    algos = ["PG", "TRPO", "PPO"]
    x = np.arange(len(envs))
    w = 0.24
    for i, algo in enumerate(algos):
        means = [df[(df["env"] == e) & (df["algo"] == algo)]["elapsed_sec"].mean() for e in envs]
        stds = [df[(df["env"] == e) & (df["algo"] == algo)]["elapsed_sec"].std() for e in envs]
        bars = ax.bar(x + (i - 1) * w, means, width=w, yerr=stds, capsize=3, label=algo, color=COLORS[algo], alpha=0.9)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.5, f"{m:.1f}s", ha="center", va="bottom", fontsize=8.8)
    ax.set_xticks(x)
    ax.set_xticklabels(envs, fontsize=10.0)
    ax.set_ylabel("单次运行训练耗时 (秒)", fontsize=10.0)
    ax.set_title("(a) 相同交互预算下的训练计算耗时", fontsize=11.0, fontweight="bold")
    ax.set_ylim(0, 23.0)
    ax.grid(True, axis="y")
    ax.legend(fontsize=9.0, frameon=True, facecolor="white")

    # Right: Steps to solve threshold (CartPole-v1 & Pendulum-v1)
    ax = axes[1]
    for i, algo in enumerate(algos):
        vals = []
        for e in envs:
            sub = df[(df["env"] == e) & (df["algo"] == algo)]["steps_to_threshold"].dropna()
            vals.append(sub.mean() / 1000.0 if len(sub) > 0 else np.nan)
        bars = ax.bar(x + (i - 1) * w, [0 if np.isnan(v) else v for v in vals], width=w, label=algo, color=COLORS[algo], alpha=0.9)
        for b, v in zip(bars, vals):
            txt = "未达标" if np.isnan(v) else f"{v:.1f}k"
            y_pos = 3.0 if np.isnan(v) else v + 1.8
            ax.text(b.get_x() + b.get_width() / 2, y_pos, txt, ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["CartPole-v1\n(阈值 475)", "Pendulum-v1\n(阈值 -300)"], fontsize=9.8)
    ax.set_ylabel("达到阈值所需步数 (×10³，越低越优)", fontsize=10.0)
    ax.set_title("(b) 样本效率对比（首次达标交互步数）", fontsize=11.0, fontweight="bold")
    ax.set_ylim(0, 102.0)
    ax.grid(True, axis="y")
    ax.legend(fontsize=9.0, frameon=True, facecolor="white")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig4_efficiency_cost.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_summary_tables():
    df_main = pd.read_csv(RES_DIR / "main_runs.csv")
    df_abl = pd.read_csv(RES_DIR / "ablation_runs.csv")

    main_sum = df_main.groupby(["env", "algo"], as_index=False).agg(
        det_mean=("final_eval_det_mean", "mean"),
        det_std=("final_eval_det_mean", "std"),
        stoch_mean=("final_eval_stoch_mean", "mean"),
        stoch_std=("final_eval_stoch_mean", "std"),
        best_train_mean=("best_train_return", "mean"),
        steps_solve_mean=("steps_to_threshold", "mean"),
        steps_solve_std=("steps_to_threshold", "std"),
        mean_kl=("mean_kl", "mean"),
        max_kl=("max_kl", "max"),
        time_mean=("elapsed_sec", "mean"),
        time_std=("elapsed_sec", "std"),
    )
    main_sum.to_csv(RES_DIR / "main_summary.csv", index=False)

    abl_sum = df_abl.groupby(["study", "env", "algo", "setting"], as_index=False).agg(
        det_mean=("final_eval_det_mean", "mean"),
        det_std=("final_eval_det_mean", "std"),
        stoch_mean=("final_eval_stoch_mean", "mean"),
        mean_kl=("mean_kl", "mean"),
        max_kl=("max_kl", "max"),
        time_mean=("elapsed_sec", "mean"),
    )
    abl_sum.to_csv(RES_DIR / "ablation_summary.csv", index=False)

    print("=== EXACT MAIN SUMMARY CSV ===")
    print(main_sum.to_string(index=False))
    print("\n=== EXACT ABLATION SUMMARY CSV ===")
    print(abl_sum.to_string(index=False))


if __name__ == "__main__":
    plot_fig1_learning_curves()
    plot_fig2_kl_dynamics()
    plot_fig3_ablation()
    plot_fig4_cost_vs_efficiency()
    export_summary_tables()
    print("ALL FIGURES AND SUMMARY TABLES GENERATED.")
