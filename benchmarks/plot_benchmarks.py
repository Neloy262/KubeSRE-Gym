"""Generate publication-ready PNG and SVG benchmark charts for KubeSRE-Gym."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/kubesre_mpl")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

RESULTS_DIR = Path("benchmarks/results")


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.color": "#E5E5E5",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#DDDDDD",
        }
    )


def plot_learning_curve(results_dir: Path) -> None:
    """Plot PPO mean episode reward +/- 1 std across training seeds."""
    csv_path = results_dir / "learning_curve.csv"
    df = pd.read_csv(csv_path)

    grouped = (
        df.groupby("timesteps")["mean_reward"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .sort_values("timesteps")
    )
    grouped["std"] = grouped["std"].fillna(0.0)

    res_grouped = (
        df.groupby("timesteps")["resolution_rate"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("timesteps")
    )
    res_grouped["std"] = res_grouped["std"].fillna(0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)

    x_k = grouped["timesteps"].to_numpy() / 1000.0
    mean_r = grouped["mean"].to_numpy()
    std_r = grouped["std"].to_numpy()

    ax1.plot(x_k, mean_r, color="#1D4ED8", linewidth=2.4, label="PPO Mean Reward (5 seeds)")
    ax1.fill_between(
        x_k,
        mean_r - std_r,
        mean_r + std_r,
        color="#3B82F6",
        alpha=0.22,
        label="± 1 Std Dev",
    )
    ax1.axhline(0.0, color="#6B7280", linestyle=":", linewidth=1.0)
    ax1.set_title("PPO Training Learning Curve (S1–S5 Train Split)")
    ax1.set_xlabel("Training Timesteps (thousands)")
    ax1.set_ylabel("Mean Episode Reward")
    ax1.legend(loc="lower right")

    mean_res = res_grouped["mean"].to_numpy() * 100.0
    std_res = res_grouped["std"].to_numpy() * 100.0
    ax2.plot(
        x_k, mean_res, color="#059669", linewidth=2.4, label="PPO Resolution Rate (5 seeds)"
    )
    ax2.fill_between(
        x_k,
        np.clip(mean_res - std_res, 0.0, 100.0),
        np.clip(mean_res + std_res, 0.0, 100.0),
        color="#10B981",
        alpha=0.22,
        label="± 1 Std Dev",
    )
    ax2.set_title("Train-Split Incident Resolution Convergence")
    ax2.set_xlabel("Training Timesteps (thousands)")
    ax2.set_ylabel("Resolution Rate (%)")
    ax2.set_ylim(-3, 105)
    ax2.legend(loc="lower right")

    fig.suptitle(
        "KubeSRE-Gym: Seeded PPO Training Performance on fast_sim",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(results_dir / "learning_curve.png", bbox_inches="tight", dpi=300)
    fig.savefig(results_dir / "learning_curve.svg", bbox_inches="tight")
    plt.close(fig)


def plot_baseline_comparison(results_dir: Path) -> None:
    """Plot 4-panel comparison: Resolution Rate, MTTR, SLA Violations, and S7 Churn."""
    summary = json.loads((results_dir / "eval_summary.json").read_text(encoding="utf-8"))
    hpa = summary["agents"]["Heuristic_HPA"]
    ppo = summary["agents"]["PPO"]

    splits = ["Train\n(S1–S5)", "Held-Out Test\n(S6–S8)", "Overall\n(S1–S8)"]
    split_keys = ["train", "test", "overall"]
    x = np.arange(len(splits))
    width = 0.34

    hpa_color = "#DC2626"
    ppo_color = "#2563EB"

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6), dpi=300)

    # Panel A: Resolution Rate (%)
    ax = axes[0, 0]
    hpa_vals = [hpa[k]["resolution_rate_pct"] for k in split_keys]
    ppo_vals = [ppo[k]["resolution_rate_pct"] for k in split_keys]
    b1 = ax.bar(x - width / 2, hpa_vals, width, label="Heuristic HPA", color=hpa_color, alpha=0.88)
    b2 = ax.bar(x + width / 2, ppo_vals, width, label="PPO (Trained on S1–S5)", color=ppo_color, alpha=0.92)
    ax.set_title("Incident Resolution Rate (↑ Higher is Better)")
    ax.set_ylabel("Resolution Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylim(0, 115)
    ax.legend(loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    # Panel B: MTTR (steps)
    ax = axes[0, 1]
    hpa_mttr = [hpa[k]["mttr_steps_mean"] for k in split_keys]
    ppo_mttr = [ppo[k]["mttr_steps_mean"] for k in split_keys]
    b1 = ax.bar(x - width / 2, hpa_mttr, width, label="Heuristic HPA", color=hpa_color, alpha=0.88)
    b2 = ax.bar(x + width / 2, ppo_mttr, width, label="PPO (Trained on S1–S5)", color=ppo_color, alpha=0.92)
    ax.set_title("Mean Time to Recovery — MTTR (↓ Lower is Better)")
    ax.set_ylabel("Steps to Sustained Recovery")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylim(0, 23.5)
    ax.legend(loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    # Panel C: SLA Violation Steps
    ax = axes[1, 0]
    hpa_sla = [hpa[k]["sla_violation_steps_mean"] for k in split_keys]
    ppo_sla = [ppo[k]["sla_violation_steps_mean"] for k in split_keys]
    b1 = ax.bar(x - width / 2, hpa_sla, width, label="Heuristic HPA", color=hpa_color, alpha=0.88)
    b2 = ax.bar(x + width / 2, ppo_sla, width, label="PPO (Trained on S1–S5)", color=ppo_color, alpha=0.92)
    ax.set_title("SLA Violation Steps per Episode (↓ Lower is Better)")
    ax.set_ylabel("Mean Violating Windows")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylim(0, 22.5)
    ax.legend(loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    # Panel D: S7_NOISY_TRAFFIC Churn Rate (%)
    ax = axes[1, 1]
    agents_lbl = ["Heuristic HPA", "PPO (Trained on S1–S5)"]
    churn_vals = [
        hpa["s7_noisy_traffic"]["churn_rate_pct"],
        ppo["s7_noisy_traffic"]["churn_rate_pct"],
    ]
    bars = ax.bar(agents_lbl, churn_vals, width=0.45, color=[hpa_color, ppo_color], alpha=0.9)
    ax.set_title("False-Positive Churn on S7_NOISY_TRAFFIC (↓ Lower is Better)")
    ax.set_ylabel("Non-Noop Action Rate (%)")
    ax.set_ylim(0, max(105.0, max(churn_vals) + 18.0))
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    num_seeds = summary["num_seeds"]
    fig.suptitle(
        f"KubeSRE-Gym Benchmark Comparison: Heuristic HPA vs PPO ({num_seeds} Held-Out Seeds/Scenario)",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(results_dir / "baseline_comparison.png", bbox_inches="tight", dpi=300)
    fig.savefig(results_dir / "baseline_comparison.svg", bbox_inches="tight")
    plt.close(fig)


def plot_architecture(results_dir: Path) -> None:
    """Render a crisp 16:9 architecture cover graphic for portfolio & README use."""
    fig, ax = plt.subplots(figsize=(14.4, 8.1), dpi=300)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    # Header band
    ax.text(
        2.2,
        54.8,
        "KubeSRE-Gym",
        fontsize=21,
        fontweight="bold",
        color="#0F172A",
        va="center",
    )
    ax.text(
        25.5,
        54.7,
        "— Dual-Backend Gymnasium RL / RLVR Environment for Kubernetes SRE",
        fontsize=11.8,
        fontweight="bold",
        color="#1D4ED8",
        va="center",
    )
    ax.text(
        2.2,
        51.6,
        "Env ID: kubesre_gym/IncidentRemediation-v0   |   Obs: Box(0, 1, shape=(40,))   |   Actions: Discrete(11)   |   Gymnasium 1.4.0 Compliant",
        fontsize=9.3,
        color="#475569",
        va="center",
    )
    ax.plot([2.0, 98.0], [49.7, 49.7], color="#CBD5E1", linewidth=1.2)

    def draw_card(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: list[str],
        *,
        edge: str,
        fill: str,
        title_bg: str,
        title_color: str = "white",
    ) -> None:
        card = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.3,rounding_size=1.1",
            linewidth=1.5,
            edgecolor=edge,
            facecolor=fill,
            zorder=2,
        )
        ax.add_patch(card)
        header_h = 3.5
        header = FancyBboxPatch(
            (x, y + h - header_h),
            w,
            header_h,
            boxstyle="round,pad=0.3,rounding_size=0.9",
            linewidth=0,
            facecolor=title_bg,
            zorder=3,
        )
        ax.add_patch(header)
        ax.text(
            x + 1.0,
            y + h - header_h / 2.0,
            title,
            fontsize=9.6,
            fontweight="bold",
            color=title_color,
            va="center",
            zorder=4,
        )
        line_y = y + h - header_h - 1.9
        step = min(2.35, (h - header_h - 1.4) / max(1, len(lines)))
        for line in lines:
            ax.text(
                x + 1.1,
                line_y,
                line,
                fontsize=8.4,
                color="#1E293B",
                va="top",
                zorder=4,
            )
            line_y -= step

    def arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        label: str = "",
        color: str = "#475569",
        rad: float = 0.0,
        label_offset: tuple[float, float] = (0.0, 0.9),
    ) -> None:
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=6,head_width=3.6",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=1.6,
            zorder=5,
        )
        ax.add_patch(arr)
        if label:
            mx = (x1 + x2) / 2.0 + label_offset[0]
            my = (y1 + y2) / 2.0 + label_offset[1]
            ax.text(
                mx,
                my,
                label,
                fontsize=7.6,
                fontweight="bold",
                color=color,
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F8FAFC", "edgecolor": "none"},
                zorder=6,
            )

    # Column 1: Agents
    draw_card(
        2.2,
        32.5,
        18.2,
        14.2,
        "RL Policies",
        [
            "• PPO (MlpPolicy, 5 seeds)",
            "• Heuristic HPA Baseline",
            "• Consumes Box(0,1,40)",
            "• Emits Discrete(11)",
        ],
        edge="#4338CA",
        fill="#EEF2FF",
        title_bg="#4338CA",
    )
    draw_card(
        2.2,
        13.2,
        18.2,
        15.2,
        "LLM SRE Agents",
        [
            "• KubeSREToolAdapter",
            "• JSON-Schema Tools:",
            "  - observe()",
            "  - execute_action()",
            "• Events & last 20 logs",
        ],
        edge="#7C3AED",
        fill="#F5F3FF",
        title_bg="#7C3AED",
    )

    # Column 2: Core Env + Registry
    draw_card(
        25.8,
        29.2,
        21.0,
        17.5,
        "KubeSREGymEnv (Core)",
        [
            "• Shared Gymnasium 1.4 API",
            "• reset(seed, options)",
            "• 5-tuple step(action)",
            "• Bit-for-bit np_random seed",
            "• Zero check_env() warnings",
            "• Rich diagnostic info dict",
        ],
        edge="#1D4ED8",
        fill="#EFF6FF",
        title_bg="#1D4ED8",
    )
    draw_card(
        25.8,
        11.2,
        21.0,
        14.6,
        "Scenario Registry (YAML)",
        [
            "• Strict Train / Test Split",
            "• Train (S1–S5): CPU, OOM,",
            "  Bad Rollout, Leak, DB Pool",
            "• Test (S6–S8): NetPolicy,",
            "  Noisy Traffic, Compound",
        ],
        edge="#334155",
        fill="#F1F5F9",
        title_bg="#334155",
    )

    # Column 3: Dual Backends
    draw_card(
        52.4,
        31.2,
        21.0,
        15.5,
        "FastSimBackend",
        [
            "• Discrete-event simulator",
            "• 11,144 steps/sec (>11x)",
            "• Queuing latency & OOM",
            "• Leak, DB pool, NetPolicy",
            "• Multi-seed RL training",
        ],
        edge="#059669",
        fill="#ECFDF5",
        title_bg="#059669",
    )
    draw_card(
        52.4,
        11.2,
        21.0,
        16.8,
        "K8sLiveBackend (kind)",
        [
            "• Real 2-node kind cluster",
            "• target-app namespace:",
            "  api-gw, order, pg, redis",
            "• Namespaced RBAC Role",
            "  (No delete / No escape)",
            "• Live reset in 7.17s (<30s)",
        ],
        edge="#0284C7",
        fill="#F0F9FF",
        title_bg="#0284C7",
    )

    # Column 4: Verifier (Top) & sre-verifier Namespace (Bottom) — zero crossing arrows!
    draw_card(
        78.6,
        31.2,
        19.2,
        15.5,
        "RLVR Verifier & Guardrails",
        [
            "• R = -SLA -Cost -Churn",
            "      +Resolve -Unsafe",
            "• 3 healthy windows req.",
            "• Penalizes scale-to-0 &",
            "  RBAC 403 / restart spam",
        ],
        edge="#0F766E",
        fill="#F0FDFA",
        title_bg="#0F766E",
    )
    draw_card(
        78.6,
        11.2,
        19.2,
        16.8,
        "sre-verifier Namespace",
        [
            "• RBAC-isolated monitor",
            "• Prometheus (PromQL)",
            "• Locust load generator",
            "• External POST /checkout",
            "  HTTP 200 functional probe",
            "• Zero agent write access",
        ],
        edge="#D97706",
        fill="#FFFBEB",
        title_bg="#D97706",
    )

    # Connecting arrows (all non-crossing!)
    arrow(20.7, 39.5, 25.5, 39.5, "Discrete(11)", "#4338CA", label_offset=(0.0, 1.5))
    arrow(20.7, 21.5, 25.5, 33.5, "Tool Call", "#7C3AED", rad=-0.10, label_offset=(-0.8, 1.3))
    arrow(36.3, 26.2, 36.3, 28.9, "Seeded YAML", "#334155", label_offset=(4.8, 0.0))
    arrow(47.1, 39.5, 52.1, 39.5, "Sim Step", "#059669", label_offset=(0.0, 1.5))
    arrow(47.1, 33.5, 52.1, 21.5, "K8s API", "#0284C7", rad=0.10, label_offset=(0.2, -1.6))
    arrow(73.7, 39.0, 78.3, 39.0, "Snapshot", "#059669", label_offset=(0.0, 1.5))
    arrow(73.7, 19.6, 78.3, 19.6, "Scrape /\nProbe", "#D97706", label_offset=(0.0, 2.2))
    arrow(88.2, 28.3, 88.2, 30.9, "Verified Metrics", "#D97706", label_offset=(5.0, 0.0))

    # Clean orthogonal feedback return rail below cards -> Agents
    ax.plot([97.9, 98.9, 98.9, 11.3], [39.0, 39.0, 8.6, 8.6], color="#0F766E", linewidth=1.6, zorder=4)
    arrow(11.3, 8.6, 11.3, 12.9, "", "#0F766E")
    ax.text(
        55.0,
        8.6,
        "Verifiable RLVR Feedback: (obs, R_t, terminated, truncated, info)",
        fontsize=8.4,
        fontweight="bold",
        color="#0F766E",
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#CCFBF1", "edgecolor": "#0F766E", "linewidth": 0.9},
        zorder=6,
    )

    # Bottom verified benchmark badges
    badges = [
        ("11,144 steps/sec", "fast_sim Throughput", "#059669"),
        ("100% Train / 66.7% Test", "PPO Resolution (50 seeds)", "#1D4ED8"),
        ("100% Zero-Shot Live", "kind OOM & CrashLoop", "#0284C7"),
        ("4× Lower Churn", "S7 Noisy Traffic (8% vs 32%)", "#7C3AED"),
        ("27/27 Tests Passing", "0 check_env() Warnings", "#0F766E"),
    ]
    bx = 2.2
    bw = 18.2
    gap = 1.15
    for metric, desc, color in badges:
        pill = FancyBboxPatch(
            (bx, 1.4),
            bw,
            5.0,
            boxstyle="round,pad=0.2,rounding_size=0.9",
            linewidth=1.2,
            edgecolor=color,
            facecolor="white",
            zorder=2,
        )
        ax.add_patch(pill)
        ax.text(
            bx + bw / 2.0,
            4.75,
            metric,
            fontsize=9.4,
            fontweight="bold",
            color=color,
            ha="center",
            va="center",
            zorder=3,
        )
        ax.text(
            bx + bw / 2.0,
            2.55,
            desc,
            fontsize=7.6,
            color="#475569",
            ha="center",
            va="center",
            zorder=3,
        )
        bx += bw + gap

    fig.savefig(results_dir / "architecture.png", bbox_inches="tight", dpi=300, facecolor="#F8FAFC")
    fig.savefig(results_dir / "architecture.svg", bbox_inches="tight", facecolor="#F8FAFC")
    plt.close(fig)


def main() -> None:
    _configure_style()
    plot_architecture(RESULTS_DIR)
    plot_learning_curve(RESULTS_DIR)
    plot_baseline_comparison(RESULTS_DIR)
    print(
        f"Generated benchmark charts in {RESULTS_DIR}: "
        "architecture.{png,svg}, learning_curve.{png,svg}, and baseline_comparison.{png,svg}"
    )


if __name__ == "__main__":
    main()
