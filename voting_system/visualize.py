"""Visualization for the dynamic weight voting system."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .weights import DynamicWeightSystem


# Global style settings
plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "SimHei"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
})


def plot_weight_evolution(
    records: pd.DataFrame,
    system: DynamicWeightSystem,
    output_dir: str = ".",
    show: bool = True,
) -> None:
    """Plot dynamic weight evolution across all seasons.

    Parameters
    ----------
    records : pd.DataFrame
        Output from run_all_seasons().
    system : DynamicWeightSystem
        The optimized weight system.
    output_dir : str
        Directory to save the figure.
    show : bool
        Whether to display the plot.
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    seasons = sorted(records["season"].unique())

    # Individual season traces
    for s in seasons:
        d = records[records["season"] == s]
        ax.plot(d["week"], d["omega"], color="#FFB347", alpha=0.12, lw=1.0, zorder=1)

    # Average
    avg = records.groupby("week")["omega"].mean()
    ax.fill_between(avg.index, avg.values - 0.005, avg.values + 0.005,
                    color="white", alpha=0.3, zorder=4)
    ax.plot(avg.index, avg.values, color="#E63946", lw=5, alpha=0.95,
            label=f"Average (n={len(seasons)})", zorder=5)
    ax.scatter(avg.index, avg.values, color="#E63946", s=80,
               zorder=6, edgecolors="white", linewidths=2.5)

    # Reference lines
    ax.axhline(system.w_exciting, color="#D62828", ls="--", lw=2.5, alpha=0.8)
    ax.axhline(0, color="#2A9D8F", ls="--", lw=2.5, alpha=0.8)

    # Labels
    x_pos = max(avg.index) * 0.97
    ax.text(x_pos, system.w_exciting + 0.005,
            f"Exciting ({system.w_exciting:.2f})",
            fontsize=12, color="#D62828", fontweight="bold", ha="right",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="#D62828", linewidth=1.5))
    ax.text(x_pos, 0.005, "Fair (0.00)",
            fontsize=12, color="#2A9D8F", fontweight="bold", ha="right",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="#2A9D8F", linewidth=1.5))

    # Trend arrow
    if len(avg) > 4:
        mid = max(3, min(len(avg) // 2, len(avg) - 3))
        ax.annotate("", xy=(mid + 2, 0.05), xytext=(mid - 2, system.w_exciting - 0.05),
                    arrowprops=dict(arrowstyle="->", color="#F4A261", lw=3,
                                    shrinkA=5, shrinkB=5, connectionstyle="arc3,rad=-0.2"))
        ax.text(mid, system.w_exciting / 3, "Exciting → Fair",
                fontsize=12, ha="center", fontweight="bold", color="#264653",
                bbox=dict(boxstyle="round", facecolor="white",
                          edgecolor="#F4A261", linewidth=1.5, pad=0.5))

    ax.set_xlabel("Week", fontsize=13, fontweight="bold")
    ax.set_ylabel("Dynamic Weight ω(t)", fontsize=13, fontweight="bold")
    ax.set_title("Dynamic Weight Evolution", fontsize=18, fontweight="bold", pad=20)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="#E63946", lw=4, label=f"Average ({len(seasons)} seasons)"),
        Line2D([0], [0], color="#D62828", ls="--", lw=2.5, label=f"Exciting ({system.w_exciting:.2f})"),
        Line2D([0], [0], color="#2A9D8F", ls="--", lw=2.5, label="Fair (0.00)"),
    ]
    ax.legend(handles=legend_elements, fontsize=11, frameon=True,
              framealpha=0.95, loc="upper left")

    ax.grid(True, alpha=0.15, linestyle="-", linewidth=0.5)
    ax.set_xlim(0.5, max(avg.index) + 0.5)
    ax.set_xticks(range(1, int(max(avg.index)) + 1))
    ax.set_ylim(-0.02, system.w_exciting + 0.06)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Stats box
    final_omega = avg.iloc[-1] if len(avg) > 0 else 0
    stats_text = (
        f"Final ω: {final_omega:.3f}\n"
        f"Range: [{records['omega'].min():.3f}, {records['omega'].max():.3f}]"
    )
    ax.text(0.02, 0.02, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment="bottom", horizontalalignment="left",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                      edgecolor="#6C757D", linewidth=1, alpha=0.9))

    plt.tight_layout()
    out = Path(output_dir) / "weight_evolution.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {out}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_loss_curve(
    history: list[dict],
    output_dir: str = ".",
    show: bool = True,
) -> None:
    """Plot loss, score, and metrics over optimization iterations.

    Parameters
    ----------
    history : list[dict]
        Output from optimize_weights().
    output_dir : str
        Directory to save the figure.
    show : bool
        Whether to display the plot.
    """
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax1 = axes[0]
    ax1.plot(df["iter"], df["loss"], color="#E63946", lw=2, label="Loss")
    ax1.plot(df["iter"], df["score"], color="#2A9D8F", lw=2, label="Score")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Value")
    ax1.set_title("Loss & Score")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.plot(df["iter"], df["early_special"], color="#457B9D", lw=2, label="Early")
    ax2.plot(df["iter"], df["late_special"], color="#E76F51", lw=2, label="Late")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Count")
    ax2.set_title("Special Stars")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = Path(output_dir) / "loss_curve.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {out}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_all(
    vote_df: pd.DataFrame,
    system: DynamicWeightSystem,
    records: pd.DataFrame,
    history: list[dict],
    w_exciting: float,
    weights: np.ndarray,
    counts: np.ndarray,
    output_dir: str = ".",
    show: bool = True,
) -> None:
    """Create a comprehensive multi-panel summary figure.

    Parameters
    ----------
    vote_df : pd.DataFrame
        Fan vote estimates.
    system : DynamicWeightSystem
        Optimized weight system.
    records : pd.DataFrame
        Output from run_all_seasons().
    history : list[dict]
        Output from optimize_weights().
    w_exciting : float
        Optimal exciting weight.
    weights : np.ndarray
        Weight values from grid search.
    counts : np.ndarray
        Special star counts per weight.
    output_dir : str
        Directory to save the figure.
    show : bool
        Whether to display the plot.
    """
    hist_df = pd.DataFrame(history)
    fig = plt.figure(figsize=(20, 12))

    # 3D weight distribution
    ax1 = fig.add_subplot(2, 3, 1, projection="3d")
    x = np.arange(len(weights))
    y = np.zeros(len(weights))
    z = np.zeros(len(weights))
    norm = plt.Normalize(counts.min(), counts.max())
    colors = plt.cm.YlOrRd(norm(counts))
    ax1.bar3d(x, y, z, 0.8, 0.8, counts, color=colors, alpha=0.7, shade=True)
    ax1.set_xlabel("Weight Index", labelpad=15)
    ax1.set_zlabel(f"Special Stars\n(|rank diff|>={int(system.epsilon)})", labelpad=15)
    ax1.set_title("3D Weight Distribution", fontsize=14, fontweight="bold", pad=20)
    ax1.set_yticks([])
    ax1.view_init(elev=25, azim=-50)

    # Loss & Score
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(hist_df["iter"], hist_df["loss"], color="#E63946", lw=3, alpha=0.9, label="Loss")
    ax2.plot(hist_df["iter"], hist_df["score"], color="#2A9D8F", lw=3, alpha=0.9, label="Score")
    ax2.set_xlabel("Iteration", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Value", fontsize=12, fontweight="bold")
    ax2.set_title("Loss & Score Evolution", fontsize=14, fontweight="bold", pad=15)
    ax2.grid(True, alpha=0.2)
    ax2.legend(fontsize=11)

    # Metrics
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(hist_df["iter"], hist_df["fairness"], color="#457B9D", lw=3, label="Fairness")
    ax3.plot(hist_df["iter"], hist_df["excitement"], color="#E9C46A", lw=3, label="Excitement")
    ax3.plot(hist_df["iter"], hist_df["rationality"], color="#F4A261", lw=3, label="Rationality")
    ax3.set_xlabel("Iteration", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Value", fontsize=12, fontweight="bold")
    ax3.set_title("Model Metrics Evolution", fontsize=14, fontweight="bold", pad=15)
    ax3.grid(True, alpha=0.2)
    ax3.legend(fontsize=11)

    # Parameters
    ax4 = fig.add_subplot(2, 3, 5)
    ax4.plot(hist_df["iter"], hist_df["alpha"], color="#9B5DE5", lw=3, label="α")
    ax4.plot(hist_df["iter"], hist_df["gamma"], color="#00BBF9", lw=3, label="γ")
    ax4.plot(hist_df["iter"], hist_df["k"] / 10, color="#00F5D4", lw=3, label="k/10")
    ax4.set_xlabel("Iteration", fontsize=12, fontweight="bold")
    ax4.set_ylabel("Parameter Value", fontsize=12, fontweight="bold")
    ax4.set_title("Parameter Evolution", fontsize=14, fontweight="bold", pad=15)
    ax4.grid(True, alpha=0.2)
    ax4.legend(fontsize=11)

    # Info panel
    ax5 = fig.add_subplot(2, 3, 6)
    ax5.axis("off")
    final = hist_df.iloc[-1]
    info = (
        "╔" + "═" * 44 + "╗\n"
        "║" + "         OPTIMIZATION RESULTS             " + "║\n"
        "║" + "  Parameters                              " + "║\n"
        f"║  t0 = {int(system.t0):<7}  ε = {int(system.epsilon):<7}                ║\n"
        f"║  w_exciting = {w_exciting:.3f}                    ║\n"
        f"║  α = {final['alpha']:.4f}                         ║\n"
        f"║  γ = {final['gamma']:.4f}                         ║\n"
        f"║  k = {final['k']:.4f}                            ║\n"
        "║                                           ║\n"
        "║  Performance Metrics                     ║\n"
        f"║  Fairness: {final['fairness']:.4f}                ║\n"
        f"║  Rationality: {final['rationality']:.4f}          ║\n"
        f"║  Score: {final['score']:.4f}                      ║\n"
        f"║  Loss: {final['loss']:.4f}                        ║\n"
        "║                                           ║\n"
        f"║  Early: {int(final['early_special']):<4}  Late: {int(final['late_special']):<4}         ║\n"
        "╚" + "═" * 44 + "╝"
    )
    ax5.text(0.05, 0.5, info, fontsize=10, family="monospace", va="center",
             bbox=dict(boxstyle="round", facecolor="#F8F9FA",
                       edgecolor="#6C757D", linewidth=2, alpha=0.95))

    # Empty placeholder
    ax_empty = fig.add_subplot(2, 3, 4)
    ax_empty.axis("off")
    ax_empty.text(0.5, 0.5, "Dynamic Weight Evolution\n(see separate figure)",
                  ha="center", va="center", fontsize=12,
                  bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.5))

    plt.tight_layout()
    out = Path(output_dir) / "analysis_panel.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {out}")
    if show:
        plt.show()
    else:
        plt.close(fig)
