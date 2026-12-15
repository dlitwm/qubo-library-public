"""Render the Max-Cut chain-strength calibration from its saved summary.

Run from the repository root without rerunning the QPU study:
    python scripts/plot_max_cut_chain_strength_calibration.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

DEFAULT_SUMMARY = Path(
    "qubo_library/data/usecases/MaximumCutProblem/Solutions/Library_10028/"
    "max_cut_chain_strength_study_summary.json"
)


def plot_calibration(summary_path: Path, output_path: Path) -> None:
    """Plot the size-wise means and their ranges without changing study data."""
    with summary_path.open(encoding="utf-8") as summary_file:
        summary = json.load(summary_file)

    if summary["decision_analysis"]["status"] != "complete":
        raise ValueError("The calibration summary must contain every size and factor.")

    factors = summary["chain_strength_factors"]
    sizes = summary["sizes"]
    candidates = summary["decision_analysis"]["candidates"]
    positions = list(range(len(factors)))
    cut_means, cut_min, cut_max = [], [], []
    break_means, break_min, break_max = [], [], []
    for factor in factors:
        candidate = candidates[str(factor)]
        cuts = [
            100 * candidate["relative_cut_retention_by_size"][str(size)]
            for size in sizes
        ]
        breaks = [
            100
            * summary["results"][str(size)][str(factor)]["chain_break_fraction_mean"]
            for size in sizes
        ]
        cut_means.append(candidate["relative_cut_retention_percent"])
        cut_min.append(min(cuts))
        cut_max.append(max(cuts))
        break_means.append(candidate["mean_chain_break_fraction_percent"])
        break_min.append(min(breaks))
        break_max.append(max(breaks))

    selected = summary["decision_analysis"]["recommendations"][
        "chain_break_limit_then_cut"
    ]
    selected_position = factors.index(selected)
    limit = summary["decision_analysis"]["chain_break_limit_percent"]

    # The other case-study figures use Matplotlib's sans-serif family.
    with plt.rc_context(
        {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"}
    ):
        fig, (cut_ax, break_ax) = plt.subplots(
            2, 1, figsize=(7.1, 4.4), sharex=True, layout="constrained"
        )
        for ax in (cut_ax, break_ax):
            ax.axvspan(
                selected_position - 0.19,
                selected_position + 0.19,
                color="#f6e8d5",
                zorder=0,
            )
            ax.axvline(selected_position, color="#a34825", ls="--", lw=1.2)
            ax.grid(axis="y", color="#d5d5d5", lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=10)
            ax.spines[["top", "right"]].set_visible(False)

        cut_ax.errorbar(
            positions,
            cut_means,
            yerr=[
                [mean - low for mean, low in zip(cut_means, cut_min)],
                [high - mean for mean, high in zip(cut_means, cut_max)],
            ],
            color="C0",
            marker="o",
            ms=4,
            lw=1.5,
            capsize=3,
        )
        cut_ax.set_ylabel("Cut retention (%)", fontsize=11)
        cut_ax.set_ylim(97.9, 100.15)

        break_ax.errorbar(
            positions,
            break_means,
            yerr=[
                [mean - low for mean, low in zip(break_means, break_min)],
                [high - mean for mean, high in zip(break_means, break_max)],
            ],
            color="C1",
            marker="s",
            ms=4,
            lw=1.5,
            capsize=3,
        )
        break_ax.axhline(limit, color="#555555", ls="--", lw=1.2)
        break_ax.set_ylabel("Chain-break fraction (%)", fontsize=11)
        break_ax.set_xlabel("Chain-strength factor $\\alpha$", fontsize=11)
        break_ax.set_xticks(positions, [f"{factor:g}" for factor in factors])
        break_ax.set_ylim(0, 5.2)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.summary.with_name(
        "maxcut_chain_strength_calibration.pdf"
    )
    plot_calibration(args.summary, output)


if __name__ == "__main__":
    main()
