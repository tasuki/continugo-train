"""Plot per-iteration self-play volume across successive runs, in CLI order."""

import argparse
import csv
import re
from pathlib import Path

from .plot_metrics import pyplot, save_figure


def collect_rows(runs):
    import torch

    rows = []
    offset = 0
    for run in runs:
        run = Path(run)
        loop = run / "loop" if (run / "loop").is_dir() else run
        state = torch.load(loop / "loop.pt", map_location="cpu", weights_only=True)
        iterations = sorted(state["iterations"], key=lambda item: item["number"])
        full = [item for item in iterations
                if item.get("games") and all(g is not None for g in item["games"])]
        if not full:
            raise ValueError(f"no fully recorded self-play batches under {run}")
        for item in full:
            games = item["games"]
            rows.append({
                "run": run.name,
                "iteration": item["number"],
                "global_iteration": offset + item["number"],
                "games": len(games),
                "eligible_games": sum(g["eligible"] for g in games),
                "positions": sum(g["moves"] for g in games),
                "eligible_positions": sum(g["eligible_positions"] for g in games),
            })
        offset += full[-1]["number"]
    return rows


def plot(rows, output):
    from matplotlib.ticker import StrMethodFormatter

    plt = pyplot(output)
    figure, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    runs = list(dict.fromkeys(row["run"] for row in rows))
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for index, run in enumerate(runs):
        group = [row for row in rows if row["run"] == run]
        x = [row["global_iteration"] for row in group]
        color = colors[index % len(colors)]
        for axis, key, label in zip(axes, ("games", "positions"), ("Games", "Positions")):
            axis.plot(x, [row[key] for row in group], color=color, marker=".",
                      linewidth=1.6)
            axis.plot(x, [row[f"eligible_{key}"] for row in group], color=color,
                      linestyle="--", linewidth=1, alpha=0.7)
            axis.axvspan(x[0] - 0.5, x[-1] + 0.5, color=color, alpha=0.04)
            if index:
                axis.axvline(x[0] - 0.5, color="0.5", linestyle=":", linewidth=1)
            axis.set_ylabel(f"{label} / iteration")
            axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            axis.grid(axis="y", alpha=0.2)
        family = re.search(r"(?:^|-)(cg\d+)(?:-|$)", run)
        axes[0].text((x[0] + x[-1]) / 2, 1.02, family[1] if family else run, color=color,
                     ha="center", transform=axes[0].get_xaxis_transform())
    for axis, key in zip(axes, ("games", "positions")):
        axis.set_ylim(0, max(row[key] for row in rows) * 1.12)
    axes[-1].set_xlabel("Successive iteration (runs in supplied order)")
    axes[-1].set_xlim(rows[0]["global_iteration"] - 0.5,
                      rows[-1]["global_iteration"] + 0.5)
    axes[0].plot([], [], color="0.3", label="Generated")
    axes[0].plot([], [], color="0.3", linestyle="--", label="Training-eligible")
    axes[0].legend(loc="upper right")
    figure.suptitle("Self-play games and positions per iteration", fontsize=16)
    figure.text(0.5, 0.015, "Fully recorded self-play batches only; no replay or bootstrap data. "
                "Positions = moves; dashed lines exclude training-ineligible data.",
                ha="center", fontsize=9, color="0.35")
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    save_figure(plt, figure, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="successive runs, in order")
    parser.add_argument("--output", type=Path, default=Path("artifacts/selfplay-volume.png"))
    args = parser.parse_args(argv)
    rows = collect_rows(args.runs)
    plot(rows, args.output)
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)
    print(csv_path)


if __name__ == "__main__":
    main()
