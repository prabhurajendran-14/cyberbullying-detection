"""Per-class F1 comparison figure from ``results/metrics.json``."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"
COLOURS = ["#94a3b8", "#2563eb", "#f59e0b", "#7c3aed"]


def main() -> None:
    metrics = json.loads((RESULTS / "metrics.json").read_text())["models"]
    classes = list(next(iter(metrics.values()))["per_class_f1"])
    x = np.arange(len(classes))
    width = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, m in enumerate(metrics.values()):
        ax.bar(
            x + (i - (len(metrics) - 1) / 2) * width,
            [m["per_class_f1"][c] for c in classes],
            width,
            label=f"{m['name']} (macro F1 {m['macro_f1']:.3f})",
            color=COLOURS[i % len(COLOURS)],
        )
    ax.set_xticks(x, [c.replace("_", " ") for c in classes])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("F1 on held-out test set")
    ax.set_title("Per-class F1 by model", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "per_class_f1.png", dpi=150)


if __name__ == "__main__":
    main()
