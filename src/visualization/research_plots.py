from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_all_research_plots(trajectory_csv: str | Path, evaluation_csv: str | Path, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    traj = pd.read_csv(trajectory_csv)
    ev = pd.read_csv(evaluation_csv)

    if not traj.empty:
        g = traj.groupby("k", as_index=False)["utility"].mean()
        plt.figure(figsize=(7, 4))
        plt.plot(g["k"], g["utility"], marker="o")
        plt.xlabel("Retrieval depth k")
        plt.ylabel("Mean G(k)")
        plt.title("Utility vs retrieval depth")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(out / "utility_vs_k.png", dpi=180)
        plt.close()

        mg = traj.groupby("k", as_index=False)["marginal_gain"].mean()
        plt.figure(figsize=(7, 4))
        plt.plot(mg["k"], mg["marginal_gain"], marker="o")
        plt.axhline(0, linestyle="--", linewidth=1)
        plt.xlabel("Retrieval depth k")
        plt.ylabel("Mean ΔG(k)")
        plt.title("Marginal gain vs retrieval depth")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(out / "marginal_gain_vs_k.png", dpi=180)
        plt.close()

    if not ev.empty:
        s = ev.groupby("method", as_index=False)[["answer_f1", "selected_k", "context_tokens"]].mean()
        ax = s.set_index("method")[["answer_f1", "selected_k"]].plot(kind="bar", figsize=(10, 4))
        ax.set_title("Method comparison")
        ax.set_ylabel("Mean value")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(out / "method_comparison.png", dpi=180)
        plt.close()
