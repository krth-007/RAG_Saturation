from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_gain_trajectory(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    group = df.groupby("k", as_index=False)["utility"].mean().sort_values("k")
    plt.figure(figsize=(7, 4))
    plt.plot(group["k"], group["utility"], marker="o")
    plt.xlabel("Retrieval depth k")
    plt.ylabel("Mean utility G(k)")
    plt.title("Mean utility trajectory")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_marginal_gain(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    group = df.groupby("k", as_index=False)["marginal_gain"].mean().sort_values("k")
    plt.figure(figsize=(7, 4))
    plt.plot(group["k"], group["marginal_gain"], marker="o")
    plt.axhline(0.0, linestyle="--", linewidth=1)
    plt.xlabel("Retrieval depth k")
    plt.ylabel("Mean ΔG(k)")
    plt.title("Marginal retrieval gain trajectory")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_method_comparison(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    grouped = df.groupby("method")["selected_k"].mean().sort_values()
    plt.figure(figsize=(9, 4))
    grouped.plot(kind="bar")
    plt.ylabel("Average selected k")
    plt.title("Average retrieval depth by method")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_predictor_scatter(y_true, y_pred, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 5))
    plt.scatter(y_true, y_pred, alpha=0.7)
    lo = float(min(min(y_true), min(y_pred)))
    hi = float(max(max(y_true), max(y_pred)))
    plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
    plt.xlabel("Actual next-step ΔG")
    plt.ylabel("Predicted next-step ΔG")
    plt.title("Marginal-gain predictor")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
