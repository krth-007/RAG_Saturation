from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=str, help="External baseline CSV")
    args = p.parse_args()
    ext = pd.read_csv(args.csv)
    required = {"query_id", "method", "selected_k", "answer_f1", "context_tokens", "retrieval_calls"}
    missing = required - set(ext.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")
    out = ROOT / "results" / "tables" / "external_baseline_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    ext.to_csv(out, index=False)
    print(f"Saved normalized external baseline results to {out}")


if __name__ == "__main__":
    main()
