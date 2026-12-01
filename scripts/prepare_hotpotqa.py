from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.hotpot_loader import build_global_corpus, load_hotpotqa
import json


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="validation")
    p.add_argument("--samples", type=int, default=50)
    p.add_argument("--max-docs", type=int, default=5000)
    args = p.parse_args()

    examples = load_hotpotqa(split=args.split, max_samples=args.samples, cache_dir=str(ROOT / "data" / "cache"))
    corpus = build_global_corpus(examples, max_docs=args.max_docs)
    out = ROOT / "results" / "tables" / "dataset_preview.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": args.split,
        "samples": len(examples),
        "corpus_documents": len(corpus),
        "sample_question": examples[0].question if examples else None,
        "sample_answer": examples[0].answer if examples else None,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
