from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.baselines import PAPER_BASELINE_NOTE
from src.config import Config
from src.controller.adaptive_controller import AdaptiveController
from src.data.hotpot_loader import build_global_corpus, load_hotpotqa
from src.data.mock_loader import load_mock_examples
from src.data.teacher_loader import load_teacher_file
from src.evaluation.evaluate import evaluate_queries
from src.evaluation.metrics import regression_metrics, stopping_classification_metrics, summarize_method_results
from src.evaluation.plots import plot_gain_trajectory, plot_marginal_gain, plot_method_comparison, plot_predictor_scatter
from src.features.feature_extractor import FeatureExtractor
from src.generation.generator import build_generator
from src.predictor.model import MarginalGainPredictor
from src.retrieval.embedding_store import EmbeddingStore
from src.retrieval.retriever import DenseRetriever
from src.utility.trajectory import build_predictor_training_frame, build_query_trajectory
from src.utility.utility import UtilityConfig
from src.utils import ensure_dir, save_json, set_seed


def load_data(cfg: Config):
    source = cfg.get("data", "source", default="mock")
    streaming = bool(cfg.get("data", "streaming", default=True))
    if source == "mock":
        examples = load_mock_examples()
        split = max(1, len(examples) // 2)
        train, test = examples[:split], examples[split:]
        return train, test, build_global_corpus(examples)
    if source == "hotpotqa":
        train = load_hotpotqa(
            split=cfg.get("data", "train_split", default="train"),
            max_samples=int(cfg.get("data", "train_samples", default=500)),
            cache_dir=cfg.get("data", "cache_dir", default=None),
            streaming=streaming,
        )
        test = load_hotpotqa(
            split=cfg.get("data", "eval_split", default="validation"),
            max_samples=int(cfg.get("data", "eval_samples", default=100)),
            cache_dir=cfg.get("data", "cache_dir", default=None),
            streaming=streaming,
        )
        # HotpotQA distractor is evaluated on its supplied 10-document candidate pool.
        # We still fit one shared index so the embedding model is trained/loaded once.
        return train, test, build_global_corpus(train + test, max_docs=int(cfg.get("data", "max_corpus_docs", default=10000)))
    if source == "benchmark":
        benchmark_file = cfg.get("data", "benchmark_file", default=None)
        if not benchmark_file:
            raise ValueError("Benchmark data source requires --benchmark-file.")

        examples = load_teacher_file(
            benchmark_file,
            max_samples=int(cfg.get("data", "benchmark_samples", default=10000)),
        )
        train_count = int(cfg.get("data", "train_samples", default=500))
        eval_count = int(cfg.get("data", "eval_samples", default=100))
        if len(examples) < 2:
            raise ValueError("Benchmark file must contain at least 2 examples.")

        train = examples[:min(train_count, len(examples))]
        eval_start = len(train)
        test = examples[eval_start:eval_start + eval_count]
        if not test:
            split = max(1, len(examples) // 2)
            train, test = examples[:split], examples[split:]

        return train, test, build_global_corpus(
            train + test,
            max_docs=int(cfg.get("data", "max_corpus_docs", default=10000)),
        )
    raise ValueError(f"Unsupported data.source: {source}")


def build_retriever(cfg: Config, corpus):
    store = EmbeddingStore(
        model_name=cfg.get("retrieval", "embedding_model", default="sentence-transformers/all-MiniLM-L6-v2"),
        backend=cfg.get("retrieval", "backend", default="sentence-transformers"),
        batch_size=int(cfg.get("retrieval", "batch_size", default=32)),
    )
    retriever = DenseRetriever(corpus, store)
    retriever.fit()
    return retriever


def build_trajectories(examples, retriever, feature_extractor, utility_cfg, generator, max_k, candidate_retrieval):
    frames = []
    for i, example in enumerate(examples, start=1):
        candidates = example.documents if candidate_retrieval else None
        rankings = retriever.progressive_search(example.question, max_k, candidate_documents=candidates)
        df = build_query_trajectory(example, rankings, feature_extractor, utility_cfg, generator=generator)
        frames.append(df)
        if i % 25 == 0 or i == len(examples):
            print(f"Trajectory build: {i}/{len(examples)} queries")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def group_split(df: pd.DataFrame, test_fraction: float = 0.2, seed: int = 42):
    groups = df["query_id"].drop_duplicates().to_numpy()
    if len(groups) < 2:
        return df.reset_index(drop=True), df.iloc[0:0].copy()
    rng = np.random.default_rng(seed)
    shuffled_groups = rng.permutation(groups)
    valid_count = min(len(groups) - 1, max(1, int(round(len(groups) * test_fraction))))
    valid_groups = set(shuffled_groups[:valid_count])
    validation_mask = df["query_id"].isin(valid_groups)
    return (
        df.loc[~validation_mask].reset_index(drop=True),
        df.loc[validation_mask].reset_index(drop=True),
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Complete RAG retrieval saturation research pipeline")
    p.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    p.add_argument("--data-source", choices=["mock", "hotpotqa", "benchmark"], default=None)
    p.add_argument("--benchmark-file", default=None)
    p.add_argument("--llm", choices=["extractive", "flan_t5"], default=None)
    p.add_argument("--train-samples", type=int, default=None)
    p.add_argument("--eval-samples", type=int, default=None)
    p.add_argument("--max-k", type=int, default=None)
    p.add_argument("--utility-mode", choices=["evidence", "answer_f1"], default=None)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--output-dir", default=str(ROOT / "results"))
    p.add_argument("--skip-plots", action="store_true")
    args = p.parse_args()

    cfg = Config.from_yaml(args.config)
    if args.data_source:
        cfg.raw["data"]["source"] = args.data_source
    if args.benchmark_file:
        cfg.raw["data"]["benchmark_file"] = args.benchmark_file
    if args.llm:
        cfg.raw["llm"]["backend"] = args.llm
    if args.train_samples:
        cfg.raw["data"]["train_samples"] = args.train_samples
    if args.eval_samples:
        cfg.raw["data"]["eval_samples"] = args.eval_samples
    if args.max_k:
        cfg.raw["retrieval"]["max_k"] = args.max_k
    if args.utility_mode:
        cfg.raw["utility"]["mode"] = args.utility_mode
    if args.threshold is not None:
        cfg.raw["controller"]["threshold"] = args.threshold

    output_root = Path(args.output_dir)
    set_seed(int(cfg.get("project", "seed", default=42)))
    for path in [output_root / x for x in ["tables", "models", "figures", "logs"]]:
        ensure_dir(path)

    print("=== Phase 1: Real dataset / data loading ===")
    train, test, corpus = load_data(cfg)
    print(f"Training queries: {len(train)} | Evaluation queries: {len(test)} | Corpus docs: {len(corpus)}")

    print("=== Phase 2-5: Dense embeddings + FAISS retrieval ===")
    retriever = build_retriever(cfg, corpus)
    meta = retriever.store.metadata()
    if bool(cfg.get("retrieval", "require_faiss", default=False)) and meta.get("index_backend_used") != "faiss":
        raise RuntimeError("Research mode requires FAISS. Install faiss-cpu and rerun environment_check.py.")
    print(json.dumps(meta, indent=2))

    print("=== Phase 6: Generator ===")
    generator = build_generator(cfg)
    print(f"Generator: {generator.__class__.__name__}")

    candidate_retrieval = bool(cfg.get("data", "candidate_retrieval", default=True))
    max_k = int(cfg.get("retrieval", "max_k", default=6))
    feature_extractor = FeatureExtractor(int(cfg.get("features", "pairwise_limit", default=20)), retriever.store)
    utility_cfg = UtilityConfig(
        mode=cfg.get("utility", "mode", default="answer_f1"),
        weight_fact_recall=float(cfg.get("utility", "weight_fact_recall", default=0.85)),
        weight_similarity=float(cfg.get("utility", "weight_similarity", default=0.15)),
        saturation_threshold=float(cfg.get("utility", "saturation_threshold", default=0.01)),
        saturation_patience=int(cfg.get("utility", "saturation_patience", default=2)),
    )

    print("=== Phase 7-8: Progressive trajectories + real G(k) + next-step gain ===")
    train_traj = build_trajectories(train, retriever, feature_extractor, utility_cfg, generator, max_k, candidate_retrieval)
    train_traj.to_csv(output_root / "tables" / "training_trajectories.csv", index=False)
    print(f"Trajectory rows: {len(train_traj)}")

    print("=== Phase 9: Predictor target construction ===")
    train_frame = build_predictor_training_frame(train_traj)
    train_frame.to_csv(output_root / "tables" / "predictor_training_data.csv", index=False)
    train_fit, train_valid = group_split(train_frame, test_fraction=0.2, seed=int(cfg.get("project", "seed", default=42)))

    print("=== Phase 10: Train marginal-gain predictor ===")
    predictor = MarginalGainPredictor().fit(
        train_fit,
        params={
            "n_estimators": int(cfg.get("predictor", "n_estimators", default=300)),
            "max_depth": int(cfg.get("predictor", "max_depth", default=5)),
            "learning_rate": float(cfg.get("predictor", "learning_rate", default=0.05)),
            "subsample": float(cfg.get("predictor", "subsample", default=0.9)),
            "colsample_bytree": float(cfg.get("predictor", "colsample_bytree", default=0.9)),
            "random_state": int(cfg.get("project", "seed", default=42)),
        },
    )
    model_path = output_root / "models" / "marginal_gain_predictor.joblib"
    predictor.save(model_path)

    threshold = float(cfg.get("controller", "threshold", default=0.01))
    controller = AdaptiveController(
        predictor,
        feature_extractor,
        threshold=threshold,
        max_k=max_k,
        min_k=int(cfg.get("controller", "min_k", default=1)),
        confidence_multiplier=float(cfg.get("controller", "confidence_multiplier", default=1.0)),
    )

    print("=== Predictor validation ===")
    if not train_valid.empty:
        y_valid = train_valid["target_delta_gain"].to_numpy()
        pred_valid = predictor.predict(train_valid)
        pred_metrics = regression_metrics(y_valid, pred_valid)
        stop_metrics = stopping_classification_metrics(y_valid, pred_valid, threshold)
        plot_predictor_scatter(y_valid, pred_valid, output_root / "figures" / "predictor_scatter.png")
        save_json({**pred_metrics, **{f"stop_{k}": v for k, v in stop_metrics.items()}}, output_root / "tables" / "predictor_validation_metrics.json")
        print(json.dumps({**pred_metrics, **stop_metrics}, indent=2))

    print("=== Phase 11-13: Proposed + baselines + answer-quality evaluation ===")
    fixed_values = tuple(int(x) for x in cfg.get("evaluation", "fixed_k_values", default=[2, 3, 5]))
    results_df = evaluate_queries(
        test,
        retriever,
        feature_extractor,
        generator,
        controller=controller,
        fixed_k_values=fixed_values,
        threshold=threshold,
        candidate_retrieval=candidate_retrieval,
    )
    results_df.to_csv(output_root / "tables" / "evaluation_results.csv", index=False)
    summary_df = summarize_method_results(results_df)
    summary_df.to_csv(output_root / "tables" / "method_summary.csv", index=False)

    print("=== Phase 14: Held-out test trajectory analysis ===")
    test_traj = build_trajectories(test, retriever, feature_extractor, utility_cfg, generator, max_k, candidate_retrieval)
    test_traj.to_csv(output_root / "tables" / "test_trajectories.csv", index=False)
    test_frame = build_predictor_training_frame(test_traj)
    if not test_frame.empty:
        y_true = test_frame["target_delta_gain"].to_numpy()
        y_pred = predictor.predict(test_frame)
        test_metrics = regression_metrics(y_true, y_pred)
        test_stop = stopping_classification_metrics(y_true, y_pred, threshold)
        save_json({**test_metrics, **{f"stop_{k}": v for k, v in test_stop.items()}}, output_root / "tables" / "predictor_test_metrics.json")
        test_frame = test_frame.copy()
        test_frame["predicted_delta_gain"] = y_pred
        test_frame.to_csv(output_root / "tables" / "predictor_test_predictions.csv", index=False)
        plot_predictor_scatter(y_true, y_pred, output_root / "figures" / "predictor_test_scatter.png")
        print(json.dumps({**test_metrics, **test_stop}, indent=2))

    if not args.skip_plots and not train_traj.empty:
        plot_gain_trajectory(train_traj, output_root / "figures" / "mean_utility_trajectory.png")
        plot_marginal_gain(train_traj, output_root / "figures" / "mean_marginal_gain.png")
        plot_method_comparison(results_df, output_root / "figures" / "method_selected_k.png")

    print("=== Phase 15: Research artifacts ===")
    metadata = {
        "data_source": cfg.get("data", "source"),
        "train_queries": len(train),
        "eval_queries": len(test),
        "corpus_documents": len(corpus),
        "candidate_retrieval": candidate_retrieval,
        "retrieval_backend": retriever.store.backend_used,
        "embedding_model": cfg.get("retrieval", "embedding_model"),
        "generator": generator.__class__.__name__,
        "utility_mode": utility_cfg.mode,
        "max_k": max_k,
        "saturation_threshold": threshold,
        "saturation_patience": utility_cfg.saturation_patience,
        "paper_baseline_note": PAPER_BASELINE_NOTE,
    }
    save_json(metadata, output_root / "run_metadata.json")
    print(summary_df.to_string(index=False))
    print("\n" + PAPER_BASELINE_NOTE)
    print(f"\nFull research pipeline completed. Artifacts: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
