from __future__ import annotations

import pandas as pd

from ..data.schema import QueryExample, RetrievedDocument
from ..features.feature_extractor import FeatureExtractor, supporting_fact_recall, supporting_title_recall
from .utility import UtilityConfig, compute_utility, evidence_utility


def build_query_trajectory(
    example: QueryExample,
    rankings: list[list[RetrievedDocument]],
    feature_extractor: FeatureExtractor,
    utility_config: UtilityConfig,
    generator=None,
) -> pd.DataFrame:
    rows = []
    previous_utility = 0.0
    previous_answer_f1 = 0.0
    for k, retrieved in enumerate(rankings, start=1):
        utility = compute_utility(example, retrieved, generator=generator, config=utility_config)
        answer_f1 = 0.0
        if generator is not None:
            answer = generator.generate(example.question, [r.document for r in retrieved])
            from ..utils import f1_score
            answer_f1 = f1_score(answer, example.answer)
        features = feature_extractor.extract(example, retrieved)
        rows.append(
            {
                "query_id": example.query_id,
                "k": k,
                "utility": float(utility),
                "marginal_gain": float(utility - previous_utility),
                "answer_f1": float(answer_f1),
                "answer_delta_gain": float(answer_f1 - previous_answer_f1),
                **features,
                "gold_fact_recall": supporting_fact_recall(example, retrieved),
                "gold_title_recall": supporting_title_recall(example, retrieved),
            }
        )
        previous_utility = utility
        previous_answer_f1 = answer_f1
    return pd.DataFrame(rows)


def build_predictor_training_frame(trajectory_df: pd.DataFrame) -> pd.DataFrame:
    """Use state at k to predict the gain from adding document k+1."""
    from ..predictor.model import FEATURE_COLUMNS

    frames = []
    for query_id, group in trajectory_df.groupby("query_id", sort=False):
        group = group.sort_values("k").reset_index(drop=True)
        if len(group) < 2:
            continue
        for idx in range(0, len(group) - 1):
            current = group.iloc[idx]
            nxt = group.iloc[idx + 1]
            feature_row = {c: float(current[c]) for c in FEATURE_COLUMNS}
            feature_row.update(
                {
                    "query_id": query_id,
                    "current_k": int(current["k"]),
                    "target_k": int(nxt["k"]),
                    "target_delta_gain": float(nxt["marginal_gain"]),
                    "target_answer_delta_gain": float(nxt["answer_delta_gain"]),
                }
            )
            frames.append(feature_row)
    return pd.DataFrame(frames)


def oracle_saturation_k(trajectory_df: pd.DataFrame, threshold: float, patience: int = 2) -> dict[str, int]:
    """Return the first current depth after which future marginal gains stay small for patience steps.

    This is an offline oracle label only; future gains are NOT available to the live controller.
    """
    out = {}
    for query_id, group in trajectory_df.groupby("query_id", sort=False):
        group = group.sort_values("k").reset_index(drop=True)
        gains = group["marginal_gain"].to_numpy(dtype=float)
        selected = int(group["k"].iloc[-1])
        for i in range(1, len(gains)):
            future = gains[i : i + patience]
            if len(future) == patience and (future <= threshold).all():
                selected = int(group["k"].iloc[i - 1])
                break
        out[str(query_id)] = selected
    return out
