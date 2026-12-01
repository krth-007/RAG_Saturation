from __future__ import annotations

import time

import pandas as pd

from ..baselines.baselines import (
    answer_stability_stop,
    fixed_k,
    similarity_threshold,
    value_proxy_stop,
)
from ..controller.adaptive_controller import AdaptiveController
from ..utility.trajectory import build_query_trajectory, oracle_saturation_k
from ..utility.utility import UtilityConfig
from ..utils import exact_match, f1_score


def evaluate_queries(
    examples,
    retriever,
    feature_extractor,
    generator,
    controller: AdaptiveController | None = None,
    fixed_k_values=(2, 3, 5),
    threshold=0.01,
    candidate_retrieval=True,
):
    rows = []
    max_k = min(6, len(retriever.documents)) if controller is None else min(controller.max_k, len(retriever.documents))
    utility_cfg = UtilityConfig(mode="answer_f1", saturation_threshold=threshold)

    for example in examples:
        rankings = retriever.progressive_search(
            example.question,
            max_k,
            candidate_documents=example.documents if candidate_retrieval else None,
        )
        truth_traj = build_query_trajectory(example, rankings, feature_extractor, utility_cfg, generator=generator)
        oracle = oracle_saturation_k(truth_traj, threshold=threshold, patience=2).get(example.query_id, len(rankings))

        methods = {}
        for k in fixed_k_values:
            methods[f"fixed_k_{k}"] = fixed_k(len(rankings), k)
        methods["similarity_threshold"] = similarity_threshold(rankings)
        methods["answer_stability_proxy"] = answer_stability_stop(generator, example, rankings)
        methods["value_based_proxy"] = value_proxy_stop(rankings, threshold=max(threshold, 0.005))
        if controller is not None:
            methods["proposed_marginal_gain"] = controller.choose_k(example, rankings)

        for method, decision in methods.items():
            selected = max(1, min(decision.selected_k, len(rankings)))
            docs = rankings[selected - 1]
            start = time.perf_counter()
            answer = generator.generate(example.question, [r.document for r in docs])
            latency_ms = (time.perf_counter() - start) * 1000.0
            context_tokens = sum(len(r.document.text.split()) for r in docs)
            f1 = f1_score(answer, example.answer)
            rows.append(
                {
                    "query_id": example.query_id,
                    "method": method,
                    "selected_k": selected,
                    "stop_reason": decision.stop_reason,
                    "answer": answer,
                    "reference": example.answer,
                    "answer_f1": f1,
                    "answer_exact_match": exact_match(answer, example.answer),
                    "context_tokens": context_tokens,
                    "retrieval_calls": selected,
                    "latency_ms": latency_ms,
                    "quality_per_call": f1 / max(1, selected),
                    "oracle_k_star": int(oracle),
                    "k_star_error": abs(selected - int(oracle)),
                    "k_star_within_1": int(abs(selected - int(oracle)) <= 1),
                }
            )
    return pd.DataFrame(rows)
