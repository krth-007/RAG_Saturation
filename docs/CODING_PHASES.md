# Complete coding phases

1. Dense embeddings: Sentence Transformers (`all-MiniLM-L6-v2`).
2. FAISS retrieval: normalized embeddings + inner-product search; sklearn fallback only in development mode.
3. Real QA dataset: HotpotQA distractor via Hugging Face `datasets`, streamed to avoid loading the entire split at once.
4. Progressive trajectories: k=1..K with per-query candidate restriction for the distractor setting.
5. Real G(k): answer-F1 utility by default; evidence utility remains configurable.
6. Real ΔG(k): next-step utility difference `G(k+1)-G(k)`.
7. Predictor: XGBoost regression, trained with query-grouped split to prevent trajectory leakage.
8. Proposed controller: at current k, predict the next-step gain; stop when predicted gain <= τ.
9. Stop-RAG: official repository is referenced for paper-level reproduction; local `value_based_proxy` is clearly labelled as a proxy.
10. TASR: official paper/code is referenced; local `answer_stability_proxy` is clearly labelled as a proxy because exact TASR needs calibrated model logit margins.
11. Full evaluation: fixed-k, similarity threshold, answer stability proxy, value proxy, proposed method; answer F1, EM, selected k, context tokens, retrieval calls, latency and k* error.
12. Analysis: utility-vs-k, marginal-gain-vs-k, method comparison, predictor scatter and CSV/JSON artifacts.

## Scientific safeguards
- Test labels are not used as predictor features.
- Predictor training uses state-at-k features to predict the gain from k to k+1.
- Oracle saturation uses future trajectory information only for offline evaluation, never at inference.
- Official paper results and local proxies are not mixed.
