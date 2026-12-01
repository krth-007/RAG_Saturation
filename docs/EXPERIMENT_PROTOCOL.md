# Experimental protocol

## Primary research setting
HotpotQA `distractor` configuration.

The official dataset card describes 97.9k distractor rows, with train/validation splits and sentence-level supporting facts. Each distractor example provides a bounded candidate context; this implementation uses that candidate pool for the first saturation experiments. The full dataset is much larger than the default research smoke sample.

## Train/evaluation separation
- Predictor training uses only training queries.
- Predictor validation uses a query-grouped split of training trajectories.
- Final predictor testing uses separate evaluation queries.
- Gold supporting facts are not predictor features.

## Utility
Default:

`G(k) = AnswerF1(answer generated from top-k evidence, reference answer)`

`ΔG(k) = G(k) - G(k-1)`

Evidence coverage utility is available as an ablation.

## Target alignment
A state at depth `k` is used to predict the gain obtained from adding document `k+1`. This keeps training and inference aligned:

`features(E_1...E_k) -> predicted ΔG(k+1)`

## Saturation oracle
For offline analysis only, the oracle identifies the earliest current depth where the next `patience` observed marginal gains are <= `τ`. This provides a reference `k*` for measuring prediction error. Future gains are never exposed to the live controller.

## Metrics
Primary:
- Answer F1
- Exact Match
- Selected retrieval depth k
- Retrieval calls
- Context token count
- Generation latency
- k* absolute error
- k* within ±1

Predictor:
- MAE
- RMSE
- R²
- Stop/continue precision, recall, F1

## Baselines
- Fixed-k
- Similarity threshold
- Answer-stability proxy
- Value-based proxy
- Proposed marginal-gain predictor

Paper-level Stop-RAG and TASR should be run from their official releases before those labels are used in final dissertation tables.
