# External paper-level baselines

## Stop-RAG
Official repository:
https://github.com/chosolbee/Stop-RAG

The official README describes training/evaluation for `musique`, `hotpotqa`, and `2wikimultihopqa`, with Contriever or BM25 retrieval. It recommends Python 3.11 and reports experiments on 4 H100 GPUs. Use the official scripts when reproducing the paper. Source: official repository.

The local project therefore does **not** call a local proxy "Stop-RAG". Instead it reports `value_based_proxy` and labels it as paper-inspired.

## TASR
Official paper/code reference:
https://github.com/JSBAICenter/TASR
Paper:
https://arxiv.org/abs/2606.13814

TASR's published rule depends on repeated normalized answers and an isotonically calibrated logit margin. The included local `answer_stability_proxy` does not expose the logit-margin calibration signal and is **not** an exact TASR reproduction.

## Normalized result import
If official runs are executed separately, place a CSV under `external_baselines/exports/` with:

```text
query_id,method,selected_k,answer_f1,context_tokens,retrieval_calls,latency_ms
```

Then use `scripts/merge_external_results.py` to append the official baseline outputs to the project summary.
