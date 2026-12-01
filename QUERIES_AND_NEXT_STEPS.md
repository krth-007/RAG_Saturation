# Dissertation implementation status

The core coding phases are implemented. The remaining dependency is execution of the real-data experiment on a machine with the optional packages and network access required to download HotpotQA and the embedding model.

## Research choices now implemented
1. Primary real-data benchmark: HotpotQA `distractor`.
2. Primary retrieval path: Sentence Transformers (`all-MiniLM-L6-v2`) + FAISS.
3. Primary utility: answer F1 at each retrieval depth.
4. Marginal target: `ΔG(k+1) = G(k+1) - G(k)` predicted from features available at depth `k`.
5. Saturation rule: predicted next-step gain <= τ.
6. Offline oracle: first depth after which `patience` future gains remain <= τ.
7. Predictor: XGBoost regression.
8. Evaluation: fixed-k, similarity, answer-stability proxy, value-based proxy, proposed controller.

## Still to finalize with actual data
- Train/eval sample size after timing the dense-retrieval run.
- Exact threshold τ and patience based on the development split.
- Whether final dissertation uses extractive generation or a stronger local/API LLM.
- Official Stop-RAG and TASR paper-level runs.

## Recommended real run

```powershell
python scripts/environment_check.py
python scripts/run_full_research.py --data-source hotpotqa --train-samples 500 --eval-samples 100 --max-k 6 --llm extractive
```

## Stronger generation ablation

```powershell
python scripts/run_full_research.py --data-source hotpotqa --train-samples 200 --eval-samples 50 --max-k 6 --llm flan_t5
```

Do not use the current mock validation numbers as dissertation results. They only validate the software/data-flow implementation.
