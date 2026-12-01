# Validation status

## Completed in the current environment
- Python import/compile validation: PASS
- Unit tests: PASS (3 tests)
- Full end-to-end mock-data research pipeline: PASS
- Trajectory generation: PASS
- Answer-F1 utility and next-step ΔG targets: PASS
- XGBoost predictor training: PASS
- Adaptive controller: PASS
- Baseline comparison pipeline: PASS
- CSV/JSON/model/figure artifact generation: PASS

## Blocked here
The current execution environment has no network access and does not have the optional research packages installed:

- sentence-transformers
- faiss
- datasets
- transformers

Therefore the actual HotpotQA + Sentence-Transformer + FAISS run cannot be truthfully reported as completed here. The strict research config will stop rather than silently replace dense retrieval with TF-IDF.

## User-machine completion
On the Windows VS Code machine, install `requirements_optional.txt`, then run:

```powershell
python scripts/environment_check.py
python scripts/run_full_research.py --data-source hotpotqa --train-samples 500 --eval-samples 100 --max-k 6 --llm extractive
```

Use the generated CSV/JSON artifacts for the dissertation results only after the real run completes.
