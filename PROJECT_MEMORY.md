# PROJECT MEMORY — Adaptive Retrieval Saturation (RAG)

> **Auto-generated** by `app.py` · Last updated: `2026-11-29T23:37:30`
> Do not edit manually — changes are overwritten on the next run.

---

## 1 · Project Overview

| Field | Value |
|---|---|
| **Title** | Instance-Level Prediction of Marginal Retrieval Gain for Adaptive Retrieval Saturation in RAG |
| **Programme** | M.Tech Data Science — Presidency University |
| **Course** | PIP7500 Dissertation / Internship-I |
| **Candidate** | M. Karthikeyan (Reg: 20252DSC0019) |
| **Stage** | Review – I |

**Research Question:** Can an individual query's retrieval saturation point be predicted from the
expected marginal utility of the next retrieved evidence — without calling the LLM at every step?

**Core Formula:**
```
ΔG(k) = G(k) − G(k−1)
Saturation rule: stop when ΔG̃(k+1) ≤ τ
```

---

## 2 · Tech Stack

| Layer | Technology |
|---|---|
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` |
| **Vector Index** | FAISS `IndexFlatIP` (sklearn NN fallback for dev) |
| **Dataset** | HotpotQA distractor (HuggingFace `datasets`) + Teacher datasets |
| **Predictor** | XGBoost regression (sklearn RandomForest fallback) |
| **Generator** | ExtractiveGenerator (Flan-T5 optional) |
| **UI** | Streamlit 1.65 — `app.py` |
| **Python** | 3.11.9 |

---

## 3 · Reference Repositories

| Repo | Purpose |
|---|---|
| [AIR-RAG](https://github.com/aialt/AIR-RAG) | Eval datasets in `data/eval_datasets/`; adaptive iterative retrieval reference |
| [RAGLAB](https://github.com/fate-ubw/RAGLAB) | `RAGLAB/data` datasets, ColBERT index, `Llama3-8B-baseline` model |

---

## 4 · Workspace File Map

```
RAG_Retrieval_Saturation_Complete_v2/
├── app.py                        ← Streamlit dashboard (this file)
├── PROJECT_MEMORY.md             ← This file (auto-generated)
├── project_history.json          ← Persistent run/event log
├── requirements.txt              ← Core deps (numpy, xgboost, streamlit…)
├── requirements_optional.txt     ← Research deps (sentence-transformers, faiss, datasets, torch)
├── configs/
│   ├── config.yaml               ← Primary research configuration
│   └── mock_validation.yaml      ← Lightweight mock validation config
├── data/
│   ├── cache/                    ← HotpotQA .arrow cache (already downloaded)
│   │   └── hotpotqa___hotpot_qa/distractor/0.0.0/…
│   ├── mock/                     ← (empty — mock data is in-memory)
│   └── teacher/                  ← DROP AIR-RAG / RAGLAB files here
├── docs/
│   ├── BASELINE_STATUS.md
│   ├── CODING_PHASES.md
│   ├── EXPERIMENT_PROTOCOL.md
│   └── VALIDATION_STATUS.md
├── external_baselines/
│   └── README.md                 ← Instructions for Stop-RAG & TASR official runs
├── results/
│   ├── run_metadata.json
│   ├── figures/                  ← Saved matplotlib plots
│   ├── mock_validation/          ← First validated mock run artefacts
│   ├── runs/                     ← One folder per experiment run
│   └── tables/                   ← Latest result CSVs & JSONs
├── scripts/
│   ├── run_full_research.py      ← Main experiment orchestrator (CLI)
│   ├── prepare_hotpotqa.py       ← Standalone HotpotQA dataset preview
│   ├── environment_check.py      ← Dependency validator
│   ├── smoke_test.py             ← Fast sanity-check pipeline
│   └── run_official_baselines.ps1
├── src/
│   ├── baselines/baselines.py    ← fixed-k, similarity, answer-stability, value-proxy
│   ├── controller/adaptive_controller.py ← Online saturation controller
│   ├── data/
│   │   ├── hotpot_loader.py      ← HotpotQA loader (requires datasets pkg)
│   │   ├── mock_loader.py        ← 5-query built-in mock examples
│   │   ├── schema.py             ← Document, QueryExample, RetrievedDocument
│   │   └── teacher_loader.py     ← NEW: AIR-RAG / RAGLAB file adapter
│   ├── evaluation/
│   │   ├── evaluate.py           ← Multi-method query evaluator
│   │   ├── metrics.py            ← Regression + classification metrics
│   │   └── plots.py              ← Matplotlib research figures
│   ├── features/feature_extractor.py ← 16 retrieval/evidence features
│   ├── generation/generator.py   ← ExtractiveGenerator + FlanT5Generator
│   ├── history.py                ← NEW: project_history.json logger
│   ├── predictor/model.py        ← MarginalGainPredictor (XGBoost)
│   ├── retrieval/
│   │   ├── embedding_store.py    ← SentenceTransformer + FAISS store
│   │   └── retriever.py          ← DenseRetriever with candidate restriction
│   ├── utility/
│   │   ├── trajectory.py         ← Progressive trajectory builder + oracle
│   │   └── utility.py            ← G(k) and ΔG(k) computation
│   └── visualization/research_plots.py
└── tests/test_core.py            ← 3 unit tests (all PASS)
```

---

## 5 · Dataset Schemas

### 5a · Mock Dataset (built-in, `src/data/mock_loader.py`)

5 hard-coded multi-hop QA examples.

| Field | Type | Description |
|---|---|---|
| `query_id` | str | `q1`…`q5` |
| `question` | str | Multi-hop question |
| `answer` | str | Reference answer string |
| `documents` | list[Document] | 4 candidate paragraphs per query |
| `supporting_facts` | list[(title, sent_id)] | Gold supporting sentence pointers |

### 5b · Teacher Dataset (AIR-RAG / RAGLAB, `src/data/teacher_loader.py`)

Auto-detected from files placed under `data/teacher/`.
Column aliases recognised:

| Canonical Field | Accepted Column Names |
|---|---|
| `question` | question, query, input, q, prompt, instruction |
| `answer` | answer, output, label, gold_answer, target, reference, ground_truth, response |
| `query_id` | id, qid, query_id, question_id, idx, index |
| `documents` | context, contexts, passages, docs, documents, retrieved_docs, ctxs, paragraphs |

Supported file formats: `.jsonl`, `.json`, `.csv`, `.tsv`, `.xlsx`

---

## 6 · Pipeline Flow

```
Query
 → query embedding (all-MiniLM-L6-v2 + FAISS)
 → dense retrieval / candidate ranking (HotpotQA 10-para pool)
 → E₁..Eₖ progressive trajectory
 → observable features (16 scalar features, NO gold labels)
 → predict ΔG(k+1)   [XGBoost regressor]
 → if predicted gain ≤ τ: STOP
 → else retrieve next evidence
 → final context → answer generation (1 LLM call)
```

---

## 7 · Baselines

| Method | Description | LLM Calls |
|---|---|---|
| `fixed_k_1/2/3/5` | Retrieve exactly k docs | 1 |
| `similarity_threshold` | Stop when next doc score < θ | 1 |
| `answer_stability_proxy` | Stop when answer text repeats | k |
| `value_based_proxy` | Stop when score increment < ε | 1 |
| `proposed_marginal_gain` | **Our method** — predicted ΔG ≤ τ | **1** |

---

## 8 · Completed Milestones

- [x] Dense embeddings + FAISS retrieval
- [x] HotpotQA distractor loading (cached locally)
- [x] Progressive trajectory builder (strict next-step target alignment)
- [x] Answer-F1 utility + ΔG targets
- [x] XGBoost predictor (query-grouped CV, no leakage)
- [x] Adaptive saturation controller
- [x] Baseline comparison pipeline (5 methods)
- [x] Full evaluation metrics (F1, EM, k*, token cost, latency)
- [x] Streamlit dashboard (`app.py`)
- [x] Mock validation — all 3 unit tests PASS
- [x] Multi-dataset switcher (Mock ↔ Teacher/AIR-RAG/RAGLAB)
- [x] Persistent run & prediction history (`project_history.json`)
- [x] Cross-AI project memory (`PROJECT_MEMORY.md`)

## 9 · Pending Next Steps

- [ ] Install `datasets` package: `pip install datasets`
- [ ] Execute real HotpotQA run: `python scripts/run_full_research.py --data-source hotpotqa --train-samples 500 --eval-samples 100 --max-k 6 --llm extractive`
- [ ] Download AIR-RAG eval_datasets and place under `data/teacher/`
- [ ] Download RAGLAB dataset files and place under `data/teacher/`
- [ ] Tune threshold τ and patience on validation split
- [ ] Run official Stop-RAG (4× H100) and TASR code for paper-level comparison
- [ ] Decide LLM backend for final dissertation: extractive vs Flan-T5 vs API

---

## 10 · Recent Events

  - `2026-11-29T18:07:18` **dataset_switch** — from=, to=C:\Users\Admin\Downloads\RAG_Retrieval_Saturation (1)\RAG_Retrieval_Saturation_Complete_v2\data\benchmarks\2Wi
  - `2026-11-29T18:06:50` **dataset_switch** — from=Mock Dataset (Development / Baseline), to=Benchmark Dataset (AIR-RAG / RAGLAB / Multi-Hop), file=
  - `2026-11-29T18:06:45` **query_inspect** — query_id=5a713ea95542994082a3e6e4, method=proposed_marginal_gain, selected_k=2, answer_f1=0.0, stop_reason=predicted_nex
  - `2026-11-29T18:06:45` **query_inspect** — query_id=5a713ea95542994082a3e6e4, method=value_based_proxy, selected_k=1, answer_f1=0.0, stop_reason=score_gain_below_t
  - `2026-11-29T18:06:45` **query_inspect** — query_id=5a713ea95542994082a3e6e4, method=answer_stability_proxy, selected_k=1, answer_f1=0.0, stop_reason=answer_repeat

---

## 11 · Saved Runs

  - `results`
  - `ui-validation`
  - `benchmark-smoke`
  - `20261122-142620-mock`
  - `20261122-142248-mock`
  - `20261122-142134-mock`
  - `20261121-140943-mock`
  - `20261121-140910-mock`

---

_Generated by `src/history.py` → `app.py::update_project_memory()`_
