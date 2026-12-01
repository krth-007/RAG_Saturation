"""Generate PROJECT_MEMORY.md from the current workspace state."""
from __future__ import annotations
import sys, json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.history import load_history

def run() -> None:
    history = load_history(ROOT)
    runs_dir = ROOT / "results" / "runs"
    runs = sorted(runs_dir.glob("*/"), key=lambda p: p.stat().st_mtime, reverse=True) if runs_dir.exists() else []
    runs_section = "\n".join(f"  - `{r.name}`" for r in runs[:8]) or "  - _No runs yet._"

    recent_events = history[-5:][::-1]
    history_lines = []
    for ev in recent_events:
        ts = ev.get("timestamp","")[:19]
        etype = ev.get("event","?")
        detail_parts = []
        for k,v in ev.items():
            if k in {"timestamp","event"}:
                continue
            sv = str(v)[:60] if not isinstance(v,dict) else json.dumps(v)[:60]
            detail_parts.append(f"{k}={sv}")
        history_lines.append(f"  - `{ts}` **{etype}** — " + ", ".join(detail_parts))
    history_section = "\n".join(history_lines) or "  - _No events yet._"

    content = f"""# PROJECT MEMORY — Adaptive Retrieval Saturation (RAG)

> **Auto-generated** by `scripts/generate_memory.py` · Last updated: `{datetime.now().isoformat(timespec='seconds')}`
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
| **Dataset** | HotpotQA distractor (HuggingFace `datasets`) + Benchmark datasets |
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
├── app.py                        ← Streamlit dashboard (multi-dataset + history)
├── PROJECT_MEMORY.md             ← This file (auto-generated)
├── project_history.json          ← Persistent run/event log
├── requirements.txt              ← Core deps
├── requirements_optional.txt     ← Research deps (sentence-transformers, faiss, datasets, torch)
├── configs/
│   ├── config.yaml
│   └── mock_validation.yaml
├── data/
│   ├── cache/                    ← HotpotQA .arrow cache (already downloaded)
│   ├── mock/
│   ├── benchmarks/               ← DROP AIR-RAG / RAGLAB files here (.jsonl/.csv/.xlsx)
│   └── teacher/                  ← Legacy benchmark files folder
│       └── README.md
├── docs/
│   ├── BASELINE_STATUS.md
│   ├── CODING_PHASES.md
│   ├── EXPERIMENT_PROTOCOL.md
│   └── VALIDATION_STATUS.md
├── external_baselines/README.md
├── results/
│   ├── run_metadata.json
│   ├── figures/
│   ├── mock_validation/
│   ├── runs/                     ← One folder per experiment run
│   └── tables/
├── scripts/
│   ├── run_full_research.py      ← Main experiment orchestrator
│   ├── generate_memory.py        ← Re-generates this file
│   ├── prepare_hotpotqa.py
│   ├── environment_check.py
│   ├── smoke_test.py
│   └── run_official_baselines.ps1
└── src/
    ├── baselines/baselines.py
    ├── controller/adaptive_controller.py
    ├── data/
    │   ├── hotpot_loader.py
    │   ├── mock_loader.py
    │   ├── schema.py
    │   └── teacher_loader.py     ← NEW: AIR-RAG / RAGLAB file adapter
    ├── evaluation/
    │   ├── evaluate.py
    │   ├── metrics.py
    │   └── plots.py
    ├── features/feature_extractor.py
    ├── generation/generator.py
    ├── history.py                ← NEW: project_history.json logger
    ├── predictor/model.py
    ├── retrieval/
    │   ├── embedding_store.py
    │   └── retriever.py
    ├── utility/
    │   ├── trajectory.py
    │   └── utility.py
    └── visualization/research_plots.py
```

---

## 5 · Dataset Schemas

### 5a · Mock Dataset (built-in)

5 hard-coded multi-hop QA examples — `src/data/mock_loader.py`.

| Field | Type | Description |
|---|---|---|
| `query_id` | str | `q1`…`q5` |
| `question` | str | Multi-hop question |
| `answer` | str | Reference answer string |
| `documents` | list[Document] | 4 candidate paragraphs per query |
| `supporting_facts` | list[(title, sent_id)] | Gold supporting sentence pointers |

### 5b · Benchmark Dataset (AIR-RAG / RAGLAB)

Auto-detected from files under `data/benchmarks/` or `data/teacher/`. Supported formats: `.jsonl`, `.json`, `.csv`, `.tsv`, `.xlsx`.

| Canonical Field | Accepted Column Names |
|---|---|
| `question` | question, query, input, q, prompt, instruction |
| `answer` | answer, output, label, gold_answer, target, reference, ground_truth, response |
| `query_id` | id, qid, query_id, question_id, idx, index |
| `documents` | context, contexts, passages, docs, documents, retrieved_docs, ctxs, paragraphs |

---

## 6 · Pipeline Flow

```
Query
 → query embedding (all-MiniLM-L6-v2 + FAISS)
 → dense retrieval / candidate ranking (HotpotQA 10-para pool)
 → E₁..Eₖ progressive trajectory
 → observable features (16 scalar, NO gold labels)
 → predict ΔG(k+1)   [XGBoost regressor]
 → if predicted gain ≤ τ: STOP
 → else retrieve next evidence
 → final context → answer generation (1 LLM call)
```

---

## 7 · Baselines

| Method | LLM Calls | Description |
|---|---|---|
| `fixed_k_1/2/3/5` | 1 | Retrieve exactly k docs |
| `similarity_threshold` | 1 | Stop when next doc score < θ |
| `answer_stability_proxy` | k | Stop when answer text repeats |
| `value_based_proxy` | 1 | Stop when score increment < ε |
| `proposed_marginal_gain` | **1** | **Our method** — predicted ΔG ≤ τ |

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
- [x] **Multi-dataset switcher** (Mock ↔ Teacher/AIR-RAG/RAGLAB)
- [x] **Persistent run & prediction history** (`project_history.json`)
- [x] **Cross-AI project memory** (`PROJECT_MEMORY.md`)
- [x] `src/data/teacher_loader.py` — universal file adapter
- [x] `src/history.py` — event logger
- [x] `data/teacher/` directory with README

## 9 · Pending Next Steps

- [ ] `pip install datasets` then run real HotpotQA pipeline
- [ ] Download AIR-RAG eval_datasets → `data/teacher/`
- [ ] Download RAGLAB dataset files → `data/teacher/`
- [ ] Tune threshold τ and patience on dev split
- [ ] Run official Stop-RAG (4× H100) and TASR code
- [ ] Decide final LLM backend: extractive vs Flan-T5 vs API

---

## 10 · Recent Events

{history_section}

---

## 11 · Saved Runs

{runs_section}

---

_Generated by `scripts/generate_memory.py`_
"""
    out = ROOT / "PROJECT_MEMORY.md"
    out.write_text(content, encoding="utf-8")
    print(f"Written: {out}")

if __name__ == "__main__":
    run()
