"""Saturation Observatory — Streamlit research dashboard.

New in this version
-------------------
1. Multi-Dataset Switcher  : sidebar selectbox toggles Mock ↔ Teacher dataset
                             (AIR-RAG / RAGLAB .jsonl / .csv / .xlsx files).
2. Persistent Run History  : every run, dataset switch, and query inspection
                             is logged to  project_history.json  and displayed
                             in a collapsible expander at the bottom.
3. Cross-AI Project Memory : PROJECT_MEMORY.md is kept up-to-date automatically.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT    = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA    = ROOT / "data"
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Lazy imports (project modules)
# ---------------------------------------------------------------------------
from src.data.teacher_loader import load_teacher_file, scan_teacher_files
from src.history import (
    append_event,
    load_history,
    log_dataset_switch,
    log_query_inspect,
    log_run_complete,
    log_run_launch,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Saturation Observatory",
    page_icon=":material/ssid_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {
      --ink:#1f2a24; --muted:#6a756d; --paper:#f1f0e8; --panel:#fffef9;
      --line:#d8ddd3; --forest:#315c48; --citrus:#d8eb78; --coral:#ef795f;
      --teacher:#4a6fa5;
    }
    .stApp { background:var(--paper); color:var(--ink); }
    html, body, [class*="css"] { font-family:'Manrope',sans-serif; }
    label, label p, [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p { color:var(--ink) !important; }
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="base-input"] { background-color:#11131a !important; border-color:#49524d !important; }
    [data-baseweb="select"] div,
    [data-baseweb="input"] div,
    [data-baseweb="base-input"] { background-color:#11131a !important; color:#f7f8f0 !important; }
    [data-baseweb="select"] input,
    [data-baseweb="input"] input,
    [data-baseweb="base-input"] input { background-color:#11131a !important; color:#f7f8f0 !important; -webkit-text-fill-color:#f7f8f0 !important; }
    [data-baseweb="select"] input::placeholder,
    [data-baseweb="input"] input::placeholder { color:#cbd8cc !important; opacity:1; }
    [data-testid="stSidebar"] { background:#e6eae0; border-right:1px solid var(--line); }
    [data-testid="stSidebar"] > div:first-child { padding-top:1.1rem; }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label p,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:var(--ink) !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] div,
    [data-testid="stSidebar"] [data-baseweb="input"] div,
    [data-testid="stSidebar"] [data-baseweb="base-input"] { background-color:#11131a !important; color:#f7f8f0 !important; }
    [data-testid="stSidebar"] input { background-color:#11131a !important; color:#f7f8f0 !important; -webkit-text-fill-color:#f7f8f0 !important; }
    [data-testid="stSidebar"] input::placeholder { color:#cbd8cc !important; opacity:1; }
    [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stThumbValue"] { color:var(--ink) !important; }
    [data-testid="stSidebar"] [data-baseweb="select"]:focus-within > div,
    [data-testid="stSidebar"] [data-baseweb="input"]:focus-within > div { border-color:var(--forest) !important; box-shadow:0 0 0 1px var(--forest); }
    [data-testid="stHeader"] { background:transparent; }
    .block-container { max-width:1460px; padding-top:2rem; padding-bottom:3rem; }
    .mono,.eyebrow,.brand-kicker { font-family:'DM Mono',monospace; letter-spacing:0; }
    .brand-row { display:flex; align-items:center; gap:11px; margin-bottom:25px; }
    .brand-symbol { width:38px; height:38px; display:grid; place-items:center; color:#fbfcf4; background:var(--forest); border-radius:9px 9px 2px 9px; font-weight:800; }
    .brand-title { font-size:14px; font-weight:800; line-height:1.1; }
    .brand-kicker { font-size:9px; color:var(--muted); text-transform:uppercase; margin-top:5px; }
    .eyebrow { font-size:10px; color:var(--forest); text-transform:uppercase; }
    .masthead { display:flex; justify-content:space-between; border-bottom:1px solid var(--line); padding-bottom:12px; margin-bottom:22px; }
    .headline { font-size:clamp(2.1rem,4vw,3.35rem); line-height:1.02; font-weight:800; margin:0; letter-spacing:0; }
    .dek { color:var(--muted); font-size:14px; margin-top:10px; }
    .run-strip { display:flex; justify-content:space-between; align-items:center; background:var(--forest); color:#f7f8f0; padding:14px 18px; margin:24px 0 15px; border-radius:8px; }
    .run-strip.teacher { background:var(--teacher); }
    .run-strip strong { font-size:12px; }
    .run-strip span { color:#cbd8cc; font:10px 'DM Mono',monospace; }
    div[data-testid="stMetric"] { min-height:108px; background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:14px 16px; }
    div[data-testid="stMetricLabel"] { font:10px 'DM Mono',monospace; text-transform:uppercase; color:var(--muted); }
    div[data-testid="stMetricValue"] { font:25px 'DM Mono',monospace; color:var(--ink); }
    .section-title { margin:24px 0 8px; display:flex; justify-content:space-between; align-items:baseline; }
    .section-title strong { font-size:14px; }
    .section-title span { color:var(--muted); font:9px 'DM Mono',monospace; }
    .stButton > button[kind="primary"] { background:var(--coral); border:0; color:#251f1b; border-radius:6px; font-weight:800; min-height:43px; }
    .stButton > button[kind="primary"]:hover { background:#df674e; color:white; }
    .stTabs [data-baseweb="tab-list"] { gap:19px; border-bottom:1px solid var(--line); }
    .stTabs [aria-selected="true"] { color:var(--forest); border-bottom-color:var(--forest); }
    div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:7px; overflow:hidden; }
    .note { color:var(--muted); font-size:11px; border-top:1px solid var(--line); margin-top:24px; padding-top:12px; }
    .history-row { font-size:12px; border-bottom:1px solid var(--line); padding:6px 0; }
    .ds-badge { display:inline-block; padding:2px 8px; border-radius:4px; font-size:10px; font-family:'DM Mono',monospace; }
    .ds-mock    { background:#d8eb78; color:#1f2a24; }
    .ds-teacher { background:#4a6fa5; color:#fff; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ===========================================================================
# Helpers
# ===========================================================================

def discover_runs() -> list[Path]:
    if not RESULTS.exists():
        return []
    runs = {path.parent.parent for path in RESULTS.rglob("method_summary.csv")}
    runs.update(path.parent.parent for path in RESULTS.rglob("evaluation_results.csv"))
    return sorted(runs, key=lambda path: path.stat().st_mtime, reverse=True)


def table(run: Path, name: str) -> pd.DataFrame:
    file_path = run / "tables" / name
    return pd.read_csv(file_path) if file_path.exists() else pd.DataFrame()


def _benchmark_files() -> list[Path]:
    """Return benchmark dataset files found under data/benchmarks, data/eval_datasets, data/teacher, and project root."""
    candidates: list[Path] = []
    for search_root in [DATA / "benchmarks", DATA / "eval_datasets", DATA / "teacher", DATA, ROOT]:
        if search_root.exists():
            candidates.extend(scan_teacher_files(search_root))
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in candidates:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


# ===========================================================================
# Multi-Dataset Switcher state helpers
# ===========================================================================

_DS_MOCK      = "Mock Dataset (Development / Baseline)"
_DS_BENCHMARK = "Benchmark Dataset (AIR-RAG / RAGLAB / Multi-Hop)"


def _init_ds_state() -> None:
    # Migrate legacy session keys if present
    current = st.session_state.get("active_dataset")
    if current not in [_DS_MOCK, _DS_BENCHMARK]:
        st.session_state["active_dataset"] = _DS_MOCK
    if "ds_selector" in st.session_state and st.session_state["ds_selector"] not in [_DS_MOCK, _DS_BENCHMARK]:
        st.session_state["ds_selector"] = _DS_MOCK
    if "benchmark_file_path" not in st.session_state:
        st.session_state["benchmark_file_path"] = None
    if "benchmark_examples_meta" not in st.session_state:
        st.session_state["benchmark_examples_meta"] = {}


def _load_benchmark_preview(file_path: Path) -> dict:
    """Load a small preview of a benchmark file (first 5 rows) for the UI."""
    key = str(file_path)
    cache = st.session_state.get("benchmark_examples_meta", {})
    if key in cache:
        return cache[key]
    try:
        examples = load_teacher_file(file_path, max_samples=5)
        meta = {
            "count_preview": len(examples),
            "columns": list(examples[0].__dataclass_fields__.keys()) if examples else [],
            "sample_questions": [ex.question[:120] for ex in examples[:3]],
            "sample_answers": [ex.answer[:80] for ex in examples[:3]],
        }
    except Exception as exc:
        meta = {"error": str(exc)}
    st.session_state["benchmark_examples_meta"][key] = meta
    return meta


# ===========================================================================
# Run experiment (unchanged logic, now logs history)
# ===========================================================================

def run_experiment(
    data_source: str, llm: str, train_count: int, eval_count: int,
    max_k: int, utility: str, threshold: float,
    benchmark_file: Path | None = None,
) -> Path:
    output_dir = RESULTS / "runs" / f"{datetime.now():%Y%m%d-%H%M%S}-{data_source}"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_full_research.py"),
        "--data-source", data_source,
        "--llm", llm,
        "--train-samples", str(train_count),
        "--eval-samples", str(eval_count),
        "--max-k", str(max_k),
        "--utility-mode", utility,
        "--threshold", str(threshold),
        "--output-dir", str(output_dir),
        "--skip-plots",
    ]
    if benchmark_file is not None:
        command.extend(["--benchmark-file", str(benchmark_file)])
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    # Log launch
    log_run_launch(ROOT, {
        "data_source": data_source, "llm": llm,
        "train_count": train_count, "eval_count": eval_count,
        "max_k": max_k, "utility": utility, "threshold": threshold,
    })

    status_area = st.empty()
    lines: list[str] = []
    with subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line.rstrip())
            status_area.code("\n".join(lines[-18:]), language="text")
        return_code = process.wait()
    if return_code:
        raise RuntimeError("Research run failed. Review the pipeline output above.")

    # Log completion summary
    summary_path = output_dir / "tables" / "method_summary.csv"
    summary_data: dict = {}
    if summary_path.exists():
        try:
            df = pd.read_csv(summary_path)
            summary_data = df.to_dict(orient="records")  # type: ignore[assignment]
        except Exception:
            pass
    log_run_complete(ROOT, output_dir.name, {"method_summary": summary_data})
    update_project_memory()
    return output_dir


# ===========================================================================
# PROJECT_MEMORY.md auto-update
# ===========================================================================

def update_project_memory() -> None:
    """Rewrite PROJECT_MEMORY.md with current workspace state."""
    teacher_files = _benchmark_files()
    runs = discover_runs()
    history = load_history(ROOT)

    teacher_section = ""
    if teacher_files:
        lines = []
        for f in teacher_files[:10]:
            lines.append(f"  - `{f.relative_to(ROOT)}` ({f.stat().st_size // 1024} KB, {f.suffix})")
        teacher_section = "\n".join(lines)
    else:
        teacher_section = "  - _No benchmark dataset files found yet — place .jsonl/.csv/.xlsx under `data/benchmarks/` or `data/teacher/`._"

    runs_section = "\n".join(f"  - `{r.name}`" for r in runs[:8]) or "  - _No runs yet._"
    recent_events = history[-5:][::-1]
    history_lines = []
    for ev in recent_events:
        ts = ev.get("timestamp", "")[:19]
        etype = ev.get("event", "?")
        history_lines.append(f"  - `{ts}` **{etype}** — " + ", ".join(
            f"{k}={v}" for k, v in ev.items() if k not in {"timestamp", "event"}
        )[:120])
    history_section = "\n".join(history_lines) or "  - _No events yet._"

    content = f"""# PROJECT MEMORY — Adaptive Retrieval Saturation (RAG)

> **Auto-generated** by `app.py` · Last updated: `{datetime.now().isoformat(timespec='seconds')}`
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

{history_section}

---

## 11 · Saved Runs

{runs_section}

---

_Generated by `src/history.py` → `app.py::update_project_memory()`_
"""
    (ROOT / "PROJECT_MEMORY.md").write_text(content, encoding="utf-8")


# ===========================================================================
# Sidebar — dataset switcher + run config
# ===========================================================================

def sidebar() -> tuple[Path | None, str]:
    """Render sidebar. Returns (selected_run_path, active_dataset_label)."""
    _init_ds_state()

    st.sidebar.markdown(
        "<div class='brand-row'><div class='brand-symbol'>S</div><div><div class='brand-title'>Saturation<br>Observatory</div><div class='brand-kicker'>Adaptive retrieval studies</div></div></div>",
        unsafe_allow_html=True,
    )

    # ---- Section 00 : Dataset selector ------------------------------------
    st.sidebar.markdown("<div class='eyebrow'>00 / Evaluation Dataset</div>", unsafe_allow_html=True)

    prev_dataset = st.session_state.get("active_dataset", _DS_MOCK)
    dataset_choice = st.sidebar.selectbox(
        "Select Dataset",
        [_DS_MOCK, _DS_BENCHMARK],
        index=0 if prev_dataset == _DS_MOCK else 1,
        key="ds_selector",
    )

    if dataset_choice != prev_dataset:
        log_dataset_switch(ROOT, prev_dataset, dataset_choice)
        st.session_state["active_dataset"] = dataset_choice
        update_project_memory()

    benchmark_file: Path | None = None
    if dataset_choice == _DS_BENCHMARK:
        benchmark_files = _benchmark_files()
        if benchmark_files:
            bf_labels = [str(f.relative_to(ROOT)) for f in benchmark_files]
            chosen_label = st.sidebar.selectbox(
                "Select Benchmark File",
                bf_labels,
                key="benchmark_file_sel",
                help="Choose a .jsonl, .csv, or .xlsx file from AIR-RAG / RAGLAB"
            )
            benchmark_file = ROOT / chosen_label

            prev_bf = st.session_state.get("benchmark_file_path")
            if str(benchmark_file) != str(prev_bf):
                st.session_state["benchmark_file_path"] = str(benchmark_file)
                log_dataset_switch(ROOT, str(prev_bf or ""), str(benchmark_file), file=str(benchmark_file))
                update_project_memory()

            meta = _load_benchmark_preview(benchmark_file)
            if "error" in meta:
                st.sidebar.error(f"Load error: {meta['error']}")
            else:
                st.sidebar.caption(
                    f"Preview: {meta.get('count_preview', 0)} rows loaded\n\n"
                    + "\n".join(f"• {q}" for q in meta.get("sample_questions", []))
                )
        else:
            st.sidebar.warning(
                "No benchmark dataset files found.\n\n"
                "Place `.jsonl` / `.csv` / `.xlsx` files from AIR-RAG or RAGLAB under:\n\n"
                "`data/benchmarks/` or `data/teacher/`"
            )
            st.sidebar.code(
                "# Quick download example:\n"
                "# git clone https://github.com/aialt/AIR-RAG\n"
                "# xcopy AIR-RAG\\data\\eval_datasets data\\benchmarks /E /I",
                language="powershell",
            )

    st.sidebar.divider()

    # ---- Section 01 : Run config -----------------------------------------
    st.sidebar.markdown("<div class='eyebrow'>01 / Design a run</div>", unsafe_allow_html=True)

    # Map UI dataset choice → pipeline data-source string
    if dataset_choice == _DS_BENCHMARK and benchmark_file is not None:
        pipeline_sources = ["benchmark", "mock"]
        default_source = "benchmark"
        st.sidebar.info("The selected benchmark file is loaded directly by the research pipeline.")
    else:
        pipeline_sources = ["mock", "hotpotqa"]
        default_source = "mock"

    with st.sidebar.form("run-config"):
        dataset_src = st.selectbox("Pipeline data source", pipeline_sources, index=0)
        generator   = st.selectbox("Answer generator", ["extractive", "flan_t5"])
        train_count = st.number_input("Training questions", min_value=2, max_value=10000, value=500, step=50)
        eval_count  = st.number_input("Evaluation questions", min_value=1, max_value=5000, value=100, step=10)
        max_k       = st.slider("Retrieval depth · k", min_value=2, max_value=10, value=6)
        utility     = st.selectbox("Utility target", ["answer_f1", "evidence"])
        threshold   = st.number_input("Stopping threshold · τ", min_value=0.0, max_value=1.0, value=0.01, step=0.005, format="%.3f")
        submitted   = st.form_submit_button("Run research pipeline", type="primary", width="stretch")

    if submitted:
        try:
            with st.status("Research pipeline running", expanded=True) as status:
                selected = run_experiment(
                    dataset_src, generator,
                    int(train_count), int(eval_count),
                    int(max_k), utility, float(threshold),
                    benchmark_file=benchmark_file,
                )
                status.update(label="Run completed", state="complete", expanded=False)
            st.session_state["active_run"] = str(selected)
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    runs    = discover_runs()
    active  = st.session_state.get("active_run")
    options = [str(path) for path in runs]
    selected_path: Path | None = None
    if options:
        index = options.index(active) if active in options else 0
        selected_path_str = st.sidebar.selectbox(
            "Inspect saved run", options, index=index,
            format_func=lambda item: Path(item).name,
        )
        selected_path = Path(selected_path_str)
        st.sidebar.markdown(
            "<div class='note'>Each new experiment gets its own folder under <span class='mono'>results/runs/</span>.</div>",
            unsafe_allow_html=True,
        )

    return selected_path, dataset_choice


# ===========================================================================
# Benchmark dataset preview panel
# ===========================================================================

def benchmark_preview_panel(benchmark_file: Path | None) -> None:
    """Render a preview of the benchmark dataset in the main area."""
    st.markdown(
        "<div class='run-strip teacher'>"
        "<strong>BENCHMARK EVALUATION DATASET &nbsp;/&nbsp; AIR-RAG · RAGLAB</strong>"
        "<span>Schema-normalised preview — pipeline adapts field names automatically</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    if benchmark_file is None:
        st.info("Select a benchmark file in the sidebar to preview it here.")
        return

    with st.spinner("Loading benchmark dataset preview…"):
        try:
            examples = load_teacher_file(benchmark_file, max_samples=50)
        except Exception as exc:
            st.error(f"Could not load `{benchmark_file.name}`: {exc}")
            return

    st.success(f"Loaded **{len(examples)}** examples from `{benchmark_file.name}`")
    cols = st.columns(3)
    cols[0].metric("Questions", len(examples))
    cols[1].metric("Avg documents / query", f"{sum(len(ex.documents) for ex in examples)/max(1,len(examples)):.1f}")
    cols[2].metric("File", benchmark_file.suffix.upper())

    rows = []
    for ex in examples:
        rows.append({
            "query_id":  ex.query_id,
            "question":  ex.question[:100],
            "answer":    ex.answer[:60] if ex.answer else "—",
            "num_docs":  len(ex.documents),
            "doc_titles": " | ".join(d.title for d in ex.documents[:3]),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=380)

    with st.expander("Schema details & field mapping"):
        st.markdown("""
| Canonical field | Accepted source column names |
|---|---|
| `question` | question, query, input, q, prompt, instruction |
| `answer` | answer, output, label, gold_answer, target, reference, ground_truth, response |
| `query_id` | id, qid, query_id, question_id, idx, index |
| `documents` | context, contexts, passages, docs, documents, retrieved_docs, ctxs, paragraphs |

Supported formats: `.jsonl`, `.json`, `.csv`, `.tsv`, `.xlsx`

**How to add your files:**
```powershell
# Create the benchmark data folder
mkdir data\\benchmarks

# Example: copy AIR-RAG eval datasets
# git clone https://github.com/aialt/AIR-RAG
# xcopy AIR-RAG\\data\\eval_datasets data\\benchmarks /E /I

# Example: copy RAGLAB datasets
# git clone https://github.com/fate-ubw/RAGLAB
# xcopy RAGLAB\\data data\\benchmarks /E /I
```
""")


# ===========================================================================
# Main results dashboard (unchanged logic from previous version)
# ===========================================================================

def results_dashboard(run: Path, dataset_label: str) -> None:
    is_benchmark = dataset_label == _DS_BENCHMARK
    summary       = table(run, "method_summary.csv")
    evaluation    = table(run, "evaluation_results.csv")
    trajectories  = table(run, "training_trajectories.csv")
    test_traj     = table(run, "test_trajectories.csv")
    metadata_path = run / "run_metadata.json"
    metadata      = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    metrics_path  = run / "tables" / "predictor_test_metrics.json"
    metrics       = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    if summary.empty:
        st.warning("The selected run has no method summary yet.")
        return

    best_quality = summary.sort_values("answer_f1", ascending=False).iloc[0]
    best_depth   = summary.sort_values("selected_k").iloc[0]

    strip_cls = "run-strip teacher" if is_benchmark else "run-strip"
    ds_tag    = "BENCHMARK / AIR-RAG · RAGLAB" if is_benchmark else metadata.get("data_source", "unknown").upper()
    st.markdown(
        f"<div class='{strip_cls}'><strong>ACTIVE RUN &nbsp;/&nbsp; {run.name}</strong>"
        f"<span>{ds_tag} &nbsp;·&nbsp; k ≤ {metadata.get('max_k', '—')} &nbsp;·&nbsp; "
        f"{metadata.get('retrieval_backend', 'backend pending')}</span></div>",
        unsafe_allow_html=True,
    )

    metric = st.columns(4)
    metric[0].metric("Best mean answer F1", f"{best_quality['answer_f1']:.3f}", str(best_quality["method"]).replace("_", " "))
    metric[1].metric("Lowest mean depth",   f"k = {best_depth['selected_k']:.1f}", str(best_depth["method"]).replace("_", " "))
    metric[2].metric("Within one of oracle", f"{best_depth.get('k_star_within_1', 0):.0%}", "lowest-depth policy")
    metric[3].metric("Test predictor MAE",   f"{metrics.get('mae', float('nan')):.3f}" if metrics else "—")

    compare, query_audit, gain, record = st.tabs(["Policy comparison", "Query decisions", "Saturation curves", "Run record"])

    with compare:
        st.markdown("<div class='section-title'><strong>Quality and retrieval cost</strong><span>MEAN ACROSS HELD-OUT QUERIES</span></div>", unsafe_allow_html=True)
        quality_chart, cost_chart = st.columns([1.2, 1])
        with quality_chart:
            st.bar_chart(summary.set_index("method")[["answer_f1"]], color="#315c48", height=300)
        with cost_chart:
            cost_column = st.selectbox("Cost signal", ["selected_k", "context_tokens", "retrieval_calls", "latency_ms"],
                                       format_func=lambda item: item.replace("_", " ").title())
            st.bar_chart(summary.set_index("method")[[cost_column]], color="#ef795f", height=300)
        columns = [n for n in ["method", "answer_f1", "answer_exact_match", "selected_k", "context_tokens",
                                "retrieval_calls", "k_star_error", "k_star_within_1", "quality_per_call"] if n in summary]
        st.dataframe(summary[columns].sort_values("answer_f1", ascending=False), width="stretch", hide_index=True)
        st.caption("Proxy methods are not exact reproductions of the Stop-RAG or TASR papers.")

    with query_audit:
        st.markdown("<div class='section-title'><strong>Inspect stopping decisions</strong><span>QUERY × METHOD</span></div>", unsafe_allow_html=True)
        if not evaluation.empty:
            methods = sorted(evaluation["method"].dropna().unique())
            chosen  = st.multiselect("Policies to show", methods, default=methods)
            filtered = evaluation[evaluation["method"].isin(chosen)]
            columns  = [n for n in ["query_id", "method", "selected_k", "oracle_k_star", "k_star_error",
                                     "stop_reason", "answer_f1", "context_tokens", "latency_ms"] if n in filtered]
            st.dataframe(filtered[columns], width="stretch", hide_index=True, height=430)

            if "answer" in filtered.columns:
                query_ids = sorted(filtered["query_id"].dropna().unique())
                query_id  = st.selectbox("Read answer trace", query_ids, key="audit_query_sel")
                traces    = filtered[filtered["query_id"] == query_id]
                for _, row in traces.iterrows():
                    with st.expander(f"{row['method']} · k={row['selected_k']} · F1={row['answer_f1']:.2f}"):
                        st.write("**Generated answer**", row["answer"])
                        st.write("**Reference**", row["reference"])
                        st.caption(f"Stop rule: {row['stop_reason']}")
                        log_query_inspect(ROOT, str(query_id), str(row["method"]), {
                            "selected_k": int(row["selected_k"]),
                            "answer_f1":  float(row["answer_f1"]),
                            "stop_reason": str(row["stop_reason"]),
                        })
        else:
            st.caption("No per-query evaluation table found.")

    with gain:
        st.markdown("<div class='section-title'><strong>Gain through retrieval depth</strong><span>TRAINING / HELD-OUT TRAJECTORIES</span></div>", unsafe_allow_html=True)
        curve = test_traj if not test_traj.empty else trajectories
        if not curve.empty:
            metric_name = st.radio("Trajectory signal", ["utility", "marginal_gain", "answer_f1"],
                                   horizontal=True, key="trajectory-metric")
            if metric_name in curve:
                st.line_chart(curve.groupby("k", as_index=False)[metric_name].mean().set_index("k"),
                              color="#315c48", height=330)
                query_ids     = sorted(curve["query_id"].dropna().unique())
                selected_qid  = st.selectbox("Single-query trajectory", query_ids, key="gain_query_sel")
                per_query     = curve[curve["query_id"] == selected_qid].set_index("k")
                visible       = [n for n in ["utility", "marginal_gain", "answer_f1"] if n in per_query]
                st.line_chart(per_query[visible], height=280)
            else:
                st.caption(f"{metric_name} is not available for this trajectory export.")
        else:
            st.caption("No trajectory data in this run.")

    with record:
        st.markdown("<div class='section-title'><strong>Experiment provenance</strong><span>CONFIGURATION & ARTIFACTS</span></div>", unsafe_allow_html=True)
        st.json(metadata, expanded=True)
        artifacts = sorted(p for p in run.rglob("*") if p.is_file())
        if artifacts:
            listing = pd.DataFrame({
                "file":    [str(p.relative_to(run)) for p in artifacts],
                "size_kb": [round(p.stat().st_size / 1024, 1) for p in artifacts],
            })
            st.dataframe(listing, width="stretch", hide_index=True)


# ===========================================================================
# History panel
# ===========================================================================

def history_panel() -> None:
    history = load_history(ROOT)
    if not history:
        return

    with st.expander(f"📋 Run & Prediction History  ({len(history)} events)", expanded=False):
        # Summary metrics
        c1, c2, c3, c4 = st.columns(4)
        event_types  = [e.get("event") for e in history]
        c1.metric("Total events",    len(history))
        c2.metric("Runs launched",   event_types.count("run_launch"))
        c3.metric("Runs completed",  event_types.count("run_complete"))
        c4.metric("Dataset switches", event_types.count("dataset_switch"))

        st.markdown("---")

        # Filter
        unique_types = sorted(set(event_types) - {None})
        filter_types = st.multiselect("Filter by event type", unique_types, default=unique_types, key="hist_filter")

        rows = []
        for ev in reversed(history):
            etype = ev.get("event", "?")
            if etype not in filter_types:
                continue
            ts     = ev.get("timestamp", "")[:19].replace("T", " ")
            detail = {k: v for k, v in ev.items() if k not in {"timestamp", "event"}}
            # Flatten nested dicts for display
            flat_detail = {}
            for k, v in detail.items():
                if isinstance(v, dict):
                    flat_detail[k] = json.dumps(v)[:120]
                elif isinstance(v, list):
                    flat_detail[k] = str(v)[:80]
                else:
                    flat_detail[k] = str(v)[:120]
            rows.append({"timestamp": ts, "event": etype, **flat_detail})

        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, width="stretch", hide_index=True, height=min(600, 55 + 35 * len(rows)))
        else:
            st.caption("No events match the current filter.")

        col_dl, _ = st.columns([1, 3])
        hist_path = ROOT / "project_history.json"
        if hist_path.exists():
            with col_dl:
                st.download_button(
                    "⬇ Download project_history.json",
                    data=hist_path.read_bytes(),
                    file_name="project_history.json",
                    mime="application/json",
                )


# ===========================================================================
# Top-level orchestration
# ===========================================================================

def dashboard() -> None:
    run, dataset_label = sidebar()

    is_benchmark = dataset_label == _DS_BENCHMARK
    benchmark_file_str = st.session_state.get("benchmark_file_path")
    benchmark_file     = Path(benchmark_file_str) if benchmark_file_str else None

    ds_badge  = ('<span class="ds-badge ds-teacher">BENCHMARK / AIR-RAG · RAGLAB</span>'
                 if is_benchmark else
                 '<span class="ds-badge ds-mock">MOCK DATASET</span>')
    right_tag = "LOCAL RUNS &nbsp;·&nbsp; REPRODUCIBLE OUTPUTS"

    st.markdown(
        f"<div class='masthead'><span class='eyebrow'>RESEARCH WORKSPACE &nbsp;/&nbsp; "
        f"HOTPOTQA DISTRACTOR + {ds_badge}</span><span class='eyebrow'>{right_tag}</span></div>",
        unsafe_allow_html=True,
    )
    st.markdown("<h1 class='headline'>How much evidence<br>is enough?</h1>", unsafe_allow_html=True)
    st.markdown("<div class='dek'>Study when retrieval saturates, what each policy costs, and how close it lands to the offline oracle.</div>", unsafe_allow_html=True)

    # Benchmark dataset panel
    if is_benchmark:
        benchmark_preview_panel(benchmark_file)
        st.divider()

    # Results panel
    if run is None:
        st.markdown(
            "<div class='run-strip'><strong>NO RUN SELECTED</strong>"
            "<span>Start a mock run in the left rail to populate the research workspace.</span></div>",
            unsafe_allow_html=True,
        )
        st.info("Use the configuration rail to launch the complete pipeline.")
        st.markdown("<div class='note'>Official Stop-RAG and TASR results remain external; local proxy policies are explicitly labeled as proxies.</div>", unsafe_allow_html=True)
    else:
        results_dashboard(run, dataset_label)

    # History panel (always at the bottom)
    st.divider()
    history_panel()

    st.markdown("<div class='note'>Offline oracle depth is evaluation-only. The live controller sees only observable query and retrieval features. Published baseline numbers require running the official external implementations.</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Ensure PROJECT_MEMORY.md exists on first load
# ---------------------------------------------------------------------------
_mem_path = ROOT / "PROJECT_MEMORY.md"
if not _mem_path.exists():
    update_project_memory()

dashboard()
