"""
Teacher Dataset Loader — AIR-RAG / RAGLAB schema adapter.

Supported file formats  : .jsonl, .csv, .xlsx, .tsv
Supported column layouts: AIR-RAG eval_datasets columns and RAGLAB columns.

Schema normalisation maps any recognized column to the canonical QueryExample
fields used by the rest of the pipeline.  Unknown columns are silently ignored.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

import pandas as pd

from .schema import Document, QueryExample

# ---------------------------------------------------------------------------
# Column-name aliases  →  canonical name
# ---------------------------------------------------------------------------
_QUESTION_ALIASES = {"question", "query", "input", "q", "prompt", "instruction", "claim"}
_ANSWER_ALIASES   = {"answer", "answers", "output", "label", "gold_answer", "target",
                     "reference", "ground_truth", "response"}
_ID_ALIASES       = {"_id", "id", "qid", "query_id", "question_id", "idx", "index"}
_CONTEXT_ALIASES  = {"context", "contexts", "context_list", "passages", "docs", "documents",
                     "retrieved_docs", "gold_docs", "ctxs", "paragraphs", "facts", "evidence"}


def _pick(columns: list[str], aliases: set[str]) -> str | None:
    for col in columns:
        if col.lower() in aliases:
            return col
    return None


def _parse_doc_list(items: list[Any], qid: str) -> list[Document]:
    """Parse list of items into Documents (handles dicts, [title, [sentences]], strings)."""
    docs: list[Document] = []
    for di, item in enumerate(items):
        if isinstance(item, dict):
            text  = item.get("text") or item.get("content") or item.get("passage") or str(item)
            title = item.get("title") or item.get("id") or f"doc{di}"
            docs.append(Document(doc_id=f"{qid}_d{di}", title=str(title), sentences=[str(text)]))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            title = str(item[0])
            sents = item[1]
            if isinstance(sents, list):
                sentences = [str(s) for s in sents if str(s).strip()]
            else:
                sentences = [str(sents)]
            docs.append(Document(doc_id=f"{qid}_d{di}", title=title, sentences=sentences or [title]))
        elif isinstance(item, str):
            docs.append(Document(doc_id=f"{qid}_d{di}", title=f"doc{di}", sentences=[item]))
        else:
            docs.append(Document(doc_id=f"{qid}_d{di}", title=f"doc{di}", sentences=[str(item)]))
    return docs


def _normalise_row(
    row: dict[str, Any],
    q_col: str,
    a_col: str | None,
    id_col: str | None,
    ctx_col: str | None,
    idx: int,
) -> QueryExample:
    """Convert one raw dict into a QueryExample."""
    question = str(row.get(q_col, "")).strip()

    raw_ans = row.get(a_col) if a_col else ""
    if isinstance(raw_ans, list):
        answer = str(raw_ans[0]) if raw_ans else ""
    elif isinstance(raw_ans, bool):
        answer = "yes" if raw_ans else "no"
    else:
        answer = str(raw_ans).strip() if raw_ans is not None else ""

    qid = str(row.get(id_col, f"teacher_{idx}")) if id_col else f"teacher_{idx}"

    docs: list[Document] = []
    raw_ctx = row.get(ctx_col) if ctx_col else None

    if raw_ctx is None:
        docs.append(Document(doc_id=f"{qid}_d0", title="context", sentences=[answer or question]))
    elif isinstance(raw_ctx, str):
        try:
            parsed = json.loads(raw_ctx)
        except (json.JSONDecodeError, TypeError):
            parsed = None

        if isinstance(parsed, list):
            docs = _parse_doc_list(parsed, qid)
        else:
            paragraphs = [p.strip() for p in raw_ctx.split("\n\n") if p.strip()]
            if not paragraphs:
                paragraphs = [raw_ctx.strip()]
            for di, para in enumerate(paragraphs):
                docs.append(Document(doc_id=f"{qid}_d{di}", title=f"para{di}", sentences=[para]))
    elif isinstance(raw_ctx, list):
        docs = _parse_doc_list(raw_ctx, qid)

    if not docs:
        docs.append(Document(doc_id=f"{qid}_d0", title="fallback", sentences=[question]))

    return QueryExample(query_id=qid, question=question, answer=answer, documents=docs)


def _load_records(path: pathlib.Path) -> list[dict]:
    """Read a file into a list of dicts regardless of extension."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    if suffix == ".json":
        with path.open(encoding="utf-8") as fh:
            obj = json.load(fh)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            # Try common wrapper keys
            for key in ("data", "examples", "questions", "rows", "items"):
                if key in obj and isinstance(obj[key], list):
                    return obj[key]
            return [obj]
    if suffix in (".csv", ".tsv"):
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(path, sep=sep, dtype=str).fillna("")
        return df.to_dict(orient="records")
    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path, dtype=str).fillna("")
        return df.to_dict(orient="records")
    raise ValueError(f"Unsupported file extension: {suffix}")


def load_teacher_file(
    path: str | pathlib.Path,
    max_samples: int | None = None,
) -> list[QueryExample]:
    """Load any .jsonl / .csv / .xlsx file from AIR-RAG or RAGLAB into QueryExamples."""
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Teacher dataset file not found: {path}")

    records = _load_records(path)
    if not records:
        raise ValueError(f"No records found in {path}")

    sample = records[0]
    columns = list(sample.keys())

    q_col  = _pick(columns, _QUESTION_ALIASES)
    a_col  = _pick(columns, _ANSWER_ALIASES)
    id_col = _pick(columns, _ID_ALIASES)
    ctx_col = _pick(columns, _CONTEXT_ALIASES)

    if q_col is None:
        # Fallback: treat the first string column as the question
        for col, val in sample.items():
            if isinstance(val, str) and len(val) > 10:
                q_col = col
                break
    if q_col is None:
        raise ValueError(
            f"Cannot identify a question column in {path}. "
            f"Found columns: {columns}"
        )

    examples: list[QueryExample] = []
    for idx, record in enumerate(records):
        if max_samples and idx >= max_samples:
            break
        try:
            ex = _normalise_row(record, q_col, a_col, id_col, ctx_col, idx)
            examples.append(ex)
        except Exception:
            continue  # skip malformed rows silently

    return examples


def scan_teacher_files(data_dir: str | pathlib.Path) -> list[pathlib.Path]:
    """Return all loadable dataset files under data_dir (recursively)."""
    data_dir = pathlib.Path(data_dir)
    extensions = {".jsonl", ".json", ".csv", ".tsv", ".xlsx", ".xls"}
    found = []
    for ext in extensions:
        found.extend(data_dir.rglob(f"*{ext}"))
    # Exclude HotpotQA cache arrow meta JSON + result CSV/JSON files
    exclude_dirs = {"cache", "__pycache__", "results", ".git"}
    filtered = [
        p for p in found
        if not any(part in exclude_dirs for part in p.parts)
        and p.stat().st_size > 100  # skip empty / tiny files
    ]
    return sorted(filtered)
