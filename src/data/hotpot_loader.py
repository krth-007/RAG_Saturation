from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

from .schema import Document, QueryExample


def _build_example(row) -> QueryExample:
    contexts: list[Document] = []
    for idx, (title, sentences) in enumerate(
        zip(row["context"]["title"], row["context"]["sentences"])
    ):
        contexts.append(
            Document(
                doc_id=f"{row['id']}_d{idx}",
                title=str(title),
                sentences=[str(s) for s in sentences],
            )
        )
    supporting = list(zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]))
    return QueryExample(
        query_id=str(row["id"]),
        question=str(row["question"]),
        answer=str(row["answer"]),
        documents=contexts,
        supporting_facts=[(str(t), int(s)) for t, s in supporting],
    )


def load_hotpotqa(
    split: str = "validation",
    max_samples: int | None = None,
    cache_dir: str | None = None,
    streaming: bool = False,
) -> list[QueryExample]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required for HotpotQA. "
            "Install requirements_optional.txt."
        ) from exc

    ds = load_dataset(
        "hotpotqa/hotpot_qa",
        name="distractor",
        split=split,
        cache_dir=cache_dir,
        streaming=streaming,
    )

    examples: list[QueryExample] = []
    iterator: Iterable = ds
    for row in iterator:
        examples.append(_build_example(row))
        if max_samples and len(examples) >= max_samples:
            break
    return examples


def build_global_corpus(examples: list[QueryExample], max_docs: int | None = None) -> list[Document]:
    unique: "OrderedDict[tuple[str, str], Document]" = OrderedDict()
    for ex in examples:
        for doc in ex.documents:
            key = (doc.title, doc.text)
            if key not in unique:
                unique[key] = Document(
                    doc_id=f"global_{len(unique)}",
                    title=doc.title,
                    sentences=doc.sentences,
                )
                if max_docs and len(unique) >= max_docs:
                    return list(unique.values())
    return list(unique.values())
