from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Document:
    doc_id: str
    title: str
    sentences: list[str]

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


@dataclass
class QueryExample:
    query_id: str
    question: str
    answer: str
    documents: list[Document]
    supporting_facts: list[tuple[str, int]] = field(default_factory=list)


@dataclass
class RetrievedDocument:
    document: Document
    score: float
    rank: int


@dataclass
class TrajectoryRow:
    query_id: str
    k: int
    utility: float
    marginal_gain: float
    mean_score: float
    max_score: float
    score_std: float
    score_drop: float
    redundancy: float
    diversity: float
    fact_recall: float
    title_recall: float
    coverage_growth: float
