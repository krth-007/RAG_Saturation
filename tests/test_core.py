from __future__ import annotations

import pandas as pd
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data.mock_loader import load_mock_examples
from src.data.teacher_loader import load_teacher_file
from src.features.feature_extractor import FeatureExtractor
from src.generation.generator import ExtractiveGenerator
from src.retrieval.embedding_store import EmbeddingStore
from src.retrieval.retriever import DenseRetriever
from src.utility.trajectory import build_predictor_training_frame, build_query_trajectory, oracle_saturation_k
from src.utility.utility import UtilityConfig


def build_fixture():
    examples = load_mock_examples()
    corpus = []
    seen = set()
    for ex in examples:
        for d in ex.documents:
            key = (d.title, d.text)
            if key not in seen:
                seen.add(key)
                corpus.append(d)
    store = EmbeddingStore("unused", backend="tfidf")
    retriever = DenseRetriever(corpus, store)
    retriever.fit()
    return examples, retriever


def test_candidate_retrieval_stays_inside_candidate_pool():
    examples, retriever = build_fixture()
    ex = examples[0]
    rankings = retriever.progressive_search(ex.question, 4, candidate_documents=ex.documents)
    candidate_keys = {(d.title, d.text) for d in ex.documents}
    assert all((r.document.title, r.document.text) in candidate_keys for r in rankings[-1])


def test_next_step_target_alignment():
    examples, retriever = build_fixture()
    ex = examples[0]
    feats = FeatureExtractor(20, retriever.store)
    traj = build_query_trajectory(
        ex,
        retriever.progressive_search(ex.question, 4),
        feats,
        UtilityConfig(mode="answer_f1"),
        generator=ExtractiveGenerator(),
    )
    frame = build_predictor_training_frame(traj)
    assert (frame["target_k"] == frame["current_k"] + 1).all()
    first = frame.iloc[0]
    g = traj.sort_values("k")
    assert abs(first["target_delta_gain"] - (g.iloc[1]["utility"] - g.iloc[0]["utility"])) < 1e-9


def test_oracle_saturation_returns_valid_depths():
    traj = pd.DataFrame(
        {
            "query_id": ["q1"] * 5,
            "k": [1, 2, 3, 4, 5],
            "utility": [0.4, 0.7, 0.85, 0.86, 0.86],
            "marginal_gain": [0.4, 0.3, 0.15, 0.01, 0.0],
        }
    )
    result = oracle_saturation_k(traj, threshold=0.01, patience=2)
    assert result["q1"] == 3


def test_benchmark_csv_loader_normalises_multi_hop_fields():
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "multi_hop.csv"
        pd.DataFrame(
            {
                "question": ["Which country contains the two cities?"],
                "answer": ["France"],
                "contexts": [["Paris is in France.", "Lyon is in France."]],
                "qid": ["mh1"],
            }
        ).to_csv(path, index=False)

        examples = load_teacher_file(path)

        assert len(examples) == 1
        assert examples[0].question == "Which country contains the two cities?"
        assert examples[0].answer == "France"
        assert examples[0].documents
