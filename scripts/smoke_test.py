from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.baselines import fixed_k
from src.controller.adaptive_controller import AdaptiveController
from src.data.mock_loader import load_mock_examples
from src.features.feature_extractor import FeatureExtractor
from src.predictor.model import MarginalGainPredictor
from src.retrieval.embedding_store import EmbeddingStore
from src.retrieval.retriever import DenseRetriever
from src.utility.trajectory import build_predictor_training_frame, build_query_trajectory
from src.utility.utility import UtilityConfig
from src.generation.generator import ExtractiveGenerator


def main() -> None:
    examples = load_mock_examples()
    corpus = [doc for ex in examples for doc in ex.documents]
    store = EmbeddingStore("unused", backend="tfidf")
    retriever = DenseRetriever(corpus, store)
    retriever.fit()
    feature_extractor = FeatureExtractor(20, retriever.store)
    generator = ExtractiveGenerator()
    cfg = UtilityConfig(mode="answer_f1", saturation_threshold=0.01, saturation_patience=2)

    traj = build_query_trajectory(
        examples[0],
        retriever.progressive_search(examples[0].question, 5),
        feature_extractor,
        cfg,
        generator=generator,
    )
    frame = build_predictor_training_frame(traj)
    predictor = MarginalGainPredictor().fit(frame)
    controller = AdaptiveController(predictor, feature_extractor, threshold=0.01, max_k=5)
    decision = controller.choose_k(
        examples[0], retriever.progressive_search(examples[0].question, 5)
    )

    assert not frame.empty
    assert decision.selected_k >= 1
    assert len(predictor.predict(frame)) == len(frame)
    assert fixed_k(5, 3).selected_k == 3
    print("SMOKE TEST PASSED")
    print(f"Retrieval backend: {retriever.store.backend_used}")
    print(f"Training rows: {len(frame)}")
    print(f"Sample predicted next-step marginal gain: {decision.predictions[:1]}")


if __name__ == "__main__":
    main()
