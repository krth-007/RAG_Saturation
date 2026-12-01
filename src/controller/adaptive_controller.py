from __future__ import annotations

from dataclasses import dataclass

from ..features.feature_extractor import FeatureExtractor
from ..predictor.model import MarginalGainPredictor


@dataclass
class AdaptiveResult:
    selected_k: int
    stop_reason: str
    predictions: list[float]


class AdaptiveController:
    """Online controller: at depth k, predict gain from the *next* retrieval step."""

    def __init__(
        self,
        predictor: MarginalGainPredictor,
        feature_extractor: FeatureExtractor,
        threshold: float = 0.01,
        max_k: int = 6,
        min_k: int = 1,
        confidence_multiplier: float = 1.0,
    ):
        self.predictor = predictor
        self.feature_extractor = feature_extractor
        self.threshold = threshold
        self.max_k = max_k
        self.min_k = min_k
        self.confidence_multiplier = confidence_multiplier

    def choose_k(self, example, progressive_rankings) -> AdaptiveResult:
        if not progressive_rankings:
            return AdaptiveResult(0, "no_retrieval_candidates", [])

        predictions = []
        upper = min(self.max_k, len(progressive_rankings))
        for k in range(1, upper + 1):
            current = progressive_rankings[k - 1]
            if k >= upper:
                return AdaptiveResult(k, "max_k_or_candidates_exhausted", predictions)

            features = self.feature_extractor.extract(example, current)
            predicted_gain = self.predictor.predict_one(features)
            predicted_gain *= self.confidence_multiplier
            predictions.append(float(predicted_gain))

            if k >= self.min_k and predicted_gain <= self.threshold:
                return AdaptiveResult(k, "predicted_next_gain_below_threshold", predictions)

        return AdaptiveResult(upper, "max_k_or_candidates_exhausted", predictions)
