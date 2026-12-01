from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "retrieval_depth",
    "top_score",
    "mean_score",
    "median_score",
    "min_score",
    "max_score",
    "score_std",
    "score_drop",
    "last_score",
    "redundancy",
    "diversity",
    "query_coverage",
    "new_information_ratio",
    "source_count",
    "avg_doc_length",
    "query_length",
]


class _NativeXGBoostRegressor:
    def __init__(self, booster):
        self.booster = booster

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb

        matrix = xgb.DMatrix(
            features.to_numpy(dtype=np.float32),
            feature_names=FEATURE_COLUMNS,
        )
        return self.booster.predict(matrix)


class MarginalGainPredictor:
    """Regressor for the *next-step* marginal gain."""

    def __init__(self, model=None):
        self.model = model

    def fit(self, df: pd.DataFrame, params: dict | None = None) -> "MarginalGainPredictor":
        if df.empty:
            raise ValueError("Cannot train predictor on an empty frame.")
        missing = [c for c in FEATURE_COLUMNS + ["target_delta_gain"] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing training columns: {missing}")

        params = params or {}
        features = df[FEATURE_COLUMNS]
        targets = df["target_delta_gain"]
        try:
            from xgboost import XGBRegressor

            model = XGBRegressor(
                n_estimators=int(params.get("n_estimators", 300)),
                max_depth=int(params.get("max_depth", 5)),
                learning_rate=float(params.get("learning_rate", 0.05)),
                subsample=float(params.get("subsample", 0.9)),
                colsample_bytree=float(params.get("colsample_bytree", 0.9)),
                objective="reg:squarederror",
                random_state=int(params.get("random_state", 42)),
                n_jobs=int(params.get("n_jobs", -1)),
            )
            model.fit(features, targets)
            self.model = model
        except Exception:
            try:
                import xgboost as xgb

                train_matrix = xgb.DMatrix(
                    features.to_numpy(dtype=np.float32),
                    label=targets.to_numpy(dtype=np.float32),
                    feature_names=FEATURE_COLUMNS,
                )
                booster = xgb.train(
                    {
                        "objective": "reg:squarederror",
                        "max_depth": int(params.get("max_depth", 5)),
                        "eta": float(params.get("learning_rate", 0.05)),
                        "subsample": float(params.get("subsample", 0.9)),
                        "colsample_bytree": float(params.get("colsample_bytree", 0.9)),
                        "seed": int(params.get("random_state", 42)),
                        "nthread": int(params.get("n_jobs", -1)),
                    },
                    train_matrix,
                    num_boost_round=int(params.get("n_estimators", 300)),
                )
                self.model = _NativeXGBoostRegressor(booster)
            except Exception as native_error:
                try:
                    from sklearn.ensemble import RandomForestRegressor

                    model = RandomForestRegressor(
                        n_estimators=300,
                        max_depth=10,
                        random_state=42,
                        n_jobs=-1,
                    )
                    model.fit(features, targets)
                    self.model = model
                except Exception as fallback_error:
                    raise RuntimeError(
                        "Could not train the predictor with XGBoost or RandomForest. "
                        "Check the XGBoost and scikit-learn installations."
                    ) from fallback_error
        return self

    def predict_one(self, features: dict[str, float]) -> float:
        if self.model is None:
            raise RuntimeError("Predictor has not been trained.")
        row = pd.DataFrame([{c: features.get(c, 0.0) for c in FEATURE_COLUMNS}])
        return float(self.model.predict(row)[0])

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Predictor has not been trained.")
        return np.asarray(self.model.predict(df[FEATURE_COLUMNS]), dtype=float)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "features": FEATURE_COLUMNS}, p)

    @classmethod
    def load(cls, path: str | Path) -> "MarginalGainPredictor":
        obj = joblib.load(path)
        return cls(model=obj["model"])
