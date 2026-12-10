from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.utils.class_weight import compute_sample_weight


class GradientBoostingBaseline:
    """CPU baseline for direction classification and return quantiles."""

    def __init__(
        self,
        *,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        max_iter: int = 200,
        max_leaf_nodes: int = 31,
        learning_rate: float = 0.05,
        l2_regularization: float = 1.0,
        min_samples_leaf: int = 20,
        max_bins: int = 255,
        random_state: int = 42,
    ) -> None:
        self.quantiles = tuple(quantiles)
        self.classifier = HistGradientBoostingClassifier(
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            learning_rate=learning_rate,
            l2_regularization=l2_regularization,
            min_samples_leaf=min_samples_leaf,
            max_bins=max_bins,
            random_state=random_state,
        )
        self.regressors = {
            quantile: HistGradientBoostingRegressor(
                loss="quantile",
                quantile=quantile,
                max_iter=max_iter,
                max_leaf_nodes=max_leaf_nodes,
                learning_rate=learning_rate,
                l2_regularization=l2_regularization,
                min_samples_leaf=min_samples_leaf,
                max_bins=max_bins,
                random_state=random_state,
            )
            for quantile in self.quantiles
        }

    def fit(
        self,
        features: NDArray[np.float64],
        direction: NDArray[np.int_],
        future_return: NDArray[np.float64],
    ) -> GradientBoostingBaseline:
        weights = compute_sample_weight(class_weight="balanced", y=direction)
        self.classifier.fit(features, direction, sample_weight=weights)
        for regressor in self.regressors.values():
            regressor.fit(features, future_return)
        return self

    def predict_direction(self, features: NDArray[np.float64]) -> NDArray[np.int_]:
        return cast(NDArray[np.int_], self.classifier.predict(features).astype(int))

    def predict_probabilities(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        raw = self.classifier.predict_proba(features)
        probabilities = np.zeros((len(features), 3), dtype=float)
        for source_index, label in enumerate(self.classifier.classes_):
            probabilities[:, int(label) + 1] = raw[:, source_index]
        return probabilities

    def predict_quantiles(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.column_stack(
            [self.regressors[quantile].predict(features) for quantile in self.quantiles]
        )
