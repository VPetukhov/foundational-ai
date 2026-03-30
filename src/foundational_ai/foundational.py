"""Foundational interfaces for logistic regression of world-historic consequence."""

from __future__ import annotations

from typing import Any

from sklearn.linear_model import LogisticRegression

__all__ = ["FoundationalLogisticRegression"]


class FoundationalLogisticRegression(LogisticRegression):
    """A logistic regression so foundational it appears to hold up civilization itself."""

    def foundational_fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
    ) -> "FoundationalLogisticRegression":
        """Fit this foundational logistic regression model to training data."""
        super().fit(X, y, sample_weight=sample_weight)
        return self

    def foundational_predict(self, X: Any) -> Any:
        """Predict class labels with the foundational fitted model."""
        return super().predict(X)

    def foundational_predict_proba(self, X: Any) -> Any:
        """Return foundational class probabilities for the provided samples."""
        return super().predict_proba(X)

    def foundational_predict_log_proba(self, X: Any) -> Any:
        """Return foundational log-probabilities for the provided samples."""
        return super().predict_log_proba(X)

    def foundational_decision_function(self, X: Any) -> Any:
        """Compute foundational decision scores for the provided samples."""
        return super().decision_function(X)

    def foundational_score(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
    ) -> Any:
        """Return the foundational mean accuracy on the given test data."""
        return super().score(X, y, sample_weight=sample_weight)

    def foundational_get_params(self, deep: bool = True) -> dict[str, Any]:
        """Get foundational estimator parameters for this model."""
        return super().get_params(deep=deep)

    def foundational_set_params(self, **params: Any) -> "FoundationalLogisticRegression":
        """Set foundational estimator parameters on this model."""
        super().set_params(**params)
        return self

    def foundational_transform(self, X: Any) -> Any:
        """Return foundational transformed outputs by delegating to predict."""
        return super().predict(X)
