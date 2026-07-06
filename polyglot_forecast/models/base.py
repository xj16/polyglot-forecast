"""The common forecaster interface."""

from __future__ import annotations

import abc

import numpy as np


class Forecaster(abc.ABC):
    """Abstract base class for all forecasters.

    Subclasses implement :meth:`_fit` and :meth:`_predict`. The public
    :meth:`fit` / :meth:`predict` wrappers handle validation so every model
    behaves consistently.
    """

    def __init__(self) -> None:
        self._fitted = False
        self._y_train: np.ndarray | None = None

    # -- public API ---------------------------------------------------------
    def fit(self, y_train) -> "Forecaster":
        y = np.asarray(y_train, dtype=float).ravel()
        if y.size == 0:
            raise ValueError("y_train is empty")
        if not np.all(np.isfinite(y)):
            raise ValueError("y_train contains non-finite values")
        self._y_train = y
        self._fit(y)
        self._fitted = True
        return self

    def predict(self, h: int) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("model must be fit before predict")
        if h < 1:
            raise ValueError("horizon h must be >= 1")
        out = np.asarray(self._predict(int(h)), dtype=float).ravel()
        if out.size != h:
            raise RuntimeError(
                f"{type(self).__name__} returned {out.size} values, expected {h}"
            )
        return out

    @property
    def name(self) -> str:
        return type(self).__name__

    # -- to implement -------------------------------------------------------
    @abc.abstractmethod
    def _fit(self, y: np.ndarray) -> None:
        ...

    @abc.abstractmethod
    def _predict(self, h: int) -> np.ndarray:
        ...
