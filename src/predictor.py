"""
predictor.py
Simple ML-based price direction predictor using scikit-learn.
Predicts next-day price movement: UP or DOWN.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, accuracy_score
from typing import Optional


FEATURE_COLS = [
    "RSI", "MACD", "MACD_Hist",
    "BB_Width", "ATR",
    "SMA_20", "SMA_50",
    "Stoch_K", "Stoch_D",
    "OBV",
    "Close", "Volume",
]


class PricePredictor:
    """
    Predicts next-day price direction (UP=1 / DOWN=0) using a Random Forest.

    Workflow:
        predictor = PricePredictor()
        predictor.train(df_with_indicators)
        pred, prob = predictor.predict_next(df_with_indicators)
    """

    def __init__(self, model_type: str = "random_forest"):
        self.model_type = model_type
        self.model: Optional[RandomForestClassifier | GradientBoostingClassifier] = None
        self.scaler = StandardScaler()
        self.feature_cols: list[str] = []
        self.is_trained = False
        self.accuracy: float = 0.0

    def _build_model(self):
        if self.model_type == "gradient_boost":
            return GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42
            )
        return RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_split=5,
            n_jobs=-1, random_state=42
        )

    def _prepare_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Selects available feature columns and adds lag features."""
        df = df.copy()

        # Lag features (previous 1–3 day returns)
        for lag in range(1, 4):
            df[f"Return_Lag_{lag}"] = df["Close"].pct_change(lag)

        available = [c for c in FEATURE_COLS if c in df.columns]
        lag_cols = [c for c in df.columns if c.startswith("Return_Lag_")]
        all_features = available + lag_cols
        return df, all_features

    def train(self, df: pd.DataFrame, test_size: float = 0.2) -> dict:
        """
        Trains the classifier on the provided indicator-enriched DataFrame.

        Args:
            df:        DataFrame with OHLCV + indicator columns.
            test_size: Fraction of data to hold out for evaluation.

        Returns:
            dict with accuracy, classification_report, feature_importances.
        """
        df, features = self._prepare_features(df)
        self.feature_cols = features

        # Target: did price go UP the next day?
        df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
        df = df.dropna(subset=features + ["Target"])

        X = df[features].values
        y = df["Target"].values

        # Time-series aware split (no shuffling)
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        self.scaler.fit(X_train)
        X_train_s = self.scaler.transform(X_train)
        X_test_s = self.scaler.transform(X_test)

        self.model = self._build_model()
        self.model.fit(X_train_s, y_train)

        y_pred = self.model.predict(X_test_s)
        self.accuracy = accuracy_score(y_test, y_pred)
        self.is_trained = True

        report = classification_report(y_test, y_pred, target_names=["DOWN", "UP"], output_dict=True)

        importances = {}
        if hasattr(self.model, "feature_importances_"):
            importances = dict(
                sorted(
                    zip(features, self.model.feature_importances_),
                    key=lambda x: x[1], reverse=True
                )[:10]
            )

        return {
            "accuracy": self.accuracy,
            "classification_report": report,
            "feature_importances": importances,
        }

    def predict_next(self, df: pd.DataFrame) -> tuple[str, float]:
        """
        Predicts tomorrow's price direction.

        Returns:
            (direction, confidence) where direction is 'UP' or 'DOWN'
            and confidence is the model's probability estimate.
        """
        if not self.is_trained:
            raise RuntimeError("Model is not trained yet. Call train() first.")

        df, _ = self._prepare_features(df)
        df = df.dropna(subset=self.feature_cols)
        last_row = df[self.feature_cols].iloc[[-1]].values
        last_row_s = self.scaler.transform(last_row)

        pred = self.model.predict(last_row_s)[0]
        prob = self.model.predict_proba(last_row_s)[0][pred]
        direction = "UP" if pred == 1 else "DOWN"
        return direction, float(prob)

    def cross_validate(self, df: pd.DataFrame, n_splits: int = 5) -> list[float]:
        """Time-series cross-validation; returns accuracy for each fold."""
        df, features = self._prepare_features(df)
        df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
        df = df.dropna(subset=features + ["Target"])

        X = df[features].values
        y = df["Target"].values

        tscv = TimeSeriesSplit(n_splits=n_splits)
        scores = []

        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            model = self._build_model()
            model.fit(X_train_s, y_train)
            scores.append(accuracy_score(y_test, model.predict(X_test_s)))

        return scores
