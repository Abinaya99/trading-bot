"""
Strategy Optimizer (Self-Improvement Engine)
---------------------------------------------
After each trading day the optimizer:

1. Reads the last N days of trade history from the database.
2. Computes per-strategy win-rate, avg P&L, and a quality score.
3. Re-weights strategies proportional to risk-adjusted performance.
4. Retrains a GradientBoosting classifier on a richer feature set
   (signal strength, sentiment, entry time, RSI, MACD, BB%,
   volume ratio, momentum, ATR) to predict win/loss probability.
5. Blends its own trade-based prediction with the market model
   prediction from MarketDataTrainer for a more robust signal filter.
6. Persists updated weights + models to disk.

The bot self-improves over days / weeks without any human input.
"""
import json
import logging
import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

import config
from ml.performance_tracker import PerformanceTracker

log = logging.getLogger(__name__)

_MODEL_PATH   = os.path.join(config.MODEL_DIR, "trade_predictor.joblib")
_SCALER_PATH  = os.path.join(config.MODEL_DIR, "scaler.joblib")
_WEIGHTS_PATH = os.path.join(config.MODEL_DIR, "strategy_weights.json")

# Full feature set shared between training and inference
FEATURE_COLS = [
    "signal_strength",
    "sentiment_score",
    "entry_hour",
    "entry_day_of_week",
    # market features (may be missing in old records — filled with defaults)
    "rsi",
    "macd_hist",
    "bb_pct",
    "volume_ratio",
    "momentum_5d",
    "atr_pct",
    "price_vs_ema20",
]

FEATURE_DEFAULTS = {
    "signal_strength":  0.5,
    "sentiment_score":  0.0,
    "entry_hour":      10,
    "entry_day_of_week": 2,
    "rsi":             50.0,
    "macd_hist":        0.0,
    "bb_pct":           0.5,
    "volume_ratio":     1.0,
    "momentum_5d":      0.0,
    "atr_pct":         0.01,
    "price_vs_ema20":   0.0,
}


class StrategyOptimizer:
    def __init__(self, tracker: PerformanceTracker):
        self.tracker = tracker
        self.model:  Optional[GradientBoostingClassifier] = None
        self.scaler: Optional[StandardScaler]             = None
        self._market_trainer = None   # injected after construction if available
        self._load_model()

    def set_market_trainer(self, trainer) -> None:
        """Inject the MarketDataTrainer so predictions can be blended."""
        self._market_trainer = trainer

    # ── Public API ────────────────────────────────────────────────────────────

    def run_eod_optimization(self) -> dict[str, float]:
        log.info("Running EOD strategy optimization …")
        new_weights = self._rebalance_weights()
        self._retrain_model()
        self._save_weights(new_weights)

        # Also retrain the market model nightly
        if self._market_trainer is not None:
            try:
                log.info("Nightly market model retraining …")
                self._market_trainer.train(months=6)
            except Exception as e:
                log.warning(f"Market model nightly retrain failed: {e}")

        log.info(f"Updated strategy weights: {new_weights}")
        return new_weights

    def predict_win_probability(self, features: dict) -> float:
        """
        Return blended P(win) combining trade history model + market model.
        Either model alone returns 0.5 when not yet trained.
        """
        trade_prob  = self._trade_model_predict(features)
        market_prob = (
            self._market_trainer.predict(features)
            if self._market_trainer is not None
            else 0.5
        )

        # Blend 60 % trade model / 40 % market model once trade model is active
        if self.model is not None:
            blended = 0.60 * trade_prob + 0.40 * market_prob
            source  = f"trade={trade_prob:.2f}×0.6 + market={market_prob:.2f}×0.4"
        else:
            blended = market_prob
            source  = f"market-only (no trade history yet) = {market_prob:.2f}"

        log.info(f"  ML prediction: {source} → blended={blended:.2f}")
        return blended

    def load_weights(self) -> dict[str, float]:
        if os.path.exists(_WEIGHTS_PATH):
            try:
                with open(_WEIGHTS_PATH) as f:
                    return json.load(f)
            except Exception:
                pass
        return dict(config.STRATEGY_WEIGHTS)

    # ── Weight rebalancing ────────────────────────────────────────────────────

    def _rebalance_weights(self, lookback_days: int = 14) -> dict[str, float]:
        stats = self.tracker.get_strategy_stats(days=lookback_days)
        if not stats:
            log.info(f"Weight rebalancing: no trades in last {lookback_days}d — keeping defaults")
            return dict(config.STRATEGY_WEIGHTS)

        old_weights = self.load_weights()
        scores: dict[str, float] = {}
        stat_map: dict[str, dict] = {}
        for s in stats:
            wr      = s.get("win_rate") or 0.0
            apnl    = s.get("avg_pnl")  or 0.0
            n       = s.get("trades")   or 1
            quality = wr * max(apnl, 0) * np.log(n + 1)
            scores[s["strategy"]]   = max(quality, 0.0)
            stat_map[s["strategy"]] = s

        for strat in config.STRATEGY_WEIGHTS:
            if strat not in scores:
                scores[strat] = 0.01

        total = sum(scores.values()) or 1.0
        new_weights = {k: round(v / total, 4) for k, v in scores.items()}
        for k in new_weights:
            new_weights[k] = max(0.05, min(0.60, new_weights[k]))
        total2 = sum(new_weights.values())
        new_weights = {k: round(v / total2, 4) for k, v in new_weights.items()}

        # Strategy scorecard
        header = f"{'Strategy':<18} {'Trades':>6} {'Win%':>6} {'AvgPnL':>8} {'TotalPnL':>9} {'OldWt':>6} {'NewWt':>6} {'Δ':>6}"
        rows   = [header, "-" * len(header)]
        for strat in sorted(new_weights.keys()):
            s    = stat_map.get(strat, {})
            wr   = (s.get("win_rate") or 0.0) * 100
            apnl = s.get("avg_pnl")   or 0.0
            tpnl = s.get("total_pnl") or 0.0
            n    = s.get("trades")    or 0
            old  = old_weights.get(strat, config.STRATEGY_WEIGHTS.get(strat, 0.0))
            new  = new_weights[strat]
            delta = new - old
            arrow = "▲" if delta > 0.005 else "▼" if delta < -0.005 else "~"
            rows.append(
                f"{strat:<18} {n:>6} {wr:>5.1f}% {apnl:>+8.2f} {tpnl:>+9.2f} "
                f"{old:>6.3f} {new:>6.3f} {arrow}{abs(delta):.3f}"
            )
        log.info("Strategy scorecard (last %dd):\n%s", lookback_days, "\n".join(rows))

        return new_weights

    # ── Model training ────────────────────────────────────────────────────────

    def _retrain_model(self, min_samples: int = 30) -> None:
        df = self._load_training_data()
        if df is None or len(df) < min_samples:
            log.info(
                f"Not enough trades to retrain "
                f"({len(df) if df is not None else 0} < {min_samples})"
            )
            return

        # Fill missing market features with defaults
        for col, default in FEATURE_DEFAULTS.items():
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = df[col].fillna(default)

        available = [c for c in FEATURE_COLS if c in df.columns]
        X = df[available].values
        y = (df["pnl"] > 0).astype(int).values

        scaler   = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.8,
            random_state=42,
        )

        n_cv = min(5, max(2, len(y) // 10))
        cv_scores = cross_val_score(model, X_scaled, y, cv=n_cv)
        log.info(
            f"Trade model CV accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f} "
            f"(n={len(y)}, features={available})"
        )

        model.fit(X_scaled, y)
        self.model  = model
        self.scaler = scaler

        joblib.dump(model,  _MODEL_PATH)
        joblib.dump(scaler, _SCALER_PATH)

        if hasattr(model, "feature_importances_"):
            importance = dict(zip(available, model.feature_importances_))
            top = sorted(importance.items(), key=lambda x: -x[1])[:5]
            log.info(f"Top feature importances: {top}")

    def _load_training_data(self) -> Optional[pd.DataFrame]:
        trades = self.tracker.get_recent_trades(limit=1000)
        if not trades:
            return None
        df = pd.DataFrame(trades)
        df = df.dropna(subset=["pnl", "exit_price"])
        if df.empty:
            return None

        try:
            df["entry_time"]       = pd.to_datetime(df["entry_time"])
            df["entry_hour"]       = df["entry_time"].dt.hour
            df["entry_day_of_week"] = df["entry_time"].dt.dayofweek
        except Exception:
            pass

        # Expand features_json column into individual columns
        if "features_json" in df.columns:
            try:
                feats = df["features_json"].apply(
                    lambda x: json.loads(x) if isinstance(x, str) else {}
                )
                feat_df = pd.json_normalize(feats)
                for col in feat_df.columns:
                    if col not in df.columns:
                        df[col] = feat_df[col].values
            except Exception as e:
                log.debug(f"features_json expand failed: {e}")

        return df

    # ── Trade model prediction ────────────────────────────────────────────────

    def _trade_model_predict(self, features: dict) -> float:
        if self.model is None or self.scaler is None:
            return 0.5
        try:
            row = [
                features.get(col, FEATURE_DEFAULTS[col])
                for col in FEATURE_COLS
            ]
            X_scaled = self.scaler.transform([row])
            return float(self.model.predict_proba(X_scaled)[0][1])
        except Exception as e:
            log.warning(f"Trade model predict failed: {e}")
            return 0.5

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_weights(self, weights: dict) -> None:
        with open(_WEIGHTS_PATH, "w") as f:
            json.dump(weights, f, indent=2)

    def _load_model(self) -> None:
        try:
            if os.path.exists(_MODEL_PATH) and os.path.exists(_SCALER_PATH):
                self.model  = joblib.load(_MODEL_PATH)
                self.scaler = joblib.load(_SCALER_PATH)
                log.info("Loaded existing trade prediction model")
        except Exception as e:
            log.warning(f"Could not load trade model: {e}")
