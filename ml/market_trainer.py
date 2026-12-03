"""
Market Data Trainer
-------------------
Trains an ensemble ML model on historical OHLCV data to bootstrap
win-probability predictions before the bot has accumulated live-trade history.

Approach:
  1. Download N months of daily bars for a broad training universe.
  2. Engineer technical features per bar: RSI, MACD histogram, Bollinger %B,
     volume ratio, 5-day momentum, ATR%, and price regime.
  3. Label: will price be up >= 50% of TAKE_PROFIT_PCT within 2 bars?
  4. Train a RandomForest + GradientBoosting soft-vote ensemble.
  5. Persist model to MODEL_DIR; loaded automatically on next startup.

Nightly retraining keeps the model current as market conditions shift.
"""
import logging
import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

import config

log = logging.getLogger(__name__)

_MKT_MODEL_PATH  = os.path.join(config.MODEL_DIR, "market_model.joblib")
_MKT_SCALER_PATH = os.path.join(config.MODEL_DIR, "market_scaler.joblib")

TRAINING_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMD",  "TSLA", "META", "AMZN", "GOOGL", "NFLX",
    "INTC", "QCOM", "MU",   "AVGO", "ORCL", "CRM",  "ADBE", "INTU",  "SNOW",
    "DDOG", "JPM",  "BAC",  "GS",   "MS",   "V",    "MA",   "PYPL",  "SOFI",
    "AFRM", "COIN", "MARA", "RIOT", "PLTR", "UBER",  "ABNB", "SHOP",  "SNAP",
    "RIVN", "NIO",  "ENPH", "FSLR", "MRNA", "LLY",   "ABBV", "SPY",   "QQQ",
    "HOOD", "CRWD", "NET",  "ZS",   "PANW", "MDB",   "RBLX", "U",    "HUBS",
]

FEATURE_COLS = [
    "rsi", "macd_hist", "bb_pct", "volume_ratio",
    "momentum_5d", "atr_pct", "price_vs_ema20",
]


class MarketDataTrainer:
    """
    Trains and serves an ensemble model built on historical OHLCV bars.
    Complements the live-trade predictor in StrategyOptimizer.
    """

    def __init__(self):
        self.model:  Optional[VotingClassifier] = None
        self.scaler: Optional[StandardScaler]   = None
        self._load()

    # ── Public ────────────────────────────────────────────────────────────────

    def train(self, months: int = 6, min_samples: int = 300) -> None:
        """Download historical data and retrain the ensemble model."""
        log.info(f"MarketDataTrainer: downloading {months}mo of data for {len(TRAINING_UNIVERSE)} symbols …")
        df = self._build_dataset(months)
        if df is None or len(df) < min_samples:
            log.warning(
                f"MarketDataTrainer: only {len(df) if df is not None else 0} samples — "
                f"need {min_samples}. Skipping."
            )
            return

        X = df[FEATURE_COLS].values
        y = df["label"].values

        scaler  = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        rf  = RandomForestClassifier(
            n_estimators=200, max_depth=6, n_jobs=-1, random_state=42,
        )
        gbm = GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42,
        )
        ensemble = VotingClassifier(
            estimators=[("rf", rf), ("gbm", gbm)], voting="soft",
        )

        cv = cross_val_score(ensemble, X_scaled, y, cv=5, scoring="roc_auc")
        log.info(f"Market model CV AUC: {cv.mean():.3f} ± {cv.std():.3f} "
                 f"(n={len(df)}, pos_rate={y.mean():.2f})")

        ensemble.fit(X_scaled, y)
        self.model  = ensemble
        self.scaler = scaler

        joblib.dump(ensemble, _MKT_MODEL_PATH)
        joblib.dump(scaler,   _MKT_SCALER_PATH)
        log.info("Market model saved ✓")

    def predict(self, features: dict) -> float:
        """Return P(profitable trade) for a dict of market features."""
        if self.model is None or self.scaler is None:
            return 0.5
        try:
            row = np.array([[
                features.get("rsi",           50.0),
                features.get("macd_hist",      0.0),
                features.get("bb_pct",         0.5),
                features.get("volume_ratio",   1.0),
                features.get("momentum_5d",    0.0),
                features.get("atr_pct",       0.01),
                features.get("price_vs_ema20", 0.0),
            ]])
            return float(self.model.predict_proba(self.scaler.transform(row))[0][1])
        except Exception as e:
            log.warning(f"MarketDataTrainer.predict failed: {e}")
            return 0.5

    # ── Dataset builder ───────────────────────────────────────────────────────

    def _build_dataset(self, months: int) -> Optional[pd.DataFrame]:
        try:
            raw = yf.download(
                TRAINING_UNIVERSE,
                period=f"{months}mo",
                interval="1d",
                progress=False,
                auto_adjust=True,
                group_by="ticker",
            )
        except Exception as e:
            log.error(f"yfinance download failed: {e}")
            return None

        frames = []
        for sym in TRAINING_UNIVERSE:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if sym not in raw.columns.get_level_values(0):
                        continue
                    df = raw[sym].dropna().copy()
                else:
                    df = raw.dropna().copy()

                if len(df) < 60:
                    continue
                df = self._engineer_features(df)
                frames.append(df)
            except Exception as e:
                log.debug(f"Feature engineering skipped {sym}: {e}")

        if not frames:
            return None
        combined = pd.concat(frames).dropna(subset=FEATURE_COLS + ["label"])
        log.info(f"Training dataset: {len(combined)} rows from {len(frames)} symbols")
        return combined

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        close  = df["Close"]
        high   = df["High"]
        low    = df["Low"]
        volume = df["Volume"]

        # RSI-14
        delta     = close.diff()
        avg_gain  = delta.clip(lower=0).ewm(com=13, min_periods=14).mean()
        avg_loss  = (-delta).clip(lower=0).ewm(com=13, min_periods=14).mean()
        rs        = avg_gain / avg_loss.replace(0, np.inf)
        df["rsi"] = 100 - 100 / (1 + rs)

        # MACD histogram (12/26/9)
        ema12         = close.ewm(span=12, adjust=False).mean()
        ema26         = close.ewm(span=26, adjust=False).mean()
        macd          = ema12 - ema26
        sig9          = macd.ewm(span=9, adjust=False).mean()
        df["macd_hist"] = macd - sig9

        # Bollinger %B  (0 = lower band, 1 = upper band)
        sma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        df["bb_pct"] = (close - (sma20 - 2 * std20)) / (4 * std20 + 1e-9)

        # Volume ratio vs 20-day average
        df["volume_ratio"] = volume / volume.rolling(20).mean()

        # 5-day momentum
        df["momentum_5d"] = close.pct_change(5)

        # ATR as % of price
        hl   = high - low
        hc   = (high - close.shift()).abs()
        lc   = (low  - close.shift()).abs()
        atr  = pd.concat([hl, hc, lc], axis=1).max(axis=1).ewm(com=13, min_periods=14).mean()
        df["atr_pct"] = atr / close

        # Price vs 20-period EMA (normalised)
        ema20              = close.ewm(span=20, adjust=False).mean()
        df["price_vs_ema20"] = (close - ema20) / (ema20 + 1e-9)

        # Forward label: close up >= 50% of TAKE_PROFIT_PCT in 2 bars
        fwd_ret    = close.shift(-2) / close - 1
        df["label"] = (fwd_ret >= config.TAKE_PROFIT_PCT * 0.5).astype(int)

        return df.dropna()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self) -> None:
        try:
            if os.path.exists(_MKT_MODEL_PATH) and os.path.exists(_MKT_SCALER_PATH):
                self.model  = joblib.load(_MKT_MODEL_PATH)
                self.scaler = joblib.load(_MKT_SCALER_PATH)
                log.info("Loaded existing market model")
        except Exception as e:
            log.warning(f"Could not load market model: {e}")
