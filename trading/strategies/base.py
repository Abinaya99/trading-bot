"""
Abstract base class every strategy must implement.
A strategy receives a DataFrame of OHLCV bars plus optional context
(news sentiment score, VWAP, etc.) and returns a signal dict.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd


@dataclass
class Signal:
    symbol:    str
    action:    str          # "buy" | "sell" | "hold"
    strength:  float        # 0.0 – 1.0
    strategy:  str
    reason:    str = ""
    meta:      dict = field(default_factory=dict)

    def is_buy(self)  -> bool: return self.action == "buy"
    def is_sell(self) -> bool: return self.action == "sell"
    def is_hold(self) -> bool: return self.action == "hold"


class BaseStrategy(ABC):
    name: str = "base"

    @abstractmethod
    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        context: Optional[dict] = None,
    ) -> Signal:
        """Return a Signal for the given symbol and bar data."""
        ...

    # ── Shared helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _ema(series: pd.Series, period: int) -> pd.Series:
        return series.ewm(span=period, adjust=False).mean()

    @staticmethod
    def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain  = delta.clip(lower=0)
        loss  = (-delta).clip(lower=0)
        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
        rs  = avg_gain / avg_loss.replace(0, float("inf"))
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _macd(
        series: pd.Series,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        ema_fast   = series.ewm(span=fast,   adjust=False).mean()
        ema_slow   = series.ewm(span=slow,   adjust=False).mean()
        macd_line  = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram  = macd_line - signal_line
        return macd_line, signal_line, histogram

    @staticmethod
    def _vwap(bars: pd.DataFrame) -> pd.Series:
        typical = (bars["high"] + bars["low"] + bars["close"]) / 3
        cum_vol  = bars["volume"].cumsum()
        cum_tp_v = (typical * bars["volume"]).cumsum()
        return cum_tp_v / cum_vol.replace(0, float("nan"))

    @staticmethod
    def _atr(bars: pd.DataFrame, period: int = 14) -> pd.Series:
        hl = bars["high"] - bars["low"]
        hc = (bars["high"] - bars["close"].shift()).abs()
        lc = (bars["low"]  - bars["close"].shift()).abs()
        tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        return tr.ewm(com=period - 1, min_periods=period).mean()
