"""
Bollinger Bands Strategy — squeeze breakout + oversold bounce
-------------------------------------------------------------
Two independent entry modes:

  1. BREAKOUT  – A Bollinger squeeze (band width below its rolling average)
     just released and price closed above the upper band.  Signals a
     volatility expansion / momentum move.

  2. BOUNCE    – Price touches the lower band while RSI < 35, indicating
     an oversold mean-reversion setup.  Target: middle band.

Sell triggers:
  • Price reaches or exceeds the upper band (both modes).
  • RSI crosses above 75 (overbought).
  • Price drops back below the lower band (failed bounce — cut loss).
"""
import pandas as pd

from .base import BaseStrategy, Signal


class BollingerBandStrategy(BaseStrategy):
    name = "bollinger_bands"

    def __init__(
        self,
        period: int = 20,
        std_dev: float = 2.0,
        rsi_period: int = 14,
        rsi_oversold: float = 35.0,
        rsi_overbought: float = 75.0,
        squeeze_lookback: int = 20,
    ):
        self.period      = period
        self.std_dev     = std_dev
        self.rsi_period  = rsi_period
        self.rsi_os      = rsi_oversold
        self.rsi_ob      = rsi_overbought
        self.squeeze_lb  = squeeze_lookback

    def generate_signal(self, symbol: str, bars: pd.DataFrame, context=None) -> Signal:
        min_bars = self.period + self.squeeze_lb + 5
        if len(bars) < min_bars:
            return Signal(symbol, "hold", 0.0, self.name, "insufficient data")

        close = bars["close"]
        sma   = close.rolling(self.period).mean()
        std   = close.rolling(self.period).std()
        upper = sma + self.std_dev * std
        lower = sma - self.std_dev * std
        width = (upper - lower) / (sma + 1e-9)

        rsi = self._rsi(close, self.rsi_period)

        price   = close.iloc[-1]
        rsi_val = rsi.iloc[-1]
        upper_b = upper.iloc[-1]
        lower_b = lower.iloc[-1]

        # BB %B: 0 = lower band, 1 = upper band
        bb_pct = (price - lower_b) / (upper_b - lower_b + 1e-9)

        # Squeeze detection: width < 85% of its rolling average
        avg_width     = width.rolling(self.squeeze_lb).mean()
        in_squeeze    = width.iloc[-1]  < avg_width.iloc[-1]  * 0.85
        was_in_squeeze = width.iloc[-2] < avg_width.iloc[-2]  * 0.85

        breakout = was_in_squeeze and (not in_squeeze) and price > upper_b
        bounce   = (price <= lower_b * 1.005) and (rsi_val < self.rsi_os)

        meta = {"bb_pct": round(bb_pct, 3), "rsi": round(rsi_val, 1)}

        if breakout:
            excess   = (price - upper_b) / (upper_b * 0.01 + 1e-9)
            strength = min(0.9, max(0.45, 0.45 + excess * 0.1))
            return Signal(
                symbol, "buy", strength, self.name,
                f"BB squeeze breakout RSI={rsi_val:.1f}",
                {**meta, "mode": "breakout"},
            )

        if bounce:
            strength = min(0.85, max(0.35, 0.35 + (self.rsi_os - rsi_val) / self.rsi_os))
            return Signal(
                symbol, "buy", strength, self.name,
                f"BB lower bounce RSI={rsi_val:.1f}",
                {**meta, "mode": "mean_reversion"},
            )

        if price >= upper_b or rsi_val > self.rsi_ob:
            reason = "BB upper band hit" if price >= upper_b else f"RSI overbought {rsi_val:.1f}"
            return Signal(symbol, "sell", 0.65, self.name, reason, meta)

        return Signal(symbol, "hold", 0.0, self.name,
                      f"BB%={bb_pct:.2f} RSI={rsi_val:.1f}")
