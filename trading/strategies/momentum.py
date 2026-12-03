"""
Dual Momentum Strategy — trend continuation with volume confirmation
--------------------------------------------------------------------
Combines absolute momentum (price vs its own history) and a volume
surge filter to catch stocks in genuine trending moves.

Entry — BUY when ALL of:
  • 5-bar ROC >= min_roc5    (short-term thrust)
  • 20-bar ROC > 0            (intermediate trend aligned)
  • Today's volume >= vol_factor × 20-day average (conviction)
  • Price above 50-bar EMA   (macro uptrend filter)
  • Rate-of-change is accelerating (ROC5 > ROC5 of 3 bars ago)

Exit — SELL when ANY of:
  • 5-bar ROC turns negative  (momentum reversal)
  • Price falls below 20-bar EMA (trend break)
  • RSI > 80                   (extreme overbought)

Signal strength scales with the magnitude of ROC and volume surge.
"""
import pandas as pd

from .base import BaseStrategy, Signal


class MomentumStrategy(BaseStrategy):
    name = "momentum"

    def __init__(
        self,
        short_period: int   = 5,
        medium_period: int  = 20,
        trend_ema: int      = 50,
        min_roc5: float     = 0.010,
        volume_factor: float = 1.05,
        rsi_ob: float       = 80.0,
    ):
        self.short        = short_period
        self.medium       = medium_period
        self.trend        = trend_ema
        self.min_roc5     = min_roc5
        self.vol_factor   = volume_factor
        self.rsi_ob       = rsi_ob

    def generate_signal(self, symbol: str, bars: pd.DataFrame, context=None) -> Signal:
        min_bars = self.trend + self.medium + 10
        if len(bars) < min_bars:
            return Signal(symbol, "hold", 0.0, self.name, "insufficient data")

        close  = bars["close"]
        volume = bars["volume"]
        ema50  = self._ema(close, self.trend)
        ema20  = self._ema(close, self.medium)
        rsi    = self._rsi(close, 14)

        # Rate-of-change values
        roc5_now  = close.iloc[-1] / close.iloc[-1 - self.short]  - 1
        roc5_prev = close.iloc[-4] / close.iloc[-4 - self.short]  - 1
        roc20     = close.iloc[-1] / close.iloc[-1 - self.medium] - 1

        # Volume ratio vs 20-bar average (exclude today from the average)
        vol_avg   = volume.iloc[-(self.medium + 1):-1].mean()
        vol_ratio = float(volume.iloc[-1] / (vol_avg + 1e-9))

        price   = close.iloc[-1]
        ema50_v = ema50.iloc[-1]
        ema20_v = ema20.iloc[-1]
        rsi_val = rsi.iloc[-1]

        # Strength: scaled by ROC magnitude and volume surge (capped at 1.0)
        roc_score = min(1.0, roc5_now / (self.min_roc5 * 2))
        vol_score = min(1.0, (vol_ratio - 1.0) / 2.0)
        strength  = max(0.0, 0.5 * roc_score + 0.5 * vol_score)

        accelerating = roc5_now > roc5_prev

        buy_cond = (
            roc5_now   >= self.min_roc5
            and roc20  >  0
            and vol_ratio >= self.vol_factor
            and price  >  ema50_v
            and accelerating
        )
        sell_cond = roc5_now < -0.01 or price < ema20_v or rsi_val > self.rsi_ob

        meta = {
            "roc5":      round(roc5_now * 100, 2),
            "roc20":     round(roc20     * 100, 2),
            "vol_ratio": round(vol_ratio, 2),
            "rsi":       round(rsi_val,   1),
        }

        if buy_cond:
            return Signal(
                symbol, "buy", max(0.35, min(strength, 0.9)), self.name,
                f"Momentum ROC5={roc5_now*100:.1f}% ROC20={roc20*100:.1f}% Vol×{vol_ratio:.1f}",
                meta,
            )

        if sell_cond:
            reason = (
                f"Momentum fading ROC5={roc5_now*100:.1f}%"
                if roc5_now < -0.01
                else f"Price<EMA20 ({price:.2f}<{ema20_v:.2f})"
                if price < ema20_v
                else f"RSI overbought {rsi_val:.1f}"
            )
            return Signal(symbol, "sell", 0.6, self.name, reason, meta)

        return Signal(symbol, "hold", 0.0, self.name,
                      f"ROC5={roc5_now*100:.1f}% ROC20={roc20*100:.1f}%")
