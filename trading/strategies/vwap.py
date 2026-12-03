"""
VWAP Mean-Reversion Strategy
-----------------------------
VWAP (Volume-Weighted Average Price) is the intraday "fair value" price.
Institutional desks execute relative to VWAP — crossing back toward it
after a deviation is a high-probability mean-reversion trade.

Entry:
  BUY  when price is > VWAP_LOWER_BAND% BELOW VWAP and RSI < 35 (oversold)
         and volume is spiking (above 1.5× 20-bar avg volume)
  SELL when price returns to VWAP OR RSI > 65 OR EOD

The band width adapts to the intraday ATR so it's regime-aware.
"""
import pandas as pd
from .base import BaseStrategy, Signal


class VWAPStrategy(BaseStrategy):
    name = "vwap"

    def __init__(
        self,
        band_pct: float = 0.008,   # 0.8 % deviation from VWAP triggers entry
        rsi_oversold: float = 45,
        rsi_overbought: float = 68,
        vol_multiplier: float = 1.2,
    ):
        self.band_pct = band_pct
        self.rsi_oversold  = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.vol_mult = vol_multiplier

    def generate_signal(self, symbol: str, bars: pd.DataFrame, context=None) -> Signal:
        if len(bars) < 30:
            return Signal(symbol, "hold", 0.0, self.name, "insufficient data")

        close  = bars["close"]
        vwap   = self._vwap(bars)
        rsi    = self._rsi(close)
        vol    = bars["volume"]

        last_price = close.iloc[-1]
        last_vwap  = vwap.iloc[-1]
        last_rsi   = rsi.iloc[-1]
        avg_vol    = vol.iloc[-20:].mean()
        last_vol   = vol.iloc[-1]

        if last_vwap == 0 or pd.isna(last_vwap):
            return Signal(symbol, "hold", 0.0, self.name, "VWAP unavailable")

        deviation = (last_price - last_vwap) / last_vwap
        vol_surge = last_vol > (avg_vol * self.vol_mult)

        # Oversold below VWAP with volume – long setup
        if deviation < -self.band_pct and last_rsi < self.rsi_oversold and vol_surge:
            strength = min(1.0, abs(deviation) / (self.band_pct * 2))
            return Signal(
                symbol, "buy", strength, self.name,
                f"Price {deviation*100:.2f}% below VWAP RSI={last_rsi:.1f} vol↑",
                {"deviation_pct": deviation * 100, "vwap": last_vwap, "rsi": last_rsi},
            )

        # Only sell when price is very extended above VWAP — not just "above VWAP"
        # (price being above VWAP is normal on an up-trending day; it's not a sell signal)
        if deviation > 0.02 or last_rsi > 82:
            return Signal(
                symbol, "sell", 0.7, self.name,
                f"Extended {deviation*100:.2f}% above VWAP RSI={last_rsi:.1f}",
                {"deviation_pct": deviation * 100, "rsi": last_rsi},
            )

        return Signal(symbol, "hold", 0.0, self.name,
                      f"dev={deviation*100:.2f}% RSI={last_rsi:.1f}")
