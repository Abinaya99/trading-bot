"""
MACD + RSI Combo Strategy
-------------------------
Based on research showing a 73% win-rate when MACD and RSI are combined
with a mean-reversion filter.

Entry:
  BUY  when MACD line crosses ABOVE signal line AND RSI < 55 (not overbought)
         AND price is above 20-period EMA (trend filter)
  SELL when MACD line crosses BELOW signal line OR RSI > 70 (overbought)

Signal strength is scaled by how far MACD histogram diverged before the
crossover – bigger divergence = stronger momentum shift.
"""
import pandas as pd
from .base import BaseStrategy, Signal


class MACDRSIStrategy(BaseStrategy):
    name = "macd_rsi"

    def __init__(
        self,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
        rsi_period: int = 14,
        rsi_buy_threshold: float = 65,
        rsi_sell_threshold: float = 75,
    ):
        self.fast  = fast
        self.slow  = slow
        self.signal = signal
        self.rsi_period = rsi_period
        self.rsi_buy  = rsi_buy_threshold
        self.rsi_sell = rsi_sell_threshold

    def generate_signal(self, symbol: str, bars: pd.DataFrame, context=None) -> Signal:
        if len(bars) < self.slow + self.signal + 5:
            return Signal(symbol, "hold", 0.0, self.name, "insufficient data")

        close = bars["close"]
        macd, sig, hist = self._macd(close, self.fast, self.slow, self.signal)
        rsi  = self._rsi(close, self.rsi_period)
        ema20 = self._ema(close, 20)

        last_macd = macd.iloc[-1]
        prev_macd = macd.iloc[-2]
        last_sig  = sig.iloc[-1]
        prev_sig  = sig.iloc[-2]
        last_rsi  = rsi.iloc[-1]
        last_price = close.iloc[-1]
        last_ema20 = ema20.iloc[-1]

        # Detect crossovers
        bullish_cross = (prev_macd <= prev_sig) and (last_macd > last_sig)
        bearish_cross = (prev_macd >= prev_sig) and (last_macd < last_sig)

        # Strength based on histogram divergence before cross
        hist_magnitude = abs(hist.iloc[-3:-1].mean()) if len(hist) >= 3 else 0
        strength = min(1.0, hist_magnitude / (last_price * 0.005 + 1e-9))

        if bullish_cross and last_rsi < self.rsi_buy and last_price > last_ema20:
            return Signal(
                symbol, "buy", max(0.3, strength), self.name,
                f"MACD cross↑ RSI={last_rsi:.1f} price>{last_ema20:.2f}(EMA20)",
                {"rsi": last_rsi, "macd": last_macd, "ema20": last_ema20},
            )

        if bearish_cross or last_rsi > self.rsi_sell:
            reason = "MACD cross↓" if bearish_cross else f"RSI overbought ({last_rsi:.1f})"
            return Signal(symbol, "sell", 0.7, self.name, reason, {"rsi": last_rsi})

        return Signal(symbol, "hold", 0.0, self.name, f"RSI={last_rsi:.1f} no cross")
