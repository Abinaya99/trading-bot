"""
Opening Range Breakout (ORB) Strategy
--------------------------------------
Classic day-trading strategy: the first 30 minutes of the session
establish the "opening range" (high and low).  A breakout beyond
either extreme with above-average volume signals the day's directional bias.

Entry:
  BUY  when price breaks above opening-range HIGH with volume > 1.5× avg
  SELL when price breaks below opening-range LOW  (or to exit longs)

Risk/Reward: initial stop = other side of range, target = 1.5 × range width.
"""
import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from .base import BaseStrategy, Signal

log = logging.getLogger(__name__)


class OpeningRangeStrategy(BaseStrategy):
    name = "opening_range"

    def __init__(
        self,
        range_minutes: int = 30,
        vol_multiplier: float = 1.5,
        min_range_pct: float = 0.003,   # ignore ranges narrower than 0.3 %
    ):
        self.range_minutes = range_minutes
        self.vol_mult = vol_multiplier
        self.min_range_pct = min_range_pct

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        context: Optional[dict] = None,
    ) -> Signal:
        if len(bars) < self.range_minutes + 5:
            return Signal(symbol, "hold", 0.0, self.name, "insufficient data")

        # Assume bars are 1-minute candles, use the first N as the range
        range_bars   = bars.iloc[:self.range_minutes]
        current_bars = bars.iloc[self.range_minutes:]

        if current_bars.empty:
            return Signal(symbol, "hold", 0.0, self.name, "still in opening range")

        or_high = range_bars["high"].max()
        or_low  = range_bars["low"].min()
        or_width = or_high - or_low

        # Skip if range is too narrow (choppy / low volatility open)
        mid = (or_high + or_low) / 2
        if mid == 0 or (or_width / mid) < self.min_range_pct:
            return Signal(symbol, "hold", 0.0, self.name,
                          f"range too narrow ({or_width/mid*100:.2f}%)")

        last   = current_bars.iloc[-1]
        price  = last["close"]
        vol    = last["volume"]
        avg_vol = bars["volume"].iloc[-20:].mean()

        breakout_up   = price > or_high and vol > avg_vol * self.vol_mult
        breakout_down = price < or_low  and vol > avg_vol * self.vol_mult

        # Strength = how far beyond the range the breakout has gone
        if breakout_up:
            pct_beyond = (price - or_high) / or_width
            strength = min(1.0, 0.5 + pct_beyond)
            return Signal(
                symbol, "buy", strength, self.name,
                f"ORB breakout ↑ high={or_high:.2f} price={price:.2f}",
                {"or_high": or_high, "or_low": or_low, "or_width": or_width},
            )

        if breakout_down:
            pct_beyond = (or_low - price) / or_width
            strength = min(1.0, 0.5 + pct_beyond)
            return Signal(
                symbol, "sell", strength, self.name,
                f"ORB breakdown ↓ low={or_low:.2f} price={price:.2f}",
                {"or_high": or_high, "or_low": or_low, "or_width": or_width},
            )

        # Inside range – hold
        return Signal(symbol, "hold", 0.0, self.name,
                      f"inside range [{or_low:.2f},{or_high:.2f}] price={price:.2f}")
