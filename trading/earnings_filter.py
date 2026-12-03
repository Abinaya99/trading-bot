"""
Earnings Calendar Filter
--------------------------
Blocks buy signals when a stock's earnings report is within `buffer_days`.

Why: earnings announcements cause unpredictable 10-20% gap moves —
no technical setup predicts the direction, so buying beforehand is
pure gambling. Better to sit out and re-enter after the report.

Results are cached for 6 hours to avoid hammering yfinance.
"""
import logging
from datetime import date, datetime, timezone

import pandas as pd

log = logging.getLogger(__name__)

_CACHE_SEC = 21_600   # 6 hours


class EarningsFilter:
    def __init__(self, buffer_days: int = 2):
        self.buffer_days = buffer_days
        self._cache: dict[str, tuple] = {}   # symbol -> (date | None, fetched_at)

    def is_earnings_risk(self, symbol: str) -> bool:
        """True if earnings are within buffer_days from today."""
        now    = datetime.now(timezone.utc)
        cached = self._cache.get(symbol)
        if cached:
            next_date, ts = cached
            if (now - ts).total_seconds() < _CACHE_SEC:
                return self._within_buffer(next_date)

        next_date = self._fetch(symbol)
        self._cache[symbol] = (next_date, now)

        if self._within_buffer(next_date):
            days = (next_date - date.today()).days
            log.info(f"[{symbol}] Earnings in {days}d — buy blocked to avoid earnings risk")
            return True
        return False

    def _within_buffer(self, next_date) -> bool:
        if next_date is None:
            return False
        return 0 <= (next_date - date.today()).days <= self.buffer_days

    def _fetch(self, symbol: str):
        try:
            import yfinance as yf
            cal = yf.Ticker(symbol).calendar
            if cal is None:
                return None

            # yfinance 0.2.x: returns a DataFrame
            if isinstance(cal, pd.DataFrame) and not cal.empty:
                if "Earnings Date" in cal.index:
                    vals = cal.loc["Earnings Date"].dropna()
                    if len(vals) > 0:
                        return pd.Timestamp(vals.iloc[0]).date()

            # Some versions return a dict
            if isinstance(cal, dict):
                ed = cal.get("Earnings Date") or cal.get("earningsDate")
                if ed:
                    if isinstance(ed, (list, pd.Series)) and len(ed) > 0:
                        ed = ed[0]
                    return pd.Timestamp(ed).date()
        except Exception as e:
            log.debug(f"Earnings fetch {symbol}: {e}")
        return None
