"""
Market-Wide and Sector Filters
--------------------------------
Applies multipliers to buy signals based on:
  1. SPY trend   — broad market direction (1-min EMA)
  2. Sector ETF  — stock's sector must also be trending
  3. RVOL        — relative volume vs same time yesterday

All results are cached to avoid hitting yfinance every loop tick.
"""
import logging
from datetime import datetime, timezone

import pandas as pd

log = logging.getLogger(__name__)

# Maps each symbol to its sector ETF (None = broad market / no sector filter)
SECTOR_MAP: dict[str, str | None] = {
    # Technology
    "AAPL": "XLK", "MSFT": "XLK", "NVDA": "XLK", "AMD": "XLK",
    "INTC": "XLK", "QCOM": "XLK", "AVGO": "XLK", "ORCL": "XLK",
    "CRM": "XLK", "SHOP": "XLK", "ZS": "XLK", "SNOW": "XLK",
    "OKTA": "XLK", "PLTR": "XLK", "SOXL": "XLK",
    # Consumer Discretionary
    "TSLA": "XLY", "AMZN": "XLY", "RIVN": "XLY",
    "F": "XLY", "GM": "XLY", "UBER": "XLY", "LYFT": "XLY", "ABNB": "XLY",
    # Communication Services
    "META": "XLC", "GOOGL": "XLC", "NFLX": "XLC", "SNAP": "XLC", "HOOD": "XLC",
    # Financials
    "JPM": "XLF", "BAC": "XLF", "GS": "XLF", "MS": "XLF",
    "WFC": "XLF", "C": "XLF", "V": "XLF", "MA": "XLF",
    "COIN": "XLF", "SOFI": "XLF", "PYPL": "XLF",
    # Energy
    "XOM": "XLE", "CVX": "XLE", "OXY": "XLE",
    # Clean Energy
    "ENPH": "ICLN", "FSLR": "ICLN", "CLSK": "ICLN",
    # Healthcare
    "AMGN": "XLV", "PFE": "XLV", "LLY": "XLV",
    # Industrials
    "GE": "XLI", "BA": "XLI", "DAL": "XLI", "AAL": "XLI", "UAL": "XLI",
    # Crypto-adjacent
    "MARA": "WGMI", "HUT": "WGMI", "RIOT": "WGMI",
    # Semiconductors (Micron = tech)
    "MU": "XLK",
    # ETFs / broad market — no sector filter
    "SPY": None, "QQQ": None, "IWM": None, "TQQQ": None,
}

_SPY_CACHE_SEC    = 300   # 5 min
_SECTOR_CACHE_SEC = 600   # 10 min


class MarketFilter:
    def __init__(self, alpaca_client):
        self.alpaca = alpaca_client
        self._spy_cache:    tuple | None = None
        self._sector_cache: dict[str, tuple] = {}

    # ── SPY trend ─────────────────────────────────────────────────────────────

    def get_spy_multiplier(self) -> float:
        """
        Returns a multiplier applied to composite_buy:
          1.00 → SPY above 20-EMA  (tailwind)
          0.85 → SPY near  20-EMA  (neutral)
          0.65 → SPY below 20-EMA  (headwind — reduce buy aggressiveness)
        """
        now = datetime.now(timezone.utc)
        if self._spy_cache:
            mult, ts = self._spy_cache
            if (now - ts).total_seconds() < _SPY_CACHE_SEC:
                return mult

        try:
            bars  = self.alpaca.get_bars("SPY", limit=50)
            if bars.empty or len(bars) < 20:
                return 1.0
            close = bars["close"]
            ema20 = close.ewm(span=20, adjust=False).mean()
            dev   = (close.iloc[-1] - ema20.iloc[-1]) / ema20.iloc[-1]
            mult  = 1.00 if dev > 0.002 else (0.85 if dev > -0.002 else 0.65)
            log.debug(
                f"SPY filter: ${close.iloc[-1]:.2f} vs EMA20=${ema20.iloc[-1]:.2f} "
                f"({dev*100:+.2f}%) → multiplier={mult}"
            )
        except Exception as e:
            log.debug(f"SPY filter error: {e}")
            mult = 1.0

        self._spy_cache = (mult, now)
        return mult

    # ── Sector alignment ──────────────────────────────────────────────────────

    def get_sector_multiplier(self, symbol: str) -> float:
        """
        Returns 1.0 if sector ETF is trending up, 0.85 flat, 0.75 down.
        Returns 1.0 for symbols not in the sector map.
        """
        etf = SECTOR_MAP.get(symbol)
        if not etf:
            return 1.0

        now    = datetime.now(timezone.utc)
        cached = self._sector_cache.get(etf)
        if cached:
            mult, ts = cached
            if (now - ts).total_seconds() < _SECTOR_CACHE_SEC:
                return mult

        try:
            bars  = self.alpaca.get_bars(etf, limit=30)
            if bars.empty or len(bars) < 20:
                return 1.0
            close = bars["close"]
            ema20 = close.ewm(span=20, adjust=False).mean()
            dev   = (close.iloc[-1] - ema20.iloc[-1]) / ema20.iloc[-1]
            mult  = 1.0 if dev > 0.001 else (0.85 if dev > -0.002 else 0.75)
        except Exception:
            mult = 1.0

        self._sector_cache[etf] = (mult, now)
        return mult

    # ── Relative volume at time-of-day ────────────────────────────────────────

    @staticmethod
    def compute_rvol(bars: pd.DataFrame) -> float:
        """
        Compares cumulative volume from today's open up to now
        vs the same number of 1-min bars from yesterday's open.
        Returns ratio: 2.0 = twice as active as same time yesterday.
        """
        try:
            if bars.empty or len(bars) < 60:
                return 1.0
            b = bars.copy()
            b["_date"] = b.index.normalize()
            dates = sorted(b["_date"].unique())
            if len(dates) < 2:
                return 1.0
            today_bars = b[b["_date"] == dates[-1]]
            yest_bars  = b[b["_date"] == dates[-2]]
            if today_bars.empty or yest_bars.empty:
                return 1.0
            n   = len(today_bars)
            tv  = float(today_bars["volume"].sum())
            yv  = float(yest_bars.iloc[:n]["volume"].sum())
            return round(tv / yv, 2) if yv > 0 else 1.0
        except Exception:
            return 1.0
