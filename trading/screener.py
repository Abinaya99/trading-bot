"""
Stock Screener
--------------
Dynamically discovers tradeable stocks each morning before the open.
Sources:
  1. Base watchlist (config.BASE_WATCHLIST)
  2. Finnhub's top gainers / losers (via market news + screener endpoints)
  3. Volume surges from yfinance intraday data
  4. News-triggered symbols (injected from NewsAnalyzer)

Applies hard filters (price, volume, spread) then ranks surviving
candidates by a composite score so the bot focuses on the best setups.
"""
import logging
from typing import Optional

import yfinance as yf
import pandas as pd

import config
from trading.alpaca_client import AlpacaClient

log = logging.getLogger(__name__)


class StockScreener:
    def __init__(self, alpaca: AlpacaClient):
        self.alpaca = alpaca
        self._universe: list[str] = list(config.BASE_WATCHLIST)

    # ── Public API ────────────────────────────────────────────────────────────

    def run_morning_scan(
        self,
        news_symbols: Optional[list[str]] = None,
    ) -> list[str]:
        """
        Run the full morning scan.  Returns a ranked list of symbols
        the bot should actively trade today.
        """
        candidates = set(self._universe)
        if news_symbols:
            candidates.update(news_symbols)

        # Enrich with S&P 500 movers (top 20 % pre-market change)
        try:
            movers = self._get_premarket_movers()
            candidates.update(movers)
        except Exception as e:
            log.warning(f"Pre-market movers fetch failed: {e}")

        # Apply hard filters via Alpaca snapshot (fast, single call)
        passed = self._apply_hard_filters(list(candidates))

        # Score and rank
        ranked = self._score_and_rank(passed)
        log.info(f"Screener: {len(candidates)} candidates → {len(passed)} passed → "
                 f"top {len(ranked)} after scoring")

        # Update the live universe
        self._universe = ranked
        return ranked

    def add_symbol(self, symbol: str) -> None:
        if symbol not in self._universe:
            self._universe.append(symbol)

    def remove_symbol(self, symbol: str) -> None:
        self._universe = [s for s in self._universe if s != symbol]

    @property
    def universe(self) -> list[str]:
        return list(self._universe)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _get_premarket_movers(self, top_n: int = 20) -> list[str]:
        """
        Find the biggest movers from the current live universe.
        Uses whatever symbols discovery has already loaded — no hardcoded list.
        """
        scan_list = self._universe if self._universe else list(config.BASE_WATCHLIST)
        tickers = yf.download(
            scan_list,
            period="2d",
            interval="1d",
            progress=False,
            auto_adjust=True,
        )
        if tickers.empty or "Close" not in tickers.columns:
            return []

        close = tickers["Close"]
        if len(close) < 2:
            return []

        pct_change = ((close.iloc[-1] - close.iloc[-2]) / close.iloc[-2]).abs()
        pct_change = pct_change.dropna().sort_values(ascending=False)
        return pct_change.head(top_n).index.tolist()

    def _apply_hard_filters(self, symbols: list[str]) -> list[str]:
        """Filter by price and volume using Alpaca snapshots."""
        chunk_size = 50
        passed  = []
        blocked = []
        for i in range(0, len(symbols), chunk_size):
            chunk = symbols[i:i + chunk_size]
            try:
                snaps = self.alpaca.get_snapshot(chunk)
                for sym, data in snaps.items():
                    price  = data.get("price",  0)
                    volume = data.get("volume", 0)
                    if (
                        config.MIN_PRICE <= price <= config.MAX_PRICE
                        and volume >= config.MIN_VOLUME
                    ):
                        passed.append(sym)
                    else:
                        reason = (
                            f"price=${price:.2f} outside [{config.MIN_PRICE},{config.MAX_PRICE}]"
                            if not (config.MIN_PRICE <= price <= config.MAX_PRICE)
                            else f"volume={volume:,} < {config.MIN_VOLUME:,}"
                        )
                        blocked.append((sym, reason))
            except Exception as e:
                log.warning(f"Snapshot for chunk failed: {e}")

        if blocked:
            log.info(
                f"Screener blocked {len(blocked)} symbols (price/volume):\n"
                + "\n".join(f"  {s}: {r}" for s, r in blocked[:20])
            )
        log.info(f"Screener hard-filter: {len(symbols)} in → {len(passed)} passed")
        return passed

    def _score_and_rank(self, symbols: list[str], max_symbols: int = 50) -> list[str]:
        """
        Score each symbol and return the top N.
        Score = 0.5 * relative_volume  +  0.3 * abs(price_change)  +  0.2 * price_ok
        """
        if not symbols:
            return []

        snaps = {}
        chunk_size = 50
        for i in range(0, len(symbols), chunk_size):
            try:
                snaps.update(self.alpaca.get_snapshot(symbols[i:i + chunk_size]))
            except Exception:
                pass

        scores = {}
        for sym, data in snaps.items():
            volume     = data.get("volume", 0)
            change_pct = abs(data.get("change_pct", 0))
            price      = data.get("price", 0)

            # Normalise volume relative to MIN_VOLUME threshold
            vol_score    = min(1.0, volume / (config.MIN_VOLUME * 10))
            change_score = min(1.0, change_pct / 0.05)   # cap at 5 % move
            price_score  = 1.0 if config.MIN_PRICE <= price <= config.MAX_PRICE else 0.0

            scores[sym] = 0.5 * vol_score + 0.3 * change_score + 0.2 * price_score

        ranked = sorted(scores, key=scores.get, reverse=True)
        return ranked[:max_symbols]
