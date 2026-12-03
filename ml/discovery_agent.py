"""
Discovery Agent — Dynamic Universe Builder
------------------------------------------
Builds a fresh top-50 trading universe every cycle by combining:

  Buzz sources (40% of score):
    1. Yahoo Finance US trending tickers   — real-time market heat
    2. StockTwits trending symbols         — retail trader focus
    3. Reddit r/wsb + r/stocks mentions    — ticker frequency in hot posts
    4. Finnhub news headline mentions      — institutional/media coverage

  Technical sources (60% of score):
    5. Unusual volume vs 20-day avg        — 30%
    6. 20-day price momentum               — 25%
    7. Relative strength vs SPY            — 20%
    8. Proximity to 52-week high           — 15%
    9. MACD histogram trend                — 10%

Universe pool: full S&P 500 (Wikipedia, cached daily) + popular extras.
Alpaca price/volume filter applied before finalising.
"""
import logging
import os
import re
from datetime import date
from typing import Optional

import pandas as pd
import requests
import yfinance as yf

import config
from trading.alpaca_client import AlpacaClient

log = logging.getLogger(__name__)

_HEADERS = {"User-Agent": "DayTradingBot/1.0 educational-paper-trading"}

_SP500_CACHE: tuple[date, list[str]] | None = None

# Popular retail/crypto-adjacent names often outside S&P 500
_EXTRAS = [
    "HOOD", "MARA", "RIVN", "SOFI", "PLTR", "COIN", "NIO", "CLSK", "HUT",
    "RIOT", "LCID", "SOXL", "TQQQ", "UPRO", "ARKK", "SNAP", "PINS", "RBLX",
    "AFRM", "UPST", "DKNG", "LYFT", "ABNB", "UBER", "SQ", "PYPL",
]

# Uppercase words that are NOT tickers — filter these from Reddit/news extraction
_IGNORE = {
    "A","I","AM","PM","AT","BE","IS","IT","AS","OR","IF","IN","ON","UP",
    "TO","DO","GO","NO","SO","BY","MY","HE","WE","US","AN","THE","ARE",
    "FOR","AND","BUT","NOT","ALL","NEW","BIG","TOP","INC","ETF","SEC",
    "CEO","CFO","COO","IPO","FDA","FED","GDP","CPI","WSB","IMO","DD",
    "YOLO","ATH","AH","EOD","DFV","WSJ","NYSE","SPY","QQQ","IWM","HOLD",
    "SELL","BUY","PUT","CALL","HIGH","LOSS","GAIN","GOOD","MORE","LESS",
    "JUST","THEM","THEY","HAVE","FROM","THIS","THAT","WITH","EDIT","TLDR",
    "FWIW","IMHO","OMG","LOL","WTF","RIP","EOW","FINRA","NASDAQ","STOCK",
    "TRADE","SHORT","LONG","CALLS","PUTS","BULL","BEAR","MOON","CASH",
    "YOLO","NEWS","WEEK","YEAR","PRICE","MARKET","MONEY","SHARES","REPORT",
}


def _get_sp500() -> list[str]:
    """Pull S&P 500 tickers from Wikipedia, cached once per day."""
    global _SP500_CACHE
    today = date.today()
    if _SP500_CACHE and _SP500_CACHE[0] == today:
        return _SP500_CACHE[1]
    try:
        tables = pd.read_html(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            attrs={"id": "constituents"},
        )
        tickers = (
            tables[0]["Symbol"]
            .str.replace(".", "-", regex=False)
            .tolist()
        )
        full = list(dict.fromkeys(tickers + _EXTRAS))
        _SP500_CACHE = (today, full)
        log.info(f"Discovery: loaded {len(full)} symbols (S&P 500 + extras)")
        return full
    except Exception as e:
        log.warning(f"S&P 500 Wikipedia fetch failed: {e}")
        if _SP500_CACHE:
            return _SP500_CACHE[1]
        # Hard fallback — representative subset
        return list(dict.fromkeys(list(config.BASE_WATCHLIST) + _EXTRAS))


class DiscoveryAgent:
    """
    Replaces the static watchlist with a dynamically ranked top-N universe
    built fresh each discovery cycle.
    """

    def __init__(self, alpaca: AlpacaClient, top_n: int = 50):
        self.alpaca = alpaca
        self.top_n  = top_n
        self._last_candidates: list[str]       = []
        self._last_scores:     dict[str, dict] = {}

    # ── Public API ─────────────────────────────────────────────────────────────

    def discover(self, existing_universe: list[str]) -> list[str]:
        """
        Build and return the full top-N ranked universe for today.
        Called by main._run_discovery() which replaces screener._universe.
        """
        log.info("Discovery: building dynamic universe …")

        broad      = _get_sp500()
        valid      = set(broad)
        buzz       = self._buzz_score(valid)
        tech       = self._technical_score(buzz, valid)
        combined   = self._combine(buzz, tech, valid)
        passed     = self._alpaca_filter(
            sorted(combined, key=combined.get, reverse=True)[: self.top_n * 3]
        )

        final = [s for s in sorted(combined, key=combined.get, reverse=True)
                 if s in passed][: self.top_n]

        # Always keep BASE_WATCHLIST symbols that passed the filter
        for sym in config.BASE_WATCHLIST:
            if sym in passed and sym not in final:
                final.append(sym)
        final = final[: self.top_n]

        self._last_candidates = final
        self._last_scores = {
            s: {
                "buzz":     round(buzz.get(s, 0.0), 2),
                "tech":     round(tech.get(s, 0.0), 4),
                "combined": round(combined.get(s, 0.0), 4),
            }
            for s in final
        }

        top_display = "  ".join(
            f"{s}({combined.get(s,0):.2f})" for s in final[:12]
        )
        log.info(f"Discovery: top {len(final)} → {top_display} …")
        return final

    @property
    def last_candidates(self) -> list[str]:
        return list(self._last_candidates)

    def top_scores(self, n: int = 10) -> list[dict]:
        return [{"symbol": s, **v} for s, v in list(self._last_scores.items())[:n]]

    # ── Buzz scoring (fast — HTTP calls only) ─────────────────────────────────

    def _buzz_score(self, valid: set[str]) -> dict[str, float]:
        scores: dict[str, float] = {}

        def add(sym: str, pts: float):
            if sym in valid:
                scores[sym] = scores.get(sym, 0.0) + pts

        # 1. Yahoo Finance trending (strongest signal — real-time market heat)
        for rank, sym in enumerate(self._yahoo_trending()):
            add(sym, max(4.0 - rank * 0.08, 0.5))

        # 2. StockTwits trending
        for rank, sym in enumerate(self._stocktwits_trending()):
            add(sym, max(3.0 - rank * 0.06, 0.5))

        # 3. Reddit mentions across WSB + stocks + investing
        for sym, count in self._reddit_mentions(valid).items():
            add(sym, min(count * 0.5, 3.0))

        # 4. Finnhub news mentions
        for sym, count in self._news_mentions(valid).items():
            add(sym, min(count * 0.3, 2.0))

        active = {s: v for s, v in scores.items() if v > 0}
        if active:
            top = sorted(active.items(), key=lambda x: -x[1])[:8]
            log.info("Discovery buzz top: " +
                     "  ".join(f"{s}={v:.1f}" for s, v in top))
        return scores

    def _yahoo_trending(self) -> list[str]:
        try:
            resp = requests.get(
                "https://query1.finance.yahoo.com/v1/finance/trending/US?count=50",
                headers=_HEADERS, timeout=8,
            )
            if resp.status_code != 200:
                return []
            quotes = resp.json()["finance"]["result"][0]["quotes"]
            return [q["symbol"] for q in quotes if q.get("symbol")]
        except Exception as e:
            log.debug(f"Yahoo trending: {e}")
            return []

    def _stocktwits_trending(self) -> list[str]:
        try:
            resp = requests.get(
                "https://api.stocktwits.com/api/2/trending/symbols.json",
                headers=_HEADERS, timeout=8,
            )
            if resp.status_code != 200:
                return []
            return [s["symbol"] for s in resp.json().get("symbols", [])]
        except Exception as e:
            log.debug(f"StockTwits trending: {e}")
            return []

    def _reddit_mentions(self, valid: set[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        ticker_re = re.compile(r'\b([A-Z]{2,5})\b')
        for sub in ("wallstreetbets", "stocks", "investing"):
            try:
                resp = requests.get(
                    f"https://www.reddit.com/r/{sub}/hot.json?limit=50",
                    headers=_HEADERS, timeout=8,
                )
                if resp.status_code != 200:
                    continue
                for post in resp.json().get("data", {}).get("children", []):
                    text = (post["data"].get("title", "") + " " +
                            post["data"].get("selftext", ""))
                    for m in ticker_re.findall(text):
                        if m not in _IGNORE and m in valid:
                            counts[m] = counts.get(m, 0) + 1
            except Exception as e:
                log.debug(f"Reddit {sub}: {e}")
        return counts

    def _news_mentions(self, valid: set[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        fh_key = os.getenv("FINNHUB_API_KEY", "")
        if not fh_key:
            return counts
        ticker_re = re.compile(r'\b([A-Z]{2,5})\b')
        try:
            resp = requests.get(
                "https://finnhub.io/api/v1/news",
                params={"category": "general", "token": fh_key},
                timeout=8,
            )
            if resp.status_code == 200:
                for item in resp.json()[:40]:
                    text = item.get("headline", "") + " " + item.get("summary", "")
                    for m in ticker_re.findall(text):
                        if m not in _IGNORE and m in valid:
                            counts[m] = counts.get(m, 0) + 1
        except Exception as e:
            log.debug(f"Finnhub news mentions: {e}")
        return counts

    # ── Technical scoring ──────────────────────────────────────────────────────

    def _technical_score(
        self, buzz: dict[str, float], valid: set[str]
    ) -> dict[str, float]:
        """
        Score top buzz candidates + BASE_WATCHLIST by OHLCV technicals.
        Downloads daily bars for up to 150 symbols in one yfinance call.
        """
        # Prioritise top buzz scorers + always include base watchlist
        candidates = sorted(buzz, key=buzz.get, reverse=True)[:120]
        candidates = list(dict.fromkeys(list(config.BASE_WATCHLIST) + candidates))
        candidates = [s for s in candidates if s in valid][:150]

        try:
            data = yf.download(
                candidates,
                period="2mo",
                interval="1d",
                progress=False,
                auto_adjust=True,
                group_by="ticker",
            )
        except Exception as e:
            log.warning(f"Technical scoring download failed: {e}")
            return {}

        if data.empty:
            return {}

        # SPY 20-day return as benchmark
        try:
            spy_close  = data["SPY"]["Close"] if "SPY" in data.columns.get_level_values(0) else None
            spy_ret20  = float(spy_close.pct_change(20).iloc[-1]) if spy_close is not None else 0.0
        except Exception:
            spy_ret20 = 0.0

        scores: dict[str, float] = {}
        for sym in candidates:
            try:
                df = (data[sym] if isinstance(data.columns, pd.MultiIndex)
                      else data).dropna()
                if len(df) < 25:
                    continue
                close  = df["Close"]
                volume = df["Volume"]

                # Volume surge vs 20-day average
                vol_avg   = volume.iloc[-21:-1].mean()
                vol_ratio = float(volume.iloc[-1] / (vol_avg + 1e-9))
                vol_score = min(1.0, vol_ratio / 3.0)

                # 20-day momentum
                mom20     = float(close.pct_change(20).iloc[-1])
                mom_score = min(1.0, max(mom20, 0.0) / 0.15)

                # Relative strength vs SPY
                rs_score  = min(1.0, max(mom20 - spy_ret20, 0.0) / 0.10)

                # Distance from 52-week high (closer = stronger)
                high_52   = close.tail(252).max()
                high_score = min(1.0, float(close.iloc[-1] / (high_52 + 1e-9)))

                # MACD histogram trending up
                ema12      = close.ewm(span=12, adjust=False).mean()
                ema26      = close.ewm(span=26, adjust=False).mean()
                hist       = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()
                macd_score = float(hist.diff().tail(3).mean() > 0)

                scores[sym] = round(
                    0.30 * vol_score
                    + 0.25 * mom_score
                    + 0.20 * rs_score
                    + 0.15 * high_score
                    + 0.10 * macd_score,
                    4,
                )
            except Exception:
                pass

        return scores

    # ── Combine + filter ───────────────────────────────────────────────────────

    def _combine(
        self,
        buzz:  dict[str, float],
        tech:  dict[str, float],
        valid: set[str],
    ) -> dict[str, float]:
        max_buzz = max(buzz.values(), default=1.0)
        combined: dict[str, float] = {}
        for sym in valid:
            b = buzz.get(sym, 0.0) / max_buzz
            t = tech.get(sym, 0.0)
            if b > 0 or t > 0:
                combined[sym] = round(0.40 * b + 0.60 * t, 4)
        return combined

    def _alpaca_filter(self, symbols: list[str]) -> set[str]:
        passed: set[str] = set()
        for i in range(0, len(symbols), 50):
            try:
                snaps = self.alpaca.get_snapshot(symbols[i: i + 50])
                for sym, data in snaps.items():
                    if (config.MIN_PRICE <= data.get("price", 0) <= config.MAX_PRICE
                            and data.get("volume", 0) >= config.MIN_VOLUME):
                        passed.add(sym)
            except Exception as e:
                log.warning(f"Discovery Alpaca filter error: {e}")
        return passed
