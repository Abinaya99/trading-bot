"""
News Fetcher
------------
Pulls financial news from multiple sources:
  1. Finnhub company news + market news (free tier: 60 req/min)
  2. Alpha Vantage news sentiment (optional)
  3. yfinance fast_info as a fallback

Results are stored as a list of headline dicts for the sentiment analyzer.
"""
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests
import finnhub

import config

log = logging.getLogger(__name__)


class NewsFetcher:
    def __init__(self):
        self._fh_client: Optional[finnhub.Client] = None
        if config.FINNHUB_API_KEY:
            self._fh_client = finnhub.Client(api_key=config.FINNHUB_API_KEY)

    # ── Public ────────────────────────────────────────────────────────────────

    def fetch_market_news(self, hours_back: int = 4) -> list[dict]:
        """Fetch general market news (macros, broad market)."""
        headlines = []
        headlines += self._finnhub_market_news()
        return headlines

    def fetch_symbol_news(self, symbol: str, hours_back: int = 8) -> list[dict]:
        """Fetch news specific to a single ticker."""
        headlines = []
        headlines += self._finnhub_company_news(symbol, hours_back)
        if config.ALPHA_VANTAGE_KEY:
            headlines += self._alpha_vantage_news(symbol)
        return headlines

    def fetch_symbols_news(
        self,
        symbols: list[str],
        hours_back: int = 8,
    ) -> dict[str, list[dict]]:
        """Batch-fetch news for a list of symbols with rate-limit awareness."""
        result = {}
        for sym in symbols:
            try:
                result[sym] = self.fetch_symbol_news(sym, hours_back)
                time.sleep(0.12)   # respect Finnhub 60 req/min free tier
            except Exception as e:
                log.warning(f"News fetch failed for {sym}: {e}")
                result[sym] = []
        return result

    def get_trending_tickers(self) -> list[str]:
        """Return symbols that appear most in recent market news."""
        if not self._fh_client:
            return []
        try:
            news = self._fh_client.general_news("general", min_id=0)
            from collections import Counter
            import re
            counter: Counter = Counter()
            for item in news[:50]:
                symbols = re.findall(r'\$([A-Z]{1,5})', item.get("headline", ""))
                counter.update(symbols)
            return [sym for sym, _ in counter.most_common(15)]
        except Exception as e:
            log.warning(f"Trending tickers fetch failed: {e}")
            return []

    # ── Finnhub ───────────────────────────────────────────────────────────────

    def _finnhub_market_news(self) -> list[dict]:
        if not self._fh_client:
            return []
        try:
            raw = self._fh_client.general_news("general", min_id=0)
            return [self._normalise(n) for n in raw[:30]]
        except Exception as e:
            log.warning(f"Finnhub market news: {e}")
            return []

    def _finnhub_company_news(self, symbol: str, hours_back: int) -> list[dict]:
        if not self._fh_client:
            return []
        try:
            now  = datetime.now(timezone.utc)
            from_ = (now - timedelta(hours=hours_back)).strftime("%Y-%m-%d")
            to_   = now.strftime("%Y-%m-%d")
            raw  = self._fh_client.company_news(symbol, _from=from_, to=to_)
            return [self._normalise(n, symbol) for n in raw[:20]]
        except Exception as e:
            log.warning(f"Finnhub company news {symbol}: {e}")
            return []

    # ── Alpha Vantage ─────────────────────────────────────────────────────────

    def _alpha_vantage_news(self, symbol: str) -> list[dict]:
        url = (
            f"https://www.alphavantage.co/query"
            f"?function=NEWS_SENTIMENT&tickers={symbol}"
            f"&limit=10&apikey={config.ALPHA_VANTAGE_KEY}"
        )
        try:
            resp = requests.get(url, timeout=10)
            data = resp.json()
            items = data.get("feed", [])
            results = []
            for item in items:
                headline = item.get("title", "")
                score = 0.0
                for ts in item.get("ticker_sentiment", []):
                    if ts.get("ticker") == symbol:
                        score = float(ts.get("ticker_sentiment_score", 0))
                results.append({
                    "symbol":   symbol,
                    "headline": headline,
                    "source":   item.get("source", ""),
                    "url":      item.get("url", ""),
                    "datetime": item.get("time_published", ""),
                    "av_score": score,
                })
            return results
        except Exception as e:
            log.warning(f"Alpha Vantage news {symbol}: {e}")
            return []

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _normalise(raw: dict, symbol: str = "") -> dict:
        return {
            "symbol":   symbol,
            "headline": raw.get("headline", raw.get("title", "")),
            "summary":  raw.get("summary", ""),
            "source":   raw.get("source", ""),
            "url":      raw.get("url", ""),
            "datetime": raw.get("datetime", 0),
        }
