"""
Social Sentiment Analyzer
--------------------------
Pulls real-time retail chatter from:
  • StockTwits — structured bullish/bearish tags on messages
  • Reddit r/wallstreetbets + r/stocks — keyword-scored post titles

No API keys required — uses public JSON endpoints.
Rate limit: StockTwits allows ~200 req/hr without auth, so we batch
fetches every 30 min and cache results in between.

Score range: -1.0 (all bears) → 0 (neutral) → +1.0 (all bulls)
"""
import logging
import time
from datetime import datetime, timezone

import requests

log = logging.getLogger(__name__)

_HEADERS   = {"User-Agent": "DayTradingBot/1.0 paper-trading-educational"}
_CACHE_SEC = 1_800   # 30 min cache

_BULL_WORDS = {
    "buy", "bull", "calls", "long", "moon", "breakout", "squeeze",
    "yolo", "profit", "gains", "undervalued", "bullish", "upside",
    "accumulate", "dip", "support", "rocket",
}
_BEAR_WORDS = {
    "sell", "bear", "puts", "short", "crash", "overvalued", "dump",
    "scam", "avoid", "losses", "bearish", "downside", "resistance",
    "bubble", "overbought",
}


class SocialSentimentAnalyzer:
    def __init__(self):
        self._cache: dict[str, tuple] = {}   # symbol -> (result, ts)

    # ── Public API ─────────────────────────────────────────────────────────────

    def fetch_batch(self, symbols: list[str]) -> dict[str, dict]:
        """
        Fetch social sentiment for a list of symbols.
        Returns {symbol: {"score": float, "mentions": int, "bullish": int, "bearish": int}}
        Adds a 0.15s delay between requests to stay within rate limits.
        """
        results: dict[str, dict] = {}
        for sym in symbols:
            try:
                results[sym] = self._fetch_symbol(sym)
                time.sleep(0.15)
            except Exception as e:
                log.debug(f"Social fetch {sym}: {e}")
                results[sym] = _empty()

        active = {s: v for s, v in results.items() if v["mentions"] > 0}
        if active:
            top = sorted(active.items(), key=lambda x: -x[1]["score"])[:5]
            log.info(
                "Social sentiment refreshed — top bullish: "
                + "  ".join(f"{s}={v['score']:+.2f}({v['mentions']})" for s, v in top)
            )
        else:
            log.info("Social sentiment refreshed — no active mentions found")
        return results

    # ── Internal ───────────────────────────────────────────────────────────────

    def _fetch_symbol(self, symbol: str) -> dict:
        now    = datetime.now(timezone.utc)
        cached = self._cache.get(symbol)
        if cached:
            data, ts = cached
            if (now - ts).total_seconds() < _CACHE_SEC:
                return data

        st     = self._stocktwits(symbol)
        reddit = self._reddit(symbol)

        # Weighted blend: 60% StockTwits (purpose-built), 40% Reddit
        if st["mentions"] > 0 and reddit["mentions"] > 0:
            score = 0.6 * st["score"] + 0.4 * reddit["score"]
        elif st["mentions"] > 0:
            score = st["score"]
        elif reddit["mentions"] > 0:
            score = reddit["score"]
        else:
            score = 0.0

        result = {
            "score":    round(score, 3),
            "mentions": st["mentions"] + reddit["mentions"],
            "bullish":  st["bullish"]  + reddit["bullish"],
            "bearish":  st["bearish"]  + reddit["bearish"],
        }
        self._cache[symbol] = (result, now)
        return result

    def _stocktwits(self, symbol: str) -> dict:
        try:
            url  = f"https://api.stocktwits.com/api/2/streams/symbol/{symbol}.json"
            resp = requests.get(url, headers=_HEADERS, timeout=10)
            if resp.status_code == 429:
                log.debug("StockTwits rate limit hit — skipping")
                return _empty()
            if resp.status_code != 200:
                return _empty()
            msgs = resp.json().get("messages", [])
            bull = sum(
                1 for m in msgs
                if (m.get("entities") or {}).get("sentiment", {}) and
                   (m.get("entities") or {}).get("sentiment", {}).get("basic") == "Bullish"
            )
            bear = sum(
                1 for m in msgs
                if (m.get("entities") or {}).get("sentiment", {}) and
                   (m.get("entities") or {}).get("sentiment", {}).get("basic") == "Bearish"
            )
            total = bull + bear
            return {
                "score":    round((bull - bear) / total, 3) if total > 0 else 0.0,
                "mentions": len(msgs),
                "bullish":  bull,
                "bearish":  bear,
            }
        except Exception:
            return _empty()

    def _reddit(self, symbol: str) -> dict:
        """
        Searches r/wallstreetbets and r/stocks for posts mentioning the symbol
        published today, then scores titles using keyword lists.
        Uses Reddit's public JSON endpoint — no API key required.
        """
        bull = bear = total = 0
        for sub in ("wallstreetbets", "stocks"):
            try:
                url  = (
                    f"https://www.reddit.com/r/{sub}/search.json"
                    f"?q={symbol}&sort=new&limit=20&t=day&restrict_sr=1"
                )
                resp = requests.get(url, headers=_HEADERS, timeout=10)
                if resp.status_code != 200:
                    continue
                posts = resp.json().get("data", {}).get("children", [])
                for post in posts:
                    title = post.get("data", {}).get("title", "").lower()
                    words = set(title.split())
                    b_hit = bool(words & _BULL_WORDS)
                    s_hit = bool(words & _BEAR_WORDS)
                    if b_hit and not s_hit:
                        bull += 1
                    elif s_hit and not b_hit:
                        bear += 1
                    total += 1
            except Exception:
                pass

        net = bull + bear
        return {
            "score":    round((bull - bear) / net, 3) if net > 0 else 0.0,
            "mentions": total,
            "bullish":  bull,
            "bearish":  bear,
        }


def _empty() -> dict:
    return {"score": 0.0, "mentions": 0, "bullish": 0, "bearish": 0}
