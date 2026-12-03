"""
Sentiment Analyzer
------------------
Converts raw news headlines into a single sentiment score per symbol.

Pipeline:
  1. VADER (rule-based NLP, no API cost, fast)      → base score
  2. Alpha Vantage pre-computed score (if present)  → blended in
  3. Recency weighting: articles < 1 h old get 2× weight

Final score per symbol: weighted average in [-1, +1].
"""
import logging
import time
from datetime import datetime, timezone

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

log = logging.getLogger(__name__)

_vader = SentimentIntensityAnalyzer()

# Finance-domain vocabulary tweaks for VADER
_finance_boosts = {
    "beat":       2.5,
    "beats":      2.5,
    "surged":     2.5,
    "bullish":    3.0,
    "upgrade":    2.5,
    "upgraded":   2.5,
    "raised":     2.0,
    "record":     2.0,
    "rally":      2.5,
    "missed":    -2.5,
    "miss":      -2.5,
    "bearish":   -3.0,
    "downgrade": -2.5,
    "downgraded":-2.5,
    "cut":       -2.0,
    "halt":      -3.0,
    "fraud":     -4.0,
    "probe":     -2.5,
    "recall":    -2.5,
    "layoff":    -2.0,
    "layoffs":   -2.0,
}
_vader.lexicon.update(_finance_boosts)


class SentimentAnalyzer:

    def analyze(
        self,
        headlines_by_symbol: dict[str, list[dict]],
        now_ts: float | None = None,
    ) -> tuple[dict[str, float], dict[str, int]]:
        """
        Returns:
          scores: {symbol: score}           — float in [-1, +1]
          counts: {symbol: headline_count}
        """
        if now_ts is None:
            now_ts = time.time()

        scores: dict[str, float] = {}
        counts: dict[str, int]   = {}

        for symbol, headlines in headlines_by_symbol.items():
            if not headlines:
                scores[symbol] = 0.0
                counts[symbol] = 0
                continue

            weighted_sum = 0.0
            total_weight = 0.0

            for h in headlines:
                text = h.get("headline", "") + " " + h.get("summary", "")
                if not text.strip():
                    continue

                # VADER score
                vs = _vader.polarity_scores(text)
                vader_score = vs["compound"]   # -1 to +1

                # Blend with Alpha Vantage score if present
                av_score = h.get("av_score")
                if av_score is not None:
                    base_score = 0.6 * vader_score + 0.4 * float(av_score)
                else:
                    base_score = vader_score

                # Recency weighting (articles within the last hour get 2×)
                age_weight = self._recency_weight(h.get("datetime", 0), now_ts)

                weighted_sum += base_score * age_weight
                total_weight += age_weight

            if total_weight > 0:
                scores[symbol] = round(weighted_sum / total_weight, 4)
            else:
                scores[symbol] = 0.0

            counts[symbol] = len(headlines)

        return scores, counts

    def analyze_market_news(self, headlines: list[dict]) -> float:
        """Return a single aggregate score for overall market sentiment."""
        if not headlines:
            return 0.0
        total = sum(_vader.polarity_scores(h.get("headline", ""))["compound"]
                    for h in headlines)
        return round(total / len(headlines), 4)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _recency_weight(timestamp, now_ts: float) -> float:
        """Give recent articles up to 2× weight, older ones approach 0.5×."""
        try:
            if isinstance(timestamp, str) and timestamp.isdigit():
                ts = float(timestamp)
            elif isinstance(timestamp, (int, float)):
                ts = float(timestamp)
            else:
                return 1.0
            age_hours = (now_ts - ts) / 3600
            # Exponential decay: weight = 2 at age 0, ~1 at 1h, ~0.5 at 4h
            return max(0.5, 2.0 * (0.5 ** (age_hours / 1.5)))
        except Exception:
            return 1.0
