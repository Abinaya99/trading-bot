"""
Social Sentiment Strategy
--------------------------
Uses StockTwits + Reddit crowd sentiment to generate signals.
Reads pre-fetched scores from context["social_sentiment"] — does no I/O itself.

A strong bullish lean in social chatter (especially combined with news)
often precedes short-term price moves driven by retail buying.
"""
import pandas as pd
from .base import BaseStrategy, Signal


class SocialSentimentStrategy(BaseStrategy):
    name = "social_sentiment"

    def __init__(
        self,
        buy_threshold:  float = 0.30,   # net bullish lean to trigger buy
        sell_threshold: float = -0.25,  # net bearish lean to trigger sell
        min_mentions:   int   = 3,      # ignore symbols with very little chatter
    ):
        self.buy_threshold  = buy_threshold
        self.sell_threshold = sell_threshold
        self.min_mentions   = min_mentions

    def generate_signal(self, symbol: str, bars: pd.DataFrame, context=None) -> Signal:
        if not context or "social_sentiment" not in context:
            return Signal(symbol, "hold", 0.0, self.name, "no social data")

        data     = context["social_sentiment"].get(symbol, {})
        score    = data.get("score",    0.0)
        mentions = data.get("mentions", 0)
        bullish  = data.get("bullish",  0)
        bearish  = data.get("bearish",  0)

        if mentions < self.min_mentions:
            return Signal(symbol, "hold", 0.0, self.name,
                          f"low activity ({mentions} mentions)")

        if score >= self.buy_threshold:
            return Signal(
                symbol, "buy", min(1.0, score), self.name,
                f"social bullish {score:+.2f} ({bullish}↑/{bearish}↓ of {mentions})",
                {"social_score": score, "mentions": mentions},
            )

        if score <= self.sell_threshold:
            return Signal(
                symbol, "sell", min(1.0, abs(score)), self.name,
                f"social bearish {score:+.2f} ({bullish}↑/{bearish}↓ of {mentions})",
                {"social_score": score, "mentions": mentions},
            )

        return Signal(symbol, "hold", 0.0, self.name,
                      f"social neutral {score:+.2f} ({mentions} mentions)")
