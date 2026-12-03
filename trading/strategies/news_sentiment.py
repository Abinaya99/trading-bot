"""
News Sentiment Strategy
------------------------
Uses real-time news headlines pulled from Finnhub to derive a sentiment
score.  High positive sentiment on a stock with momentum = entry signal.
High negative sentiment = exit / avoid.

The strategy reads a sentiment score already computed by the NewsAnalyzer
from context["sentiment"][symbol] so it does no I/O itself.

Score range: -1.0 (very bearish) → +1.0 (very bullish)
"""
from typing import Optional
import pandas as pd
from .base import BaseStrategy, Signal


class NewsSentimentStrategy(BaseStrategy):
    name = "news_sentiment"

    def __init__(
        self,
        buy_threshold:  float = 0.35,   # positive sentiment score to trigger buy
        sell_threshold: float = -0.25,  # negative score to trigger exit
        confirm_with_price: bool = True, # require price also trending up for buy
    ):
        self.buy_threshold  = buy_threshold
        self.sell_threshold = sell_threshold
        self.confirm_with_price = confirm_with_price

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        context: Optional[dict] = None,
    ) -> Signal:
        if context is None or "sentiment" not in context:
            return Signal(symbol, "hold", 0.0, self.name, "no sentiment data")

        score = context["sentiment"].get(symbol, 0.0)
        headline_count = context.get("headline_count", {}).get(symbol, 0)

        if headline_count < 1:
            return Signal(symbol, "hold", 0.0, self.name, "no recent headlines")

        close = bars["close"]
        price_trend_up = (
            close.iloc[-1] > close.iloc[-5:].mean()
            if len(close) >= 5 else True
        )

        if score >= self.buy_threshold:
            if self.confirm_with_price and not price_trend_up:
                return Signal(symbol, "hold", 0.0, self.name,
                              f"sentiment={score:.2f} but price not trending up")
            strength = min(1.0, score)
            return Signal(
                symbol, "buy", strength, self.name,
                f"positive sentiment score={score:.2f} ({headline_count} headlines)",
                {"sentiment_score": score, "headline_count": headline_count},
            )

        if score <= self.sell_threshold:
            strength = min(1.0, abs(score))
            return Signal(
                symbol, "sell", strength, self.name,
                f"negative sentiment score={score:.2f} ({headline_count} headlines)",
                {"sentiment_score": score, "headline_count": headline_count},
            )

        return Signal(symbol, "hold", 0.0, self.name,
                      f"neutral sentiment={score:.2f}")
