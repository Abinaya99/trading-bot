"""
Thin wrapper around alpaca-py that provides the bot with a clean, tested
interface to the Alpaca Paper Trading API.
"""
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest,
    LimitOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
    GetOrdersRequest,
)
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import (
    StockBarsRequest,
    StockLatestQuoteRequest,
    StockSnapshotRequest,
)
from alpaca.data.timeframe import TimeFrame

import config

log = logging.getLogger(__name__)


class AlpacaClient:
    def __init__(self):
        self.trading = TradingClient(
            config.ALPACA_API_KEY,
            config.ALPACA_SECRET_KEY,
            paper=True,
        )
        self.data = StockHistoricalDataClient(
            config.ALPACA_API_KEY,
            config.ALPACA_SECRET_KEY,
        )
        log.info("AlpacaClient initialized (paper trading)")

    # ── Account ──────────────────────────────────────────────────────────────

    def get_account(self) -> dict:
        acc = self.trading.get_account()
        return {
            "equity":        float(acc.equity),
            "buying_power":  float(acc.buying_power),
            "cash":          float(acc.cash),
            "portfolio_value": float(acc.portfolio_value),
            "daytrade_count": acc.daytrade_count,
        }

    def get_positions(self) -> list[dict]:
        positions = self.trading.get_all_positions()
        return [
            {
                "symbol":     p.symbol,
                "qty":        float(p.qty),
                "avg_entry":  float(p.avg_entry_price),
                "market_value": float(p.market_value),
                "unrealized_pl": float(p.unrealized_pl),
                "unrealized_plpc": float(p.unrealized_plpc),
                "side":       p.side.value,
            }
            for p in positions
        ]

    def get_open_orders(self) -> list[dict]:
        req = GetOrdersRequest(status=QueryOrderStatus.OPEN)
        orders = self.trading.get_orders(filter=req)
        return [{"id": o.id, "symbol": o.symbol, "qty": float(o.qty or 0),
                 "side": o.side.value, "type": o.order_type.value} for o in orders]

    # ── Market data ──────────────────────────────────────────────────────────

    def get_bars(
        self,
        symbol: str,
        timeframe: TimeFrame = TimeFrame.Minute,
        limit: int = 200,
    ) -> pd.DataFrame:
        try:
            end   = datetime.now(timezone.utc)
            start = end - timedelta(days=5)
            req = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=timeframe,
                start=start,
                end=end,
                limit=limit,
            )
            bars = self.data.get_stock_bars(req)
            df = bars.df
            if df.empty:
                return self._yfinance_bars(symbol, timeframe, limit)
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(symbol, level="symbol")
            df.index = pd.to_datetime(df.index, utc=True)
            return df[["open", "high", "low", "close", "volume"]].copy()
        except Exception as e:
            log.debug(f"Alpaca get_bars({symbol}) failed: {e} — falling back to yfinance")
            return self._yfinance_bars(symbol, timeframe, limit)

    def _yfinance_bars(
        self,
        symbol: str,
        timeframe: TimeFrame = TimeFrame.Minute,
        limit: int = 200,
    ) -> pd.DataFrame:
        import yfinance as yf
        try:
            # Map Alpaca timeframe to yfinance interval
            if timeframe == TimeFrame.Minute:
                interval, period = "1m", "5d"
            elif timeframe == TimeFrame.Hour:
                interval, period = "1h", "60d"
            else:  # Day
                interval, period = "1d", f"{max(limit, 60)}d"
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval, auto_adjust=True)
            if df.empty:
                return pd.DataFrame()
            df.index = pd.to_datetime(df.index, utc=True)
            df = df.rename(columns={"Open": "open", "High": "high", "Low": "low",
                                     "Close": "close", "Volume": "volume"})
            df = df[["open", "high", "low", "close", "volume"]].dropna()
            return df.iloc[-limit:] if len(df) > limit else df
        except Exception as e:
            log.warning(f"yfinance bars fallback for {symbol} failed: {e}")
            return pd.DataFrame()

    def get_daily_bars(self, symbol: str, days: int = 60) -> pd.DataFrame:
        return self.get_bars(symbol, TimeFrame.Day, limit=days)

    def get_latest_quote(self, symbol: str) -> dict:
        req = StockLatestQuoteRequest(symbol_or_symbols=symbol)
        q = self.data.get_stock_latest_quote(req)[symbol]
        return {
            "bid": float(q.bid_price),
            "ask": float(q.ask_price),
            "mid": (float(q.bid_price) + float(q.ask_price)) / 2,
        }

    def get_snapshot(self, symbols: list[str]) -> dict[str, dict]:
        result = {}
        try:
            req   = StockSnapshotRequest(symbol_or_symbols=symbols)
            snaps = self.data.get_stock_snapshot(req)
            for sym, s in snaps.items():
                try:
                    result[sym] = {
                        "price":  float(s.latest_trade.price),
                        "volume": float(s.daily_bar.volume) if s.daily_bar else 0,
                        "vwap":   float(s.daily_bar.vwap)   if s.daily_bar else 0,
                        "change_pct": (
                            (float(s.daily_bar.close) - float(s.prev_daily_bar.close))
                            / float(s.prev_daily_bar.close)
                            if s.daily_bar and s.prev_daily_bar else 0
                        ),
                    }
                except Exception:
                    pass
        except Exception as e:
            log.debug(f"Alpaca snapshot failed: {e}")

        # Alpaca free-tier accounts often can't access snapshot — fall back to yfinance
        if not result:
            log.info(f"Alpaca snapshot empty for {len(symbols)} symbols — falling back to yfinance")
            result = self._yfinance_snapshot(symbols)

        return result

    def _yfinance_snapshot(self, symbols: list[str]) -> dict[str, dict]:
        import yfinance as yf
        result = {}
        try:
            tickers = yf.download(
                symbols,
                period="2d",
                interval="1d",
                progress=False,
                auto_adjust=True,
                group_by="ticker",
            )
            if tickers.empty:
                return result

            for sym in symbols:
                try:
                    if isinstance(tickers.columns, pd.MultiIndex):
                        df = tickers[sym].dropna()
                    else:
                        df = tickers.dropna()
                    if df.empty:
                        continue
                    price      = float(df["Close"].iloc[-1])
                    volume     = float(df["Volume"].iloc[-1])
                    prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else price
                    change_pct = (price - prev_close) / prev_close if prev_close else 0
                    result[sym] = {
                        "price":      price,
                        "volume":     volume,
                        "vwap":       price,
                        "change_pct": change_pct,
                    }
                except Exception:
                    pass
        except Exception as e:
            log.warning(f"yfinance snapshot fallback failed: {e}")
        return result

    # ── Orders ───────────────────────────────────────────────────────────────

    def buy(
        self,
        symbol: str,
        qty: float,
        stop_loss_price: Optional[float] = None,
        take_profit_price: Optional[float] = None,
    ) -> dict:
        """Submit a market buy with optional bracket legs."""
        try:
            if stop_loss_price and take_profit_price:
                req = MarketOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.DAY,
                    order_class="bracket",
                    stop_loss=StopLossRequest(stop_price=round(stop_loss_price, 2)),
                    take_profit=TakeProfitRequest(limit_price=round(take_profit_price, 2)),
                )
            else:
                req = MarketOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.DAY,
                )
            order = self.trading.submit_order(req)
            log.info(f"BUY  {qty} {symbol} | order_id={order.id}")
            return {"id": order.id, "symbol": symbol, "qty": qty, "side": "buy"}
        except Exception as e:
            log.error(f"BUY  {symbol} failed: {e}")
            return {}

    def sell(self, symbol: str, qty: float) -> dict:
        try:
            req = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
            )
            order = self.trading.submit_order(req)
            log.info(f"SELL {qty} {symbol} | order_id={order.id}")
            return {"id": order.id, "symbol": symbol, "qty": qty, "side": "sell"}
        except Exception as e:
            log.error(f"SELL {symbol} failed: {e}")
            return {}

    def close_position(self, symbol: str) -> bool:
        try:
            self.trading.close_position(symbol)
            log.info(f"Closed position: {symbol}")
            return True
        except Exception as e:
            log.error(f"Close {symbol} failed: {e}")
            return False

    def close_all_positions(self) -> None:
        try:
            self.trading.close_all_positions(cancel_orders=True)
            log.info("All positions closed")
        except Exception as e:
            log.error(f"close_all_positions failed: {e}")

    def cancel_all_orders(self) -> None:
        try:
            self.trading.cancel_orders()
            log.info("All orders cancelled")
        except Exception as e:
            log.error(f"cancel_all_orders failed: {e}")

    # ── Utilities ────────────────────────────────────────────────────────────

    def is_market_open(self) -> bool:
        clock = self.trading.get_clock()
        return clock.is_open

    def get_next_open(self) -> datetime:
        clock = self.trading.get_clock()
        return clock.next_open
