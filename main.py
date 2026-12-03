"""
Day Trading Bot – Main Orchestrator
=====================================
Fully automated intraday trading system using:
  • Alpaca Paper Trading API
  • 6 strategies: MACD+RSI, VWAP, Opening Range, News Sentiment,
                  Bollinger Bands, Momentum
  • Finnhub real-time news with VADER sentiment
  • MarketDataTrainer: RF+GBM ensemble trained on 6 months of OHLCV history
  • StrategyOptimizer: GBM trade model trained on live trade outcomes,
    prediction blended 60/40 with the market model
  • DiscoveryAgent: hunts new stocks every 30 min via volume/momentum/RS
  • Position-sizing risk manager with circuit breakers
  • Flask web dashboard on localhost:5000

Run:
    python main.py
    python main.py --dashboard-only   (just view the UI without trading)
"""
import argparse
import logging
import signal
import sys
import threading
import time
from datetime import datetime, timezone

import colorlog
import schedule
import pytz

import config
from trading.alpaca_client                  import AlpacaClient
from trading.screener                       import StockScreener
from trading.risk_manager                   import RiskManager
from trading.strategies.macd_rsi                  import MACDRSIStrategy
from trading.strategies.vwap                      import VWAPStrategy
from trading.strategies.opening_range             import OpeningRangeStrategy
from trading.strategies.news_sentiment            import NewsSentimentStrategy
from trading.strategies.bollinger_bands           import BollingerBandStrategy
from trading.strategies.momentum                  import MomentumStrategy
from trading.strategies.social_sentiment_strategy import SocialSentimentStrategy
from trading.market_filter                        import MarketFilter
from trading.earnings_filter                      import EarningsFilter
from news.fetcher                                 import NewsFetcher
from news.sentiment                               import SentimentAnalyzer
from news.social_sentiment                        import SocialSentimentAnalyzer
from ml.performance_tracker                 import PerformanceTracker, TradeRecord
from ml.strategy_optimizer                  import StrategyOptimizer
from ml.market_trainer                      import MarketDataTrainer
from ml.discovery_agent                     import DiscoveryAgent
from dashboard.app                          import create_dashboard

# ── Logging setup ──────────────────────────────────────────────────────────────

def setup_logging() -> logging.Logger:
    # Coloured console output
    console = colorlog.StreamHandler()
    console.setFormatter(colorlog.ColoredFormatter(
        "%(log_color)s%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        log_colors={
            "DEBUG":    "cyan",
            "INFO":     "green",
            "WARNING":  "yellow",
            "ERROR":    "red",
            "CRITICAL": "bold_red",
        },
    ))
    # Plain UTF-8 file — always readable, no encoding issues
    file_handler = logging.FileHandler("bot.log", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    ))
    logging.basicConfig(level=logging.INFO, handlers=[console, file_handler])
    return logging.getLogger("bot")


log = setup_logging()
ET  = pytz.timezone("America/New_York")


# ── Market feature extraction ─────────────────────────────────────────────────

def extract_market_features(bars) -> dict:
    """
    Compute the rich feature set used by both the trade model and the
    market model from 1-minute bars.  Returns a flat dict.
    """
    close  = bars["close"]
    volume = bars["volume"]

    features: dict = {}

    # RSI-14
    try:
        delta    = close.diff()
        avg_gain = delta.clip(lower=0).ewm(com=13, min_periods=14).mean()
        avg_loss = (-delta).clip(lower=0).ewm(com=13, min_periods=14).mean()
        import numpy as np
        rs = avg_gain / avg_loss.replace(0, float("inf"))
        features["rsi"] = float(100 - 100 / (1 + rs.iloc[-1]))
    except Exception:
        features["rsi"] = 50.0

    # MACD histogram
    try:
        ema12  = close.ewm(span=12, adjust=False).mean()
        ema26  = close.ewm(span=26, adjust=False).mean()
        macd   = ema12 - ema26
        sig9   = macd.ewm(span=9, adjust=False).mean()
        features["macd_hist"] = float((macd - sig9).iloc[-1])
    except Exception:
        features["macd_hist"] = 0.0

    # Bollinger %B
    try:
        sma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        upper = sma20 + 2 * std20
        lower = sma20 - 2 * std20
        features["bb_pct"] = float(
            (close.iloc[-1] - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1] + 1e-9)
        )
    except Exception:
        features["bb_pct"] = 0.5

    # Volume ratio vs 20-bar average
    try:
        vol_avg = volume.iloc[-21:-1].mean()
        features["volume_ratio"] = float(volume.iloc[-1] / (vol_avg + 1e-9))
    except Exception:
        features["volume_ratio"] = 1.0

    # 5-bar momentum
    try:
        features["momentum_5d"] = float(close.pct_change(5).iloc[-1])
    except Exception:
        features["momentum_5d"] = 0.0

    # ATR% (14-period)
    try:
        high = bars["high"]
        low  = bars["low"]
        hl   = high - low
        hc   = (high - close.shift()).abs()
        lc   = (low  - close.shift()).abs()
        import pandas as pd
        atr  = pd.concat([hl, hc, lc], axis=1).max(axis=1).ewm(com=13, min_periods=14).mean()
        features["atr_pct"] = float(atr.iloc[-1] / (close.iloc[-1] + 1e-9))
    except Exception:
        features["atr_pct"] = 0.01

    # Price vs 20-bar EMA
    try:
        ema20 = close.ewm(span=20, adjust=False).mean()
        features["price_vs_ema20"] = float(
            (close.iloc[-1] - ema20.iloc[-1]) / (ema20.iloc[-1] + 1e-9)
        )
    except Exception:
        features["price_vs_ema20"] = 0.0

    return features


# ── Bot class ──────────────────────────────────────────────────────────────────

class TradingBot:
    def __init__(self):
        log.info("Initializing trading bot …")
        self.alpaca    = AlpacaClient()
        self.screener  = StockScreener(self.alpaca)
        self.risk_mgr  = RiskManager(self.alpaca)
        self.tracker   = PerformanceTracker()
        self.optimizer = StrategyOptimizer(self.tracker)
        self.fetcher   = NewsFetcher()
        self.sentiment = SentimentAnalyzer()

        # Market data trainer — trains on historical OHLCV
        self.mkt_trainer = MarketDataTrainer()
        self.optimizer.set_market_trainer(self.mkt_trainer)

        # Discovery agent — auto-finds new stocks
        self.discovery = DiscoveryAgent(self.alpaca, top_n=config.DISCOVERY_TOP_N)

        # Strategies keyed by name — 7 total
        self.strategies = {
            "macd_rsi":           MACDRSIStrategy(),
            "vwap":               VWAPStrategy(),
            "opening_range":      OpeningRangeStrategy(),
            "news_sentiment":     NewsSentimentStrategy(),
            "bollinger_bands":    BollingerBandStrategy(),
            "momentum":           MomentumStrategy(),
            "social_sentiment":   SocialSentimentStrategy(),
        }

        self.weights = self.optimizer.load_weights()

        # New signal enrichment layers
        self.market_filter   = MarketFilter(self.alpaca)
        self.earnings_filter = EarningsFilter(buffer_days=2)
        self.social_analyzer = SocialSentimentAnalyzer()

        self._sentiment_cache:  dict[str, float] = {}
        self._headline_counts:  dict[str, int]   = {}
        self._market_sentiment: float             = 0.0
        self._social_cache:     dict[str, dict]  = {}   # social sentiment per symbol

        self._open_trades: dict[str, TradeRecord] = {}
        # Shared watchlist state — read by the dashboard's /api/watchlist
        self._watchlist_state: dict[str, dict] = {}
        self._running = True
        log.info("Bot initialized ✓")

    # ── One-time startup training ──────────────────────────────────────────────

    def initial_train(self) -> None:
        """Train the market model on historical data at startup."""
        log.info("=== INITIAL MARKET MODEL TRAINING ===")
        log.info("Downloading 6 months of OHLCV data … (this may take ~60 s)")
        try:
            self.mkt_trainer.train(months=6)
            log.info("Market model ready ✓")
        except Exception as e:
            log.error(f"Initial training failed: {e}", exc_info=True)

    # ── Scheduled jobs ─────────────────────────────────────────────────────────

    def morning_prep(self) -> None:
        """09:00 ET – pre-market scan, news pull, screener, discovery."""
        log.info("=== MORNING PREP ===")
        self.risk_mgr.reset_daily()

        # Account snapshot
        try:
            acct = self.alpaca.get_account()
            log.info(
                f"Account: equity=${acct['equity']:,.2f}  "
                f"cash=${acct['cash']:,.2f}  "
                f"buying_power=${acct['buying_power']:,.2f}  "
                f"day_trades_used={acct['daytrade_count']}"
            )
        except Exception as e:
            log.warning(f"Could not fetch account info: {e}")

        log.info("Fetching market news …")
        market_news = self.fetcher.fetch_market_news(hours_back=12)
        self._market_sentiment = self.sentiment.analyze_market_news(market_news)
        mood = "BULLISH" if self._market_sentiment > 0.1 else "BEARISH" if self._market_sentiment < -0.1 else "NEUTRAL"
        log.info(
            f"Market sentiment: {self._market_sentiment:+.3f} ({mood})  "
            f"based on {len(market_news)} headlines"
        )

        trending = self.fetcher.get_trending_tickers()
        log.info(f"Trending tickers from news: {trending if trending else '(none)'}")

        # Screener pass
        watchlist = self.screener.run_morning_scan(news_symbols=trending)
        log.info(f"Today's watchlist ({len(watchlist)}): {watchlist[:10]} …")

        # Discovery agent — find additional stocks
        self._run_discovery()

        # Pre-populate watchlist with placeholder prices so dashboard isn't blank
        # during the (slow) first trading loop
        try:
            snaps = self.alpaca.get_snapshot(self.screener.universe)
            for sym, data in snaps.items():
                if sym not in self._watchlist_state:
                    self._watchlist_state[sym] = {
                        "price": round(data.get("price", 0), 2),
                        "rsi": 50.0, "bb_pct": 0.5, "momentum_5d": 0.0,
                        "volume_ratio": 1.0, "rvol": 1.0,
                        "sentiment": 0.0, "headlines": 0,
                        "social_score": 0.0, "social_mentions": 0,
                        "spy_mult": 1.0, "sector_mult": 1.0,
                        "composite_buy": 0.0, "composite_sell": 0.0,
                        "signals": {}, "in_position": False,
                        "updated": "loading…", "reason": "not yet evaluated",
                    }
        except Exception:
            pass

        # Batch-fetch news for expanded watchlist
        log.info("Fetching symbol news …")
        all_news = self.fetcher.fetch_symbols_news(self.screener.universe, hours_back=8)
        scores, counts = self.sentiment.analyze(all_news)
        self._sentiment_cache.update(scores)
        self._headline_counts.update(counts)

        # Log top sentiment movers
        if scores:
            sorted_scores = sorted(scores.items(), key=lambda x: abs(x[1]), reverse=True)[:8]
            score_lines = "  ".join(
                f"{sym}={score:+.2f}({counts.get(sym, 0)})"
                for sym, score in sorted_scores
            )
            log.info(f"Symbol sentiment (top movers): {score_lines}")
        log.info(f"Morning prep complete — watching {len(self.screener.universe)} symbols")

    def trading_loop(self) -> None:
        """09:35–15:45 ET – signal evaluation and order placement."""
        if not self.alpaca.is_market_open():
            log.debug("Market closed – skipping trading loop tick")
            return
        if self.risk_mgr.is_halted:
            log.warning("Trading halted (daily loss limit). No new orders.")
            return

        watchlist = self.screener.universe
        if not watchlist:
            log.warning("Empty watchlist – skipping loop tick")
            return

        # Reconcile internal state with Alpaca on every loop to stay in sync
        self._reconcile_positions()
        open_pos = len(self._open_trades)
        log.info(
            f"--- Trading loop: {len(watchlist)} symbols | "
            f"{open_pos} open position(s) | "
            f"daily PnL=${self.risk_mgr.daily_pnl:.2f} ---"
        )

        buy_signals  = 0
        sell_signals = 0
        for symbol in watchlist:
            try:
                action = self._evaluate_symbol(symbol)
                if action == "buy":
                    buy_signals += 1
                elif action == "sell":
                    sell_signals += 1
            except Exception as e:
                log.error(f"Error evaluating {symbol}: {e}", exc_info=True)

        log.info(
            f"--- Loop done: {buy_signals} buy(s) executed, "
            f"{sell_signals} sell(s) executed ---"
        )
        self._monitor_open_positions()

    def eod_close(self) -> None:
        """15:45 ET – force-close all day-trade positions (skips long-term holds)."""
        log.info("=== EOD CLOSE ===")
        long_term_syms = self.tracker.get_long_term_symbols()
        if long_term_syms:
            log.info(f"Skipping EOD close for long-term holds: {sorted(long_term_syms)}")

        positions = self.alpaca.get_positions()
        for pos in positions:
            sym = pos["symbol"]
            if sym in long_term_syms:
                continue  # never auto-close long-term holds
            if sym in self._open_trades:
                trade = self._open_trades[sym]
                if trade.db_id:
                    pnl = self.tracker.record_exit(
                        trade.db_id, pos["market_value"] / max(trade.qty, 1)
                    )
                    self.risk_mgr.record_trade_pnl(pnl)
                del self._open_trades[sym]

        # Close remaining non-long-term positions via Alpaca
        syms_to_close = [p["symbol"] for p in positions if p["symbol"] not in long_term_syms]
        if syms_to_close:
            self.risk_mgr.enforce_eod_close(exclude=long_term_syms)

    def eod_optimize(self) -> None:
        """16:15 ET – ML optimizer re-trains and updates strategy weights."""
        log.info("=== EOD OPTIMIZATION ===")
        self.weights = self.optimizer.run_eod_optimization()
        log.info(f"Strategy weights updated: {self.weights}")

    def refresh_news(self) -> None:
        """Refresh sentiment every 30 minutes during market hours."""
        if not self.alpaca.is_market_open():
            return
        watchlist = self.screener.universe[:20]
        log.info(f"Refreshing news sentiment for {len(watchlist)} symbols …")
        all_news  = self.fetcher.fetch_symbols_news(watchlist, hours_back=2)
        scores, counts = self.sentiment.analyze(all_news)
        self._sentiment_cache.update(scores)
        self._headline_counts.update(counts)

        changed = {
            sym: score for sym, score in scores.items()
            if abs(score) >= 0.20 or counts.get(sym, 0) >= 2
        }
        if changed:
            lines = "  ".join(
                f"{sym}={score:+.2f}({counts.get(sym,0)}news)"
                for sym, score in sorted(changed.items(), key=lambda x: -abs(x[1]))
            )
            log.info(f"Notable sentiment updates: {lines}")
        else:
            log.info("News refresh: no notable sentiment changes")

        # Social sentiment refresh (top 20 symbols, every 30 min)
        social_syms = self.screener.universe[:20]
        log.info(f"Refreshing social sentiment for {len(social_syms)} symbols …")
        try:
            self._social_cache.update(self.social_analyzer.fetch_batch(social_syms))
        except Exception as e:
            log.warning(f"Social sentiment refresh failed: {e}")

        # Also run discovery every 30 min
        self._run_discovery()

    # ── Discovery ─────────────────────────────────────────────────────────────

    def _reconcile_positions(self) -> None:
        """Sync _open_trades with actual Alpaca positions to handle bot restarts."""
        try:
            alpaca_positions = {p["symbol"]: p for p in self.alpaca.get_positions()}
            if not alpaca_positions:
                return

            db_open_trades = {t["symbol"]: t for t in self.tracker.get_open_trades()}
            reconciled = []

            for sym, pos in alpaca_positions.items():
                if sym not in self._open_trades:
                    db_trade = db_open_trades.get(sym)
                    trade = TradeRecord(
                        symbol=sym,
                        strategy=db_trade["strategy"] if db_trade else "unknown",
                        qty=pos["qty"],
                        entry_price=(
                            db_trade["entry_price"] if db_trade else pos["avg_entry"]
                        ),
                        signal_strength=db_trade["signal_strength"] if db_trade else 0.0,
                    )
                    if db_trade:
                        trade.db_id = db_trade["id"]
                    self._open_trades[sym] = trade
                    reconciled.append(sym)

            if reconciled:
                log.info(
                    f"Reconciled {len(reconciled)} pre-existing Alpaca position(s) "
                    f"into _open_trades: {reconciled}"
                )
        except Exception as e:
            log.warning(f"Position reconciliation failed: {e}")

    def _run_discovery(self) -> None:
        try:
            universe = self.discovery.discover(self.screener.universe)
            if universe:
                # Replace the full universe with the freshly ranked top-N list
                self.screener._universe = universe
                log.info(f"Discovery rebuilt universe → {len(universe)} symbols: "
                         f"{universe[:10]} …")
        except Exception as e:
            log.error(f"Discovery run failed: {e}", exc_info=True)

    # ── Core signal evaluation ─────────────────────────────────────────────────

    def _evaluate_symbol(self, symbol: str) -> str:
        """Returns 'buy', 'sell', or 'hold' indicating what action was taken."""
        # ── Earnings guard — skip buys near earnings announcements ────────────
        if self.earnings_filter.is_earnings_risk(symbol):
            if symbol in self._watchlist_state:
                self._watchlist_state[symbol]["reason"] = "earnings risk — buys blocked"
            return "hold"

        # ── Trade window check — computed here, enforced later ───────────────
        now_et    = datetime.now(ET)
        now_str   = now_et.strftime("%H:%M")
        in_window = config.TRADE_WINDOW_START <= now_str <= config.TRADE_WINDOW_END

        bars_1m = self.alpaca.get_bars(symbol, limit=200)
        if bars_1m.empty or len(bars_1m) < 60:
            log.debug(f"[{symbol}] skipped — only {len(bars_1m)} bars available")
            if symbol in self._watchlist_state:
                self._watchlist_state[symbol]["reason"] = "insufficient bar data"
            return "hold"

        price = bars_1m["close"].iloc[-1]

        # ── Multi-timeframe RSI (resample 1-min → 5-min, no extra API call) ──
        try:
            bars_5m = bars_1m.resample("5min").agg(
                {"open": "first", "high": "max", "low": "min",
                 "close": "last", "volume": "sum"}
            ).dropna()
            if len(bars_5m) >= 14:
                delta   = bars_5m["close"].diff()
                gain    = delta.clip(lower=0).ewm(com=13, adjust=False).mean()
                loss    = (-delta.clip(upper=0)).ewm(com=13, adjust=False).mean()
                rsi_5m  = float(100 - 100 / (1 + gain.iloc[-1] / (loss.iloc[-1] + 1e-9)))
            else:
                rsi_5m = 50.0
        except Exception:
            rsi_5m = 50.0

        # ── RVOL — relative volume vs same time yesterday ────────────────────
        rvol = MarketFilter.compute_rvol(bars_1m)

        # Compute rich market features once, share across strategies
        mkt_features = extract_market_features(bars_1m)
        mkt_features["rvol"] = rvol

        context = {
            "sentiment":        self._sentiment_cache,
            "headline_count":   self._headline_counts,
            "market_sentiment": self._market_sentiment,
            "social_sentiment": self._social_cache,
        }

        signals = []
        active_signals = []   # non-hold signals for logging
        for name, strategy in self.strategies.items():
            try:
                sig    = strategy.generate_signal(symbol, bars_1m, context)
                weight = self.weights.get(name, 1.0 / len(self.strategies))
                signals.append((sig, weight))
                if not sig.is_hold():
                    active_signals.append((name, sig, weight))
            except Exception as e:
                log.warning(f"[{symbol}] Strategy {name} error: {e}")

        raw_buy  = sum(w for s, w in signals if s.is_buy())
        composite_sell = sum(w for s, w in signals if s.is_sell())

        # ── Market-wide and sector multipliers ───────────────────────────────
        spy_mult    = self.market_filter.get_spy_multiplier()
        sector_mult = self.market_filter.get_sector_multiplier(symbol)

        # Multi-timeframe RSI confirmation: both 1m and 5m oversold = boost
        rsi_1m = mkt_features.get("rsi", 50.0)
        if rsi_1m < 40 and rsi_5m < 45:
            mtf_mult = 1.20   # both timeframes oversold — strong confirmation
        elif rsi_1m > 68 and rsi_5m > 65:
            mtf_mult = 0.85   # both overbought — reduce buy confidence
        elif abs(rsi_1m - rsi_5m) > 15:
            mtf_mult = 0.90   # timeframes diverging — noisy signal
        else:
            mtf_mult = 1.0

        # RVOL boost: unusual volume activity increases buy confidence
        rvol_mult = 1.10 if rvol >= 1.5 else (1.05 if rvol >= 1.2 else 1.0)

        composite_buy = round(raw_buy * spy_mult * sector_mult * mtf_mult * rvol_mult, 3)

        # Update shared watchlist state for the dashboard
        social_data = self._social_cache.get(symbol, {})
        self._watchlist_state[symbol] = {
            "price":         round(price, 2),
            "rsi":           round(rsi_1m, 1),
            "bb_pct":        round(mkt_features.get("bb_pct", 0.5), 3),
            "momentum_5d":   round(mkt_features.get("momentum_5d", 0.0) * 100, 2),
            "volume_ratio":  round(mkt_features.get("volume_ratio", 1.0), 2),
            "rvol":          round(rvol, 2),
            "sentiment":     round(self._sentiment_cache.get(symbol, 0.0), 3),
            "headlines":     self._headline_counts.get(symbol, 0),
            "social_score":  round(social_data.get("score", 0.0), 3),
            "social_mentions": social_data.get("mentions", 0),
            "spy_mult":      round(spy_mult, 2),
            "sector_mult":   round(sector_mult, 2),
            "composite_buy":  composite_buy,
            "composite_sell": round(composite_sell, 3),
            "signals":       {
                name: sig.action
                for (sig, _), name in zip(signals, self.strategies.keys())
            },
            "in_position":   symbol in self._open_trades,
            "updated":       datetime.now(ET).strftime("%H:%M:%S"),
            "reason":        "",
        }

        # One-liner per symbol — always INFO so you can follow the full scan
        bb_pct  = mkt_features.get("bb_pct",        0.5)
        mom     = mkt_features.get("momentum_5d",   0.0) * 100
        vol_r   = mkt_features.get("volume_ratio",  1.0)
        sent    = self._sentiment_cache.get(symbol, 0.0)
        hdlines = self._headline_counts.get(symbol, 0)
        soc     = social_data.get("score", 0.0)

        indicators = (
            f"RSI={rsi_1m:.0f}/{rsi_5m:.0f}  BB%={bb_pct:.2f}  "
            f"mom={mom:+.1f}%  RVOL={rvol:.1f}×  "
            f"news={sent:+.2f}({hdlines})  soc={soc:+.2f}  "
            f"SPY×{spy_mult:.2f} sect×{sector_mult:.2f}"
        )

        if active_signals:
            signal_summary = "  ".join(
                f"{name}={sig.action.upper()}({sig.strength:.2f})"
                for name, sig, _ in active_signals
            )
            log.info(
                f"[{symbol}] ${price:.2f}  {indicators}\n"
                f"         signals → {signal_summary} | "
                f"raw={raw_buy:.3f} → adjusted buy={composite_buy:.3f}  sell={composite_sell:.3f}"
            )
        else:
            log.info(f"[{symbol}] ${price:.2f}  {indicators}  → HOLD")

        buy_threshold  = config.BUY_SCORE_THRESHOLD
        sell_threshold = 0.25
        reason = "hold"

        if composite_buy >= buy_threshold and symbol not in self._open_trades:
            buy_sigs = [s for s, _ in signals if s.is_buy()]

            # Gate 0 — trade window
            if not in_window:
                reason = f"outside trade window ({now_str})"
                log.debug(f"[{symbol}] {reason} — no new buys")
                self._watchlist_state[symbol]["reason"] = reason
                return "hold"

            # Gate 1 — minimum strategy consensus
            if len(buy_sigs) < config.MIN_STRATEGIES_BUY:
                reason = f"only {len(buy_sigs)}/{config.MIN_STRATEGIES_BUY} strategies agree"
                log.info(f"[{symbol}] GATE: {reason} — skip")
                self._watchlist_state[symbol]["reason"] = reason
                return "hold"

            # Gate 2 — volume confirmation (RVOL)
            if rvol < config.MIN_RVOL:
                reason = f"RVOL {rvol:.2f} < {config.MIN_RVOL} min"
                log.info(f"[{symbol}] GATE: {reason} — no volume behind move, skip")
                self._watchlist_state[symbol]["reason"] = reason
                return "hold"

            # Gate 3 — don't buy overbought (RSI)
            if rsi_1m > config.MAX_RSI_BUY:
                reason = f"RSI {rsi_1m:.0f} overbought (max {config.MAX_RSI_BUY:.0f})"
                log.info(f"[{symbol}] GATE: {reason} — skip")
                self._watchlist_state[symbol]["reason"] = reason
                return "hold"

            # Gate 4 — don't fight a bearish market (SPY)
            if spy_mult < 0.85:
                reason = f"SPY bearish (mult {spy_mult:.2f})"
                log.info(f"[{symbol}] GATE: {reason} — skip")
                self._watchlist_state[symbol]["reason"] = reason
                return "hold"

            # Gate 5 — don't buy negative price momentum
            if mkt_features.get("momentum_5d", 0.0) < 0:
                reason = "negative 5d momentum"
                log.info(f"[{symbol}] GATE: {reason} — skip")
                self._watchlist_state[symbol]["reason"] = reason
                return "hold"

            best_buy = max(buy_sigs, key=lambda s: s.strength, default=None)
            if best_buy:
                log.info(
                    f"[{symbol}] ✅ ALL GATES PASSED — BUY "
                    f"(composite={composite_buy:.3f}  RVOL={rvol:.1f}×  "
                    f"RSI={rsi_1m:.0f}  strategies={len(buy_sigs)}) "
                    f"best: {best_buy.strategy} | {best_buy.reason}"
                )
                bought, reason = self._execute_buy(symbol, best_buy, composite_buy, mkt_features)
                self._watchlist_state[symbol]["reason"] = reason
                return "buy" if bought else "hold"

        elif composite_sell >= sell_threshold and symbol in self._open_trades:
            reason = "sell signal triggered"
            log.info(
                f"[{symbol}] SELL threshold reached "
                f"(composite={composite_sell:.3f} >= {sell_threshold})"
            )
            self._execute_sell(symbol, "composite sell signal")
            self._watchlist_state[symbol]["reason"] = reason
            return "sell"
        elif symbol in self._open_trades:
            reason = "holding position"
        elif composite_buy > 0.10:
            reason = f"weak buy signal ({composite_buy:.2f} < {buy_threshold})"
            log.debug(f"[{symbol}] {reason}")
        else:
            reason = "no signal"

        self._watchlist_state[symbol]["reason"] = reason
        return "hold"

    def _execute_buy(
        self,
        symbol: str,
        signal,
        composite_strength: float,
        mkt_features: dict,
    ) -> tuple[bool, str]:
        quote = self.alpaca.get_latest_quote(symbol)
        price = quote.get("ask", quote.get("mid", 0))
        if price <= 0:
            return False, "no quote available"

        now_et = datetime.now(ET)
        features = {
            "signal_strength":   composite_strength,
            "sentiment_score":   self._sentiment_cache.get(symbol, 0.0),
            "entry_hour":        now_et.hour,
            "entry_day_of_week": now_et.weekday(),
            **mkt_features,
        }

        log.info(
            f"[{symbol}] ML features: "
            f"RSI={features.get('rsi', 50):.1f}  "
            f"MACD_hist={features.get('macd_hist', 0):.4f}  "
            f"BB%={features.get('bb_pct', 0.5):.2f}  "
            f"vol×{features.get('volume_ratio', 1):.2f}  "
            f"mom5d={features.get('momentum_5d', 0)*100:.2f}%  "
            f"ATR%={features.get('atr_pct', 0.01)*100:.2f}%  "
            f"sentiment={features.get('sentiment_score', 0):.3f}"
        )

        win_prob  = self.optimizer.predict_win_probability(features)
        gate      = config.ML_WIN_PROB_GATE
        if win_prob >= gate + 0.08:
            ml_verdict = "PASS ✓"
        elif win_prob >= gate:
            ml_verdict = f"CAUTION ({win_prob:.2f}) — allowing"
        else:
            ml_verdict = f"BLOCKED ({win_prob:.2f} < {gate:.2f})"
        log.info(f"[{symbol}] ML win_prob={win_prob:.2f} → {ml_verdict}")
        if win_prob < gate:
            return False, f"ML blocked (win_prob {win_prob:.2f} < {gate:.2f})"

        approved, block_reason, params = self.risk_mgr.approve_buy(
            symbol, price, composite_strength
        )
        if not approved:
            log.info(f"[{symbol}] Risk manager BLOCKED: {block_reason}")
            return False, f"risk manager blocked: {block_reason}"

        order = self.alpaca.buy(
            symbol,
            qty=params["qty"],
            stop_loss_price=params.get("stop_loss_price"),
            take_profit_price=params.get("take_profit_price"),
        )
        if not order:
            return False, "order rejected by broker"

        trade = TradeRecord(
            symbol=symbol,
            strategy=signal.strategy,
            qty=params["qty"],
            entry_price=price,
            signal_strength=composite_strength,
            sentiment_score=self._sentiment_cache.get(symbol, 0.0),
            features=features,
        )
        self.tracker.record_entry(trade)
        self._open_trades[symbol] = trade
        log.info(
            f"BOUGHT {params['qty']} {symbol} @ ${price:.2f} "
            f"SL=${params.get('stop_loss_price', 0):.2f} "
            f"TP=${params.get('take_profit_price', 0):.2f} "
            f"win_prob={win_prob:.2f} | {signal.reason}"
        )
        return True, f"BOUGHT @ ${price:.2f} (win_prob {win_prob:.2f})"

    def _execute_sell(self, symbol: str, reason: str) -> None:
        approved, msg = self.risk_mgr.approve_sell(symbol)
        if not approved:
            log.debug(f"Risk blocked sell {symbol}: {msg}")
            return

        quote = self.alpaca.get_latest_quote(symbol)
        price = quote.get("bid", quote.get("mid", 0))

        self.alpaca.close_position(symbol)

        trade = self._open_trades.pop(symbol, None)
        if trade and trade.db_id and price > 0:
            pnl = self.tracker.record_exit(trade.db_id, price)
            self.risk_mgr.record_trade_pnl(pnl)
            log.info(f"SOLD {symbol} @ ${price:.2f}  PnL=${pnl:.2f} | {reason}")

    # ── Position monitoring ────────────────────────────────────────────────────

    def _monitor_open_positions(self) -> None:
        positions = {p["symbol"]: p for p in self.alpaca.get_positions()}

        if self._open_trades:
            log.info(f"Open positions ({len(self._open_trades)}):")
        for sym, trade in list(self._open_trades.items()):
            pos = positions.get(sym)
            if not pos:
                log.info(f"  [{sym}] position no longer held (bracket order triggered)")
                self._open_trades.pop(sym, None)
                continue

            unreal_pl  = pos.get("unrealized_pl",   0.0)
            pnl_pct    = pos.get("unrealized_plpc",  0.0)
            mkt_value  = pos.get("market_value",     0.0)
            avg_entry  = pos.get("avg_entry",        trade.entry_price)
            cur_price  = mkt_value / max(pos.get("qty", trade.qty), 1)
            sl_price   = round(avg_entry * (1 - config.STOP_LOSS_PCT), 2)
            tp_price   = round(avg_entry * (1 + config.TAKE_PROFIT_PCT), 2)

            status = "  "
            if pnl_pct <= -config.STOP_LOSS_PCT:
                status = "⚠ SL HIT"
            elif pnl_pct >= config.TAKE_PROFIT_PCT:
                status = "✓ TP HIT"
            elif pnl_pct > 0:
                status = "▲ UP    "
            else:
                status = "▼ DOWN  "

            log.info(
                f"  [{sym}] {status}  "
                f"entry=${avg_entry:.2f}  now=${cur_price:.2f}  "
                f"P&L=${unreal_pl:+.2f} ({pnl_pct*100:+.2f}%)  "
                f"SL=${sl_price:.2f}  TP=${tp_price:.2f}  "
                f"strategy={trade.strategy}"
            )

            if pnl_pct <= -config.STOP_LOSS_PCT:
                self._execute_sell(sym, f"manual stop-loss ({pnl_pct*100:.1f}%)")
            elif pnl_pct >= config.TAKE_PROFIT_PCT:
                self._execute_sell(sym, f"take-profit ({pnl_pct*100:.1f}%)")

    # ── Scheduler ─────────────────────────────────────────────────────────────

    def _schedule_jobs(self) -> None:
        schedule.every().day.at("09:00").do(self.morning_prep)
        schedule.every(5).minutes.do(self.trading_loop)
        schedule.every(config.DISCOVERY_INTERVAL_MIN).minutes.do(self.refresh_news)
        schedule.every().day.at("15:45").do(self.eod_close)
        schedule.every().day.at("16:15").do(self.eod_optimize)
        log.info("Jobs scheduled")

    def run(self) -> None:
        # Reload any Alpaca positions that were open before this run started
        self._reconcile_positions()

        # Train market model once at startup (background thread so bot starts fast)
        train_thread = threading.Thread(
            target=self.initial_train, daemon=True, name="market-trainer"
        )
        train_thread.start()

        self._schedule_jobs()

        now_et = datetime.now(ET)
        if 9 <= now_et.hour < 16:
            log.info("Market hours detected – running morning prep now")
            self.morning_prep()
            self.trading_loop()

        log.info("Bot running. Press Ctrl+C to stop.")
        while self._running:
            schedule.run_pending()
            time.sleep(30)

    def stop(self) -> None:
        self._running = False
        log.info("Bot stopped")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Alpaca Day Trading Bot")
    parser.add_argument("--dashboard-only", action="store_true",
                        help="Start only the web dashboard (no trading)")
    parser.add_argument("--no-dashboard", action="store_true",
                        help="Run bot without the web dashboard")
    args = parser.parse_args()

    if not config.ALPACA_API_KEY:
        log.error("ALPACA_API_KEY not set. Copy .env.example to .env and add your keys.")
        sys.exit(1)

    tracker   = PerformanceTracker()
    optimizer = StrategyOptimizer(tracker)

    if not args.dashboard_only:
        bot = TradingBot()

        def _shutdown(sig, frame):
            log.info("Shutdown signal received …")
            bot.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT,  _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

    if not args.no_dashboard:
        alpaca_client   = bot.alpaca if not args.dashboard_only else AlpacaClient()
        watchlist_state = bot._watchlist_state if not args.dashboard_only else {}
        app = create_dashboard(tracker, alpaca_client, optimizer, watchlist_state)
        dash_thread = threading.Thread(
            target=lambda: app.run(
                host="0.0.0.0",
                port=config.DASHBOARD_PORT,
                debug=False,
                use_reloader=False,
            ),
            daemon=True,
            name="dashboard",
        )
        dash_thread.start()
        log.info(f"Dashboard running at http://localhost:{config.DASHBOARD_PORT}")

    if args.dashboard_only:
        log.info(f"Dashboard-only mode. Open http://localhost:{config.DASHBOARD_PORT}")
        while True:
            time.sleep(60)
    else:
        bot.run()


if __name__ == "__main__":
    main()
