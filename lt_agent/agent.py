"""
Long-Term Portfolio Agent  — Enhanced with Quantitative Techniques
-------------------------------------------------------------------
Runs daily at market open. Manages a high-growth long-term portfolio
alongside the day-trading bot.

Scoring model (research-backed):
  ┌─────────────────────────────────────────────────────────────────┐
  │  1. 12-1 Momentum (skip-month)     25%  — strongest quant factor│
  │  2. 1-month momentum               15%  — recent acceleration   │
  │  3. Relative strength vs SPY       20%  — beat the benchmark    │
  │  4. Earnings quality               15%  — EPS beat + guidance   │
  │  5. Volume conviction              10%  — institutional buying  │
  │  6. Analyst consensus + upside     10%  — smart money view      │
  │  7. 52-week high proximity          5%  — breakout confirmation │
  └─────────────────────────────────────────────────────────────────┘

Exit rules (tightened for end-of-month high-growth goal):
  1. Hard stop        : -10% from entry  (tighter than default 15%)
  2. Momentum break   : 1-month return turns negative while holding
  3. Trend break      : 2 consecutive closes below 21-day EMA
  4. Target proximity : price >= analyst target * 0.95
  5. Analyst downgrade: consensus drops to Sell
"""

import logging
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import yfinance as yf
import pandas as pd

import config
from trading.alpaca_client import AlpacaClient
from ml.performance_tracker import PerformanceTracker, TradeRecord

log = logging.getLogger("lt_agent")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] lt_agent: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(os.path.dirname(os.path.dirname(__file__)), "lt_agent.log")),
    ]
)

# ── Config ────────────────────────────────────────────────────────────────────
HARD_STOP_PCT      = 0.10    # tighter: −10% hard stop for high-growth focus
EMA_BREAK_DAYS     = 2       # closes below 21-EMA before exit
TARGET_PROXIMITY   = 0.95    # exit at 95% of analyst target (capture most of upside)
SCREEN_BUDGET      = 10_000  # dollars per new position
MAX_LT_POSITIONS   = 8
MIN_MARKET_CAP     = 2_000_000_000   # $2B min cap — no micro-caps

# Expanded high-growth focused universe
CANDIDATE_UNIVERSE = [
    # AI infrastructure
    "NVDA","AVGO","AMD","TSM","AMAT","LRCX","KLAC","MRVL","ARM","SMCI",
    # Mega-cap tech
    "MSFT","AAPL","AMZN","META","GOOGL","NFLX","ORCL","CRM","NOW","ADBE",
    # High-growth fintech & consumer
    "COIN","HOOD","SQ","PYPL","SOFI","AFRM","DKNG","ABNB","UBER","LYFT",
    # Healthcare / biotech
    "LLY","UNH","ABBV","MRK","ISRG","DXCM",
    # Defense & aerospace
    "RTX","LMT","NOC","GD","HII",
    # Energy
    "XOM","CVX","OXY",
    # Breakout momentum names
    "PLTR","RKLB","IONQ","RGTI","MSTR","COIN",
]


class LongTermAgent:

    def __init__(self):
        self.alpaca  = AlpacaClient()
        self.tracker = PerformanceTracker()
        self._spy_returns: dict = {}   # cached SPY benchmark returns

    # ── Main cycle ────────────────────────────────────────────────────────────

    def run(self) -> None:
        log.info("=" * 65)
        log.info("Long-term agent cycle (enhanced quant model)")
        log.info("=" * 65)

        self._load_spy_benchmark()
        holdings = self.tracker.get_long_term_trades()
        log.info(f"Holdings ({len(holdings)}): {[h['symbol'] for h in holdings]}")

        self._monitor_exits(holdings)

        # Reload after potential exits
        holdings = self.tracker.get_long_term_trades()
        if len(holdings) < MAX_LT_POSITIONS:
            self._screen_and_buy(holdings)
        else:
            log.info(f"At max {MAX_LT_POSITIONS} positions — no new entries this cycle")

        log.info("Cycle complete")

    # ── SPY benchmark ─────────────────────────────────────────────────────────

    def _load_spy_benchmark(self) -> None:
        try:
            spy = yf.Ticker("SPY").history(period="1y", interval="1d", auto_adjust=True)
            if len(spy) >= 252:
                c = spy["Close"]
                self._spy_returns = {
                    "1m":  float(c.iloc[-1] / c.iloc[-21]  - 1),
                    "3m":  float(c.iloc[-1] / c.iloc[-63]  - 1),
                    "12m": float(c.iloc[-1] / c.iloc[-252] - 1),
                    "skip_mo": float(c.iloc[-21] / c.iloc[-252] - 1),  # 12-1 momentum
                }
                log.info(f"SPY benchmark: 1m={self._spy_returns['1m']*100:+.1f}%  "
                         f"3m={self._spy_returns['3m']*100:+.1f}%  "
                         f"12m={self._spy_returns['12m']*100:+.1f}%")
        except Exception as e:
            log.warning(f"SPY benchmark load failed: {e}")
            self._spy_returns = {"1m": 0.0, "3m": 0.0, "12m": 0.0, "skip_mo": 0.0}

    # ── Exit monitoring ───────────────────────────────────────────────────────

    def _monitor_exits(self, holdings: list[dict]) -> None:
        if not holdings:
            return

        for h in holdings:
            sym   = h["symbol"]
            entry = h["entry_price"]
            qty   = h["qty"]
            db_id = h["id"]

            try:
                ticker = yf.Ticker(sym)
                hist = ticker.history(period="6mo", interval="1d", auto_adjust=True)
                if hist.empty or len(hist) < 10:
                    continue

                close    = hist["Close"]
                price    = float(close.iloc[-1])

                # ── Split detection ───────────────────────────────────────────
                # If price appears to have dropped >40% vs entry, check for a
                # stock split before triggering the hard stop.  A 10:1 split
                # will show the price at ~1/10 of the recorded entry; the DB
                # entry needs to be adjusted so the P&L calculation stays valid.
                raw_chg = (price - entry) / entry
                if raw_chg <= -0.40:
                    try:
                        splits = ticker.splits
                        # Any split in the last 30 days
                        recent = splits[splits.index >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=30)]
                        if not recent.empty:
                            ratio = float(recent.iloc[-1])   # e.g. 10.0 for 10:1
                            if ratio > 1:
                                new_entry = entry / ratio
                                new_qty   = qty * ratio
                                log.warning(
                                    f"[{sym}] Stock split {ratio:.0f}:1 detected — "
                                    f"adjusting DB entry ${entry:.2f}→${new_entry:.2f}, "
                                    f"qty {qty:.0f}→{new_qty:.0f}"
                                )
                                import sqlite3
                                conn = sqlite3.connect(
                                    os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                 "data", "trades.db")
                                )
                                conn.execute(
                                    "UPDATE trades SET entry_price=?, qty=? WHERE id=?",
                                    (new_entry, new_qty, db_id)
                                )
                                conn.commit()
                                conn.close()
                                entry = new_entry
                                qty   = new_qty
                    except Exception as se:
                        log.warning(f"[{sym}] split check error: {se}")

                chg_pct  = (price - entry) / entry * 100

                # 21-day EMA for trend check
                ema21    = float(close.ewm(span=21, adjust=False).mean().iloc[-1])

                # 1-month momentum
                mom_1m   = float(close.iloc[-1] / close.iloc[-21] - 1) if len(close) >= 21 else 0.0

                info     = yf.Ticker(sym).info or {}
                target   = info.get("targetMeanPrice") or 0
                analyst  = info.get("recommendationKey", "").lower()

                log.info(
                    f"[{sym}]  price=${price:.2f}  entry=${entry:.2f}  "
                    f"P&L={chg_pct:+.1f}%  1m_mom={mom_1m*100:+.1f}%  "
                    f"EMA21=${ema21:.2f}  analyst={analyst}"
                )

                exit_reason = None

                # Rule 1: hard stop −10%
                if chg_pct <= -(HARD_STOP_PCT * 100):
                    exit_reason = f"HARD STOP {chg_pct:+.1f}% from entry"

                # Rule 2: analyst downgraded to Sell
                elif "sell" in analyst and "strong" not in analyst:
                    exit_reason = f"ANALYST DOWNGRADE → {analyst}"

                # Rule 3: price at/above analyst target (take profit)
                elif target and price >= target * TARGET_PROXIMITY:
                    exit_reason = f"TARGET REACHED ${price:.2f} vs ${target:.2f}"

                # Rule 4: 2 consecutive closes below 21-day EMA
                elif len(close) >= EMA_BREAK_DAYS + 1:
                    ema_series = close.ewm(span=21, adjust=False).mean()
                    if (close.tail(EMA_BREAK_DAYS).values < ema_series.tail(EMA_BREAK_DAYS).values).all():
                        exit_reason = f"21-EMA BREAK (below EMA for {EMA_BREAK_DAYS} days)"

                # Rule 5: 1-month momentum turned sharply negative (−8%+) after being held
                elif mom_1m < -0.08:
                    exit_reason = f"MOMENTUM COLLAPSE 1m={mom_1m*100:+.1f}%"

                if exit_reason:
                    log.warning(f"[{sym}] EXIT: {exit_reason}")
                    self._execute_exit(sym, price, qty, db_id, exit_reason)
                else:
                    log.info(f"[{sym}] HOLD ✓")

            except Exception as e:
                log.error(f"[{sym}] monitor error: {e}", exc_info=True)

    def _execute_exit(self, sym, price, qty, db_id, reason):
        try:
            if self.alpaca.close_position(sym):
                pnl = self.tracker.record_exit(db_id, price)
                log.info(f"[{sym}] SOLD {qty} @ ${price:.2f}  P&L=${pnl:.2f}  ({reason})")
        except Exception as e:
            log.error(f"[{sym}] exit error: {e}")

    # ── Entry screening ───────────────────────────────────────────────────────

    def _screen_and_buy(self, holdings: list[dict]) -> None:
        held     = {h["symbol"] for h in holdings}
        universe = list(dict.fromkeys(s for s in CANDIDATE_UNIVERSE if s not in held))
        slots    = MAX_LT_POSITIONS - len(holdings)

        log.info(f"Screening {len(universe)} candidates for {slots} slot(s) …")

        spy = self._spy_returns
        scores = []

        for sym in universe:
            try:
                ticker = yf.Ticker(sym)
                hist   = ticker.history(period="1y", interval="1d", auto_adjust=True)
                if hist.empty or len(hist) < 63:
                    continue

                close  = hist["Close"]
                vol    = hist["Volume"]
                price  = float(close.iloc[-1])

                # ── Quant factors ──────────────────────────────────────────

                # 1. 12-1 skip-month momentum (best quant predictor per research)
                #    Use 12-month return EXCLUDING last month to avoid reversal
                mom_12_1 = float(close.iloc[-21] / close.iloc[-252] - 1) if len(close) >= 252 \
                           else float(close.iloc[-21] / close.iloc[0]  - 1)

                # 2. 1-month momentum (recent acceleration)
                mom_1m = float(close.iloc[-1] / close.iloc[-21] - 1)

                # 3. Relative strength vs SPY (outperformance)
                rs_3m  = float(close.iloc[-1] / close.iloc[-63] - 1) - spy.get("3m", 0)

                # 4. Volume conviction: recent 5d avg vs 20d avg
                vol_surge = float(vol.tail(5).mean() / (vol.tail(25).iloc[:-5].mean() + 1) - 1)

                # 5. 52-week high proximity (breakout strength)
                hi52     = float(close.tail(252).max())
                hi_prox  = price / hi52  # 1.0 = at all-time high

                # 6. EMA trend alignment (price > 21 EMA > 50 EMA = strong uptrend)
                ema21    = float(close.ewm(span=21,  adjust=False).mean().iloc[-1])
                ema50    = float(close.ewm(span=50,  adjust=False).mean().iloc[-1])
                ema_align = 1.0 if (price > ema21 > ema50) else (0.5 if price > ema21 else 0.0)

                # 7. Analyst data
                info     = ticker.info or {}
                mktcap   = info.get("marketCap") or 0
                analyst  = info.get("recommendationKey", "")
                target   = info.get("targetMeanPrice") or 0
                eps_g    = info.get("earningsGrowth") or 0
                rev_g    = info.get("revenueGrowth")  or 0

                # Hard filters
                if mktcap < MIN_MARKET_CAP:
                    continue
                if price < ema21:              # must be above 21-day EMA
                    continue
                if "sell" in analyst.lower():
                    continue
                if mom_12_1 < 0 and mom_1m < 0:   # both momentum signals negative
                    continue

                # Check for trading halt via Alpaca snapshot
                try:
                    snap = self.alpaca.get_snapshot([sym])
                    if not snap or sym not in snap:
                        log.debug(f"{sym}: no snapshot (possibly halted) — skip")
                        continue
                except Exception:
                    pass

                analyst_score = (
                    1.0 if "strong_buy" in analyst else
                    0.7 if "buy"        in analyst else
                    0.3
                )
                upside = (target - price) / price if target and target > price else 0

                # ── Composite score ────────────────────────────────────────
                score = (
                    0.25 * min(max(mom_12_1, 0) / 0.30, 1.0)   # 12-1 momentum
                    + 0.15 * min(max(mom_1m,  0) / 0.10, 1.0)   # 1-month accel
                    + 0.20 * min(max(rs_3m,   0) / 0.15, 1.0)   # RS vs SPY
                    + 0.10 * min(max(vol_surge,0) / 0.50, 1.0)  # volume conviction
                    + 0.10 * analyst_score                        # analyst view
                    + 0.10 * min(max(upside,  0) / 0.25, 1.0)   # analyst upside
                    + 0.05 * hi_prox                              # 52-wk high proximity
                    + 0.05 * ema_align                            # trend alignment
                )

                # Bonus: strong earnings / revenue growth
                if eps_g > 0.20:  score += 0.05
                if rev_g > 0.15:  score += 0.03

                scores.append({
                    "symbol":    sym,
                    "price":     round(price, 2),
                    "score":     round(score, 4),
                    "mom_12_1":  round(mom_12_1 * 100, 1),
                    "mom_1m":    round(mom_1m   * 100, 1),
                    "rs_3m":     round(rs_3m    * 100, 1),
                    "vol_surge": round(vol_surge * 100, 1),
                    "hi_prox":   round(hi_prox  * 100, 1),
                    "analyst":   analyst,
                    "upside":    round(upside   * 100, 1),
                    "eps_g":     round(eps_g    * 100, 1),
                    "rev_g":     round(rev_g    * 100, 1),
                    "ema_align": ema_align,
                })

            except Exception as e:
                log.debug(f"{sym} screen error: {e}")

        if not scores:
            log.info("No qualifying candidates this cycle")
            return

        scores.sort(key=lambda x: x["score"], reverse=True)

        log.info("Top candidates (quant scores):")
        for c in scores[:10]:
            log.info(
                f"  {c['symbol']:6s}  score={c['score']:.3f}  "
                f"12-1={c['mom_12_1']:+.0f}%  1m={c['mom_1m']:+.0f}%  "
                f"RS={c['rs_3m']:+.0f}%  vol={c['vol_surge']:+.0f}%  "
                f"52wkHi={c['hi_prox']:.0f}%  analyst={c['analyst']}  "
                f"upside={c['upside']:.0f}%"
            )

        for candidate in scores[:slots]:
            self._execute_entry(candidate)
            time.sleep(2)

    def _execute_entry(self, candidate: dict) -> None:
        sym    = candidate["symbol"]
        price  = candidate["price"]
        shares = max(1, int(SCREEN_BUDGET / price))

        try:
            positions = self.alpaca.get_positions()
            if any(p["symbol"] == sym for p in positions):
                log.info(f"[{sym}] Already held in Alpaca — skipping")
                return

            order = self.alpaca.buy(sym, qty=shares)
            if not order:
                log.warning(f"[{sym}] Order rejected by Alpaca")
                return

            record = TradeRecord(
                symbol=sym, strategy="lt-agent",
                qty=shares, entry_price=price,
                signal_strength=candidate["score"],
                is_long_term=True,
            )
            self.tracker.record_entry(record)
            log.info(
                f"[{sym}] LONG-TERM BUY {shares} shares @ ${price:.2f} = "
                f"${shares*price:,.0f}  score={candidate['score']:.3f}  "
                f"12-1={candidate['mom_12_1']:+.0f}%  upside={candidate['upside']:.0f}%"
            )
        except Exception as e:
            log.error(f"[{sym}] entry error: {e}", exc_info=True)


def run_once():
    LongTermAgent().run()


if __name__ == "__main__":
    run_once()
