"""
Long-term trade executor — runs once at market open, then exits.
Scheduled by Task Scheduler; deletes its own scheduled task after running.
"""
import sys
import time
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)

# ── Trades to place ───────────────────────────────────────────────────────────
TRADES = [
    {"symbol": "NVDA", "shares": 47},   # ~$9,924  AI / Tech
    {"symbol": "LLY",  "shares": 9},    # ~$9,945  Healthcare
    {"symbol": "RTX",  "shares": 55},   # ~$9,881  Defense
    {"symbol": "JPM",  "shares": 33},   # ~$9,877  Financials
    {"symbol": "RIVN", "shares": 490},  # ~$7,987  EV momentum
]

def wait_for_market(max_wait_min: int = 15) -> bool:
    """Poll Alpaca clock until market is open. Returns True if open."""
    sys.path.insert(0, os.path.dirname(__file__))
    from trading.alpaca_client import AlpacaClient
    client = AlpacaClient()
    for _ in range(max_wait_min * 2):
        try:
            clock = client.trading.get_clock()
            if clock.is_open:
                log.info("Market is open — proceeding with trades")
                return True
            mins = round((clock.next_open - clock.timestamp).total_seconds() / 60, 1)
            log.info(f"Market not open yet, next open in {mins} min — waiting 30s …")
        except Exception as e:
            log.warning(f"Clock check failed: {e}")
        time.sleep(30)
    log.error("Market did not open within expected window — aborting")
    return False


def execute_trades():
    from trading.alpaca_client import AlpacaClient
    from ml.performance_tracker import PerformanceTracker, TradeRecord

    client  = AlpacaClient()
    tracker = PerformanceTracker()

    for trade in TRADES:
        sym    = trade["symbol"]
        shares = trade["shares"]
        try:
            # Get live quote
            q     = client.get_latest_quote(sym)
            price = q.get("ask") or q.get("mid") or q.get("bid") or 0
            if not price:
                import yfinance as yf
                hist  = yf.Ticker(sym).history(period="1d", interval="1m")
                price = float(hist["Close"].iloc[-1]) if not hist.empty else 0
            if not price:
                log.error(f"{sym}: could not get price — skipping")
                continue

            # Plain market order, no bracket (long-term hold)
            order = client.buy(sym, qty=shares)
            if not order:
                log.error(f"{sym}: order rejected by Alpaca")
                continue

            record = TradeRecord(
                symbol=sym, strategy="lt-auto",
                qty=shares, entry_price=price,
                signal_strength=1.0, is_long_term=True,
            )
            db_id = tracker.record_entry(record)
            log.info(f"✅ LONG-TERM BUY  {shares} {sym} @ ${price:.2f}  db_id={db_id}  "
                     f"total=${price*shares:.2f}")

            time.sleep(1)  # small gap between orders

        except Exception as e:
            log.error(f"{sym}: unexpected error — {e}", exc_info=True)

    log.info("All long-term trades submitted.")


if __name__ == "__main__":
    log.info("Long-term trade executor starting …")
    if wait_for_market():
        execute_trades()
    else:
        sys.exit(1)
