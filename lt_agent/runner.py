"""
Long-Term Agent Runner
-----------------------
Runs the long-term agent daily at 9:35 AM ET (after market open settles).
Also runs an immediate cycle on startup to buy initial positions.

Usage:
  python lt_agent/runner.py
"""
import logging
import os
import sys
import time
from datetime import datetime

import pytz

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

log = logging.getLogger("lt_runner")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] lt_runner: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(os.path.dirname(os.path.dirname(__file__)), "lt_agent.log")),
    ]
)

ET = pytz.timezone("America/New_York")
RUN_HOUR   = 9
RUN_MINUTE = 35   # 9:35 AM ET — after open settles


def wait_for_market() -> bool:
    """Wait until the market is open. Returns False if closed all day (weekend/holiday)."""
    from trading.alpaca_client import AlpacaClient
    client = AlpacaClient()
    for _ in range(60):
        try:
            clock = client.trading.get_clock()
            if clock.is_open:
                return True
            secs = (clock.next_open - clock.timestamp).total_seconds()
            if secs > 18 * 3600:  # more than 18h away = weekend/holiday, don't wait
                log.info(f"Market closed for the day (next open in {secs/3600:.1f}h) — skipping")
                return False
            log.info(f"Market not open — waiting (opens in {secs/60:.0f} min)")
            time.sleep(min(secs / 2, 300))
        except Exception as e:
            log.warning(f"Clock check error: {e}")
            time.sleep(60)
    return False


def seconds_until_next_run() -> float:
    """Seconds until next 9:35 AM ET."""
    now   = datetime.now(ET)
    today = now.replace(hour=RUN_HOUR, minute=RUN_MINUTE, second=0, microsecond=0)
    if now >= today:
        from datetime import timedelta
        today += timedelta(days=1)
    return (today - now).total_seconds()


def main():
    from lt_agent.agent import LongTermAgent

    log.info("Long-term agent runner started")

    # Immediate startup cycle (buys initial positions if market is open)
    log.info("Running startup cycle …")
    try:
        from trading.alpaca_client import AlpacaClient
        clock = AlpacaClient().trading.get_clock()
        if clock.is_open:
            log.info("Market is open — running agent now")
            LongTermAgent().run()
        else:
            log.info("Market closed on startup — will run at next 9:35 AM ET open")
    except Exception as e:
        log.error(f"Startup cycle error: {e}", exc_info=True)

    # Daily loop
    while True:
        secs = seconds_until_next_run()
        log.info(f"Next run in {secs/3600:.1f}h ({secs/60:.0f} min)")
        time.sleep(secs)

        log.info("Daily cycle: waiting for market open …")
        if wait_for_market():
            time.sleep(5 * 60)   # settle 5 min after open before acting
            try:
                LongTermAgent().run()
            except Exception as e:
                log.error(f"Daily cycle error: {e}", exc_info=True)
        else:
            log.info("Market not open today — sleeping until tomorrow")


if __name__ == "__main__":
    main()
