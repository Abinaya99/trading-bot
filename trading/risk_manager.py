"""
Risk Manager
------------
Every trade idea flows through here before an order is placed.
Responsibilities:
  • Position sizing  (fixed-dollar risk model)
  • Stop-loss / take-profit price calculation
  • Daily loss circuit breaker
  • Max concurrent positions guard
  • Duplicate-entry prevention
"""
import logging
from typing import Optional

import config
from trading.alpaca_client import AlpacaClient

log = logging.getLogger(__name__)


class RiskManager:
    def __init__(self, alpaca: AlpacaClient):
        self.alpaca = alpaca
        self._daily_realized_pnl: float = 0.0
        self._halted: bool = False

    # ── Circuit breaker ───────────────────────────────────────────────────────

    def record_trade_pnl(self, pnl: float) -> None:
        self._daily_realized_pnl += pnl
        if self._daily_realized_pnl <= -config.MAX_DAILY_LOSS:
            self._halted = True
            log.warning(
                f"Daily loss limit hit (${self._daily_realized_pnl:.2f}). "
                "Trading halted for today."
            )

    def reset_daily(self) -> None:
        self._daily_realized_pnl = 0.0
        self._halted = False
        log.info("Risk manager daily state reset")

    @property
    def is_halted(self) -> bool:
        return self._halted

    @property
    def daily_pnl(self) -> float:
        return self._daily_realized_pnl

    # ── Trade approval ────────────────────────────────────────────────────────

    def approve_buy(
        self,
        symbol: str,
        price: float,
        strategy_strength: float,
        long_term_syms: Optional[set] = None,
    ) -> tuple[bool, str, dict]:
        """
        Returns (approved, reason, order_params).
        order_params contains qty, stop_loss_price, take_profit_price.
        long_term_syms: symbols held as long-term — excluded from the day-trade slot count.
        """
        if self._halted:
            return False, "daily loss limit reached", {}

        positions  = self.alpaca.get_positions()
        open_syms  = [p["symbol"] for p in positions]
        lt         = long_term_syms or set()

        if symbol in open_syms:
            return False, f"already holding {symbol}", {}

        # Long-term holds don't count against the day-trade slot limit
        day_trade_count = sum(1 for p in positions if p["symbol"] not in lt)
        if day_trade_count >= config.MAX_OPEN_POSITIONS:
            return False, f"max positions ({config.MAX_OPEN_POSITIONS}) reached", {}

        account = self.alpaca.get_account()
        buying_power = account["buying_power"]
        if buying_power < 100:
            return False, "insufficient buying power", {}

        # Scale position size by strategy strength (0.5–1.0× max)
        scale       = 0.5 + 0.5 * strategy_strength
        dollar_risk = min(config.MAX_POSITION_SIZE * scale, buying_power * 0.15)

        # Enforce minimum position value of $200
        dollar_risk = max(dollar_risk, min(config.MIN_POSITION_VALUE, buying_power * 0.9))
        qty = max(1, int(dollar_risk / price))
        stop_loss_price   = round(price * (1 - config.STOP_LOSS_PCT),  2)
        take_profit_price = round(price * (1 + config.TAKE_PROFIT_PCT), 2)

        log.info(
            f"[{symbol}] Position sizing: "
            f"signal_strength={strategy_strength:.2f} → scale={scale:.2f}  "
            f"risk=${dollar_risk:.0f}  qty={qty} shares @ ${price:.2f}  "
            f"SL=${stop_loss_price:.2f} (-{config.STOP_LOSS_PCT*100:.1f}%)  "
            f"TP=${take_profit_price:.2f} (+{config.TAKE_PROFIT_PCT*100:.1f}%)  "
            f"buying_power=${buying_power:.0f}  "
            f"day_trade_positions={day_trade_count}/{config.MAX_OPEN_POSITIONS}"
        )

        params = {
            "qty":               qty,
            "stop_loss_price":   stop_loss_price,
            "take_profit_price": take_profit_price,
            "dollar_risk":       dollar_risk,
        }
        return True, "approved", params

    def approve_sell(self, symbol: str) -> tuple[bool, str]:
        positions = self.alpaca.get_positions()
        held = {p["symbol"] for p in positions}
        if symbol not in held:
            return False, f"no position in {symbol}"
        return True, "approved"

    # ── EOD risk ─────────────────────────────────────────────────────────────

    def enforce_eod_close(self, exclude: Optional[set] = None) -> None:
        """Close all day-trade positions before market close, skipping long-term holds."""
        lt = exclude or set()
        positions = self.alpaca.get_positions()
        to_close  = [p["symbol"] for p in positions if p["symbol"] not in lt]
        if not to_close:
            log.info("EOD risk enforcement: no day-trade positions to close")
            return
        log.info(f"EOD risk enforcement: closing {to_close}")
        for sym in to_close:
            try:
                self.alpaca.close_position(sym)
            except Exception as e:
                log.warning(f"EOD close {sym} failed: {e}")
