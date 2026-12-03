"""
Performance Tracker
-------------------
Records every trade to a SQLite database and exposes aggregated
statistics for the ML optimizer.

Schema (trades table):
  id, symbol, strategy, side, qty, entry_price, exit_price,
  entry_time, exit_time, pnl, pnl_pct, signal_strength,
  sentiment_score, market_regime, features_json
"""
import json
import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import config

log = logging.getLogger(__name__)

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS trades (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol          TEXT    NOT NULL,
    strategy        TEXT    NOT NULL,
    side            TEXT    NOT NULL DEFAULT 'buy',
    qty             REAL    NOT NULL,
    entry_price     REAL    NOT NULL,
    exit_price      REAL,
    entry_time      TEXT    NOT NULL,
    exit_time       TEXT,
    pnl             REAL,
    pnl_pct         REAL,
    signal_strength REAL,
    sentiment_score REAL,
    market_regime   TEXT,
    features_json   TEXT,
    is_long_term    INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS strategy_performance (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    date        TEXT    NOT NULL,
    strategy    TEXT    NOT NULL,
    trades      INTEGER NOT NULL DEFAULT 0,
    wins        INTEGER NOT NULL DEFAULT 0,
    losses      INTEGER NOT NULL DEFAULT 0,
    total_pnl   REAL    NOT NULL DEFAULT 0.0,
    win_rate    REAL    NOT NULL DEFAULT 0.0,
    avg_pnl     REAL    NOT NULL DEFAULT 0.0,
    weight      REAL    NOT NULL DEFAULT 0.25
);
"""


@dataclass
class TradeRecord:
    symbol:          str
    strategy:        str
    qty:             float
    entry_price:     float
    entry_time:      str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    side:            str = "buy"
    exit_price:      Optional[float] = None
    exit_time:       Optional[str]   = None
    pnl:             Optional[float] = None
    pnl_pct:         Optional[float] = None
    signal_strength: float = 0.0
    sentiment_score: float = 0.0
    market_regime:   str   = "unknown"
    features:        dict  = field(default_factory=dict)
    db_id:           Optional[int] = None
    is_long_term:    bool  = False


class PerformanceTracker:
    def __init__(self, db_path: str = config.DB_PATH):
        self._db_path = db_path
        self._init_db()

    # ── DB setup ──────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(_CREATE_SQL)
        self._migrate()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    # ── Trade lifecycle ───────────────────────────────────────────────────────

    def _migrate(self) -> None:
        """Add columns that may be missing in older DB files."""
        with self._conn() as conn:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(trades)").fetchall()}
            if "is_long_term" not in cols:
                conn.execute("ALTER TABLE trades ADD COLUMN is_long_term INTEGER NOT NULL DEFAULT 0")

    def record_entry(self, trade: TradeRecord) -> int:
        sql = """
        INSERT INTO trades
            (symbol, strategy, side, qty, entry_price, entry_time,
             signal_strength, sentiment_score, market_regime, features_json, is_long_term)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """
        with self._conn() as conn:
            cur = conn.execute(sql, (
                trade.symbol, trade.strategy, trade.side,
                trade.qty, trade.entry_price, trade.entry_time,
                trade.signal_strength, trade.sentiment_score,
                trade.market_regime, json.dumps(trade.features),
                int(trade.is_long_term),
            ))
            trade.db_id = cur.lastrowid
            log.info(f"Trade recorded id={trade.db_id} {trade.symbol} @ {trade.entry_price} "
                     f"{'[LONG-TERM]' if trade.is_long_term else ''}")
            return trade.db_id

    def set_long_term(self, db_id: int, flag: bool) -> None:
        """Mark or unmark a trade as a long-term hold."""
        with self._conn() as conn:
            conn.execute("UPDATE trades SET is_long_term=? WHERE id=?", (int(flag), db_id))
        log.info(f"Trade id={db_id} long_term set to {flag}")

    def get_long_term_symbols(self) -> set[str]:
        """Return symbols of open long-term positions."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT symbol FROM trades WHERE is_long_term=1 AND exit_price IS NULL"
            ).fetchall()
        return {r[0] for r in rows}

    def get_long_term_trades(self) -> list[dict]:
        """Return all open long-term trades."""
        sql = """
        SELECT id, symbol, strategy, qty, entry_price, entry_time, signal_strength
        FROM trades WHERE is_long_term=1 AND exit_price IS NULL
        ORDER BY entry_time DESC
        """
        with self._conn() as conn:
            rows = conn.execute(sql).fetchall()
        cols = ["id","symbol","strategy","qty","entry_price","entry_time","signal_strength"]
        return [dict(zip(cols, r)) for r in rows]

    def record_exit(
        self,
        db_id: int,
        exit_price: float,
        exit_time: Optional[str] = None,
    ) -> float:
        if exit_time is None:
            exit_time = datetime.now(timezone.utc).isoformat()

        # Fetch entry info
        with self._conn() as conn:
            row = conn.execute(
                "SELECT entry_price, qty, strategy, symbol FROM trades WHERE id=?",
                (db_id,),
            ).fetchone()
            if not row:
                log.warning(f"record_exit: no trade with id={db_id}")
                return 0.0

            entry_price, qty, strategy, symbol = row

            # Regulatory fees (always apply, even on commission-free brokers)
            sell_value = exit_price * qty
            sec_fee    = round(sell_value * 0.0000278, 4)           # SEC fee on sell
            finra_fee  = round(min(qty * 0.000145, 7.27), 4)        # FINRA TAF on sell
            flat_fee   = round(config.COMMISSION_PER_SHARE * qty * 2, 4)  # both legs
            total_fees = sec_fee + finra_fee + flat_fee

            pnl     = round((exit_price - entry_price) * qty - total_fees, 4)
            pnl_pct = (exit_price - entry_price) / entry_price

            conn.execute(
                """UPDATE trades
                   SET exit_price=?, exit_time=?, pnl=?, pnl_pct=?
                   WHERE id=?""",
                (exit_price, exit_time, pnl, pnl_pct, db_id),
            )
        log.info(
            f"Trade exit id={db_id} {symbol} pnl=${pnl:.2f} ({pnl_pct*100:.2f}%)"
            f"  fees=SEC${sec_fee:.4f}+FINRA${finra_fee:.4f}+flat${flat_fee:.4f}"
        )
        self._update_strategy_stats(strategy)
        return pnl

    # ── Query helpers ─────────────────────────────────────────────────────────

    def get_strategy_stats(
        self, strategy: Optional[str] = None, days: int = 30
    ) -> list[dict]:
        sql = """
        SELECT strategy,
               COUNT(*)  AS trades,
               SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins,
               SUM(CASE WHEN pnl <= 0 THEN 1 ELSE 0 END) AS losses,
               ROUND(SUM(COALESCE(pnl, 0)), 2)  AS total_pnl,
               ROUND(AVG(COALESCE(pnl, 0)), 2)  AS avg_pnl,
               ROUND(
                   SUM(CASE WHEN pnl > 0 THEN 1.0 ELSE 0.0 END)
                   / NULLIF(COUNT(*), 0), 4
               ) AS win_rate
        FROM trades
        WHERE entry_time >= datetime('now', ?)
          AND exit_price IS NOT NULL
        """
        params: list = [f"-{days} days"]
        if strategy:
            sql += " AND strategy = ?"
            params.append(strategy)
        sql += " GROUP BY strategy ORDER BY total_pnl DESC"

        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            dict(zip(["strategy","trades","wins","losses",
                      "total_pnl","avg_pnl","win_rate"], r))
            for r in rows
        ]

    def get_recent_trades(self, limit: int = 50) -> list[dict]:
        sql = """
        SELECT id, symbol, strategy, side, qty, entry_price, exit_price,
               entry_time, exit_time, pnl, pnl_pct, signal_strength
        FROM trades
        ORDER BY id DESC LIMIT ?
        """
        with self._conn() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
        cols = ["id","symbol","strategy","side","qty","entry_price","exit_price",
                "entry_time","exit_time","pnl","pnl_pct","signal_strength"]
        return [dict(zip(cols, r)) for r in rows]

    def get_open_trades(self) -> list[dict]:
        sql = """
        SELECT id, symbol, strategy, qty, entry_price, entry_time, signal_strength
        FROM trades WHERE exit_price IS NULL
        """
        with self._conn() as conn:
            rows = conn.execute(sql).fetchall()
        cols = ["id","symbol","strategy","qty","entry_price","entry_time","signal_strength"]
        return [dict(zip(cols, r)) for r in rows]

    def get_daily_pnl(self, days: int = 30) -> list[dict]:
        sql = """
        SELECT DATE(exit_time) AS date, ROUND(SUM(pnl), 2) AS daily_pnl
        FROM trades
        WHERE exit_price IS NOT NULL AND exit_time IS NOT NULL
          AND exit_time >= datetime('now', ?)
        GROUP BY DATE(exit_time)
        ORDER BY date
        """
        with self._conn() as conn:
            rows = conn.execute(sql, (f"-{days} days",)).fetchall()
        return [{"date": r[0], "pnl": r[1]} for r in rows]

    # ── Internal ──────────────────────────────────────────────────────────────

    def _update_strategy_stats(self, strategy: str) -> None:
        stats_list = self.get_strategy_stats(strategy, days=1)
        if not stats_list:
            return
        s = stats_list[0]
        today = datetime.now(timezone.utc).date().isoformat()
        sql = """
        INSERT OR REPLACE INTO strategy_performance
            (date, strategy, trades, wins, losses, total_pnl, win_rate, avg_pnl)
        VALUES (?,?,?,?,?,?,?,?)
        """
        with self._conn() as conn:
            conn.execute(sql, (
                today, strategy,
                s["trades"], s["wins"], s["losses"],
                s["total_pnl"], s["win_rate"] or 0.0, s["avg_pnl"],
            ))
