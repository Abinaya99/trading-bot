# Alpaca Automated Day Trading Bot

Fully automated day trading system running on Alpaca Paper Trading (fake money).
No manual intervention required once configured.

---

## Features

| Feature | Detail |
|---|---|
| **4 Strategies** | MACD+RSI, VWAP Mean-Reversion, Opening Range Breakout, News Sentiment |
| **Self-improvement** | Nightly ML optimizer reweights strategies based on win-rate & P&L |
| **Trade predictor** | GradientBoosting model filters low-probability entries |
| **Live news** | Finnhub + Alpha Vantage news pulled every 30 min, VADER sentiment |
| **Stock screener** | Finds pre-market movers + volume surges each morning |
| **Risk management** | Position sizing, bracket stop-loss/take-profit, daily loss circuit breaker |
| **Web dashboard** | Real-time Flask UI at http://localhost:5000 |
| **Paper money** | 100% safe – uses Alpaca's paper trading endpoint |

---

## Quick Start

### 1. Get API Keys (all free)

| Service | URL | Notes |
|---|---|---|
| **Alpaca** | https://alpaca.markets | Sign up → Paper Trading → API Keys |
| **Finnhub** | https://finnhub.io | Free: 60 req/min |
| **Alpha Vantage** | https://www.alphavantage.co | Optional, adds extra news sentiment |

### 2. Install

```bash
cd day_trading_bot
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 3. Configure

```bash
copy .env.example .env
# Edit .env and fill in your API keys
```

### 4. Run

```bash
python main.py
```

Then open **http://localhost:5000** in your browser.

---

## How It Works

```
09:00 ET  Morning prep
  ├── Pull market + symbol news (Finnhub)
  ├── Run VADER sentiment analysis
  ├── Run stock screener (pre-market movers + volume)
  └── Build today's watchlist (up to 30 symbols)

09:35–15:45 ET  Every 5 minutes
  For each symbol in watchlist:
  ├── Fetch 200 1-minute OHLCV bars (Alpaca)
  ├── Run all 4 strategies → signals
  ├── Compute weighted composite score
  ├── ML win-probability filter (GradientBoosting)
  ├── Risk check (position size, daily loss, max positions)
  └── Place bracket order (entry + stop-loss + take-profit)

15:45 ET  Force-close all open positions (no overnight holds)

16:15 ET  Nightly ML optimization
  ├── Compute per-strategy win-rate / avg P&L (last 14 days)
  ├── Re-weight strategies proportionally
  └── Retrain trade-outcome predictor on all completed trades
```

---

## Strategy Details

### MACD + RSI (default weight 30%)
- Buy when MACD crosses above signal line AND RSI < 55 AND price > 20-EMA
- Sell when bearish MACD cross OR RSI > 70
- Backed by research showing 73% win-rate on MACD+RSI combo

### VWAP Mean Reversion (25%)
- Buy when price is >1.5% below VWAP with oversold RSI (<35) and volume spike
- Sell when price returns to VWAP or RSI overbought
- Institutions trade relative to VWAP; reversions are high-probability

### Opening Range Breakout (25%)
- First 30 min establishes the range (high/low)
- Buy breakout above range high with volume confirmation
- Classic intraday strategy with defined risk (stop = other side of range)

### News Sentiment (20%)
- Reads latest headlines from Finnhub for each watchlist symbol
- VADER NLP scores headlines with finance-domain vocabulary tweaks
- Buys on strong positive sentiment + uptrending price confirmation

---

## Risk Management

- **Per-trade risk**: scales with signal strength (0.5–1.0× `MAX_POSITION_SIZE`)
- **Stop-loss**: `STOP_LOSS_PCT` below entry (default 2%)
- **Take-profit**: `TAKE_PROFIT_PCT` above entry (default 4%)
- **Max positions**: `MAX_OPEN_POSITIONS` concurrent (default 5)
- **Daily circuit breaker**: halts all trading if daily loss exceeds `MAX_DAILY_LOSS`
- **EOD close**: all positions force-closed by 15:45 ET (no overnight risk)

---

## Self-Improvement Loop

Every night at 16:15 the optimizer:

1. Reads last 14 days of completed trades from `data/trades.db`
2. Scores each strategy: `quality = win_rate × avg_pnl × log(trade_count)`
3. Re-normalises weights (clamped 5%–60% per strategy)
4. Retrains a `GradientBoostingClassifier` on trade features:
   - Signal strength, sentiment score, entry hour, day of week
5. Saves model to `data/models/` – loaded on next morning run
6. Next morning the bot uses updated weights + model predictions

Over weeks the bot converges to the strategies and market conditions that
actually produce profits on your account.

---

## Dashboard

Open **http://localhost:5000** for:

- Live portfolio value, buying power, open positions
- Today's P&L vs daily loss limit
- 30-day P&L bar chart
- Open positions table with unrealized P&L
- Recent trade history (entry/exit/P&L)
- Per-strategy performance statistics
- Current strategy weights (updated nightly)
- Emergency halt / resume button

---

## Files

```
day_trading_bot/
├── main.py                          Main orchestrator + scheduler
├── config.py                        All configuration
├── requirements.txt
├── .env.example                     → copy to .env and fill in keys
├── trading/
│   ├── alpaca_client.py             Alpaca API wrapper (paper trading)
│   ├── screener.py                  Morning stock screener
│   ├── risk_manager.py              Position sizing + circuit breaker
│   └── strategies/
│       ├── base.py                  Base class + indicator helpers
│       ├── macd_rsi.py              MACD + RSI strategy
│       ├── vwap.py                  VWAP mean-reversion
│       ├── opening_range.py         Opening Range Breakout
│       └── news_sentiment.py        News-driven strategy
├── news/
│   ├── fetcher.py                   Finnhub + Alpha Vantage news pull
│   └── sentiment.py                 VADER sentiment analyzer
├── ml/
│   ├── performance_tracker.py       SQLite trade logger
│   └── strategy_optimizer.py        Nightly ML weight optimizer
├── dashboard/
│   └── app.py                       Flask web dashboard
└── data/
    ├── trades.db                    Auto-created SQLite database
    └── models/                      Auto-saved ML models
```

---

## Customisation

**Add a new strategy**
1. Create `trading/strategies/my_strategy.py` subclassing `BaseStrategy`
2. Implement `generate_signal()` returning a `Signal`
3. Add to `self.strategies` dict in `main.py`
4. Add an initial weight in `config.STRATEGY_WEIGHTS`

**Change the watchlist**
Edit `BASE_WATCHLIST` in `config.py` – the screener adds dynamic movers on top.

**Adjust risk per trade**
Set `MAX_POSITION_SIZE`, `STOP_LOSS_PCT`, `TAKE_PROFIT_PCT` in `.env`.

---

## Disclaimer

This software is for **educational and paper-trading purposes only**.
Past performance of any strategy does not guarantee future results.
Never risk money you cannot afford to lose.
