import os
from dotenv import load_dotenv

load_dotenv()

# ── Alpaca ──────────────────────────────────────────────────────────────────
ALPACA_API_KEY    = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_BASE_URL   = "https://paper-api.alpaca.markets"   # paper trading
ALPACA_DATA_URL   = "https://data.alpaca.markets"

# ── News APIs ────────────────────────────────────────────────────────────────
FINNHUB_API_KEY      = os.getenv("FINNHUB_API_KEY", "")
ALPHA_VANTAGE_KEY    = os.getenv("ALPHA_VANTAGE_KEY", "")

# ── Risk Management ──────────────────────────────────────────────────────────
MAX_POSITION_SIZE   = float(os.getenv("MAX_POSITION_SIZE", 500))
MIN_POSITION_VALUE  = float(os.getenv("MIN_POSITION_VALUE", 200))   # min $ per trade
STOP_LOSS_PCT       = float(os.getenv("STOP_LOSS_PCT", 0.015))   # tighter SL
TAKE_PROFIT_PCT     = float(os.getenv("TAKE_PROFIT_PCT", 0.03))  # realistic TP
MAX_OPEN_POSITIONS  = int(os.getenv("MAX_OPEN_POSITIONS", 3))    # fewer, better positions
MAX_DAILY_LOSS      = float(os.getenv("MAX_DAILY_LOSS", 200))

# ── Trade quality gates ───────────────────────────────────────────────────────
# Only trade during the predictable mid-session window (ET).
# 9:30-10:00 = chaotic gap fills.  15:00-16:00 = thin/manipulated close.
TRADE_WINDOW_START  = "10:00"
TRADE_WINDOW_END    = "15:00"

BUY_SCORE_THRESHOLD  = float(os.getenv("BUY_SCORE_THRESHOLD",  0.25))
MIN_STRATEGIES_BUY   = int(os.getenv("MIN_STRATEGIES_BUY",     2))     # at least 2 must agree
MIN_RVOL             = float(os.getenv("MIN_RVOL",              1.2))   # volume must confirm
MAX_RSI_BUY          = float(os.getenv("MAX_RSI_BUY",           68.0))  # don't buy overbought
ML_WIN_PROB_GATE     = float(os.getenv("ML_WIN_PROB_GATE",      0.35))  # was 0.25

# ── Commission simulation ─────────────────────────────────────────────────────
# Alpaca is commission-free, but real regulatory fees still apply:
#   SEC fee  : $0.0000278 × sell value  (charged on every sell)
#   FINRA TAF: $0.000145  × shares sold (capped at $7.27 per trade)
# COMMISSION_PER_SHARE adds an optional flat per-share fee on top (default 0).
# Set to 0.005 in .env to simulate a $0.005/share broker like older platforms.
COMMISSION_PER_SHARE = float(os.getenv("COMMISSION_PER_SHARE", 0.0))

# ── Screener universe ────────────────────────────────────────────────────────
# Baseline watchlist – screener adds/removes symbols dynamically
BASE_WATCHLIST = [
    "AAPL", "MSFT", "NVDA", "AMD", "TSLA",
    "META", "AMZN", "GOOGL", "SPY",  "QQQ",
    "SOFI", "PLTR", "RIVN", "HOOD",  "MARA",
]

MIN_PRICE        = 5.0      # ignore penny stocks
MAX_PRICE        = 2000.0
MIN_VOLUME       = 500_000  # minimum avg daily volume

# ── Strategy weights (auto-adjusted by ML) ───────────────────────────────────
STRATEGY_WEIGHTS = {
    "macd_rsi":           0.18,
    "vwap":               0.15,
    "opening_range":      0.15,
    "news_sentiment":     0.13,
    "bollinger_bands":    0.14,
    "momentum":           0.13,
    "social_sentiment":   0.12,
}

# ── Discovery agent ──────────────────────────────────────────────────────────
DISCOVERY_TOP_N        = 50    # size of the dynamic universe rebuilt each cycle
DISCOVERY_INTERVAL_MIN = 30    # how often to run discovery during market hours

# ── Scheduling ───────────────────────────────────────────────────────────────
MARKET_OPEN_ET  = "09:30"
MARKET_CLOSE_ET = "16:00"
PRE_MARKET_SCAN = "09:00"   # run screener + news before open
EOD_REVIEW      = "15:45"   # close all day-trade positions

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR  = os.path.join(os.path.dirname(__file__), "data")
DB_PATH   = os.path.join(DATA_DIR, "trades.db")
MODEL_DIR = os.path.join(DATA_DIR, "models")

os.makedirs(DATA_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Dashboard ────────────────────────────────────────────────────────────────
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", 5000))
