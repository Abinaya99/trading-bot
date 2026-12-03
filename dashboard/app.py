"""
Flask Web Dashboard
--------------------
Real-time monitoring UI for the trading bot.
Routes:
  GET  /                → main dashboard HTML
  GET  /api/status      → account + market status
  GET  /api/positions   → current open positions
  GET  /api/trades      → recent trade history
  GET  /api/performance → per-strategy stats
  GET  /api/daily-pnl   → daily P&L time-series
  GET  /api/weights     → current strategy weights
  GET  /api/watchlist   → live scan results (candidates + indicators)
  GET  /api/news        → aggregated news feed (yfinance + Finnhub)
  POST /api/halt        → emergency halt
  POST /api/resume      → resume after halt

News sources (all free, no extra keys needed):
  • yfinance  — Yahoo Finance company news (already installed, no key)
  • Finnhub   — market + company news (key already in .env)
"""
import logging
import os
import time as _time
from flask import Flask, jsonify, render_template_string, request

log = logging.getLogger(__name__)

# ── News helpers (module-level so cache survives across requests) ─────────────

_news_cache: dict = {"data": [], "ts": 0.0}
_NEWS_TTL = 300   # 5 minutes

# ── Trending research cache ───────────────────────────────────────────────────
_trending_cache: dict = {"data": [], "ts": 0.0}
_TRENDING_TTL = 1800  # 30 minutes

_BULL = {"surge","soar","beat","gain","rally","jump","rise","climb","record",
         "upgrade","strong","profit","growth","bullish","buy","breakout","high"}
_BEAR = {"drop","fall","miss","loss","crash","plunge","decline","cut","fear",
         "concern","risk","downgrade","weak","bearish","sell","low","warning"}

def _score(text: str) -> float:
    words = set(text.lower().split())
    p = len(words & _BULL)
    n = len(words & _BEAR)
    return round((p - n) / max(p + n, 1), 2) if (p + n) > 0 else 0.0

def _thumb(item: dict) -> str:
    try:
        return item["thumbnail"]["resolutions"][-1]["url"]
    except Exception:
        return ""

def _fetch_news(symbols: list[str]) -> list[dict]:
    articles: list[dict] = []

    # ── yfinance per-symbol news ──────────────────────────────────────────────
    try:
        import yfinance as yf
        for sym in symbols[:12]:
            try:
                for item in (yf.Ticker(sym).news or [])[:4]:
                    ts = item.get("providerPublishTime", 0)
                    if not ts or not item.get("title"):
                        continue
                    articles.append({
                        "symbol":    sym,
                        "title":     item["title"],
                        "publisher": item.get("publisher", "Yahoo Finance"),
                        "link":      item.get("link", "#"),
                        "timestamp": ts,
                        "thumbnail": _thumb(item),
                        "sentiment": _score(item["title"]),
                    })
            except Exception:
                pass
    except Exception as e:
        log.debug(f"yfinance news error: {e}")

    # ── Finnhub general market news ───────────────────────────────────────────
    fh_key = os.getenv("FINNHUB_API_KEY", "")
    if fh_key:
        try:
            import requests as _req
            resp = _req.get(
                "https://finnhub.io/api/v1/news",
                params={"category": "general", "token": fh_key},
                timeout=8,
            )
            if resp.status_code == 200:
                for item in resp.json()[:20]:
                    headline = item.get("headline") or item.get("title", "")
                    if not headline:
                        continue
                    # Map related symbols from Finnhub (best-effort)
                    sym = (item.get("related") or "MARKET").split(",")[0].strip() or "MARKET"
                    articles.append({
                        "symbol":    sym,
                        "title":     headline,
                        "publisher": item.get("source", "Finnhub"),
                        "link":      item.get("url", "#"),
                        "timestamp": item.get("datetime", 0),
                        "thumbnail": item.get("image", ""),
                        "sentiment": _score(headline),
                    })
        except Exception as e:
            log.debug(f"Finnhub news error: {e}")

    # Deduplicate by title prefix, sort newest first
    seen: set[str] = set()
    unique: list[dict] = []
    for a in sorted(articles, key=lambda x: x["timestamp"], reverse=True):
        key = a["title"][:60].lower()
        if key not in seen:
            seen.add(key)
            unique.append(a)

    return unique[:60]


_DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Abinaya's Trading Bot</title>
<link href="https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Nunito', 'Segoe UI', sans-serif; background: #0d1117; color: #ffffff; }
  .header { background: linear-gradient(135deg, #5c0040 0%, #a0136e 40%, #c2185b 70%, #7b0055 100%);
            padding: 18px 28px; border-bottom: 2px solid #ff69b4;
            display: flex; align-items: center; justify-content: space-between;
            box-shadow: 0 4px 24px rgba(255,105,180,0.35); position:relative; overflow:hidden; }
  .header h1 { font-family:'Nunito',sans-serif; font-size:1.5rem; font-weight:800;
               color:#fff; letter-spacing:.03em; }
  .badge { padding: 4px 12px; border-radius: 20px; font-size: 0.8rem; font-weight: 700; }
  .badge-open   { background: linear-gradient(90deg,#d81b8c,#ff69b4); color: #fff; box-shadow:0 1px 8px rgba(255,105,180,0.4); }
  .badge-closed { background: #7b2460; color: #cccccc; }
  .badge-halted { background: #da3633; color: #fff; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
          gap: 16px; padding: 24px; }
  .card { background: linear-gradient(135deg,#161b22,#21262d); border: 1px solid #7b2460; border-radius: 12px; padding: 18px;
          box-shadow: 0 2px 12px rgba(255,105,180,0.08); }
  .card h3 { font-family:'Nunito',sans-serif; font-size: 0.78rem; color: #cccccc; text-transform: uppercase;
             letter-spacing: 0.05em; margin-bottom: 8px; }
  .card .value { font-size: 1.6rem; font-weight: 700; }
  .green  { color: #3fb950; }
  .red    { color: #f85149; }
  .yellow { color: #ff85c2; }
  .section h2 { font-family:'Nunito',sans-serif; font-size: 1rem; font-weight:800;
                color: #ffffff; margin-bottom: 12px;
                text-transform: uppercase; letter-spacing: 0.06em; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th { color: #ff85c2; font-weight: 700; font-family:'Nunito',sans-serif; padding: 8px 10px; text-align: left;
       border-bottom: 1px solid #7b2460; white-space: nowrap; font-size:0.8rem; letter-spacing:.03em; }
  td { padding: 7px 10px; border-bottom: 1px solid #21262d; white-space: nowrap; }
  tr:hover td { background: #1c2128; }
  .chart-wrap { background: linear-gradient(135deg,#161b22,#21262d); border: 1px solid #7b2460; border-radius: 12px;
                padding: 16px; height: 260px; box-shadow: 0 2px 12px rgba(255,105,180,0.08); }
  .weights-bar { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }
  .weight-chip { background: linear-gradient(135deg,#d81b8c22,#ff69b422); border: 1px solid #d81b8c55; border-radius: 20px;
                 padding: 6px 16px; font-size: 0.85rem; color:#ffffff; font-weight:600; }
  .btn { padding: 8px 18px; border-radius: 6px; border: none; cursor: pointer;
         font-size: 0.9rem; font-weight: 600; }
  .btn-red  { background: #da3633; color: #fff; }
  .btn-pink { background: linear-gradient(135deg,#d81b8c,#ff69b4); color: #fff; margin-left: 8px;
              box-shadow: 0 2px 10px rgba(255,105,180,0.4); }
  .controls { display: flex; padding: 0 24px 16px; gap: 8px; }
  /* Score bar */
  .score-bar-wrap { width: 80px; background: #21262d; border-radius: 4px; height: 8px; display:inline-block; vertical-align:middle; border:1px solid #7b2460; }
  .score-bar      { height: 8px; border-radius: 4px; }
  .score-buy      { background: linear-gradient(90deg,#ff69b4,#d81b8c); }
  .score-neutral  { background: #7b2460; }
  /* Signal chips */
  .chip { display:inline-block; padding: 2px 6px; border-radius: 10px; font-size:0.72rem;
          font-weight:700; margin: 1px; }
  .chip-buy  { background:#3fb95033; color:#66d48a; border:1px solid #3fb95066; }
  .chip-sell { background:#f8514933; color:#f85149; border:1px solid #f8514966; }
  .chip-hold { background:#21262d66; color:#cccccc; border:1px solid #7b2460; }
  /* Row highlight */
  tr.row-candidate td:first-child { border-left: 3px solid #ff69b4; }
  tr.row-position  td:first-child { border-left: 3px solid #66d48a; }
  footer { text-align: center; color: #aaaaaa; font-size: 0.78rem; padding: 24px;
           font-family:'Nunito',sans-serif; letter-spacing:.03em; }
  /* ── Ticker tape ── */
  .ticker-outer { background:#0d1117; border-top:2px solid #d81b8c; border-bottom:1px solid #21262d;
                  padding:0; overflow:hidden; position:relative; height:34px; }
  .ticker-label { position:absolute; left:0; top:0; bottom:0; z-index:10;
                  background:#d81b8c; color:#fff; font-size:0.72rem; font-weight:700;
                  padding:0 12px; display:flex; align-items:center; gap:5px;
                  letter-spacing:.06em; white-space:nowrap; }
  .ticker-live-dot { width:6px; height:6px; border-radius:50%; background:#fff;
                     animation:blink 1.2s infinite; }
  @keyframes blink { 0%,100%{opacity:1} 50%{opacity:.3} }
  .ticker-track-wrap { margin-left:88px; overflow:hidden; height:34px; }
  .ticker-track { display:inline-flex; gap:0; white-space:nowrap;
                  animation:ticker 90s linear infinite; }
  .ticker-track:hover { animation-play-state:paused; }
  @keyframes ticker { 0%{transform:translateX(0)} 100%{transform:translateX(-50%)} }
  .ticker-item { display:inline-flex; align-items:center; gap:8px;
                 padding:0 28px; height:34px; font-size:0.8rem;
                 border-right:1px solid #21262d; cursor:pointer; }
  .ticker-item:hover { background:#161b22; }
  .ticker-sym { font-weight:700; font-size:0.75rem; }
  .ticker-sym.up   { color:#66d48a; }
  .ticker-sym.down { color:#f85149; }
  .ticker-sym.neut { color:#ff85c2; }
  .ticker-headline { color:#ffffff; max-width:340px; overflow:hidden;
                     text-overflow:ellipsis; white-space:nowrap; }
  .ticker-src { color:#aaaaaa; font-size:0.72rem; }
  /* ── News section ── */
  .news-controls { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:16px; }
  .news-search { background:#161b22; border:1px solid #7b2460; border-radius:6px;
                 color:#ffffff; padding:7px 13px; font-size:0.85rem; width:220px; }
  .news-search::placeholder { color:#aaaaaa; }
  .news-filter { background:#161b22; border:1px solid #7b2460; border-radius:6px;
                 color:#ffffff; padding:7px 10px; font-size:0.85rem; cursor:pointer; }
  .news-count  { color:#aaaaaa; font-size:0.82rem; margin-left:auto; }
  .news-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr));
               gap:16px; }
  .news-card { background:#161b22; border:1px solid #7b2460; border-radius:10px;
               overflow:hidden; display:flex; flex-direction:column;
               transition:border-color .15s, transform .15s; cursor:pointer; }
  .news-card:hover { border-color:#ff69b4; transform:translateY(-2px); box-shadow:0 6px 20px rgba(255,105,180,0.2); }
  .news-card.pos { border-left:3px solid #3fb950; }
  .news-card.neg { border-left:3px solid #f85149; }
  .news-card.neu { border-left:3px solid #7b2460; }
  .news-thumb { width:100%; height:160px; object-fit:cover; display:block; }
  .news-thumb-placeholder { width:100%; height:120px; background:linear-gradient(135deg,#161b22,#21262d);
                             display:flex; align-items:center; justify-content:center;
                             font-size:2rem; letter-spacing:.05em; color:#7b2460; }
  .news-body  { padding:14px 16px; flex:1; display:flex; flex-direction:column; gap:8px; }
  .news-tags  { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
  .news-sym-badge { font-size:0.7rem; font-weight:700; padding:2px 7px; border-radius:4px;
                    letter-spacing:.04em; }
  .news-sym-badge.pos { background:#3fb95022; color:#3fb950; border:1px solid #3fb95055; }
  .news-sym-badge.neg { background:#f8514922; color:#f85149; border:1px solid #f8514955; }
  .news-sym-badge.neu { background:#d81b8c22; color:#ff85c2; border:1px solid #d81b8c55; }
  .news-new-tag { font-size:0.68rem; padding:2px 7px; border-radius:4px;
                  background:#ff85c222; color:#ff85c2; border:1px solid #ff85c255; }
  .news-headline { font-size:0.92rem; font-weight:600; color:#ffffff; line-height:1.45;
                   display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical;
                   overflow:hidden; flex:1; }
  .news-meta  { display:flex; align-items:center; justify-content:space-between;
                margin-top:auto; padding-top:8px; border-top:1px solid #21262d; }
  .news-source { font-size:0.75rem; font-weight:600; }
  .news-time  { font-size:0.72rem; color:#aaaaaa; }
  .news-sent-bar { height:3px; border-radius:2px; margin-top:8px; }
  .news-sent-bar.pos { background:linear-gradient(90deg,#3fb950,transparent); }
  .news-sent-bar.neg { background:linear-gradient(90deg,#f85149,transparent); }
  .news-sent-bar.neu { background:#21262d; }
  .news-loading { grid-column:1/-1; text-align:center; color:#aaaaaa; padding:40px; font-size:0.9rem; }
  /* Watchlist controls */
  .wl-controls { display:flex; gap:10px; align-items:center; margin-bottom:12px; flex-wrap:wrap; }
  .wl-search { background:#161b22; border:1px solid #7b2460; border-radius:6px; color:#ffffff;
               padding:6px 12px; font-size:0.85rem; width:200px; }
  .wl-search::placeholder { color:#aaaaaa; }
  .wl-filter { background:#161b22; border:1px solid #7b2460; border-radius:6px; color:#ffffff;
               padding:6px 10px; font-size:0.85rem; cursor:pointer; }
  /* Sortable headers */
  th.sortable { cursor:pointer; user-select:none; }
  th.sortable:hover { color:#fff; }
  th.sort-asc::after  { content:' ▲'; font-size:0.7rem; color:#ffffff; }
  th.sort-desc::after { content:' ▼'; font-size:0.7rem; color:#ffffff; }
  /* Tooltips */
  [data-tip] { position:relative; }
  [data-tip]:hover::after {
    content: attr(data-tip);
    position:absolute; top:120%; left:50%; transform:translateX(-50%);
    background:linear-gradient(135deg,#161b22,#21262d); border:1px solid #d81b8c; border-radius:8px;
    color:#ffffff; font-size:0.78rem; font-weight:400; padding:10px 14px;
    white-space:normal; width:230px; z-index:99; line-height:1.45;
    text-transform:none; letter-spacing:0;
    box-shadow: 0 4px 20px rgba(216,27,140,0.3);
  }
  /* ── Market chart ── */
  .market-chart-wrap { background:linear-gradient(135deg,#161b22,#21262d);
    border:1px solid #7b2460; border-radius:12px; padding:20px;
    box-shadow:0 2px 12px rgba(255,105,180,0.08); position:relative; }
  .market-chart-header { display:flex; align-items:baseline; gap:16px; margin-bottom:16px; flex-wrap:wrap; }
  .market-chart-price { font-size:1.8rem; font-weight:800; }
  .market-chart-change { font-size:1rem; font-weight:700; }
  .market-chart-label { font-size:0.78rem; color:#aaaaaa; margin-left:auto; }
  .market-chart-stats { display:flex; gap:24px; flex-wrap:wrap; margin-top:12px; }
  .mcs { display:flex; flex-direction:column; }
  .mcs-label { font-size:0.7rem; color:#aaaaaa; text-transform:uppercase; letter-spacing:.05em; }
  .mcs-val   { font-size:0.95rem; font-weight:700; }
  /* ── Long-term holdings ── */
  .lt-badge { background:linear-gradient(135deg,#5c0040,#7b0055); color:#ff85c2;
    font-size:0.7rem; font-weight:700; padding:2px 8px; border-radius:20px;
    letter-spacing:.04em; border:1px solid #d81b8c; vertical-align:middle; }
  .lt-toggle { background:none; border:1px solid #7b2460; color:#cccccc;
    border-radius:6px; padding:3px 10px; font-size:0.75rem; cursor:pointer;
    transition:background .2s,color .2s; }
  .lt-toggle:hover { background:#d81b8c22; color:#ff85c2; border-color:#d81b8c; }
  /* ── Trending cards ── */
  .trending-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:14px; }
  .trend-card { background:linear-gradient(135deg,#161b22,#21262d); border:1px solid #7b2460;
    border-radius:12px; padding:16px; display:flex; flex-direction:column; gap:8px;
    transition:border-color .2s,box-shadow .2s,transform .15s; cursor:default; position:relative; }
  .trend-card:hover { border-color:#d81b8c; box-shadow:0 6px 28px rgba(216,27,140,0.25);
    transform:translateY(-2px); }
  .trend-header { display:flex; justify-content:space-between; align-items:center; }
  .trend-sym { font-size:1.15rem; font-weight:800; color:#ff85c2; }
  .trend-name { font-size:0.78rem; color:#aaaaaa; margin-top:2px; }
  .trend-chg { font-size:1rem; font-weight:700; }
  .trend-chg.pos { color:#ff69b4; }
  .trend-chg.neg { color:#f85149; }
  .trend-meta { display:flex; flex-wrap:wrap; gap:8px; font-size:0.75rem; }
  .trend-pill { background:#21262d; border:1px solid #7b2460; border-radius:20px;
    padding:2px 8px; color:#cccccc; }
  .trend-analyst { font-size:0.8rem; }
  .trend-analyst.buy { color:#ff69b4; } .trend-analyst.hold { color:#cccccc; }
  .trend-analyst.sell { color:#f85149; }
  .trend-headline { font-size:0.78rem; color:#aaaaaa; border-top:1px solid #21262d;
    padding-top:8px; line-height:1.4; }
  .trend-headline a { color:#ff85c2; text-decoration:none; }
  .trend-headline a:hover { text-decoration:underline; }
  .trend-upside { font-size:0.78rem; font-weight:600; }
  .trend-upside.pos { color:#ff69b4; } .trend-upside.neg { color:#f85149; }
  .trend-loading { color:#aaaaaa; padding:20px 0; text-align:center; }
  /* Hover detail panel */
  .trend-detail { max-height:0; overflow:hidden;
    transition:max-height .35s ease,opacity .25s ease,padding .25s ease;
    opacity:0; border-top:0px solid #21262d; }
  .trend-card:hover .trend-detail { max-height:600px; opacity:1;
    border-top:1px solid #2d2d3a; padding-top:10px; }
  .trend-detail-grid { display:grid; grid-template-columns:1fr 1fr; gap:4px 16px;
    font-size:0.76rem; margin-bottom:8px; }
  .td-row { display:flex; justify-content:space-between; }
  .td-label { color:#aaaaaa; }
  .td-val   { color:#ffffff; font-weight:600; }
  .trend-desc { font-size:0.73rem; color:#aaaaaa; line-height:1.5;
    border-top:1px solid #2d2d3a; padding-top:8px; margin-top:4px; }
  .trend-news-list { display:flex; flex-direction:column; gap:4px;
    border-top:1px solid #2d2d3a; padding-top:8px; margin-top:4px; }
  .trend-news-item { font-size:0.73rem; color:#aaaaaa; line-height:1.4; }
  .trend-news-item a { color:#ff85c2; text-decoration:none; }
  .trend-news-item a:hover { text-decoration:underline; }
  /* ── Manual trade panel ── */
  .trade-panel { background:linear-gradient(135deg,#161b22,#21262d);
                 border:1px solid #7b2460; border-radius:12px; padding:24px;
                 max-width:520px; box-shadow:0 4px 20px rgba(216,27,140,0.15); }
  .trade-row   { display:flex; gap:10px; align-items:flex-end; flex-wrap:wrap; margin-bottom:14px; }
  .trade-field { display:flex; flex-direction:column; gap:5px; }
  .trade-label { font-size:0.75rem; color:#aaaaaa; text-transform:uppercase; letter-spacing:.05em; }
  .trade-input { background:#0d1117; border:1px solid #7b2460; border-radius:6px;
                 color:#ffffff; padding:9px 13px; font-size:0.95rem; font-family:'Nunito',sans-serif;
                 width:120px; }
  .trade-input.wide { width:200px; }
  .trade-input:focus { outline:none; border-color:#ff69b4; box-shadow:0 0 0 2px rgba(255,105,180,0.2); }
  .trade-side-wrap { display:flex; gap:0; border-radius:6px; overflow:hidden; border:1px solid #7b2460; }
  .trade-side-btn  { padding:9px 22px; font-size:0.9rem; font-weight:700; border:none;
                     cursor:pointer; background:#0d1117; color:#aaaaaa; transition:.15s; }
  .trade-side-btn.active-buy  { background:#1a4a1a; color:#66d48a; }
  .trade-side-btn.active-sell { background:#4a1a1a; color:#f85149; }
  .trade-side-btn:hover { filter:brightness(1.2); }
  .quote-box { background:#0d1117; border:1px solid #7b2460; border-radius:8px;
               padding:10px 16px; margin-bottom:14px; display:none; }
  .quote-price { font-size:1.4rem; font-weight:700; }
  .quote-sym   { font-size:0.8rem; color:#aaaaaa; margin-left:6px; }
  .btn-execute { background:linear-gradient(135deg,#d81b8c,#ff69b4); color:#fff;
                 border:none; border-radius:8px; padding:11px 32px; font-size:1rem;
                 font-weight:700; cursor:pointer; font-family:'Nunito',sans-serif;
                 box-shadow:0 3px 12px rgba(255,105,180,0.4);
                 transition:transform .1s, box-shadow .1s; }
  .btn-execute:hover  { transform:translateY(-1px); box-shadow:0 5px 18px rgba(255,105,180,0.5); }
  .btn-execute:active { transform:translateY(0); }
  .btn-execute.sell-mode { background:linear-gradient(135deg,#c0392b,#e74c3c); }
  .trade-result { border-radius:8px; padding:12px 16px; margin-top:14px;
                  font-size:0.9rem; font-weight:600; display:none; }
  .trade-result.ok  { background:#1a4a1a; color:#66d48a; border:1px solid #3fb95055; }
  .trade-result.err { background:#4a1a1a; color:#f85149; border:1px solid #f8514955; }
  .sl-tp-row { display:flex; gap:10px; }
  /* ── Scrollbar ── */
  ::-webkit-scrollbar { width:8px; }
  ::-webkit-scrollbar-track { background:#0d1117; }
  ::-webkit-scrollbar-thumb { background:linear-gradient(#d81b8c,#ff69b4); border-radius:4px; }
  ::-webkit-scrollbar-thumb:hover { background:#ff69b4; }
  /* ── Section divider glow ── */
  .section { padding: 0 24px 28px; position:relative; }
  .section::before { content:''; display:block; height:1px;
    background:linear-gradient(90deg,transparent,#d81b8c44,transparent);
    margin-bottom:20px; }
  /* ── Input focus ── */
  input:focus, select:focus { outline:none; border-color:#ff69b4 !important;
    box-shadow:0 0 0 2px rgba(255,105,180,0.2); }
</style>
</head>
<body>
<div class="header">
  <h1>Abinaya's Trading Bot</h1>
  <span id="market-badge" class="badge">Loading…</span>
</div>

<div class="grid" id="summary-cards">
  <div class="card"><h3>💰 Portfolio Value</h3><div class="value" id="portfolio-val">—</div></div>
  <div class="card"><h3>💳 Buying Power</h3><div class="value" id="buying-power">—</div></div>
  <div class="card"><h3>💹 Today's P&L</h3><div class="value" id="today-pnl">—</div></div>
  <div class="card"><h3>💼 Open Positions</h3><div class="value" id="open-pos">—</div></div>
  <div class="card"><h3>📈 Day Trades</h3><div class="value" id="day-trades">—</div></div>
  <div class="card"><h3>🌡️ Market Sentiment</h3><div class="value" id="mkt-sentiment">—</div></div>
</div>

<div class="controls">
  <button class="btn btn-red"  onclick="haltBot()">⛔ Halt Trading</button>
  <button class="btn btn-pink" onclick="resumeBot()">▶️ Resume</button>
</div>

<div class="ticker-outer">
  <div class="ticker-label"><span class="ticker-live-dot"></span>LIVE</div>
  <div class="ticker-track-wrap">
    <div class="ticker-track" id="ticker-track">
      <span class="ticker-item" style="color:#aaaaaa">Loading headlines…</span>
    </div>
  </div>
</div>

<div class="section">
  <h2>🔍 Watchlist — Live Scan Results <span id="watchlist-count" style="color:#aaaaaa;font-size:0.8rem;margin-left:8px;text-transform:none;font-weight:400"></span></h2>
  <div class="wl-controls">
    <input id="wl-search" class="wl-search" placeholder="Filter symbol or name…" oninput="renderWatchlist()" />
    <select id="wl-signal-filter" class="wl-filter" onchange="renderWatchlist()">
      <option value="">All signals</option>
      <option value="buy">Has BUY signal</option>
      <option value="sell">Has SELL signal</option>
      <option value="position">In position</option>
    </select>
    <span style="color:#cccccc;font-size:0.8rem">⚡ Near threshold &nbsp;|&nbsp; 💚 In position &nbsp;|&nbsp; Score bar = buy strength (threshold 0.25)</span>
  </div>
  <table id="watchlist-table">
    <thead>
      <tr>
        <th class="sortable" data-col="symbol" data-tip="Ticker symbol. Click to sort.">Symbol</th>
        <th>Name</th>
        <th class="sortable" data-col="price" data-tip="Last traded price from yfinance.">Price</th>
        <th class="sortable" data-col="rsi" data-tip="Relative Strength Index (14-period). Below 35 = oversold (good to buy). Above 70 = overbought (risky to buy). Neutral zone is 35–70.">RSI</th>
        <th class="sortable" data-col="bb_pct" data-tip="Bollinger Band % — where the price sits between the lower (0) and upper (1) band. Above 1.0 means price broke above the upper band (extended). Below 0 means below lower band (oversold).">BB%</th>
        <th class="sortable" data-col="momentum_5d" data-tip="5-day price momentum: how much the stock moved over the last 5 days. Positive = uptrend. Used to identify stocks with strong recent price movement.">Mom 5d</th>
        <th class="sortable" data-col="volume_ratio" data-tip="Today's volume relative to the 20-day average. 1.5× means 50% more shares traded than usual — suggests strong interest or a news catalyst.">Vol×</th>
        <th class="sortable" data-col="sentiment" data-tip="News sentiment score from Finnhub headlines, analyzed with AI. +1.0 = very positive news. -1.0 = very negative. Number in brackets = recent headline count.">Sentiment</th>
        <th class="sortable" data-col="composite_buy" data-tip="Composite buy score: sum of weights from all strategies that voted BUY. Needs to reach 0.25 to trigger a trade. Green bar = threshold reached.">Buy Score</th>
        <th data-tip="How each strategy voted: BUY (green), SELL (red), or HOLD (grey). MACD=momentum crossover, VWAP=fair-value deviation, ORB=opening range breakout, News=sentiment, BB=Bollinger Bands, Mom=trend strength.">Signals</th>
        <th data-tip="Why this symbol was or wasn't traded this cycle: which gate blocked it (trade window, strategy consensus, RVOL, RSI, SPY trend, momentum), an ML/risk-manager block, or the actual buy/sell outcome.">Reason</th>
        <th>Updated</th>
      </tr>
    </thead>
    <tbody id="watchlist-tbody">
      <tr><td colspan="12" style="color:#aaaaaa">Waiting for first scan…</td></tr>
    </tbody>
  </table>
</div>

<div class="section">
  <h2>📊 Daily P&L (last 30 days)</h2>
  <div class="chart-wrap"><canvas id="pnlChart"></canvas></div>
</div>

<div class="section">
  <h2>📊 Portfolio vs Market (30-day % Return)</h2>
  <div class="chart-wrap" style="height:280px"><canvas id="vsChart"></canvas></div>
  <div style="display:flex;gap:20px;margin-top:10px;font-size:0.78rem;color:#aaaaaa;padding:0 4px">
    <span style="color:#ff69b4;font-weight:700">▬</span> My Portfolio (realized P&amp;L)
    <span style="color:#aaaaaa;font-weight:700">▬</span> SPY S&amp;P 500
    <span id="vs-outperf" style="margin-left:auto;font-weight:700"></span>
  </div>
</div>

<div class="section">
  <h2>📈 SPY Market Performance (Hourly)</h2>
  <div class="market-chart-wrap">
    <div class="market-chart-header">
      <span class="market-chart-price" id="mkt-price">—</span>
      <span class="market-chart-change" id="mkt-change">—</span>
      <span class="market-chart-label">SPY · Hourly · Last 2 sessions</span>
    </div>
    <div style="height:240px"><canvas id="marketChart"></canvas></div>
    <div class="market-chart-stats" id="mkt-stats"></div>
  </div>
</div>

<div class="section">
  <h2>💰 Open Positions <span style="font-size:0.75rem;color:#aaaaaa;font-weight:400">(day trades)</span></h2>
  <table>
    <thead><tr><th>Symbol</th><th>Qty</th><th>Avg Entry</th><th>Market Value</th><th>Unrealized P&L</th><th>%</th><th>Action</th></tr></thead>
    <tbody id="positions-tbody"><tr><td colspan="7" style="color:#aaaaaa">Loading…</td></tr></tbody>
  </table>
</div>

<div class="section" id="lt-section">
  <h2>💎 Long-term Holdings
    <span style="font-size:0.75rem;color:#ff85c2;font-weight:400;margin-left:8px">Never auto-closed · No bracket SL/TP</span>
  </h2>
  <table>
    <thead><tr><th>Symbol</th><th>Name</th><th>Qty</th><th>Avg Entry</th><th>Current</th><th>Unrealized P&L</th><th>%</th><th>Since</th><th>Action</th></tr></thead>
    <tbody id="lt-tbody"><tr><td colspan="9" style="color:#aaaaaa">No long-term holds yet</td></tr></tbody>
  </table>
</div>

<div class="section">
  <h2>📋 Recent Trades</h2>
  <table>
    <thead><tr><th>Symbol</th><th>Name</th><th>Strategy</th><th>Entry</th><th>Exit</th><th>P&L</th><th>%</th><th>Time</th></tr></thead>
    <tbody id="trades-tbody"><tr><td colspan="8" style="color:#aaaaaa">Loading…</td></tr></tbody>
  </table>
</div>

<div class="section">
  <h2>📉 Strategy Performance (last 30 days)</h2>
  <table>
    <thead><tr><th>Strategy</th><th>Trades</th><th>Win Rate</th><th>Avg P&L</th><th>Total P&L</th><th>Weight</th></tr></thead>
    <tbody id="perf-tbody"><tr><td colspan="6" style="color:#aaaaaa">Loading…</td></tr></tbody>
  </table>
</div>

<div class="section">
  <h2>⚖️ Strategy Weights</h2>
  <div class="weights-bar" id="weights-bar">Loading…</div>
</div>

<div class="section" id="trending-section">
  <h2>🔥 Trending on Yahoo Finance
    <span style="font-size:0.75rem;color:#ff85c2;font-weight:400;margin-left:8px">Live research</span>
    <span id="trending-updated" style="font-size:0.72rem;color:#aaaaaa;font-weight:400;margin-left:12px"></span>
  </h2>
  <div class="trending-grid" id="trending-grid">
    <div class="trend-loading">Fetching trending stocks…</div>
  </div>
</div>

<div class="section" id="news-section">
  <h2>📰 Market &amp; Stock News
    <span style="font-size:0.75rem;color:#ff85c2;font-weight:400;margin-left:8px">🔴 Live feed</span>
    <span id="news-updated" style="font-size:0.72rem;color:#aaaaaa;font-weight:400;margin-left:12px"></span>
  </h2>
  <div class="news-controls">
    <input id="news-search" class="news-search" placeholder="Search headlines…" oninput="renderNews()" />
    <select id="news-sym-filter" class="news-filter" onchange="renderNews()">
      <option value="">All symbols</option>
    </select>
    <select id="news-sent-filter" class="news-filter" onchange="renderNews()">
      <option value="">All sentiment</option>
      <option value="pos">Positive only</option>
      <option value="neg">Negative only</option>
    </select>
    <span class="news-count" id="news-count"></span>
  </div>
  <div class="news-grid" id="news-grid">
    <div class="news-loading">Fetching latest news…</div>
  </div>
</div>

<div class="section" id="manual-trade-section">
  <h2>💸 Manual Trade</h2>
  <div class="trade-panel">

    <!-- Symbol + quote -->
    <div class="trade-row">
      <div class="trade-field">
        <span class="trade-label">Symbol</span>
        <input id="mt-symbol" class="trade-input wide" placeholder="e.g. AAPL"
               oninput="this.value=this.value.toUpperCase()"
               onkeydown="if(event.key==='Enter') getManualQuote()" />
      </div>
      <button class="btn btn-pink" style="margin-left:0;height:40px;align-self:flex-end"
              onclick="getManualQuote()">Get Quote</button>
    </div>

    <!-- Live quote display -->
    <div class="quote-box" id="mt-quote-box">
      <span class="quote-price" id="mt-price">—</span>
      <span class="quote-sym"  id="mt-sym-label"></span>
    </div>

    <!-- Buy / Sell toggle -->
    <div class="trade-row">
      <div class="trade-field">
        <span class="trade-label">Side</span>
        <div class="trade-side-wrap">
          <button class="trade-side-btn active-buy" id="btn-buy"
                  onclick="setSide('buy')">BUY</button>
          <button class="trade-side-btn" id="btn-sell"
                  onclick="setSide('sell')">SELL</button>
        </div>
      </div>
    </div>

    <!-- Quantity / dollars -->
    <div class="trade-row" id="mt-qty-row">
      <div class="trade-field">
        <span class="trade-label">Shares</span>
        <input id="mt-qty" class="trade-input" type="number" min="1" placeholder="e.g. 10"
               oninput="mtCalcDollars()" />
      </div>
      <div style="align-self:flex-end;color:#aaaaaa;padding-bottom:10px">or</div>
      <div class="trade-field">
        <span class="trade-label">Dollar Amount ($)</span>
        <input id="mt-dollars" class="trade-input" type="number" min="1" placeholder="e.g. 500"
               oninput="mtCalcShares()" />
      </div>
    </div>

    <!-- Stop loss / take profit (buy only) -->
    <div class="trade-row" id="mt-sl-tp-row">
      <div class="trade-field">
        <span class="trade-label">Stop Loss %</span>
        <input id="mt-sl" class="trade-input" type="number" step="0.1" value="1.5" min="0.1" max="10" />
      </div>
      <div class="trade-field">
        <span class="trade-label">Take Profit %</span>
        <input id="mt-tp" class="trade-input" type="number" step="0.1" value="3.0" min="0.1" max="20" />
      </div>
    </div>

    <!-- Long-term toggle -->
    <div class="trade-row" style="align-items:center;gap:10px;margin-bottom:14px">
      <label style="display:flex;align-items:center;gap:8px;cursor:pointer;user-select:none">
        <input type="checkbox" id="mt-longterm" onchange="updatePreview()"
               style="width:16px;height:16px;accent-color:#d81b8c" />
        <span style="font-size:0.9rem;color:#ff85c2;font-weight:600">💎 Long-term Hold</span>
      </label>
      <span style="font-size:0.75rem;color:#aaaaaa">No stop-loss · Never auto-closed at EOD</span>
    </div>

    <!-- Order preview -->
    <div id="mt-preview" style="color:#aaaaaa;font-size:0.85rem;margin-bottom:14px"></div>

    <!-- Execute -->
    <button class="btn-execute" id="mt-execute-btn" onclick="executeManualTrade()">
      ✅ Execute Buy
    </button>

    <!-- Result -->
    <div class="trade-result" id="mt-result"></div>
  </div>
</div>

<footer>Auto-refreshes every 10 seconds &mdash; Paper Trading Mode &mdash; News updates every 5 min</footer>

<script>
let pnlChart    = null;
let marketChart = null;
const BUY_THRESHOLD = 0.25;

const COMPANY_NAMES = {
  AAPL:'Apple',MSFT:'Microsoft',NVDA:'Nvidia',AMD:'AMD',TSLA:'Tesla',
  META:'Meta',AMZN:'Amazon',GOOGL:'Alphabet',NFLX:'Netflix',INTC:'Intel',
  QCOM:'Qualcomm',MU:'Micron',AVGO:'Broadcom',ORCL:'Oracle',CRM:'Salesforce',
  SHOP:'Shopify',SQ:'Block',PYPL:'PayPal',SNAP:'Snap',UBER:'Uber',
  LYFT:'Lyft',ABNB:'Airbnb',COIN:'Coinbase',HOOD:'Robinhood',PLTR:'Palantir',
  SOFI:'SoFi',NIO:'NIO',RIVN:'Rivian',F:'Ford',GM:'GM',GE:'GE Aero',
  BA:'Boeing',DAL:'Delta',AAL:'Amer Airlines',UAL:'United Airlines',
  XOM:'ExxonMobil',CVX:'Chevron',OXY:'Occidental',JPM:'JPMorgan',
  BAC:'Bank of Amer',GS:'Goldman',MS:'Morgan Stanley',WFC:'Wells Fargo',
  C:'Citigroup',V:'Visa',MA:'Mastercard',AMGN:'Amgen',PFE:'Pfizer',
  SPY:'S&P 500 ETF',QQQ:'Nasdaq ETF',IWM:'Russell 2000',
  ZS:'Zscaler',CLSK:'CleanSpark',SNOW:'Snowflake',FSLR:'First Solar',
  OKTA:'Okta',SOXL:'Semi 3× Bull',TQQQ:'Nasdaq 3× Bull',ENPH:'Enphase',
  HUT:'Hut 8',RIOT:'Riot Platforms',LLY:'Eli Lilly',MARA:'Marathon Digital',
};

function companyName(symbol) {
  return COMPANY_NAMES[symbol] || '';
}

async function fetchJSON(url) {
  const r = await fetch(url);
  return r.json();
}

function fmt(val, decimals=2) {
  if (val == null) return '—';
  const n = parseFloat(val);
  return isNaN(n) ? '—' : n.toFixed(decimals);
}

function colorClass(val) {
  return parseFloat(val) >= 0 ? 'green' : 'red';
}

function scoreBar(score) {
  const pct = Math.min(100, (score / BUY_THRESHOLD) * 100);
  const cls = score >= BUY_THRESHOLD ? 'score-buy' : 'score-neutral';
  return `<div class="score-bar-wrap"><div class="score-bar ${cls}" style="width:${pct}%"></div></div>
          <span style="margin-left:6px;font-size:0.8rem">${score.toFixed(3)}</span>`;
}

function signalChips(signals) {
  if (!signals) return '—';
  return Object.entries(signals).map(([name, action]) => {
    const shortName = name.replace('_', ' ').replace('bollinger bands','bb').replace('opening range','orb').replace('news sentiment','news').replace('macd rsi','macd');
    const cls = action === 'buy' ? 'chip-buy' : action === 'sell' ? 'chip-sell' : 'chip-hold';
    return `<span class="chip ${cls}">${shortName}</span>`;
  }).join('');
}

async function loadStatus() {
  const d = await fetchJSON('/api/status');
  document.getElementById('portfolio-val').textContent = '$' + fmt(d.portfolio_value);
  document.getElementById('buying-power').textContent  = '$' + fmt(d.buying_power);
  document.getElementById('open-pos').textContent      = d.open_positions ?? '0';
  document.getElementById('day-trades').textContent    = d.daytrade_count  ?? '0';

  const badge = document.getElementById('market-badge');
  if (d.halted) {
    badge.textContent = 'HALTED'; badge.className = 'badge badge-halted';
  } else if (d.market_open) {
    badge.textContent = 'MARKET OPEN'; badge.className = 'badge badge-open';
  } else {
    badge.textContent = 'MARKET CLOSED'; badge.className = 'badge badge-closed';
  }

  const pnlEl = document.getElementById('today-pnl');
  pnlEl.textContent = '$' + fmt(d.today_pnl);
  pnlEl.className   = 'value ' + colorClass(d.today_pnl);

  const sentEl = document.getElementById('mkt-sentiment');
  const score  = parseFloat(d.market_sentiment || 0);
  sentEl.textContent = score.toFixed(3);
  sentEl.className   = 'value ' + (score >= 0 ? 'green' : 'red');
}

let _watchlistData = {};
let _wlSortCol = 'composite_buy';
let _wlSortDir = -1; // -1 = desc, 1 = asc

function renderWatchlist() {
  const tbody  = document.getElementById('watchlist-tbody');
  const search = document.getElementById('wl-search').value.toLowerCase();
  const sigFilter = document.getElementById('wl-signal-filter').value;

  let items = Object.entries(_watchlistData);

  // Filter
  if (search) {
    items = items.filter(([sym, d]) =>
      sym.toLowerCase().includes(search) ||
      (companyName(sym) || '').toLowerCase().includes(search));
  }
  if (sigFilter === 'buy')      items = items.filter(([,d]) => d.composite_buy > 0);
  if (sigFilter === 'sell')     items = items.filter(([,d]) => d.composite_sell > 0);
  if (sigFilter === 'position') items = items.filter(([,d]) => d.in_position);

  // Sort
  items.sort((a, b) => {
    const col = _wlSortCol;
    const av = col === 'symbol' ? a[0] : (a[1][col] ?? 0);
    const bv = col === 'symbol' ? b[0] : (b[1][col] ?? 0);
    return _wlSortDir * (av < bv ? -1 : av > bv ? 1 : 0);
  });

  document.getElementById('watchlist-count').textContent =
    `${Object.keys(_watchlistData).length} symbols  •  ` +
    `${Object.values(_watchlistData).filter(v => v.in_position).length} in position  •  ` +
    `${Object.values(_watchlistData).filter(v => v.composite_buy >= BUY_THRESHOLD * 0.7).length} near threshold` +
    (items.length < Object.keys(_watchlistData).length ? `  •  showing ${items.length}` : '');

  if (!items.length) {
    tbody.innerHTML = '<tr><td colspan="12" style="color:#aaaaaa">No matches</td></tr>';
    return;
  }

  tbody.innerHTML = items.map(([symbol, d]) => {
    const rowCls = d.in_position
      ? 'row-position'
      : d.composite_buy >= BUY_THRESHOLD * 0.7 ? 'row-candidate' : '';
    const momCls  = d.momentum_5d >= 0 ? 'green' : 'red';
    const rsiCls  = d.rsi < 35 ? 'green' : d.rsi > 65 ? 'red' : '';
    const sentCls = d.sentiment > 0.1 ? 'green' : d.sentiment < -0.1 ? 'red' : '';
    const posTag  = d.in_position ? ' <span style="color:#66d48a;font-size:0.75rem">●</span>' : '';
    const reasonCls = /^BOUGHT/.test(d.reason || '') ? 'green'
      : /GATE|blocked|risk manager|earnings|insufficient/i.test(d.reason || '') ? '' : '';
    return `<tr class="${rowCls}">
      <td><strong>${symbol}</strong>${posTag}</td>
      <td style="color:#cccccc;font-size:0.8rem">${companyName(symbol)}</td>
      <td>$${fmt(d.price)}</td>
      <td class="${rsiCls}">${fmt(d.rsi, 1)}</td>
      <td>${fmt(d.bb_pct, 2)}</td>
      <td class="${momCls}">${d.momentum_5d >= 0 ? '+' : ''}${fmt(d.momentum_5d, 2)}%</td>
      <td>${fmt(d.volume_ratio, 2)}×</td>
      <td class="${sentCls}">${d.sentiment >= 0 ? '+' : ''}${fmt(d.sentiment, 3)} (${d.headlines})</td>
      <td>${scoreBar(d.composite_buy)}</td>
      <td>${signalChips(d.signals)}</td>
      <td class="${reasonCls}" style="font-size:0.78rem;max-width:220px">${d.reason || '—'}</td>
      <td style="color:#aaaaaa;font-size:0.8rem">${d.updated || '—'}</td>
    </tr>`;
  }).join('');

  // Update sort indicators on headers
  document.querySelectorAll('#watchlist-table th.sortable').forEach(th => {
    th.classList.remove('sort-asc', 'sort-desc');
    if (th.dataset.col === _wlSortCol) {
      th.classList.add(_wlSortDir === 1 ? 'sort-asc' : 'sort-desc');
    }
  });
}

// Attach sort click handlers once DOM is ready
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('#watchlist-table th.sortable').forEach(th => {
    th.addEventListener('click', () => {
      if (_wlSortCol === th.dataset.col) {
        _wlSortDir *= -1;
      } else {
        _wlSortCol = th.dataset.col;
        _wlSortDir = th.dataset.col === 'symbol' ? 1 : -1;
      }
      renderWatchlist();
    });
  });
});

async function loadWatchlist() {
  _watchlistData = await fetchJSON('/api/watchlist');
  renderWatchlist();
}

async function loadPositions() {
  const [positions, ltTrades] = await Promise.all([
    fetchJSON('/api/positions'),
    fetchJSON('/api/long-term'),
  ]);
  const ltSyms = new Set((ltTrades||[]).map(t => t.symbol));
  const dayPos = positions.filter(p => !ltSyms.has(p.symbol));
  const tbody = document.getElementById('positions-tbody');
  if (!dayPos.length) {
    tbody.innerHTML = '<tr><td colspan="7" style="color:#aaaaaa">No open day-trade positions</td></tr>';
  } else {
    tbody.innerHTML = dayPos.map(p => `
      <tr>
        <td><strong>${p.symbol}</strong></td>
        <td>${fmt(p.qty, 0)}</td>
        <td>$${fmt(p.avg_entry)}</td>
        <td>$${fmt(p.market_value)}</td>
        <td class="${colorClass(p.unrealized_pl)}">$${fmt(p.unrealized_pl)}</td>
        <td class="${colorClass(p.unrealized_plpc)}">${(parseFloat(p.unrealized_plpc||0)*100).toFixed(2)}%</td>
        <td><button class="lt-toggle" onclick="markLongTerm('${p.symbol}',true)">💎 Hold</button></td>
      </tr>`).join('');
  }
  renderLongTerm(ltTrades || []);
}

function renderLongTerm(trades) {
  const tbody = document.getElementById('lt-tbody');
  if (!trades.length) {
    tbody.innerHTML = '<tr><td colspan="9" style="color:#aaaaaa">No long-term holds yet — use the Manual Trade panel with 💎 Long-term Hold checked, or click Hold on an open position above.</td></tr>';
    return;
  }
  tbody.innerHTML = trades.map(t => {
    const pnlCls = colorClass(t.unrealized_pnl);
    const pct    = t.unrealized_pct != null ? (t.unrealized_pct >= 0 ? '+' : '') + t.unrealized_pct.toFixed(2) + '%' : '—';
    const since  = (t.entry_time || '').slice(0, 10);
    return `<tr>
      <td><strong>${t.symbol}</strong> <span class="lt-badge">HOLD</span></td>
      <td style="color:#aaaaaa;font-size:0.82rem">${COMPANY_NAMES[t.symbol] || '—'}</td>
      <td>${t.qty}</td>
      <td>$${fmt(t.entry_price)}</td>
      <td>${t.current_price ? '$'+fmt(t.current_price) : '—'}</td>
      <td class="${pnlCls}">${t.unrealized_pnl != null ? '$'+fmt(t.unrealized_pnl) : '—'}</td>
      <td class="${pnlCls}">${pct}</td>
      <td style="color:#aaaaaa;font-size:0.8rem">${since}</td>
      <td><button class="lt-toggle" onclick="markLongTerm('${t.symbol}',false)" style="color:#f85149;border-color:#f85149">↩ Day</button></td>
    </tr>`;
  }).join('');
}

async function markLongTerm(symbol, flag) {
  const resp = await fetch('/api/long-term/mark', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({symbol, flag}),
  });
  const d = await resp.json();
  if (d.error) { alert('Error: ' + d.error); return; }
  loadPositions();  // refresh both sections
}

async function loadTrades() {
  const trades = await fetchJSON('/api/trades');
  const tbody  = document.getElementById('trades-tbody');
  if (!trades.length) {
    tbody.innerHTML = '<tr><td colspan="8" style="color:#aaaaaa">No trades yet</td></tr>';
    return;
  }
  tbody.innerHTML = trades.slice(0,20).map(t => `
    <tr>
      <td><strong>${t.symbol}</strong></td>
      <td style="color:#aaaaaa;font-size:0.82rem">${COMPANY_NAMES[t.symbol] || '—'}</td>
      <td>${t.strategy}</td>
      <td>$${fmt(t.entry_price)}</td>
      <td>${t.exit_price ? '$'+fmt(t.exit_price) : '<span style="color:#aaaaaa">open</span>'}</td>
      <td class="${colorClass(t.pnl)}">${t.pnl!=null ? '$'+fmt(t.pnl) : '—'}</td>
      <td class="${colorClass(t.pnl_pct)}">${t.pnl_pct!=null ? (t.pnl_pct*100).toFixed(2)+'%' : '—'}</td>
      <td style="color:#aaaaaa;font-size:0.8rem">${(t.entry_time||'').slice(11,19)}</td>
    </tr>`).join('');
}

async function loadPerformance() {
  const [perf, weights] = await Promise.all([
    fetchJSON('/api/performance'),
    fetchJSON('/api/weights'),
  ]);
  const tbody = document.getElementById('perf-tbody');
  tbody.innerHTML = perf.map(p => `
    <tr>
      <td>${p.strategy}</td>
      <td>${p.trades}</td>
      <td>${p.win_rate!=null ? (p.win_rate*100).toFixed(1)+'%' : '—'}</td>
      <td class="${colorClass(p.avg_pnl)}">$${fmt(p.avg_pnl)}</td>
      <td class="${colorClass(p.total_pnl)}">$${fmt(p.total_pnl)}</td>
      <td>${((weights[p.strategy]||0)*100).toFixed(1)}%</td>
    </tr>`).join('') || '<tr><td colspan="6" style="color:#aaaaaa">No completed trades yet</td></tr>';

  const bar = document.getElementById('weights-bar');
  bar.innerHTML = Object.entries(weights)
    .sort((a,b) => b[1]-a[1])
    .map(([k,v]) => `<div class="weight-chip">${k}: ${(v*100).toFixed(1)}%</div>`)
    .join('');
}

async function loadPnLChart() {
  const data = await fetchJSON('/api/daily-pnl');
  const labels = data.map(d => d.date);
  const values = data.map(d => d.pnl);
  if (pnlChart) pnlChart.destroy();
  const ctx = document.getElementById('pnlChart').getContext('2d');
  pnlChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Daily P&L',
        data: values,
        backgroundColor: values.map(v => v >= 0 ? '#ff69b455' : '#f8514955'),
        borderColor:     values.map(v => v >= 0 ? '#ff69b4'   : '#f85149'),
        borderWidth: 1,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#cccccc' }, grid: { color: '#21262d' } },
        y: { ticks: { color: '#cccccc' }, grid: { color: '#21262d' } },
      },
    },
  });
}

let vsChart = null;

async function loadVsChart() {
  const data = await fetchJSON('/api/portfolio-vs-market');
  if (!data || !data.length) return;

  const labels   = data.map(d => d.date.slice(5));   // MM-DD
  const portPct  = data.map(d => d.portfolio_pct);
  const spyPct   = data.map(d => d.spy_pct);

  // Outperformance label
  const lastPort = portPct[portPct.length - 1];
  const lastSpy  = spyPct[spyPct.length - 1];
  const diff     = lastPort - (lastSpy || 0);
  const outEl    = document.getElementById('vs-outperf');
  if (outEl) {
    outEl.textContent = diff >= 0
      ? `Outperforming SPY by ${diff.toFixed(2)}%`
      : `Underperforming SPY by ${Math.abs(diff).toFixed(2)}%`;
    outEl.style.color = diff >= 0 ? '#ff69b4' : '#f85149';
  }

  if (vsChart) vsChart.destroy();
  const ctx = document.getElementById('vsChart').getContext('2d');

  // Gradient fill for portfolio line
  const grad = ctx.createLinearGradient(0, 0, 0, 260);
  grad.addColorStop(0, 'rgba(255,105,180,0.25)');
  grad.addColorStop(1, 'rgba(255,105,180,0)');

  vsChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'My Portfolio',
          data: portPct,
          borderColor: '#ff69b4',
          backgroundColor: grad,
          borderWidth: 2.5,
          pointRadius: 2,
          pointHoverRadius: 5,
          fill: true,
          tension: 0.3,
        },
        {
          label: 'SPY',
          data: spyPct,
          borderColor: '#888888',
          backgroundColor: 'transparent',
          borderWidth: 1.5,
          borderDash: [5, 4],
          pointRadius: 0,
          pointHoverRadius: 4,
          fill: false,
          tension: 0.3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y >= 0 ? '+' : ''}${ctx.parsed.y.toFixed(2)}%`,
          },
        },
      },
      scales: {
        x: { ticks: { color: '#aaaaaa', maxRotation: 45, font: { size: 10 } }, grid: { color: '#21262d' } },
        y: {
          ticks: { color: '#cccccc', callback: v => (v >= 0 ? '+' : '') + v.toFixed(1) + '%' },
          grid: { color: '#21262d' },
        },
      },
    },
  });
}

async function haltBot()   { await fetch('/api/halt',   { method: 'POST' }); loadStatus(); }
async function resumeBot() { await fetch('/api/resume', { method: 'POST' }); loadStatus(); }

// ── Market chart (SPY hourly) ─────────────────────────────────────────────────

async function loadMarketChart() {
  const bars = await fetchJSON('/api/market-chart');
  if (!bars || !bars.length) return;

  const last  = bars[bars.length - 1];
  const first = bars[0];
  const pct   = last.pct;
  const up    = pct >= 0;

  document.getElementById('mkt-price').textContent  = '$' + last.close.toFixed(2);
  document.getElementById('mkt-price').style.color  = up ? '#ff69b4' : '#f85149';
  const chEl = document.getElementById('mkt-change');
  chEl.textContent = (up ? '+' : '') + pct.toFixed(2) + '%';
  chEl.style.color = up ? '#ff69b4' : '#f85149';

  // Stats row
  const hi  = Math.max(...bars.map(b => b.high));
  const lo  = Math.min(...bars.map(b => b.low));
  const vol = bars.reduce((s, b) => s + b.volume, 0);
  document.getElementById('mkt-stats').innerHTML = `
    <div class="mcs"><span class="mcs-label">Session High</span><span class="mcs-val">$${hi.toFixed(2)}</span></div>
    <div class="mcs"><span class="mcs-label">Session Low</span><span class="mcs-val">$${lo.toFixed(2)}</span></div>
    <div class="mcs"><span class="mcs-label">Open</span><span class="mcs-val">$${first.open.toFixed(2)}</span></div>
    <div class="mcs"><span class="mcs-label">Volume</span><span class="mcs-val">${(vol/1e6).toFixed(1)}M</span></div>`;

  const labels   = bars.map(b => b.time);
  const closes   = bars.map(b => b.close);
  const gradient = document.getElementById('marketChart').getContext('2d')
                     .createLinearGradient(0, 0, 0, 240);
  gradient.addColorStop(0, up ? 'rgba(255,105,180,0.35)' : 'rgba(248,81,73,0.35)');
  gradient.addColorStop(1, 'rgba(0,0,0,0)');

  if (marketChart) marketChart.destroy();
  const ctx = document.getElementById('marketChart').getContext('2d');
  marketChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [{
        label: 'SPY Close',
        data:  closes,
        borderColor:     up ? '#ff69b4' : '#f85149',
        backgroundColor: gradient,
        borderWidth: 2,
        pointRadius: 3,
        pointHoverRadius: 5,
        fill: true,
        tension: 0.3,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false },
        tooltip: { callbacks: { label: ctx => '$' + ctx.parsed.y.toFixed(2) } } },
      scales: {
        x: { ticks: { color: '#aaaaaa', maxRotation: 45, font: { size: 11 } },
             grid:  { color: '#21262d' } },
        y: { ticks: { color: '#cccccc', callback: v => '$' + v.toFixed(0) },
             grid:  { color: '#21262d' } },
      },
    },
  });
}

// ── News feed ────────────────────────────────────────────────────────────────

let _allNews = [];

function timeAgo(unixSec) {
  const diff = Math.floor(Date.now() / 1000) - unixSec;
  if (diff <  60)  return 'just now';
  if (diff <  3600) return `${Math.floor(diff/60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff/3600)}h ago`;
  return `${Math.floor(diff/86400)}d ago`;
}

function sentClass(score) {
  return score >  0.05 ? 'pos' : score < -0.05 ? 'neg' : 'neu';
}

function sourceColor(name) {
  // Consistent hue from source name
  let h = 0;
  for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i)) & 0xffff;
  const hues = [210, 160, 30, 280, 340, 190, 50];
  return `hsl(${hues[h % hues.length]},60%,60%)`;
}

function renderNews() {
  const grid       = document.getElementById('news-grid');
  const search     = (document.getElementById('news-search')?.value || '').toLowerCase();
  const symFilter  = document.getElementById('news-sym-filter')?.value || '';
  const sentFilter = document.getElementById('news-sent-filter')?.value || '';

  let items = _allNews;
  if (search)     items = items.filter(a => a.title.toLowerCase().includes(search) ||
                                           a.publisher.toLowerCase().includes(search) ||
                                           a.symbol.toLowerCase().includes(search));
  if (symFilter)  items = items.filter(a => a.symbol === symFilter);
  if (sentFilter === 'pos') items = items.filter(a => a.sentiment >  0.05);
  if (sentFilter === 'neg') items = items.filter(a => a.sentiment < -0.05);

  document.getElementById('news-count').textContent =
    `${items.length} article${items.length !== 1 ? 's' : ''}`;

  if (!items.length) {
    grid.innerHTML = '<div class="news-loading">No articles match your filter.</div>';
    return;
  }

  grid.innerHTML = items.map(a => {
    const sc   = sentClass(a.sentiment);
    const isNew = (Date.now()/1000 - a.timestamp) < 1800;
    const thumb = a.thumbnail
      ? `<img class="news-thumb" src="${a.thumbnail}" alt="" onerror="this.style.display='none'">`
      : `<div class="news-thumb-placeholder">${a.symbol}</div>`;
    const srcColor = sourceColor(a.publisher);
    return `<div class="news-card ${sc}" onclick="window.open('${a.link}','_blank')">
      ${thumb}
      <div class="news-body">
        <div class="news-tags">
          <span class="news-sym-badge ${sc}">${a.symbol}</span>
          ${isNew ? '<span class="news-new-tag">NEW</span>' : ''}
        </div>
        <div class="news-headline">${a.title}</div>
        <div class="news-sent-bar ${sc}"></div>
        <div class="news-meta">
          <span class="news-source" style="color:${srcColor}">${a.publisher}</span>
          <span class="news-time">${timeAgo(a.timestamp)}</span>
        </div>
      </div>
    </div>`;
  }).join('');
}

function populateTicker(articles) {
  const track = document.getElementById('ticker-track');
  if (!articles.length) return;
  // Duplicate items so the animation loops seamlessly
  const html = [...articles, ...articles].map(a => {
    const sc = sentClass(a.sentiment);
    const cls = sc === 'pos' ? 'up' : sc === 'neg' ? 'down' : 'neut';
    return `<span class="ticker-item" onclick="window.open('${a.link}','_blank')">
      <span class="ticker-sym ${cls}">${a.symbol}</span>
      <span class="ticker-headline">${a.title}</span>
      <span class="ticker-src">${a.publisher}</span>
    </span>`;
  }).join('');
  track.innerHTML = html;
}

// ── Trending research ─────────────────────────────────────────────────────────

async function loadTrending() {
  const grid = document.getElementById('trending-grid');
  const upd  = document.getElementById('trending-updated');
  try {
    const stocks = await fetchJSON('/api/trending');
    if (!stocks || !stocks.length) {
      grid.innerHTML = '<div class="trend-loading">No trending data available</div>';
      return;
    }
    upd.textContent = 'Updated ' + new Date().toLocaleTimeString();
    grid.innerHTML = stocks.map(s => {
      const chgCls     = s.day_chg >= 0 ? 'pos' : 'neg';
      const chgStr     = (s.day_chg >= 0 ? '+' : '') + s.day_chg.toFixed(2) + '%';
      const analystCls = (s.analyst||'').toLowerCase().includes('buy') ? 'buy'
                       : (s.analyst||'').toLowerCase().includes('sell') ? 'sell' : 'hold';
      const upside = s.upside != null
        ? `<span class="trend-upside ${s.upside >= 0 ? 'pos' : 'neg'}">
             Analyst target $${s.target} (${s.upside >= 0 ? '+' : ''}${s.upside}%)</span>`
        : '';
      const pe  = s.pe  ? `<span class="trend-pill">P/E ${s.pe}</span>`  : '';
      const w52 = s.week52_high
        ? `<span class="trend-pill">52w $${s.week52_low}–$${s.week52_high}</span>` : '';
      const headline = s.headline
        ? `<div class="trend-headline">📰 <a href="${s.news_link}" target="_blank">${s.headline}</a></div>` : '';

      // ── Hover detail panel ─────────────────────────────────────────────────
      const row = (label, val, cls='') =>
        val != null ? `<div class="td-row"><span class="td-label">${label}</span>
          <span class="td-val ${cls}">${val}</span></div>` : '';

      const fmtPct = v => v != null ? (v >= 0 ? '+' : '') + v + '%' : null;
      const detailRows = [
        row('Industry',     s.industry),
        row('Volume',       s.volume),
        row('Avg Volume',   s.avg_volume),
        row('Fwd P/E',      s.fwd_pe),
        row('Beta',         s.beta),
        row('Dividend',     s.div_yield != null ? s.div_yield + '%' : null),
        row('Short Float',  s.short_pct != null ? s.short_pct + '%' : null),
        row('Rev Growth',   fmtPct(s.rev_growth),  s.rev_growth >= 0 ? 'pos' : 'neg'),
        row('EPS Growth',   fmtPct(s.eps_growth),  s.eps_growth >= 0 ? 'pos' : 'neg'),
        row('Profit Margin',s.profit_margin != null ? s.profit_margin + '%' : null),
        row('# Analysts',   s.n_analysts || null),
      ].filter(Boolean).join('');

      const desc = s.description
        ? `<div class="trend-desc">${s.description}${s.description.length >= 300 ? '…' : ''}</div>` : '';

      const newsList = (s.news||[]).length > 1
        ? `<div class="trend-news-list">`
          + (s.news||[]).map(n =>
              `<div class="trend-news-item">📰 <a href="${n.link}" target="_blank">${n.title}</a></div>`
            ).join('')
          + `</div>` : '';

      return `
        <div class="trend-card">
          <div class="trend-header">
            <div>
              <div class="trend-sym">${s.symbol}</div>
              <div class="trend-name">${s.name}</div>
            </div>
            <div style="text-align:right">
              <div style="font-size:1rem;font-weight:700">$${s.price.toFixed(2)}</div>
              <div class="trend-chg ${chgCls}">${chgStr}</div>
            </div>
          </div>
          <div class="trend-meta">
            <span class="trend-pill">📦 ${s.market_cap}</span>
            <span class="trend-pill">🏢 ${s.sector}</span>
            ${pe}${w52}
          </div>
          <div class="trend-analyst ${analystCls}">
            🎯 Analyst: <strong>${s.analyst || '—'}</strong>
            ${upside}
          </div>
          ${headline}
          <div class="trend-detail">
            <div class="trend-detail-grid">${detailRows}</div>
            ${desc}${newsList}
          </div>
        </div>`;
    }).join('');
  } catch(e) {
    grid.innerHTML = '<div class="trend-loading">Failed to load trending stocks</div>';
  }
}

async function loadNews() {
  try {
    const articles = await fetchJSON('/api/news');
    _allNews = articles;

    // Populate symbol filter dropdown
    const syms = [...new Set(articles.map(a => a.symbol))].sort();
    const sel  = document.getElementById('news-sym-filter');
    const cur  = sel.value;
    sel.innerHTML = '<option value="">All symbols</option>' +
      syms.map(s => `<option value="${s}"${s===cur?' selected':''}>${s}</option>`).join('');

    renderNews();
    populateTicker(articles.slice(0, 30));

    const now = new Date();
    document.getElementById('news-updated').textContent =
      `Updated ${now.getHours()}:${String(now.getMinutes()).padStart(2,'0')}`;
  } catch(e) {
    document.getElementById('news-grid').innerHTML =
      '<div class="news-loading">Could not load news — retrying…</div>';
  }
}

// ── Main refresh loop ────────────────────────────────────────────────────────

let _newsRefreshCount     = 0;
let _chartRefreshCount    = 0;
let _trendingRefreshCount = 0;

async function refreshAll() {
  await Promise.all([
    loadStatus(), loadWatchlist(), loadPositions(),
    loadTrades(), loadPerformance(), loadPnLChart(),
  ]);
  // Market chart + portfolio vs market refresh every 6 cycles (≈60s)
  _chartRefreshCount++;
  if (_chartRefreshCount === 1 || _chartRefreshCount % 6 === 0) {
    loadMarketChart();
    loadVsChart();
  }
  // Trending refreshes every 30 cycles (≈5 min) — cached 30 min server-side
  _trendingRefreshCount++;
  if (_trendingRefreshCount === 1 || _trendingRefreshCount % 30 === 0) {
    loadTrending();
  }
  // News refreshes every 30 cycles (≈5 min)
  _newsRefreshCount++;
  if (_newsRefreshCount === 1 || _newsRefreshCount % 30 === 0) {
    loadNews();
  }
}

refreshAll();
setInterval(refreshAll, 10000);

// ── Manual Trade ─────────────────────────────────────────────────────────────

let _mtSide  = 'buy';
let _mtPrice = 0;

function setSide(side) {
  _mtSide = side;
  document.getElementById('btn-buy').className  =
    'trade-side-btn' + (side === 'buy'  ? ' active-buy'  : '');
  document.getElementById('btn-sell').className =
    'trade-side-btn' + (side === 'sell' ? ' active-sell' : '');
  const slTpRow  = document.getElementById('mt-sl-tp-row');
  const qtyRow   = document.getElementById('mt-qty-row');
  const execBtn  = document.getElementById('mt-execute-btn');
  slTpRow.style.display = side === 'buy' ? '' : 'none';
  qtyRow.style.display  = side === 'buy' ? '' : 'none';
  execBtn.className = 'btn-execute' + (side === 'sell' ? ' sell-mode' : '');
  execBtn.textContent   = side === 'buy' ? '✅ Execute Buy' : '⛔ Execute Sell';
  updatePreview();
}

async function getManualQuote() {
  const sym = document.getElementById('mt-symbol').value.trim().toUpperCase();
  if (!sym) return;
  const box   = document.getElementById('mt-quote-box');
  const prEl  = document.getElementById('mt-price');
  const symEl = document.getElementById('mt-sym-label');
  prEl.textContent  = 'Loading…';
  box.style.display = 'block';
  try {
    const d = await fetchJSON('/api/quote?symbol=' + sym);
    if (d.error) { prEl.textContent = '⚠ ' + d.error; _mtPrice = 0; return; }
    _mtPrice = d.price;
    prEl.textContent  = '$' + d.price.toFixed(2);
    prEl.style.color  = '#66d48a';
    symEl.textContent = sym + ' · via ' + d.source;
    updatePreview();
    mtCalcShares();
  } catch(e) {
    prEl.textContent = '⚠ Could not fetch';
    _mtPrice = 0;
  }
}

function mtCalcShares() {
  const dollars = parseFloat(document.getElementById('mt-dollars').value);
  if (_mtPrice > 0 && dollars > 0) {
    document.getElementById('mt-qty').value = Math.max(1, Math.floor(dollars / _mtPrice));
  }
  updatePreview();
}

function mtCalcDollars() {
  const qty = parseFloat(document.getElementById('mt-qty').value);
  if (_mtPrice > 0 && qty > 0) {
    document.getElementById('mt-dollars').value = (qty * _mtPrice).toFixed(2);
  }
  updatePreview();
}

function updatePreview() {
  const el       = document.getElementById('mt-preview');
  const sym      = document.getElementById('mt-symbol').value.trim().toUpperCase();
  const isLongTm = document.getElementById('mt-longterm') && document.getElementById('mt-longterm').checked;
  const slTpRow  = document.getElementById('mt-sl-tp-row');
  if (slTpRow) slTpRow.style.display = (isLongTm && _mtSide === 'buy') ? 'none' : '';
  if (!sym || !_mtPrice) { el.textContent = ''; return; }

  if (_mtSide === 'buy') {
    const qty  = parseInt(document.getElementById('mt-qty').value)    || 0;
    const cost = (qty * _mtPrice).toFixed(2);
    if (isLongTm) {
      el.innerHTML = qty > 0
        ? `Buy <strong>${qty} ${sym}</strong> @ $${_mtPrice.toFixed(2)} = <strong>$${cost}</strong>
           &nbsp;|&nbsp; <span style="color:#ff85c2">💎 Long-term hold — no auto stop-loss</span>`
        : '';
    } else {
      const sl   = parseFloat(document.getElementById('mt-sl').value)   || 1.5;
      const tp   = parseFloat(document.getElementById('mt-tp').value)   || 3.0;
      const slP  = (_mtPrice * (1 - sl/100)).toFixed(2);
      const tpP  = (_mtPrice * (1 + tp/100)).toFixed(2);
      el.innerHTML = qty > 0
        ? `Buy <strong>${qty} ${sym}</strong> @ $${_mtPrice.toFixed(2)} = <strong>$${cost}</strong>
           &nbsp;|&nbsp; SL $${slP} &nbsp; TP $${tpP}`
        : '';
    }
  } else {
    el.innerHTML = `Close full position in <strong>${sym}</strong> @ ~$${_mtPrice.toFixed(2)}`;
  }
}

async function executeManualTrade() {
  const sym      = document.getElementById('mt-symbol').value.trim().toUpperCase();
  const isLongTm = document.getElementById('mt-longterm').checked;
  if (!sym) { showTradeResult(false, 'Enter a symbol first'); return; }
  if (!_mtPrice) { showTradeResult(false, 'Get a quote first'); return; }

  const sl  = parseFloat(document.getElementById('mt-sl').value)  || 1.5;
  const tp  = parseFloat(document.getElementById('mt-tp').value)  || 3.0;
  const qty = parseInt(document.getElementById('mt-qty').value)   || 0;

  if (_mtSide === 'buy' && qty < 1) {
    showTradeResult(false, 'Enter shares or dollar amount'); return;
  }

  const ltLabel = isLongTm ? ' [LONG-TERM HOLD — no stop-loss]' : '';
  const msg  = _mtSide === 'buy'
    ? `Buy ${qty} shares of ${sym} @ ~$${_mtPrice.toFixed(2)}?${ltLabel}`
    : `Close entire position in ${sym}?`;

  if (!confirm(msg)) return;

  const btn = document.getElementById('mt-execute-btn');
  btn.disabled = true;
  btn.textContent = 'Submitting…';

  try {
    const body = { symbol: sym, side: _mtSide, sl_pct: sl/100, tp_pct: tp/100,
                   is_long_term: isLongTm };
    if (_mtSide === 'buy') body.qty = qty;

    const r = await fetch('/api/manual-trade', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const d = await r.json();

    if (d.error) {
      showTradeResult(false, d.error);
    } else if (_mtSide === 'buy') {
      const ltMsg = d.is_long_term ? '  💎 Marked as long-term hold' : `  SL $${d.stop_loss}  TP $${d.take_profit}`;
      showTradeResult(true, `✅ Bought ${d.qty} ${d.symbol} @ $${d.price.toFixed(2)}${ltMsg}`);
    } else {
      showTradeResult(true, `✅ Closed position in ${d.symbol} @ ~$${d.price.toFixed(2)}`);
    }
    refreshAll();
  } catch(e) {
    showTradeResult(false, 'Network error — check bot is running');
  } finally {
    btn.disabled = false;
    setSide(_mtSide);
  }
}

function showTradeResult(ok, msg) {
  const el = document.getElementById('mt-result');
  el.className     = 'trade-result ' + (ok ? 'ok' : 'err');
  el.textContent   = msg;
  el.style.display = 'block';
  setTimeout(() => { el.style.display = 'none'; }, 8000);
}
</script>
</body>
</html>
"""


def create_dashboard(tracker, alpaca_client, optimizer, watchlist_state=None):
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "trading-bot-secret"

    if watchlist_state is None:
        watchlist_state = {}

    _halted            = {"value": False}
    _market_sentiment  = {"value": 0.0}

    @app.route("/")
    def index():
        return render_template_string(_DASHBOARD_HTML)

    @app.route("/api/status")
    def status():
        try:
            acc         = alpaca_client.get_account()
            positions   = alpaca_client.get_positions()
            market_open = alpaca_client.is_market_open()
            daily       = tracker.get_daily_pnl(days=1)
            today_pnl   = daily[-1]["pnl"] if daily else 0.0
            return jsonify({
                "portfolio_value":  acc["portfolio_value"],
                "buying_power":     acc["buying_power"],
                "cash":             acc["cash"],
                "open_positions":   len(positions),
                "daytrade_count":   acc.get("daytrade_count", 0),
                "market_open":      market_open,
                "today_pnl":        today_pnl,
                "market_sentiment": _market_sentiment["value"],
                "halted":           _halted["value"],
            })
        except Exception as e:
            log.error(f"/api/status error: {e}")
            return jsonify({"error": str(e)}), 500

    @app.route("/api/watchlist")
    def watchlist():
        return jsonify(dict(watchlist_state))

    @app.route("/api/positions")
    def positions():
        try:
            return jsonify(alpaca_client.get_positions())
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/trades")
    def trades():
        try:
            return jsonify(tracker.get_recent_trades(limit=50))
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/performance")
    def performance():
        try:
            return jsonify(tracker.get_strategy_stats(days=30))
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/daily-pnl")
    def daily_pnl():
        try:
            from datetime import date, timedelta
            rows = tracker.get_daily_pnl(days=30)
            # Fill missing dates with $0 so the chart always shows up to today
            existing = {r["date"]: r["pnl"] for r in rows}
            today = date.today()
            start = today - timedelta(days=29)
            filled = []
            d = start
            while d <= today:
                ds = d.isoformat()
                filled.append({"date": ds, "pnl": existing.get(ds, 0.0)})
                d += timedelta(days=1)
            return jsonify(filled)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/portfolio-vs-market")
    def portfolio_vs_market():
        try:
            from datetime import date, timedelta
            import yfinance as yf

            today = date.today()
            start = today - timedelta(days=29)

            # Build date list
            dates = []
            d = start
            while d <= today:
                dates.append(d.isoformat())
                d += timedelta(days=1)

            # Cumulative realized P&L from DB
            rows     = tracker.get_daily_pnl(days=30)
            existing = {r["date"]: r["pnl"] for r in rows}
            cum, running = [], 0.0
            for ds in dates:
                running += existing.get(ds, 0.0)
                cum.append(round(running, 2))

            # Starting equity to convert P&L → % return
            try:
                acc             = alpaca_client.get_account()
                current_equity  = float(acc["portfolio_value"])
                starting_equity = max(current_equity - running, 1.0)
            except Exception:
                starting_equity = 100_000.0

            port_pct = [round(p / starting_equity * 100, 3) for p in cum]

            # SPY % return over same window
            spy_hist   = yf.Ticker("SPY").history(
                start=start.isoformat(),
                end=(today + timedelta(days=1)).isoformat(),
                interval="1d", auto_adjust=True,
            )
            spy_map = {ts.strftime("%Y-%m-%d"): float(row["Close"])
                       for ts, row in spy_hist.iterrows()}

            spy_vals  = [spy_map.get(ds) for ds in dates]
            first_spy = next((v for v in spy_vals if v is not None), None)
            spy_pct   = [
                round((v - first_spy) / first_spy * 100, 3) if (v and first_spy) else 0.0
                for v in spy_vals
            ]

            return jsonify([
                {"date": ds, "portfolio_pct": port_pct[i], "spy_pct": spy_pct[i]}
                for i, ds in enumerate(dates)
            ])
        except Exception as e:
            log.error(f"/api/portfolio-vs-market error: {e}")
            return jsonify([]), 500

    @app.route("/api/weights")
    def weights():
        try:
            return jsonify(optimizer.load_weights())
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/news")
    def news_feed():
        now = _time.time()
        if now - _news_cache["ts"] < _NEWS_TTL and _news_cache["data"]:
            return jsonify(_news_cache["data"])
        symbols = list(watchlist_state.keys()) or ["AAPL", "MSFT", "NVDA", "SPY"]
        try:
            articles = _fetch_news(symbols)
            _news_cache["data"] = articles
            _news_cache["ts"]   = now
            return jsonify(articles)
        except Exception as e:
            log.error(f"/api/news error: {e}")
            return jsonify(_news_cache.get("data", []))

    @app.route("/api/trending")
    def trending():
        now = _time.time()
        if now - _trending_cache["ts"] < _TRENDING_TTL and _trending_cache["data"]:
            return jsonify(_trending_cache["data"])
        try:
            import yfinance as yf
            import requests as _rq

            # 1. Fetch Yahoo Finance trending tickers
            skip = {"BTC-USD","ETH-USD","GC=F","CL=F","SI=F","^GSPC","^IXIC","^DJI","^VIX",
                    "INHD","SPCX"}  # known halted / delisted tickers
            tickers: list[str] = []
            try:
                resp = _rq.get(
                    "https://query1.finance.yahoo.com/v1/finance/trending/US?count=25",
                    headers={"User-Agent": "Mozilla/5.0"}, timeout=8,
                )
                if resp.status_code == 200:
                    quotes = resp.json()["finance"]["result"][0]["quotes"]
                    tickers = [q["symbol"] for q in quotes
                               if q.get("symbol") and q["symbol"] not in skip][:15]
                    log.info(f"Trending: Yahoo returned {len(tickers)} tickers: {tickers[:8]}")
            except Exception as ex:
                log.warning(f"Yahoo trending fetch: {ex}")

            if not tickers:
                return jsonify([])

            # 2. Batch download OHLCV for all tickers at once (fast single call)
            raw = yf.download(tickers, period="2d", interval="1d",
                              progress=False, auto_adjust=True)
            if raw.empty:
                return jsonify([])

            # Normalise to MultiIndex regardless of ticker count
            if not isinstance(raw.columns, yf.utils.__class__ if False else type(raw.columns)):
                pass
            close  = raw["Close"]  if "Close"  in raw.columns else raw.xs("Close",  axis=1, level=0) if isinstance(raw.columns, object) else None
            volume = raw["Volume"] if "Volume" in raw.columns else None

            # 3. Per-ticker research via yf.Ticker (one at a time, capped at 12)
            results = []
            for sym in tickers[:12]:
                try:
                    ticker_obj = yf.Ticker(sym)
                    info = ticker_obj.fast_info  # lightweight, no heavy HTTP call

                    # Price from batch download (reliable)
                    try:
                        if isinstance(close, type(None)):
                            price = float(info.last_price or 0)
                        elif hasattr(close, sym):
                            price = float(close[sym].dropna().iloc[-1])
                        else:
                            price = float(close.dropna().iloc[-1]) if close is not None else float(info.last_price or 0)
                    except Exception:
                        price = float(info.last_price or 0)

                    try:
                        prev = float(info.previous_close or price)
                    except Exception:
                        prev = price
                    day_chg = round((price - prev) / prev * 100, 2) if prev else 0

                    # Market cap
                    mktcap = getattr(info, "market_cap", None) or 0
                    if mktcap >= 1e12:   cap_str = f"${mktcap/1e12:.1f}T"
                    elif mktcap >= 1e9:  cap_str = f"${mktcap/1e9:.1f}B"
                    elif mktcap >= 1e6:  cap_str = f"${mktcap/1e6:.1f}M"
                    else:                cap_str = "—"

                    # 52wk range
                    hi52 = getattr(info, "year_high", None)
                    lo52 = getattr(info, "year_low",  None)

                    # Deeper info (analyst, sector) — one additional call, tolerant
                    full_info: dict = {}
                    try:
                        full_info = ticker_obj.info or {}
                    except Exception:
                        pass

                    analyst    = full_info.get("recommendationKey", "").replace("_", " ").title() or "—"
                    target     = full_info.get("targetMeanPrice") or 0
                    upside     = round((target - price) / price * 100, 1) if price and target else None
                    sector     = full_info.get("sector") or full_info.get("industry") or "—"
                    industry   = full_info.get("industry") or "—"
                    name       = full_info.get("longName") or full_info.get("shortName") or sym
                    pe         = full_info.get("trailingPE")
                    pe         = round(pe, 1) if pe else None
                    fwd_pe     = full_info.get("forwardPE")
                    fwd_pe     = round(fwd_pe, 1) if fwd_pe else None
                    beta       = full_info.get("beta")
                    beta       = round(beta, 2) if beta else None
                    div_yield  = full_info.get("dividendYield")
                    div_yield  = round(div_yield * 100, 2) if div_yield else None
                    short_pct  = full_info.get("shortPercentOfFloat")
                    short_pct  = round(short_pct * 100, 1) if short_pct else None
                    rev_growth = full_info.get("revenueGrowth")
                    rev_growth = round(rev_growth * 100, 1) if rev_growth else None
                    eps_growth = full_info.get("earningsGrowth")
                    eps_growth = round(eps_growth * 100, 1) if eps_growth else None
                    profit_m   = full_info.get("profitMargins")
                    profit_m   = round(profit_m * 100, 1) if profit_m else None
                    n_analysts = full_info.get("numberOfAnalystOpinions") or 0
                    description = (full_info.get("longBusinessSummary") or "")[:300]
                    avg_vol    = full_info.get("averageVolume") or 0
                    cur_vol    = full_info.get("regularMarketVolume") or 0
                    vol_str    = f"{cur_vol/1e6:.1f}M" if cur_vol >= 1e6 else (f"{cur_vol/1e3:.0f}K" if cur_vol else "—")
                    avg_str    = f"{avg_vol/1e6:.1f}M" if avg_vol >= 1e6 else (f"{avg_vol/1e3:.0f}K" if avg_vol else "—")

                    # Up to 3 news headlines
                    news_items_list = []
                    try:
                        raw_news = ticker_obj.news or []
                        for item in raw_news[:3]:
                            t_val = item.get("title","")
                            l_val = item.get("link","#")
                            if t_val:
                                news_items_list.append({"title": t_val, "link": l_val})
                    except Exception:
                        pass
                    headline  = news_items_list[0]["title"] if news_items_list else ""
                    news_link = news_items_list[0]["link"]  if news_items_list else "#"

                    results.append({
                        "symbol":      sym,
                        "name":        name,
                        "sector":      sector,
                        "industry":    industry,
                        "description": description,
                        "price":       round(price, 2),
                        "day_chg":     day_chg,
                        "volume":      vol_str,
                        "avg_volume":  avg_str,
                        "market_cap":  cap_str,
                        "pe":          pe,
                        "fwd_pe":      fwd_pe,
                        "beta":        beta,
                        "div_yield":   div_yield,
                        "short_pct":   short_pct,
                        "rev_growth":  rev_growth,
                        "eps_growth":  eps_growth,
                        "profit_margin": profit_m,
                        "analyst":     analyst,
                        "n_analysts":  n_analysts,
                        "target":      round(target, 2) if target else None,
                        "upside":      upside,
                        "week52_high": round(hi52, 2) if hi52 else None,
                        "week52_low":  round(lo52, 2) if lo52 else None,
                        "headline":    headline,
                        "news_link":   news_link,
                        "news":        news_items_list,
                    })
                    log.debug(f"Trending enriched {sym}: ${price:.2f} {day_chg:+.2f}%")
                except Exception as ex:
                    log.warning(f"Trending enrich {sym}: {ex}")

            log.info(f"Trending: returning {len(results)} enriched stocks")
            _trending_cache["data"] = results
            _trending_cache["ts"]   = now
            return jsonify(results)
        except Exception as e:
            log.error(f"/api/trending error: {e}", exc_info=True)
            return jsonify(_trending_cache.get("data", []))

    @app.route("/api/market-chart")
    def market_chart():
        try:
            import yfinance as yf
            from datetime import datetime, timedelta
            spy = yf.Ticker("SPY")
            # Get 5 days of 1h bars so we have data even after close
            hist = spy.history(period="5d", interval="1h", auto_adjust=True)
            if hist.empty:
                return jsonify([])
            # Keep only regular market hours (9:30–16:00 ET)
            hist.index = hist.index.tz_convert("America/New_York")
            hist = hist.between_time("09:30", "16:00")
            # Return last 2 trading days max
            hist = hist.tail(16)
            result = []
            for ts, row in hist.iterrows():
                result.append({
                    "time":   ts.strftime("%a %H:%M"),
                    "open":   round(float(row["Open"]),  2),
                    "high":   round(float(row["High"]),  2),
                    "low":    round(float(row["Low"]),   2),
                    "close":  round(float(row["Close"]), 2),
                    "volume": int(row["Volume"]),
                })
            # Add % change from first bar's open
            if result:
                base = result[0]["open"]
                for r in result:
                    r["pct"] = round((r["close"] - base) / base * 100, 3)
            return jsonify(result)
        except Exception as e:
            log.error(f"/api/market-chart error: {e}")
            return jsonify([])

    @app.route("/api/long-term")
    def long_term_positions():
        try:
            trades = tracker.get_long_term_trades()
            # Enrich with current price from Alpaca
            syms = [t["symbol"] for t in trades]
            prices = {}
            if syms:
                try:
                    snaps = alpaca_client.get_snapshot(syms)
                    prices = {s: d.get("price", 0) for s, d in snaps.items()}
                except Exception:
                    pass
            result = []
            for t in trades:
                price = prices.get(t["symbol"], 0)
                entry = t["entry_price"]
                qty   = t["qty"]
                unreal_pnl = round((price - entry) * qty, 2) if price else None
                unreal_pct = round((price - entry) / entry * 100, 2) if price and entry else None
                result.append({**t, "current_price": price,
                                "unrealized_pnl": unreal_pnl,
                                "unrealized_pct": unreal_pct})
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/long-term/mark", methods=["POST"])
    def long_term_mark():
        """Mark or unmark an open trade as a long-term hold by db_id or symbol."""
        data   = request.get_json(force=True)
        db_id  = data.get("db_id")
        symbol = (data.get("symbol") or "").upper().strip()
        flag   = bool(data.get("flag", True))
        try:
            if db_id:
                tracker.set_long_term(int(db_id), flag)
            elif symbol:
                # Find the open trade for this symbol
                open_trades = tracker.get_open_trades()
                matched = [t for t in open_trades if t["symbol"] == symbol]
                if not matched:
                    return jsonify({"error": f"No open trade for {symbol}"}), 404
                for t in matched:
                    tracker.set_long_term(t["id"], flag)
                db_id = matched[0]["id"]
            else:
                return jsonify({"error": "db_id or symbol required"}), 400
            action = "marked as long-term" if flag else "unmarked (day-trade)"
            log.info(f"Dashboard: {symbol or db_id} {action}")
            return jsonify({"status": "ok", "flag": flag})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/halt", methods=["POST"])
    def halt():
        _halted["value"] = True
        log.warning("Bot halted via dashboard")
        return jsonify({"status": "halted"})

    @app.route("/api/resume", methods=["POST"])
    def resume():
        _halted["value"] = False
        log.info("Bot resumed via dashboard")
        return jsonify({"status": "running"})

    @app.route("/api/quote")
    def quote():
        symbol = request.args.get("symbol", "").upper().strip()
        if not symbol:
            return jsonify({"error": "symbol required"}), 400
        try:
            q = alpaca_client.get_latest_quote(symbol)
            price = q.get("ask") or q.get("mid") or q.get("bid") or 0
            if not price:
                raise ValueError("no price from Alpaca")
            return jsonify({"symbol": symbol, "price": round(price, 2), "source": "alpaca"})
        except Exception:
            pass
        try:
            import yfinance as yf
            t = yf.Ticker(symbol)
            hist = t.history(period="1d", interval="1m")
            if not hist.empty:
                price = round(float(hist["Close"].iloc[-1]), 2)
                return jsonify({"symbol": symbol, "price": price, "source": "yfinance"})
        except Exception:
            pass
        return jsonify({"error": f"Could not fetch price for {symbol}"}), 404

    @app.route("/api/manual-trade", methods=["POST"])
    def manual_trade():
        from ml.performance_tracker import TradeRecord
        import config as _cfg

        data         = request.get_json(force=True)
        symbol       = (data.get("symbol") or "").upper().strip()
        side         = (data.get("side")   or "").lower().strip()
        qty          = data.get("qty")
        dollars      = data.get("dollars")
        sl_pct       = float(data.get("sl_pct",  _cfg.STOP_LOSS_PCT))
        tp_pct       = float(data.get("tp_pct",  _cfg.TAKE_PROFIT_PCT))
        is_long_term = bool(data.get("is_long_term", False))

        if not symbol or side not in ("buy", "sell"):
            return jsonify({"error": "symbol and side (buy/sell) required"}), 400

        try:
            # Block buys when market is closed
            if side == "buy":
                clock = alpaca_client.trading.get_clock()
                if not clock.is_open:
                    next_open = clock.next_open.strftime("%a %b %d at %I:%M %p ET")
                    return jsonify({"error": f"Market is closed. Next open: {next_open}"}), 400

            # Get current price
            q     = alpaca_client.get_latest_quote(symbol)
            price = q.get("ask") or q.get("mid") or q.get("bid") or 0
            if not price:
                import yfinance as yf
                hist  = yf.Ticker(symbol).history(period="1d", interval="1m")
                price = float(hist["Close"].iloc[-1]) if not hist.empty else 0
            if not price:
                return jsonify({"error": f"Cannot get price for {symbol}"}), 400

            if side == "buy":
                # Resolve quantity
                if dollars:
                    shares = max(1, int(float(dollars) / price))
                elif qty:
                    shares = int(float(qty))
                else:
                    return jsonify({"error": "qty or dollars required"}), 400

                if is_long_term:
                    # Long-term: plain market order, no bracket SL/TP
                    order    = alpaca_client.buy(symbol, qty=shares)
                    sl_price = None
                    tp_price = None
                else:
                    sl_price = round(price * (1 - sl_pct), 2)
                    tp_price = max(round(price * (1 + tp_pct), 2), round(price + 0.02, 2))
                    order    = alpaca_client.buy(symbol, qty=shares,
                                                 stop_loss_price=sl_price,
                                                 take_profit_price=tp_price)
                if not order:
                    return jsonify({"error": "Order rejected by Alpaca"}), 500

                trade = TradeRecord(
                    symbol=symbol,
                    strategy="manual-longterm" if is_long_term else "manual",
                    qty=shares, entry_price=price,
                    signal_strength=1.0,
                    is_long_term=is_long_term,
                )
                db_id = tracker.record_entry(trade)
                label = "LONG-TERM BUY" if is_long_term else "MANUAL BUY"
                log.info(f"{label} {shares} {symbol} @ ${price:.2f}"
                         + (f"  SL=${sl_price}  TP=${tp_price}" if sl_price else "  (no bracket)"))
                return jsonify({
                    "status": "filled", "side": "buy", "symbol": symbol,
                    "qty": shares, "price": price,
                    "stop_loss": sl_price, "take_profit": tp_price,
                    "is_long_term": is_long_term,
                    "trade_id": db_id,
                })

            else:  # sell
                order = alpaca_client.close_position(symbol)
                if not order:
                    return jsonify({"error": f"No position in {symbol} to close"}), 400
                log.info(f"MANUAL SELL {symbol} @ ~${price:.2f}")
                return jsonify({
                    "status": "filled", "side": "sell",
                    "symbol": symbol, "price": price,
                })

        except Exception as e:
            log.error(f"Manual trade error: {e}", exc_info=True)
            return jsonify({"error": str(e)}), 500

    return app
