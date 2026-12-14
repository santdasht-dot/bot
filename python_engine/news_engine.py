"""
Live Trading News & Gold/BTC High-Volatility Advance Warning Engine.

Fetches real-time financial/crypto/commodity RSS feeds + ForexFactory weekly
economic calendar using connection-pooled httpx, classifies relevance specifically
for GOLD (XAUUSD) and BTC (Crypto), and raises advance pre-news & during-news
high-volatility alerts.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import html
import re
import threading
import time
from typing import Any
import xml.etree.ElementTree as ET

from data_fetcher import _SHARED_CLIENT

_NEWS_LOCK = threading.Lock()
_NEWS_CACHE: dict[str, Any] = {"ts": 0.0, "payload": None}
_NEWS_TTL_SEC = 90.0

IST_TZ = timezone(timedelta(hours=5, minutes=30))

RSS_SOURCES = [
    ("CoinTelegraph", "BTC", "https://cointelegraph.com/rss"),
    ("FXStreet", "MACRO", "https://www.fxstreet.com/rss/news"),
    (
        "Trading Wire",
        "GOLD_BTC",
        "https://news.google.com/rss/search?q=Gold+XAUUSD+OR+Bitcoin+BTC+OR+FOMC+OR+CPI+when:1d&hl=en-US&gl=US&ceid=US:en",
    ),
]

CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

GOLD_KW = (
    "gold", "xau", "bullion", "precious metal", "cpi", "core cpi", "ppi",
    "fomc", "fed ", "federal reserve", "powell", "rate cut", "rate hike",
    "interest rate", "non-farm", "nonfarm", "nfp", "payroll", "unemployment",
    "pce", "gdp", "treasury", "yield", "dxy", "dollar", "inflation",
    "geopolit", "tariff", "central bank", "retail sales", "ism ",
)
BTC_KW = (
    "bitcoin", "btc", "crypto", "ethereum", "eth ", "etf", "sec ",
    "binance", "coinbase", "tether", "usdt", "stablecoin", "halving",
    "blackrock", "microstrategy", "whale", "liquidation", "altcoin",
    "fomc", "fed ", "federal reserve", "powell", "cpi", "core cpi",
    "rate cut", "rate hike", "nfp", "payroll", "pce", "inflation", "liquidity",
)
HIGH_VOL_KW = (
    "cpi", "fomc", "fed ", "powell", "rate decision", "rate cut", "rate hike",
    "non-farm", "nonfarm", "nfp", "payroll", "pce", "ppi", "gdp",
    "volatility", "surge", "crash", "plunge", "breakout", "liquidation",
    "flash", "emergency", "war", "tariff", "sec ", "etf", "all-time high",
    "record high", "bank run", "default",
)
BULL_KW = (
    "surge", "rally", "soar", "jump", "gain", "bullish", "rate cut",
    "dovish", "inflow", "record high", "breakout", "safe haven", "climb",
    "rebound", "accumulate", "approval", "beats",
)
BEAR_KW = (
    "crash", "plunge", "drop", "fall", "slump", "bearish", "rate hike",
    "hawkish", "outflow", "hack", "ban", "sell-off", "selloff",
    "liquidation", "hot inflation", "warning", "lawsuit", "tumble",
)


def _strip_html(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _parse_pub_ts(raw_date: str) -> int:
    if not raw_date:
        return int(time.time())
    s = raw_date.strip()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return int(dt.timestamp())
    except Exception:
        pass
    for fmt in (
        "%a, %d %b %Y %H:%M:%S %z",
        "%a, %d %b %Y %H:%M:%S %Z",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        except Exception:
            continue
    return int(time.time())


def _fmt_ago(ts: int, now_ts: int) -> str:
    diff = max(0, now_ts - ts)
    if diff < 60:
        return f"{diff}s ago"
    if diff < 3600:
        return f"{diff // 60}m ago"
    if diff < 86400:
        return f"{diff // 3600}h ago"
    return f"{diff // 86400}d ago"


def _fmt_countdown(secs: int) -> str:
    if secs <= 0:
        mins_ago = abs(secs) // 60
        return "LIVE NOW" if mins_ago <= 5 else f"{mins_ago}m ago (Active)"
    if secs < 60:
        return f"in {secs}s"
    if secs < 3600:
        return f"in {secs // 60}m"
    hrs = secs // 3600
    rem_m = (secs % 3600) // 60
    return f"in {hrs}h {rem_m}m"


def classify_news_item(title: str, summary: str = "", source_hint: str = "") -> dict[str, Any]:
    """Classify asset targets (GOLD / BTC), sentiment, and volatility rating."""
    hay = f" {title} {summary} ".lower()
    is_gold = any(k in hay for k in GOLD_KW)
    is_btc = any(k in hay for k in BTC_KW) or source_hint == "BTC"

    assets: list[str] = []
    if is_gold:
        assets.append("GOLD")
    if is_btc:
        assets.append("BTC")
    if not assets:
        assets.append("TRADING")

    bull_hits = sum(1 for k in BULL_KW if k in hay)
    bear_hits = sum(1 for k in BEAR_KW if k in hay)
    vol_hits = sum(1 for k in HIGH_VOL_KW if k in hay)

    if bull_hits > bear_hits:
        sentiment = "BULLISH"
    elif bear_hits > bull_hits:
        sentiment = "BEARISH"
    else:
        sentiment = "NEUTRAL"

    impact = "HIGH" if (vol_hits >= 2 or (vol_hits >= 1 and (is_gold or is_btc))) else ("MEDIUM" if (is_gold or is_btc) else "LOW")
    return {
        "assets": assets,
        "affects_gold": is_gold,
        "affects_btc": is_btc,
        "sentiment": sentiment,
        "impact": impact,
    }


def _fetch_rss(source_name: str, hint: str, url: str) -> list[dict[str, Any]]:
    try:
        r = _SHARED_CLIENT.get(url, timeout=5.0)
        if r.status_code != 200:
            return []
        root = ET.fromstring(r.text)
    except Exception:
        return []

    now_ts = int(time.time())
    items: list[dict[str, Any]] = []
    for node in root.findall(".//item")[:18]:
        title = _strip_html(node.findtext("title") or "")
        link = (node.findtext("link") or "").strip()
        desc = _strip_html(node.findtext("description") or "")
        pub_raw = node.findtext("pubDate") or node.findtext("{http://purl.org/dc/elements/1.1/}date") or ""
        ts = _parse_pub_ts(pub_raw)
        if not title:
            continue
        meta = classify_news_item(title, desc, hint)
        items.append({
            "title": title,
            "summary": desc[:190] + ("..." if len(desc) > 190 else ""),
            "url": link,
            "source": source_name,
            "ts": ts,
            "ago": _fmt_ago(ts, now_ts),
            **meta,
        })
    return items


def parse_calendar_events(raw_events: list[dict[str, Any]], now_ts: int | None = None) -> list[dict[str, Any]]:
    """Convert raw economic calendar entries into Gold/BTC volatility-aware schedule items."""
    if now_ts is None:
        now_ts = int(time.time())
    out: list[dict[str, Any]] = []
    for ev in raw_events:
        title = str(ev.get("title") or "").strip()
        country = str(ev.get("country") or "").upper()
        date_str = str(ev.get("date") or "")
        impact = str(ev.get("impact") or "Low").capitalize()
        forecast = str(ev.get("forecast") or "—").strip() or "—"
        previous = str(ev.get("previous") or "—").strip() or "—"
        if not title or not date_str:
            continue

        ev_ts = _parse_pub_ts(date_str)
        secs = ev_ts - now_ts
        # Keep window from 3h ago up to 4 days ahead
        if secs < -10800 or secs > 4 * 86400:
            continue

        hay = title.lower()
        is_usd_macro = country == "USD" and impact in ("High", "Medium")
        is_explicit_gb = any(k in hay for k in ("gold", "xau", "bitcoin", "btc", "fomc", "federal reserve", "powell", "fed chair"))
        is_major_cb_rate = impact == "High" and country in ("USD", "EUR", "GBP", "JPY") and any(k in hay for k in ("cpi", "interest rate", "rate decision", "monetary policy"))
        is_gold_rel = is_usd_macro or is_explicit_gb or is_major_cb_rate
        is_btc_rel = (country == "USD" and impact in ("High", "Medium")) or is_explicit_gb or (impact == "High" and country in ("USD", "EUR") and "cpi" in hay)

        assets: list[str] = []
        if is_gold_rel:
            assets.append("GOLD")
        if is_btc_rel:
            assets.append("BTC")
        if not assets:
            assets.append(country or "MACRO")

        # Advance & active status for Gold & BTC volatility radar
        if -1800 <= secs <= 0 and (is_gold_rel or is_btc_rel) and impact in ("High", "Medium"):
            status = "LIVE_VOLATILITY"
        elif 0 < secs <= 7200 and (is_gold_rel or is_btc_rel) and impact in ("High", "Medium"):
            status = "UPCOMING_SOON"
        elif 7200 < secs <= 43200 and (is_gold_rel or is_btc_rel) and impact in ("High", "Medium"):
            status = "UPCOMING_TODAY"
        elif secs < 0:
            status = "RELEASED"
        else:
            status = "SCHEDULED"

        dt_ist = datetime.fromtimestamp(ev_ts, tz=IST_TZ)
        out.append({
            "title": title,
            "country": country,
            "impact": impact.upper(),
            "forecast": forecast,
            "previous": previous,
            "ts": ev_ts,
            "time_ist": dt_ist.strftime("%d %b, %H:%M IST"),
            "secs_to_event": secs,
            "countdown": _fmt_countdown(secs),
            "assets": assets,
            "affects_gold_btc": bool(is_gold_rel or is_btc_rel),
            "status": status,
        })

    # Prioritize nearest upcoming / active events first
    out.sort(key=lambda x: (0 if x["secs_to_event"] >= -1800 else 1, abs(x["secs_to_event"])))
    return out


def _fetch_calendar() -> list[dict[str, Any]]:
    try:
        r = _SHARED_CLIENT.get(CALENDAR_URL, timeout=5.0)
        if r.status_code != 200:
            return []
        raw = r.json()
        if not isinstance(raw, list):
            return []
        return parse_calendar_events(raw)
    except Exception:
        return []


def build_gold_btc_volatility_alert(
    news_items: list[dict[str, Any]],
    cal_events: list[dict[str, Any]],
    now_ts: int | None = None,
) -> dict[str, Any]:
    """
    Generate the advance + during-news High Volatility Alert SPECIFICALLY for GOLD & BTC.
    """
    if now_ts is None:
        now_ts = int(time.time())

    live_cal = [e for e in cal_events if e.get("affects_gold_btc") and e.get("status") == "LIVE_VOLATILITY"]
    soon_cal = [e for e in cal_events if e.get("affects_gold_btc") and e.get("status") == "UPCOMING_SOON"]
    today_cal = [e for e in cal_events if e.get("affects_gold_btc") and e.get("status") == "UPCOMING_TODAY"]

    # Breaking high-impact Gold/BTC headlines in the last 45 minutes
    breaking_gb = [
        n for n in news_items
        if (n.get("affects_gold") or n.get("affects_btc"))
        and n.get("impact") == "HIGH"
        and (now_ts - int(n.get("ts", 0))) <= 2700
    ]

    affected_set: set[str] = set()
    for ev in (live_cal or soon_cal or today_cal):
        for a in ev.get("assets", []):
            if a in ("GOLD", "BTC"):
                affected_set.add(a)
    for b in breaking_gb:
        if b.get("affects_gold"):
            affected_set.add("GOLD")
        if b.get("affects_btc"):
            affected_set.add("BTC")
    affected = sorted(affected_set) or ["GOLD", "BTC"]

    if live_cal:
        ev = live_cal[0]
        return {
            "level": "CRITICAL",
            "title": f"🔴 LIVE NEWS VOLATILITY ({' & '.join(affected)}): {ev['country']} {ev['title']}",
            "advice": "Live news release window active! Expect sharp spikes, spread widening & stop-hunts in Gold & BTC. Wait for 15m candle close before entry.",
            "affected": affected,
            "event_ts": ev["ts"],
            "event_title": ev["title"],
            "countdown": ev["countdown"],
            "breaking_count": len(breaking_gb),
        }

    if soon_cal:
        ev = soon_cal[0]
        mins = max(1, ev["secs_to_event"] // 60)
        return {
            "level": "CRITICAL" if (ev["impact"] == "HIGH" and mins <= 45) else "WARNING",
            "title": f"⚠️ PRE-NEWS VOLATILITY ALERT ({' & '.join(affected)}): {ev['country']} {ev['title']} in {mins}m",
            "advice": f"{ev['impact']}-impact macro news arriving soon (Forecast: {ev['forecast']} | Prev: {ev['previous']}). Protect open Gold/BTC trades or move SL to Breakeven.",
            "affected": affected,
            "event_ts": ev["ts"],
            "event_title": ev["title"],
            "countdown": ev["countdown"],
            "breaking_count": len(breaking_gb),
        }

    if breaking_gb:
        top = breaking_gb[0]
        return {
            "level": "WARNING",
            "title": f"⚡ BREAKING GOLD/BTC NEWS ({top['ago']}): {top['title'][:85]}",
            "advice": "Fresh high-impact headline detected for Gold/BTC. Expect sudden momentum bursts & liquidation sweeps.",
            "affected": affected,
            "event_ts": top["ts"],
            "event_title": top["title"],
            "countdown": top["ago"],
            "breaking_count": len(breaking_gb),
        }

    if today_cal:
        ev = today_cal[0]
        return {
            "level": "WATCH",
            "title": f"⏳ UPCOMING GOLD/BTC EVENT ({ev['countdown']}): {ev['country']} {ev['title']}",
            "advice": f"Scheduled today at {ev['time_ist']} ({ev['impact']} Impact). Volatility usually ramps up 30m prior.",
            "affected": affected,
            "event_ts": ev["ts"],
            "event_title": ev["title"],
            "countdown": ev["countdown"],
            "breaking_count": 0,
        }

    return {
        "level": "CALM",
        "title": "✓ NO IMMEDIATE GOLD / BTC HIGH-IMPACT NEWS SHOCK",
        "advice": "Clean technical session ahead — normal ICT / VCP / Trap rules apply.",
        "affected": ["GOLD", "BTC"],
        "event_ts": 0,
        "event_title": "",
        "countdown": "Clear",
        "breaking_count": 0,
    }


def get_news_feed(category: str = "ALL", force: bool = False) -> dict[str, Any]:
    """Fetch or return cached live Trading News, Economic Calendar & Gold/BTC Alerts."""
    now = time.time()
    with _NEWS_LOCK:
        cached = _NEWS_CACHE.get("payload")
        if cached and not force and (now - float(_NEWS_CACHE.get("ts", 0.0))) < _NEWS_TTL_SEC:
            base = cached
        else:
            base = None

    if base is None:
        with ThreadPoolExecutor(max_workers=4) as pool:
            f_cal = pool.submit(_fetch_calendar)
            f_rss = [pool.submit(_fetch_rss, name, hint, url) for name, hint, url in RSS_SOURCES]
            cal_events = f_cal.result()
            merged: list[dict[str, Any]] = []
            for fut in f_rss:
                merged.extend(fut.result())

        # Deduplicate headlines by normalized prefix
        seen: set[str] = set()
        dedup: list[dict[str, Any]] = []
        merged.sort(key=lambda x: x.get("ts", 0), reverse=True)
        for item in merged:
            key = re.sub(r"[^a-z0-9]", "", item["title"].lower())[:48]
            if not key or key in seen:
                continue
            seen.add(key)
            dedup.append(item)

        now_ts = int(time.time())
        alert = build_gold_btc_volatility_alert(dedup, cal_events, now_ts=now_ts)
        base = {
            "items": dedup[:45],
            "calendar": cal_events[:30],
            "gold_btc_alert": alert,
            "updated_at": now_ts,
            "updated_ist": datetime.fromtimestamp(now_ts, tz=IST_TZ).strftime("%H:%M:%S IST"),
        }
        with _NEWS_LOCK:
            _NEWS_CACHE["ts"] = time.time()
            _NEWS_CACHE["payload"] = base

    cat = (category or "ALL").upper()
    items = base["items"]
    if cat == "GOLD_BTC":
        items = [x for x in items if x["affects_gold"] or x["affects_btc"]]
    elif cat == "GOLD":
        items = [x for x in items if x["affects_gold"]]
    elif cat == "BTC":
        items = [x for x in items if x["affects_btc"]]
    elif cat == "MACRO":
        items = [x for x in items if x["source"] == "FXStreet" or "GOLD" in x["assets"]]

    return {
        "items": items,
        "calendar": base["calendar"],
        "gold_btc_alert": base["gold_btc_alert"],
        "updated_at": base["updated_at"],
        "updated_ist": base["updated_ist"],
    }
