"""Historical and live market data fetcher for BTC and Gold (XAUUSD / GC=F) + DXY macro."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_SHARED_CLIENT = httpx.Client(
    timeout=15.0,
    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
    limits=httpx.Limits(max_keepalive_connections=16, max_connections=32),
)


@dataclass
class Candle:
    timestamp: int  # Unix timestamp in seconds
    open: float
    high: float
    low: float
    close: float
    volume: float

    @property
    def dt_utc(self) -> datetime:
        return datetime.fromtimestamp(self.timestamp, tz=timezone.utc)


def fetch_binance_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    total_bars: int = 1500,
) -> list[Candle]:
    """Fetch paginated historical klines from Binance public spot API."""
    urls = [
        "https://data-api.binance.vision/api/v3/klines",
        "https://api.binance.com/api/v3/klines",
    ]
    candles: list[Candle] = []
    end_time: int | None = None
    active_url = urls[0]

    while len(candles) < total_bars:
        limit = min(1000, total_bars - len(candles))
        params: dict[str, str | int] = {
            "symbol": symbol,
            "interval": interval,
            "limit": limit,
        }
        if end_time is not None:
            params["endTime"] = end_time

        try:
            resp = _SHARED_CLIENT.get(active_url, params=params)
            resp.raise_for_status()
        except Exception:
            if active_url == urls[0]:
                active_url = urls[1]
                resp = _SHARED_CLIENT.get(active_url, params=params)
                resp.raise_for_status()
            else:
                raise
        rows = resp.json()
        if not rows:
            break

        batch = [
            Candle(
                timestamp=int(r[0] // 1000),
                open=float(r[1]),
                high=float(r[2]),
                low=float(r[3]),
                close=float(r[4]),
                volume=float(r[5]),
            )
            for r in rows
        ]
        candles = batch + candles
        # Step backward before earliest fetched bar
        earliest_ms = int(rows[0][0])
        end_time = earliest_ms - 1
        if len(rows) < limit:
            break
        time.sleep(0.05)

    # Deduplicate and sort ascending
    seen: dict[int, Candle] = {c.timestamp: c for c in candles}
    return [seen[ts] for ts in sorted(seen.keys())][-total_bars:]


def fetch_yahoo_candles(
    symbol: str = "GC=F",
    interval: str = "1h",
    range_str: str = "6mo",
) -> list[Candle]:
    """Fetch historical OHLCV candles from Yahoo Finance chart API."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"interval": interval, "range": range_str}
    resp = _SHARED_CLIENT.get(url, params=params)
    resp.raise_for_status()
    payload = resp.json()

    result = payload["chart"]["result"][0]
    timestamps = result.get("timestamp", [])
    quote = result["indicators"]["quote"][0]
    opens = quote.get("open", [])
    highs = quote.get("high", [])
    lows = quote.get("low", [])
    closes = quote.get("close", [])
    volumes = quote.get("volume", [])

    candles: list[Candle] = []
    for i, ts in enumerate(timestamps):
        o = opens[i] if i < len(opens) else None
        h = highs[i] if i < len(highs) else None
        l = lows[i] if i < len(lows) else None
        c = closes[i] if i < len(closes) else None
        v = volumes[i] if i < len(volumes) else 0
        if o is None or h is None or l is None or c is None:
            continue
        candles.append(
            Candle(
                timestamp=int(ts),
                open=float(o),
                high=float(h),
                low=float(l),
                close=float(c),
                volume=float(v or 1.0),
            )
        )
    return candles


def save_candles(candles: list[Candle], name: str) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.json"
    serializable = [
        {
            "t": c.timestamp,
            "o": c.open,
            "h": c.high,
            "l": c.low,
            "c": c.close,
            "v": c.volume,
        }
        for c in candles
    ]
    path.write_text(json.dumps(serializable), encoding="utf-8")
    return path


def load_candles(name: str) -> list[Candle]:
    path = DATA_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Cached dataset not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        Candle(
            timestamp=int(r["t"]),
            open=float(r["o"]),
            high=float(r["h"]),
            low=float(r["l"]),
            close=float(r["c"]),
            volume=float(r["v"]),
        )
        for r in raw
    ]


def download_all_datasets() -> dict[str, int]:
    """Download and cache BTC, Gold (GC=F), and DXY datasets across key timeframes."""
    stats: dict[str, int] = {}

    btc_specs = [
        ("btc_15m", "15m", 1500),
        ("btc_1h", "1h", 2000),
        ("btc_4h", "4h", 1000),
        ("btc_1d", "1d", 730),
    ]
    for name, tf, bars in btc_specs:
        data = fetch_binance_klines("BTCUSDT", tf, bars)
        save_candles(data, name)
        stats[name] = len(data)

    gold_specs = [
        ("gold_15m", "GC=F", "15m", "1mo"),
        ("gold_1h", "GC=F", "1h", "6mo"),
        ("gold_1d", "GC=F", "1d", "2y"),
        ("dxy_1h", "DX-Y.NYB", "1h", "6mo"),
        ("dxy_1d", "DX-Y.NYB", "1d", "2y"),
    ]
    for name, sym, tf, rng in gold_specs:
        data = fetch_yahoo_candles(sym, tf, rng)
        save_candles(data, name)
        stats[name] = len(data)

    return stats


if __name__ == "__main__":
    summary = download_all_datasets()
    for k, v in summary.items():
        print(f"{k}: {v} candles saved")
