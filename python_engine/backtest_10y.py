"""10-Year Historical Multi-Cycle Backtester for APEX v2 (BTC & Gold)."""

from __future__ import annotations

import time
from collections import defaultdict
from datetime import datetime, timezone

import httpx

from backtester import run_backtest
from data_fetcher import DATA_DIR, Candle, fetch_yahoo_candles, load_candles, save_candles
from indicators import BTC_CONFIG, GOLD_CONFIG, compute_signals


def fetch_binance_full_history(
    symbol: str = "BTCUSDT",
    interval: str = "4h",
    start_ms: int = 1502928000000,  # 2017-08-17
) -> list[Candle]:
    """Paginate forward from start_ms to fetch complete Binance spot history."""
    url = "https://api.binance.com/api/v3/klines"
    candles: list[Candle] = []
    cur_start = start_ms

    with httpx.Client(timeout=20.0) as client:
        while True:
            resp = client.get(
                url,
                params={"symbol": symbol, "interval": interval, "startTime": cur_start, "limit": 1000},
            )
            resp.raise_for_status()
            rows = resp.json()
            if not rows:
                break
            for r in rows:
                candles.append(
                    Candle(
                        timestamp=int(r[0] // 1000),
                        open=float(r[1]),
                        high=float(r[2]),
                        low=float(r[3]),
                        close=float(r[4]),
                        volume=float(r[5]),
                    )
                )
            last_open_ms = int(rows[-1][0])
            if len(rows) < 1000:
                break
            cur_start = last_open_ms + 1
            time.sleep(0.05)

    seen = {c.timestamp: c for c in candles}
    return [seen[ts] for ts in sorted(seen.keys())]


def resample_to_higher_tf(candles: list[Candle], mode: str = "W") -> list[Candle]:
    """Resample daily candles to Weekly ('W') or 4H candles to Daily ('D')."""
    buckets: dict[tuple[int, int], list[Candle]] = defaultdict(list)
    for c in candles:
        dt = c.dt_utc
        if mode == "W":
            iso = dt.isocalendar()
            key = (iso.year, iso.week)
        else:
            key = (dt.year, dt.timetuple().tm_yday)
        buckets[key].append(c)

    out: list[Candle] = []
    for key in sorted(buckets.keys()):
        grp = buckets[key]
        out.append(
            Candle(
                timestamp=grp[0].timestamp,
                open=grp[0].open,
                high=max(x.high for x in grp),
                low=min(x.low for x in grp),
                close=grp[-1].close,
                volume=sum(x.volume for x in grp),
            )
        )
    return out


def ensure_10y_datasets() -> None:
    targets = {
        "btc_1d_10y": lambda: fetch_yahoo_candles("BTC-USD", "1d", "10y"),
        "gold_1d_10y": lambda: fetch_yahoo_candles("GC=F", "1d", "10y"),
        "dxy_1d_10y": lambda: fetch_yahoo_candles("DX-Y.NYB", "1d", "10y"),
        "btc_4h_full": lambda: fetch_binance_full_history("BTCUSDT", "4h", 1502928000000),
        "paxg_4h_full": lambda: fetch_binance_full_history("PAXGUSDT", "4h", 1598486400000),
    }
    for name, fn in targets.items():
        path = DATA_DIR / f"{name}.json"
        if not path.exists():
            print(f"Downloading {name}...")
            data = fn()
            save_candles(data, name)
            print(f"  Saved {len(data)} candles ({data[0].dt_utc:%Y-%m-%d} -> {data[-1].dt_utc:%Y-%m-%d})")


def print_yearly_breakdown(title: str, candles: list[Candle], trades: list) -> None:
    by_year: dict[int, list] = defaultdict(list)
    for t in trades:
        yr = candles[t.entry_idx].dt_utc.year
        by_year[yr].append(t)

    print(f"\n  Yearly Breakdown — {title}:")
    print(f"  {'Year':<6} | {'Trades':>6} | {'Win%':>6} | {'Net R':>7} | {'Return%':>8}")
    print("  " + "-" * 45)
    for yr in sorted(by_year.keys()):
        ts = by_year[yr]
        wins = sum(1 for t in ts if t.pnl_r > 0)
        wr = wins / len(ts) * 100.0
        net_r = sum(t.pnl_r for t in ts)
        ret = sum(t.pnl_pct for t in ts)
        print(f"  {yr:<6} | {len(ts):>6} | {wr:>5.1f}% | {net_r:>+7.2f} | {ret:>+7.1f}%")


def main() -> None:
    ensure_10y_datasets()

    btc_1d_10y = load_candles("btc_1d_10y")
    btc_1w_10y = resample_to_higher_tf(btc_1d_10y, "W")

    gold_1d_10y = load_candles("gold_1d_10y")
    gold_1w_10y = resample_to_higher_tf(gold_1d_10y, "W")
    dxy_1d_10y = load_candles("dxy_1d_10y")

    btc_4h_full = load_candles("btc_4h_full")
    btc_1d_from_4h = resample_to_higher_tf(btc_4h_full, "D")

    paxg_4h_full = load_candles("paxg_4h_full")
    paxg_1d_from_4h = resample_to_higher_tf(paxg_4h_full, "D")

    jobs = [
        ("BTC-USD 1D (10 Years, HTF 1W)", btc_1d_10y, BTC_CONFIG, btc_1w_10y, 604800, True, 20, None),
        ("BTCUSDT 4H (9.3 Yrs, HTF 1D)", btc_4h_full, BTC_CONFIG, btc_1d_from_4h, 86400, True, 20, None),
        ("GOLD GC=F 1D (10 Yrs, HTF 1W+DXY)", gold_1d_10y, GOLD_CONFIG, gold_1w_10y, 604800, True, 20, dxy_1d_10y),
        ("GOLD PAXG 4H (6.3 Yrs, HTF 1D+DXY)", paxg_4h_full, GOLD_CONFIG, paxg_1d_from_4h, 86400, True, 20, dxy_1d_10y),
    ]

    print("\n" + "=" * 112)
    print(f"{'Dataset':<36} | {'Span':<11} | {'Trades':>6} | {'Win%':>6} | {'PF':>5} | {'Exp(R)':>6} | {'Ret%':>7} | {'MaxDD%':>6} | {'BestR':>6}")
    print("-" * 112)

    details = []
    for title, data, cfg, htf, htf_sec, w_vwap, sw_lb, dxy in jobs:
        sigs = compute_signals(
            data, cfg, htf_candles=htf, htf_duration_sec=htf_sec,
            weekly_vwap=w_vwap, swing_lookback=sw_lb, dxy_candles=dxy
        )
        rep, trades = run_backtest(title, data, sigs, cfg)
        span = f"{data[0].dt_utc.year}-{data[-1].dt_utc.year}"
        print(
            f"{rep.name:<36} | {span:<11} | {rep.trades:>6} | {rep.win_rate:>5.1f}% | "
            f"{rep.profit_factor:>5.2f} | {rep.expectancy_r:>+6.2f} | {rep.total_return_pct:>+6.1f}% | "
            f"{rep.max_drawdown_pct:>5.1f}% | {rep.max_trade_r:>+5.1f}R"
        )
        details.append((title, data, trades))

    print("=" * 112)
    for title, data, trades in details:
        print_yearly_breakdown(title, data, trades)


if __name__ == "__main__":
    main()
