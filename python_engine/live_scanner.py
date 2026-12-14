"""Live Multi-Timeframe Institutional Scanner for BTC and Gold (XAUUSD / GC=F)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from data_fetcher import fetch_binance_klines, fetch_yahoo_candles
from indicators import BTC_CONFIG, GOLD_CONFIG, compute_signals


def get_active_session(now_utc: datetime) -> str:
    if now_utc.weekday() >= 5:
        return "WEEKEND (Crypto 24/7 | Gold Closed)"
    h = now_utc.hour
    if h < 7:
        base = "ASIAN (TOKYO)"
    elif h < 12:
        base = "LONDON SESSION"
    elif h < 17:
        base = "LONDON + NY OVERLAP"
    elif h < 21:
        base = "NEW YORK SESSION"
    else:
        base = "SYDNEY / ROLLOVER"
    sb = " [ICT SILVER BULLET!]" if h in (8, 15, 19) else ""
    return base + sb


def scan_live(refresh: bool = True) -> None:
    now_utc = datetime.now(timezone.utc)
    print("\n" + "=" * 88)
    print(f"  APEX INSTITUTIONAL CONFLUENCE SCANNER | UTC: {now_utc:%Y-%m-%d %H:%M}")
    print(f"  Active Market Session: {get_active_session(now_utc)}")
    print("=" * 88)

    # Fetch fresh live candles
    btc_15m = fetch_binance_klines("BTCUSDT", "15m", 400)
    btc_1h = fetch_binance_klines("BTCUSDT", "1h", 400)
    btc_4h = fetch_binance_klines("BTCUSDT", "4h", 400)
    btc_1d = fetch_binance_klines("BTCUSDT", "1d", 300)

    gold_15m = fetch_yahoo_candles("GC=F", "15m", "1mo")[-400:]
    gold_1h = fetch_yahoo_candles("GC=F", "1h", "3mo")[-400:]
    gold_1d = fetch_yahoo_candles("GC=F", "1d", "2y")[-300:]
    dxy_1h = fetch_yahoo_candles("DX-Y.NYB", "1h", "3mo")[-400:]

    jobs = [
        ("BTCUSDT 15m (Scalp/Intraday)", btc_15m, BTC_CONFIG, btc_4h, 14400, False, 15, None),
        ("BTCUSDT 1H  (Intraday)", btc_1h, BTC_CONFIG, btc_1d, 86400, False, 18, None),
        ("BTCUSDT 4H  (Swing)", btc_4h, BTC_CONFIG, btc_1d, 86400, True, 20, None),
        ("GOLD GC=F 15m (Intraday)", gold_15m, GOLD_CONFIG, gold_1h, 3600, False, 15, dxy_1h),
        ("GOLD GC=F 1H  (Swing)", gold_1h, GOLD_CONFIG, gold_1d, 86400, False, 18, dxy_1h),
    ]

    for label, data, cfg, htf, htf_sec, w_vwap, sw_lb, dxy in jobs:
        sigs = compute_signals(
            data, cfg, htf_candles=htf, htf_duration_sec=htf_sec,
            weekly_vwap=w_vwap, swing_lookback=sw_lb, dxy_candles=dxy
        )
        # Inspect latest CLOSED candle (-2) and forming candle (-1)
        last_closed = sigs[-2] if len(sigs) >= 2 else sigs[-1]
        htf_str = "BULLISH" if last_closed.htf_bias == 1 else ("BEARISH" if last_closed.htf_bias == -1 else "NEUTRAL")
        sig_str = {
            2: "STRONG BUY",
            1: "BUY",
            0: "WAIT / NO SETUP",
            -1: "SELL",
            -2: "STRONG SELL",
        }[last_closed.signal]

        print(f"\n[{label}] Close: {last_closed.close:,.2f} | Regime: {last_closed.regime} | HTF: {htf_str}")
        print(f"  ADX: {last_closed.adx:.1f} | CHOP: {last_closed.chop:.1f} | Long Score: {last_closed.long_score}/100 | Short Score: {last_closed.short_score}/100")
        print(f"  Vol Profile -> VAL: {last_closed.val:,.2f} | POC: {last_closed.poc:,.2f} | VAH: {last_closed.vah:,.2f}")
        print(f"  Status: {sig_str}" + (f" ({last_closed.setup_type})" if last_closed.setup_type else ""))
        if last_closed.signal != 0:
            print(
                f"  Levels -> SL: {last_closed.sl_price:,.2f} | TP1: {last_closed.tp1_price:,.2f} | "
                f"TP2: {last_closed.tp2_price:,.2f} | TP3: {last_closed.tp3_price:,.2f}"
            )
            print(f"  Factors -> {', '.join(last_closed.reasons)}")

    print("\n" + "=" * 88)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run APEX Institutional Live Scanner")
    parser.parse_args()
    scan_live()
