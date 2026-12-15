"""Localhost Web Chart + APEX v4 PRO + Liquidation Heatmap + Demo Auto-Bot Server."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from backtester import run_backtest
from broker_connector import BrokerConnector
from candle_forensics import analyze_candle_forensics
from chart_patterns import detect_chart_patterns
from data_fetcher import Candle, DATA_DIR, fetch_binance_klines, fetch_yahoo_candles, load_candles, save_candles
from indicators import BTC_CONFIG, GOLD_CONFIG, compute_signals
from liq_engine import compute_chart_overlays, fetch_real_futures_liquidity
from live_scanner import get_active_session
from news_engine import get_news_feed
from paper_broker import DemoPaperBroker
from pine_runner import PRESET_SCRIPTS, PineCompileError, run_pine_script
from symbol_catalog import AssetSpec, get_asset_config, list_catalog, resolve_symbol, search_symbols, supports_leverage_liq
from trade_admin import evaluate_admin_verdict

UI_PATH = ENGINE_DIR / "web_ui.html"
PINE_SCRIPTS_PATH = DATA_DIR / "pine_scripts.json"
_LOCK = threading.Lock()
_CACHE: dict[tuple[str, str, int], tuple[float, dict]] = {}
_FORENSIC_CACHE: dict[tuple[str, str, int], tuple[list[Candle], list, dict, AssetSpec, str, str]] = {}
_FEED_CACHE: dict[tuple[str, str], tuple[float, list[Candle]]] = {}
_REFRESHING: set[tuple[str, str, int]] = set()
_MARKS: dict[str, float] = {}
_BROKER = DemoPaperBroker()
_EXT_BROKER = BrokerConnector()


SUPPORTED_TFS = ("1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "1d", "1w", "1M")

HTF_SPEC = {
    "1m": ("1h", 3600, False, 16),
    "3m": ("1h", 3600, False, 18),
    "5m": ("1h", 3600, False, 18),
    "15m": ("1h", 3600, False, 20),
    "30m": ("4h", 14400, False, 20),
    "1h": ("1d", 86400, False, 22),
    "2h": ("1d", 86400, False, 22),
    "4h": ("1d", 86400, True, 22),
    "1d": ("1w", 604800, True, 24),
    "1w": ("1w", 604800, True, 24),
    "1M": ("1M", 2592000, True, 24),
}

GOLD_YAHOO_SPEC = {
    "1m": ("1m", "5d", None),
    "3m": ("1m", "5d", 180),
    "5m": ("5m", "1mo", None),
    "15m": ("15m", "60d", None),
    "30m": ("30m", "60d", None),
    "1h": ("1h", "1y", None),
    "2h": ("1h", "1y", 7200),
    "4h": ("1h", "1y", 14400),
    "1d": ("1d", "5y", None),
    "1w": ("1wk", "10y", None),
    "1M": ("1mo", "max", None),
}


def _aggregate_candles(candles: list[Candle], step_sec: int) -> list[Candle]:
    buckets: dict[int, list[Candle]] = {}
    for c in candles:
        b_ts = (c.timestamp // step_sec) * step_sec
        buckets.setdefault(b_ts, []).append(c)
    out: list[Candle] = []
    for ts in sorted(buckets.keys()):
        grp = buckets[ts]
        out.append(
            Candle(
                timestamp=ts,
                open=grp[0].open,
                high=max(x.high for x in grp),
                low=min(x.low for x in grp),
                close=grp[-1].close,
                volume=sum(x.volume for x in grp),
            )
        )
    return out


def _safe_cache_name(ticker: str, tf: str) -> str:
    return f"live_{re.sub(r'[^A-Za-z0-9_-]', '_', ticker)}_{tf}"


def _canonical_sym_label(raw_symbol: str, spec: AssetSpec) -> str:
    up = (raw_symbol or "").strip().upper()
    if up in ("GOLD", "XAUUSD", "GC=F"):
        return "GOLD"
    if up in ("BTC", "BTCUSD", "BTCUSDT"):
        return "BTC"
    return spec.key


def _get_feed_cached(key: tuple[str, str], ttl_sec: float) -> list[Candle] | None:
    now = time.time()
    with _LOCK:
        hit = _FEED_CACHE.get(key)
        if hit and (now - hit[0]) < ttl_sec:
            return hit[1]
    return None


def _set_feed_cached(key: tuple[str, str], data: list[Candle]) -> None:
    if not data:
        return
    with _LOCK:
        _FEED_CACHE[key] = (time.time(), data)


def _load_market_data(spec: AssetSpec, tf: str, use_live: bool) -> tuple[list[Candle], list[Candle], list[Candle] | None, str]:
    """Fetch live Binance/Yahoo candles for ANY symbol across 1m..1M with HTF/DXY cache & fallback."""
    is_gold = spec.key in ("GC=F", "SI=F") or "XAU" in spec.display
    source = "CACHED"
    htf_tf, _, _, _ = HTF_SPEC[tf]

    if use_live:
        try:
            cached_htf = _get_feed_cached((spec.key, f"htf_{htf_tf}"), 300.0)
            cached_dxy = _get_feed_cached(("DX-Y.NYB", "1h"), 600.0) if is_gold else None
            with ThreadPoolExecutor(max_workers=3) as pool:
                if spec.feed_type == "binance":
                    if tf == "1M":
                        bars_n = 180
                    elif tf == "1w":
                        bars_n = 400
                    else:
                        bars_n = 1000
                    f_main = pool.submit(fetch_binance_klines, spec.key, tf, bars_n)
                    f_htf = None if cached_htf is not None else pool.submit(fetch_binance_klines, spec.key, htf_tf, 400)
                    main = f_main.result(timeout=20)
                    htf = cached_htf if cached_htf is not None else f_htf.result(timeout=20)
                    if cached_htf is None and htf:
                        _set_feed_cached((spec.key, f"htf_{htf_tf}"), htf)
                    if main:
                        save_candles(main, _safe_cache_name(spec.key, tf))
                    return main, htf, None, f"LIVE (Binance {spec.key})"
                else:
                    y_tf, y_rng, agg_sec = GOLD_YAHOO_SPEC[tf]
                    htf_y_tf, htf_y_rng, htf_agg = GOLD_YAHOO_SPEC[htf_tf]
                    f_main = pool.submit(fetch_yahoo_candles, spec.key, y_tf, y_rng)
                    f_htf = None if cached_htf is not None else pool.submit(fetch_yahoo_candles, spec.key, htf_y_tf, htf_y_rng)
                    f_dxy = None if (not is_gold or cached_dxy is not None) else pool.submit(fetch_yahoo_candles, "DX-Y.NYB", "1h", "1y")
                    raw_main = f_main.result(timeout=20)
                    main = (_aggregate_candles(raw_main, agg_sec) if agg_sec else raw_main)[-1000:]
                    if cached_htf is not None:
                        htf = cached_htf
                    else:
                        raw_htf = f_htf.result(timeout=20)
                        htf = (_aggregate_candles(raw_htf, htf_agg) if htf_agg else raw_htf)[-800:]
                        _set_feed_cached((spec.key, f"htf_{htf_tf}"), htf)
                    if not is_gold:
                        dxy = None
                    elif cached_dxy is not None:
                        dxy = cached_dxy
                    else:
                        dxy = f_dxy.result(timeout=20)[-2000:]
                        _set_feed_cached(("DX-Y.NYB", "1h"), dxy)
                    if main and htf:
                        save_candles(main, _safe_cache_name(spec.key, tf))
                        return main, htf, dxy, f"LIVE (Yahoo {spec.display})"
        except Exception:
            source = "CACHED (Offline Fallback)"

    # Fallback cache
    try:
        main = load_candles(_safe_cache_name(spec.key, tf))[-2500:]
        source = "LIVE CACHE"
        htf = main
        dxy = load_candles("dxy_1h")[-2000:] if is_gold else None
        return main, htf, dxy, source
    except FileNotFoundError:
        pass

    if spec.key not in ("BTCUSDT", "GC=F"):
        raise RuntimeError(f"Live market feed unavailable for {spec.display} ({spec.key})")

    pfx = "gold" if is_gold else "btc"
    if not is_gold:
        if tf in ("1m", "3m", "5m", "15m", "30m"):
            main = load_candles("btc_15m")[-1500:]
        elif tf in ("1h", "2h"):
            raw = load_candles("btc_1h")
            main = (_aggregate_candles(raw, 7200) if tf == "2h" else raw)[-2000:]
        elif tf == "4h":
            main = load_candles("btc_4h_full")[-2000:]
        elif tf == "1d":
            main = load_candles("btc_1d_10y")[-1500:]
        else:
            raw = load_candles("btc_1d_10y")
            main = _aggregate_candles(raw, 604800 if tf == "1w" else 2592000)[-520:]
    else:
        if tf in ("1m", "3m", "5m", "15m", "30m"):
            main = load_candles("gold_15m")[-2000:]
        elif tf in ("1h", "2h", "4h"):
            raw = load_candles("gold_1h")
            step = 7200 if tf == "2h" else (14400 if tf == "4h" else None)
            main = (_aggregate_candles(raw, step) if step else raw)[-2500:]
        elif tf == "1d":
            main = load_candles("gold_1d_10y")[-1500:]
        else:
            raw = load_candles("gold_1d_10y")
            main = _aggregate_candles(raw, 604800 if tf == "1w" else 2592000)[-520:]

    htf = load_candles(f"{pfx}_1h")[-800:] if htf_tf == "1h" else (load_candles("btc_4h_full")[-800:] if (not is_gold and htf_tf == "4h") else load_candles(f"{pfx}_1d_10y")[-800:])
    dxy = load_candles("dxy_1h")[-2000:] if is_gold else None
    return main, htf, dxy, source


def _trigger_swr_refresh(symbol: str, tf: str, strict_weinstein: bool, cache_key: tuple[str, str, int]) -> None:
    with _LOCK:
        if cache_key in _REFRESHING:
            return
        _REFRESHING.add(cache_key)

    def _run() -> None:
        try:
            build_chart_payload(symbol=symbol, tf=tf, use_live=True, strict_weinstein=strict_weinstein, force_refresh=True)
        except Exception:
            pass
        finally:
            with _LOCK:
                _REFRESHING.discard(cache_key)

    threading.Thread(target=_run, daemon=True).start()


def _compute_live_signal_state(
    candles: list[Candle],
    sig: object,
    st_vals: list[float],
    st_dirs: list[int],
) -> dict:
    """Replay active signal through subsequent bars so chart/HUD show live BE / Trail SL."""
    d = 1 if sig.signal > 0 else -1
    risk_dist = abs(sig.close - sig.sl_price)
    if risk_dist <= 0 or sig.index + 1 >= len(candles):
        return {
            "sl": sig.sl_price,
            "initial_sl": sig.sl_price,
            "is_open": True,
            "be_locked": False,
            "tp1_hit": False,
            "status": "OPEN",
        }

    entry_idx = sig.index + 1
    entry = candles[entry_idx].open
    initial_sl = entry - d * risk_dist
    current_sl = initial_sl
    tp1 = entry + d * 1.5 * risk_dist
    be_locked = False
    tp1_hit = False

    for j in range(entry_idx, len(candles)):
        b = candles[j]
        hit_sl = (b.low <= current_sl) if d == 1 else (b.high >= current_sl)
        if hit_sl:
            status = "CLOSED (RUNNER)" if tp1_hit else ("CLOSED (BE LOCK)" if be_locked else "CLOSED (SL)")
            return {
                "sl": current_sl,
                "initial_sl": initial_sl,
                "is_open": False,
                "be_locked": be_locked,
                "tp1_hit": tp1_hit,
                "status": status,
            }

        mfe_r = ((b.high - entry) / risk_dist) if d == 1 else ((entry - b.low) / risk_dist)
        if not tp1_hit and mfe_r >= 1.10:
            lvl = entry + d * 0.25 * risk_dist
            if (d == 1 and lvl > current_sl) or (d == -1 and lvl < current_sl):
                current_sl = lvl
                be_locked = True
        if mfe_r >= 2.40:
            lvl = entry + d * 1.00 * risk_dist
            if (d == 1 and lvl > current_sl) or (d == -1 and lvl < current_sl):
                current_sl = lvl
                be_locked = True

        hit_tp1 = (b.high >= tp1) if d == 1 else (b.low <= tp1)
        if not tp1_hit and hit_tp1:
            tp1_hit = True
            be_locked = True
            lvl = entry + d * 0.15 * risk_dist
            if (d == 1 and lvl > current_sl) or (d == -1 and lvl < current_sl):
                current_sl = lvl

        if tp1_hit:
            if st_dirs[j] == d:
                if (d == 1 and st_vals[j] > current_sl) or (d == -1 and st_vals[j] < current_sl):
                    current_sl = st_vals[j]
            elif j > entry_idx + 2:
                return {
                    "sl": current_sl,
                    "initial_sl": initial_sl,
                    "is_open": False,
                    "be_locked": be_locked,
                    "tp1_hit": tp1_hit,
                    "status": "CLOSED (RUNNER)",
                }

    status = "RUNNER" if tp1_hit else ("BE LOCKED" if be_locked else "OPEN")
    return {
        "sl": current_sl,
        "initial_sl": initial_sl,
        "is_open": True,
        "be_locked": be_locked,
        "tp1_hit": tp1_hit,
        "status": status,
    }


def build_chart_payload(
    symbol: str = "GOLD",
    tf: str = "15m",
    use_live: bool = True,
    strict_weinstein: bool = False,
    force_refresh: bool = False,
) -> dict:
    spec = resolve_symbol(symbol)
    sym_label = _canonical_sym_label(symbol, spec)
    tf = tf if tf in SUPPORTED_TFS else ("15m" if spec.tight_liq else "1h")
    cache_key = (spec.key, tf, 1 if strict_weinstein else 0)

    now = time.time()
    if not force_refresh:
        with _LOCK:
            if cache_key in _CACHE:
                ts_cached, cached_data = _CACHE[cache_key]
                age = now - ts_cached
                ttl = 25.0 if (use_live and spec.feed_type == "binance") else (90.0 if use_live else 300.0)
                if age < ttl:
                    cached_copy = dict(cached_data)
                    cached_copy["demo"] = _BROKER.get_snapshot(_MARKS)
                    return cached_copy
                if use_live and age < 300.0:
                    cached_copy = dict(cached_data)
                    cached_copy["demo"] = _BROKER.get_snapshot(_MARKS)
                    threading.Thread(
                        target=_trigger_swr_refresh,
                        args=(symbol, tf, strict_weinstein, cache_key),
                        daemon=True,
                    ).start()
                    return cached_copy

    # Instant disk-cache first serve only if reasonably fresh; otherwise fetch live immediately
    if use_live and not force_refresh:
        try:
            disk_candles = load_candles(_safe_cache_name(spec.key, tf))
            step_sec = tf_sec if "tf_sec" in locals() else 3600
            is_fresh = bool(disk_candles) and (now - disk_candles[-1].timestamp) <= max(7200, step_sec * 3)
            if is_fresh:
                threading.Thread(
                    target=_trigger_swr_refresh,
                    args=(symbol, tf, strict_weinstein, cache_key),
                    daemon=True,
                ).start()
                use_live_now = False
            else:
                use_live_now = True
        except FileNotFoundError:
            use_live_now = True
    else:
        use_live_now = use_live

    candles, htf_candles, dxy_candles, data_source = _load_market_data(spec, tf, use_live_now)
    cfg = get_asset_config(spec)
    _, htf_sec, weekly_vwap, sw_lb = HTF_SPEC[tf]
    prec = max(4, spec.decimals)

    signals = compute_signals(
        candles,
        cfg,
        htf_candles=htf_candles,
        htf_duration_sec=htf_sec,
        weekly_vwap=weekly_vwap,
        swing_lookback=sw_lb,
        dxy_candles=dxy_candles,
        strict_weinstein=strict_weinstein,
    )
    enable_liq = supports_leverage_liq(spec)
    real_liq = fetch_real_futures_liquidity(spec.key, candles[-1].close) if (enable_liq and use_live) else None
    overlays = compute_chart_overlays(candles, is_gold=spec.tight_liq, enable_liq=enable_liq, real_liq=real_liq)
    chart_patterns = detect_chart_patterns(candles, lookback_bars=260, max_patterns=4)
    news_snap = get_news_feed() if use_live else None
    signals, admin_verdict = evaluate_admin_verdict(candles, signals, chart_patterns, news_feed=news_snap)
    report, bt_trades = run_backtest(f"{spec.display} {tf}", candles, signals, cfg)

    with _LOCK:
        _MARKS[sym_label] = candles[-1].close
        _BROKER.sync_auto_bot(
            symbol=sym_label,
            candles=candles,
            signals=signals,
            st_vals=overlays["supertrend"],
            st_dirs=overlays["st_dir"],
        )
        demo_snap = _BROKER.get_snapshot(_MARKS)

    last_closed = signals[-2] if len(signals) >= 2 else signals[-1]
    last_sig_bar = next((s for s in reversed(signals[:-1]) if s.signal != 0), None)
    last_sig_state = (
        _compute_live_signal_state(candles, last_sig_bar, overlays["supertrend"], overlays["st_dir"])
        if last_sig_bar is not None
        else None
    )

    sig_markers = []
    for s in signals:
        if s.signal != 0:
            sig_markers.append({
                "timestamp": s.timestamp,
                "signal": s.signal,
                "setup_type": s.setup_type,
                "score": s.long_score if s.signal > 0 else s.short_score,
                "price": round(s.close, prec),
                "sl": round(s.sl_price, prec),
                "tp1": round(s.tp1_price, prec),
                "tp2": round(s.tp2_price, prec),
                "tp3": round(s.tp3_price, prec),
            })

    candle_rows = [
        {
            "time": c.timestamp,
            "open": round(c.open, prec),
            "high": round(c.high, prec),
            "low": round(c.low, prec),
            "close": round(c.close, prec),
            "volume": round(c.volume, 2),
        }
        for c in candles
    ]

    ema21_rows = [{"time": candles[i].timestamp, "value": round(overlays["ema21"][i], prec)} for i in range(len(candles))]
    ema50_rows = [{"time": candles[i].timestamp, "value": round(overlays["ema50"][i], prec)} for i in range(len(candles))]
    ema200_rows = [{"time": candles[i].timestamp, "value": round(overlays["ema200"][i], prec)} for i in range(len(candles))]
    poc_rows = [
        {"time": candles[i].timestamp, "value": round(signals[i].poc, prec)}
        for i in range(len(candles))
        if signals[i].poc > 0
    ]

    payload = {
        "symbol": sym_label,
        "ticker": spec.key,
        "display": spec.display,
        "name": spec.name,
        "category": spec.category,
        "feed_type": spec.feed_type,
        "decimals": spec.decimals,
        "supports_liq": enable_liq,
        "tf": tf,
        "data_source": data_source,
        "last_price": round(candles[-1].close, prec),
        "last_bar_ts": candles[-1].timestamp,
        "candles": candle_rows,
        "ema21": ema21_rows,
        "ema50": ema50_rows,
        "ema200": ema200_rows,
        "poc": poc_rows,
        "signal_markers": sig_markers[-60:],
        "liq_clusters": overlays["clusters"],
        "ob_zones": overlays["ob_zones"],
        "chart_patterns": chart_patterns,
        "liq_sweeps": overlays["sweep_markers"],
        "sweep_log": overlays["sweep_log"],
        "liq_summary": overlays["liq_summary"],
        "hud": {
            "regime": last_closed.regime,
            "adx": round(last_closed.adx, 1),
            "chop": round(last_closed.chop, 1),
            "htf_bias": last_closed.htf_bias,
            "long_score": last_closed.long_score,
            "short_score": last_closed.short_score,
            "poc": round(last_closed.poc, prec),
            "vah": round(last_closed.vah, prec),
            "val": round(last_closed.val, prec),
            "session": get_active_session(datetime.now(timezone.utc)),
            "admin": admin_verdict,
            "last_signal": {
                "direction": (1 if last_sig_bar.signal > 0 else -1),
                "setup": last_sig_bar.setup_type,
                "score": last_sig_bar.long_score if last_sig_bar.signal > 0 else last_sig_bar.short_score,
                "entry": round(last_sig_bar.close, prec),
                "sl": round(last_sig_state["sl"], prec),
                "initial_sl": round(last_sig_state["initial_sl"], prec),
                "is_open": last_sig_state["is_open"],
                "be_locked": last_sig_state["be_locked"],
                "tp1_hit": last_sig_state["tp1_hit"],
                "status": last_sig_state["status"],
                "tp1": round(last_sig_bar.tp1_price, prec),
                "tp2": round(last_sig_bar.tp2_price, prec),
                "tp3": round(last_sig_bar.tp3_price, prec),
                "ts": last_sig_bar.timestamp,
            } if last_sig_bar else None,
        },
        "backtest_summary": {
            "trades": report.trades,
            "win_rate": round(report.win_rate, 1),
            "profit_factor": round(report.profit_factor, 2),
            "expectancy_r": round(report.expectancy_r, 2),
            "total_return_pct": round(report.total_return_pct, 1),
            "max_drawdown_pct": round(report.max_drawdown_pct, 1),
        },
        "backtest_trades": [
            {
                "dir": "LONG" if t.direction == 1 else "SHORT",
                "setup": t.setup_type,
                "score": t.score,
                "entry": round(t.entry_price, prec),
                "exit": round(t.exit_price, prec),
                "pnl_r": round(t.pnl_r, 2),
                "reason": t.exit_reason,
                "entry_ts": candles[t.entry_idx].timestamp,
                "exit_ts": candles[t.exit_idx].timestamp,
            }
            for t in reversed(bt_trades[-25:])
        ],
        "demo": demo_snap,
    }

    with _LOCK:
        _FORENSIC_CACHE[cache_key] = (candles, signals, overlays, spec, sym_label, tf)
        if use_live:
            _CACHE[cache_key] = (now, payload)
    return payload


def explain_candle(
    symbol: str = "BTC",
    tf: str = "1h",
    ts: int | None = None,
    bar_idx: int | None = None,
    strict_weinstein: bool = False,
) -> dict:
    spec = resolve_symbol(symbol)
    tf = tf if tf in SUPPORTED_TFS else ("15m" if spec.tight_liq else "1h")
    cache_key = (spec.key, tf, 1 if strict_weinstein else 0)
    with _LOCK:
        cached = _FORENSIC_CACHE.get(cache_key)
    if not cached:
        build_chart_payload(symbol=symbol, tf=tf, use_live=True, strict_weinstein=strict_weinstein)
        with _LOCK:
            cached = _FORENSIC_CACHE.get(cache_key)
    if not cached:
        raise RuntimeError("No cached candle dataset found")
    candles, signals, overlays, spec, sym_label, tf = cached
    return analyze_candle_forensics(
        candles=candles,
        signals=signals,
        overlays=overlays,
        target_ts=ts,
        bar_idx=bar_idx,
        symbol=sym_label,
        tf=tf,
        decimals=spec.decimals,
    )


def fetch_live_tick(symbol: str = "BTC", tf: str = "15m") -> dict:
    """Fast 1-request latest-candle tick for real-time chart updates across any symbol & 1m..1M."""
    spec = resolve_symbol(symbol)
    sym_label = _canonical_sym_label(symbol, spec)
    tf = tf if tf in SUPPORTED_TFS else ("15m" if spec.tight_liq else "1h")
    prec = max(4, spec.decimals)
    bars: list[Candle] = []
    source = "CACHED"
    if spec.feed_type == "binance":
        bars = fetch_binance_klines(spec.key, tf, 2)
        source = f"LIVE (Binance {spec.key})"
    else:
        y_tf, _, agg_sec = GOLD_YAHOO_SPEC[tf]
        y_rng = "1d" if y_tf in ("1m", "5m", "15m", "30m") else ("5d" if y_tf == "1h" else "1mo")
        raw = fetch_yahoo_candles(spec.key, y_tf, y_rng)
        bars = (_aggregate_candles(raw, agg_sec) if agg_sec else raw)[-2:]
        source = f"LIVE (Yahoo {spec.display})"
    if not bars:
        raise RuntimeError("No tick candles returned")
    latest = bars[-1]
    with _LOCK:
        _MARKS[sym_label] = latest.close
        demo_snap = _BROKER.get_snapshot(_MARKS)
    return {
        "symbol": sym_label,
        "tf": tf,
        "source": source,
        "last_price": round(latest.close, prec),
        "bar": {
            "time": latest.timestamp,
            "open": round(latest.open, prec),
            "high": round(latest.high, prec),
            "low": round(latest.low, prec),
            "close": round(latest.close, prec),
            "volume": round(latest.volume, 2),
        },
        "demo": demo_snap,
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return  # Keep terminal clean

    def _send_json(self, data: dict, status: int = 200) -> None:
        raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
        accept_enc = self.headers.get("Accept-Encoding", "")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        if "gzip" in accept_enc and len(raw) > 1024:
            body = gzip.compress(raw, compresslevel=4)
            self.send_header("Content-Encoding", "gzip")
        else:
            body = raw
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw_html = UI_PATH.read_bytes()
            accept_enc = self.headers.get("Accept-Encoding", "")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            if "gzip" in accept_enc:
                html = gzip.compress(raw_html, compresslevel=4)
                self.send_header("Content-Encoding", "gzip")
            else:
                html = raw_html
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/health":
            self._send_json({"ok": True})
            return

        if parsed.path == "/api/symbols":
            qs = parse_qs(parsed.query)
            q = qs.get("q", [""])[0]
            cat = qs.get("cat", ["ALL"])[0]
            remote = qs.get("remote", ["1"])[0] != "0"
            items = search_symbols(q, allow_remote=remote) if q else list_catalog(cat)
            self._send_json({"items": items})
            return

        if parsed.path == "/api/tick":
            qs = parse_qs(parsed.query)
            symbol = qs.get("symbol", ["BTC"])[0]
            tf = qs.get("tf", ["15m"])[0]
            try:
                self._send_json(fetch_live_tick(symbol=symbol, tf=tf))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if parsed.path == "/api/chart":
            qs = parse_qs(parsed.query)
            symbol = qs.get("symbol", ["GOLD"])[0]
            tf = qs.get("tf", ["15m"])[0]
            use_live = qs.get("live", ["1"])[0] != "0"
            strict_w = qs.get("weinstein", ["0"])[0] == "1"
            try:
                payload = build_chart_payload(symbol=symbol, tf=tf, use_live=use_live, strict_weinstein=strict_w)
                self._send_json(payload)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if parsed.path == "/api/demo":
            with _LOCK:
                snap = _BROKER.get_snapshot(_MARKS)
            self._send_json(snap)
            return

        if parsed.path == "/api/pine/presets":
            saved = {}
            if PINE_SCRIPTS_PATH.exists():
                try:
                    saved = json.loads(PINE_SCRIPTS_PATH.read_text(encoding="utf-8"))
                except Exception:
                    saved = {}
            self._send_json({"presets": PRESET_SCRIPTS, "saved": saved})
            return

        if parsed.path == "/api/broker":
            with _LOCK:
                st = _EXT_BROKER.get_public_status()
            self._send_json(st)
            return

        if parsed.path == "/api/news":
            qs = parse_qs(parsed.query)
            cat = qs.get("cat", ["ALL"])[0]
            force = qs.get("force", ["0"])[0] == "1"
            try:
                self._send_json(get_news_feed(category=cat, force=force))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if parsed.path == "/api/candle_explain":
            qs = parse_qs(parsed.query)
            symbol = qs.get("symbol", ["BTC"])[0]
            tf = qs.get("tf", ["1h"])[0]
            strict_w = qs.get("weinstein", ["0"])[0] == "1"
            ts_raw = qs.get("ts", [None])[0]
            idx_raw = qs.get("idx", [None])[0]
            try:
                ts_val = int(float(ts_raw)) if ts_raw not in (None, "", "null", "undefined") else None
                idx_val = int(idx_raw) if idx_raw not in (None, "", "null", "undefined") else None
                self._send_json(explain_candle(symbol=symbol, tf=tf, ts=ts_val, bar_idx=idx_val, strict_weinstein=strict_w))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON"}, status=400)
            return

        if parsed.path == "/api/pine/run":
            sym = str(body.get("symbol", "GOLD"))
            tf = str(body.get("tf", "15m"))
            code = str(body.get("code", ""))
            try:
                spec = resolve_symbol(sym)
                tf = tf if tf in SUPPORTED_TFS else ("15m" if spec.tight_liq else "1h")
                candles, _, _, _ = _load_market_data(spec, tf, use_live=True)
                res = run_pine_script(code, candles, decimals=spec.decimals)
                self._send_json(res)
            except PineCompileError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if parsed.path == "/api/pine/save":
            name = str(body.get("name", "")).strip()
            code = str(body.get("code", ""))
            if not name:
                self._send_json({"error": "Script name required"}, status=400)
                return
            saved = {}
            if PINE_SCRIPTS_PATH.exists():
                try:
                    saved = json.loads(PINE_SCRIPTS_PATH.read_text(encoding="utf-8"))
                except Exception:
                    saved = {}
            saved[name] = code
            PINE_SCRIPTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            PINE_SCRIPTS_PATH.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            self._send_json({"ok": True, "saved": saved})
            return

        if parsed.path == "/api/broker/config":
            try:
                with _LOCK:
                    st = _EXT_BROKER.update_config(body)
                self._send_json(st)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if parsed.path == "/api/broker/test":
            with _LOCK:
                st = _EXT_BROKER.test_connection()
            self._send_json(st)
            return

        if parsed.path == "/api/broker/order":
            sym = str(body.get("symbol", "GOLD"))
            tf = str(body.get("tf", "15m"))
            side = str(body.get("side", "BUY")).upper()
            try:
                payload = build_chart_payload(symbol=sym, tf=tf, use_live=True)
                price = float(payload["last_price"])
                c_rows = payload["candles"]
                recent = c_rows[-14:]
                avg_rng = sum(x["high"] - x["low"] for x in recent) / max(1, len(recent))
                r_dist = max(avg_rng * 1.5, price * 0.001)
                d = 1 if side == "BUY" else -1
                sl_p = price - d * r_dist
                tp1_p = price + d * 1.5 * r_dist
                with _LOCK:
                    order_rec = _EXT_BROKER.dispatch_order(payload["ticker"], side, price, sl=sl_p, tp1=tp1_p)
                    st = _EXT_BROKER.get_public_status()
                self._send_json({"ok": True, "order": order_rec, "broker": st})
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if parsed.path != "/api/demo/action":
            self._send_json({"error": "Not found"}, status=404)
            return

        action = body.get("action")
        symbol = str(body.get("symbol", "GOLD")).upper()
        tf = str(body.get("tf", "15m"))

        with _LOCK:
            if action == "reset":
                bal = float(body.get("balance", 1000.0))
                rp = body.get("risk_pct")
                snap = _BROKER.reset(balance=bal, risk_pct=float(rp) if rp is not None else None)
                self._send_json(snap)
                return

            if action == "config":
                auto_bot = body.get("auto_bot")
                rp = body.get("risk_pct")
                snap = _BROKER.set_config(auto_bot=auto_bot, risk_pct=float(rp) if rp is not None else None)
                self._send_json(snap)
                return

            if action == "close_all":
                sym_label = _canonical_sym_label(symbol, resolve_symbol(symbol))
                mark = _MARKS.get(sym_label, 0.0)
                if mark > 0:
                    _BROKER.close_symbol_positions(sym_label, mark, reason="MANUAL")
                else:
                    _BROKER.close_symbol_positions(None, 0.0, reason="MANUAL")
                snap = _BROKER.get_snapshot(_MARKS)
                self._send_json(snap)
                return

        if action in ("buy", "sell"):
            payload = build_chart_payload(symbol=symbol, tf=tf, use_live=bool(body.get("live", False)))
            sym_label = payload["symbol"]
            price = float(payload["last_price"])
            c_rows = payload["candles"]
            recent = c_rows[-14:]
            avg_rng = sum(x["high"] - x["low"] for x in recent) / max(1, len(recent))
            sl_mult = 1.45 if sym_label == "GOLD" else 1.65
            r_dist = max(avg_rng * sl_mult, price * 0.001)
            d = 1 if action == "buy" else -1
            with _LOCK:
                _BROKER.open_trade(
                    symbol=sym_label,
                    direction=d,
                    entry_price=price,
                    sl_price=price - d * r_dist,
                    tp1_price=price + d * 1.5 * r_dist,
                    tp2_price=price + d * 3.0 * r_dist,
                    tp3_price=price + d * 5.0 * r_dist,
                    setup_type="MANUAL",
                    entry_ts=int(payload["last_bar_ts"]),
                )
                ext_msg = ""
                if _EXT_BROKER.state["broker_type"] != "PAPER" and _EXT_BROKER.state.get("armed"):
                    try:
                        _EXT_BROKER.dispatch_order(payload["ticker"], action.upper(), price, sl=price - d * r_dist, tp1=price + d * 1.5 * r_dist)
                        ext_msg = _EXT_BROKER.state["last_status"]
                    except Exception as exc:
                        ext_msg = f"External Broker Error: {exc}"
                snap = _BROKER.get_snapshot(_MARKS)
                if ext_msg:
                    snap["broker_notice"] = ext_msg
            self._send_json(snap)
            return

        self._send_json({"error": f"Unknown action: {action}"}, status=400)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), DashboardHandler)


def _start_prewarm_thread() -> None:
    def _warm_one(sym: str, tf: str) -> None:
        try:
            build_chart_payload(symbol=sym, tf=tf, use_live=True)
        except Exception:
            pass

    def _worker() -> None:
        jobs = [
            ("GOLD", "15m"), ("BTC", "1h"), ("ETHUSDT", "1h"), ("SOLUSDT", "1h"),
            ("EURUSD=X", "15m"), ("GBPUSD=X", "15m"), ("USDINR=X", "15m"),
            ("^NSEI", "15m"), ("^NSEBANK", "15m"), ("NVDA", "15m"), ("RELIANCE.NS", "15m"),
            ("GOLD", "1h"), ("BTC", "4h"),
        ]
        while True:
            try:
                get_news_feed("ALL", force=False)
            except Exception:
                pass
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda j: _warm_one(j[0], j[1]), jobs))
            time.sleep(50.0)

    threading.Thread(target=_worker, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description="APEX v4 Local Web Chart & Demo Bot")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    _start_prewarm_thread()
    server = create_server(args.host, args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"APEX v4 PRO Live Terminal running at {url}")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down APEX v4 Terminal...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
