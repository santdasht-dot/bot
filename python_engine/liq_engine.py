"""Liquidation Cluster Proxy, Sweep/Cascade Tracker, and Chart Overlay Series."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from data_fetcher import _SHARED_CLIENT, Candle
from indicators import _compute_supertrend, _compute_tr, _ema, _rma

_FAPI_LOCK = threading.Lock()
_FAPI_CACHE: dict[str, tuple[float, dict]] = {}


def _fmt_usd_compact(usd: float) -> str:
    if usd >= 1e9:
        return f"${usd / 1e9:.2f}B"
    if usd >= 1e6:
        return f"${usd / 1e6:.1f}M"
    if usd >= 1e3:
        return f"${usd / 1e3:.0f}K"
    return f"${usd:.0f}"


def resolve_fapi_symbol(symbol_key: str) -> str | None:
    """Map chart symbol key to Binance USDT-M Perpetual symbol for real OI & depth data."""
    up = (symbol_key or "").strip().upper()
    if up in ("GC=F", "XAUUSD", "GOLD"):
        return "XAUUSDT"
    if up.endswith("USDT"):
        return up
    return None


def fetch_real_futures_liquidity(symbol_key: str, chart_last_price: float = 0.0) -> dict | None:
    """Fetch live Binance Futures Open Interest, Top L/S Ratio, Funding & Orderbook Liquidity Walls."""
    fapi_sym = resolve_fapi_symbol(symbol_key)
    if not fapi_sym:
        return None

    now = time.time()
    with _FAPI_LOCK:
        cached = _FAPI_CACHE.get(fapi_sym)
        if cached and (now - cached[0]) < 45.0:
            return cached[1]

    base = "https://fapi.binance.com"

    def _get_json(path: str):
        resp = _SHARED_CLIENT.get(base + path, timeout=5.0)
        resp.raise_for_status()
        return resp.json()

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            f_oi = pool.submit(_get_json, f"/futures/data/openInterestHist?symbol={fapi_sym}&period=15m&limit=2")
            f_ls = pool.submit(_get_json, f"/futures/data/topLongShortPositionRatio?symbol={fapi_sym}&period=15m&limit=2")
            f_pm = pool.submit(_get_json, f"/fapi/v1/premiumIndex?symbol={fapi_sym}")
            f_dp = pool.submit(_get_json, f"/fapi/v1/depth?symbol={fapi_sym}&limit=500")
            oi_rows = f_oi.result(timeout=6.0)
            ls_rows = f_ls.result(timeout=6.0)
            pm = f_pm.result(timeout=6.0)
            dp = f_dp.result(timeout=6.0)
    except Exception:
        return None

    mark_px = float(pm.get("markPrice") or 0.0)
    if mark_px <= 0:
        return None
    scale = (chart_last_price / mark_px) if chart_last_price > 0 else 1.0
    oi_usd = float(oi_rows[-1].get("sumOpenInterestValue", 0.0)) if oi_rows else 0.0
    long_pct = float(ls_rows[-1].get("longAccount", 0.5)) if ls_rows else 0.5
    short_pct = float(ls_rows[-1].get("shortAccount", 0.5)) if ls_rows else 0.5
    funding_pct = float(pm.get("lastFundingRate", 0.0)) * 100.0

    # Aggregate 500-level Futures Orderbook into ~0.12% price buckets to isolate real Bid/Ask Liquidity Walls
    step = max(mark_px * 0.0012, 1e-6)
    bid_buckets: dict[float, float] = {}
    ask_buckets: dict[float, float] = {}
    for px_s, qty_s in dp.get("bids", []):
        p, q = float(px_s), float(qty_s)
        if p >= mark_px * 0.9992:
            continue  # Skip immediate spread tick; focus on resting magnet walls
        b = round(p / step) * step
        bid_buckets[b] = bid_buckets.get(b, 0.0) + p * q
    for px_s, qty_s in dp.get("asks", []):
        p, q = float(px_s), float(qty_s)
        if p <= mark_px * 1.0008:
            continue
        b = round(p / step) * step
        ask_buckets[b] = ask_buckets.get(b, 0.0) + p * q

    top_bids = sorted(bid_buckets.items(), key=lambda kv: kv[1], reverse=True)[:4]
    top_asks = sorted(ask_buckets.items(), key=lambda kv: kv[1], reverse=True)[:4]

    walls: list[dict] = []
    for p, usd in top_bids:
        walls.append({"price": round(p * scale, 5), "usd": round(usd, 0), "side": 1})
    for p, usd in top_asks:
        walls.append({"price": round(p * scale, 5), "usd": round(usd, 0), "side": -1})

    result = {
        "fapi_symbol": fapi_sym,
        "mark_price": round(mark_px, 4),
        "oi_usd": round(oi_usd, 0),
        "long_pct": round(long_pct * 100.0, 1),
        "short_pct": round(short_pct * 100.0, 1),
        "funding_pct": round(funding_pct, 4),
        "walls": walls,
    }
    with _FAPI_LOCK:
        _FAPI_CACHE[fapi_sym] = (now, result)
    return result


@dataclass
class LiqCluster:
    price: float
    side: int  # -1 = Short Liq (above), +1 = Long Liq (below)
    leverage: int  # 100, 50, 25, 10
    start_ts: int
    color: str
    label: str


@dataclass
class LiqSweepEvent:
    timestamp: int
    price: float
    side: int
    leverage: int
    color: str
    result: str  # "BOUNCE", "CASCADE", "PENDING"


def _liq_color(lev: int) -> str:
    return {
        100: "#ff5252",
        50: "#ff9800",
        25: "#00e5ff",
        10: "#2962ff",
    }.get(lev, "#2962ff")


def _fmt_px(val: float) -> str:
    if val < 10.0:
        return f"{val:,.5f}"
    if val < 100.0:
        return f"{val:,.3f}"
    return f"{val:,.2f}"


def compute_chart_overlays(
    candles: list[Candle],
    is_gold: bool,
    pivot_len: int = 5,
    zone_atr: float = 0.30,
    max_clusters: int = 16,
    window_bars: int = 400,
    enable_liq: bool = True,
    real_liq: dict | None = None,
) -> dict:
    """Compute EMA/Supertrend overlays plus Section 10B Liquidation Clusters & Sweep Log."""
    n = len(candles)
    if n == 0:
        return {}

    closes = [c.close for c in candles]
    ema21 = _ema(closes, 21)
    ema50 = _ema(closes, 50)
    ema200 = _ema(closes, 200)
    tr = _compute_tr(candles)
    atr10 = _rma(tr, 10)
    atr14 = _rma(tr, 14)
    st_dir, st_val = _compute_supertrend(candles, atr10, factor=3.0)

    start_idx = max(pivot_len + 1, n - window_bars)
    clusters: list[dict] = []
    ob_zones: list[dict] = []
    pending_sweeps: list[dict] = []
    sweep_log: list[dict] = []
    sweep_markers: list[dict] = []
    total_sweeps = 0
    bounce_count = 0
    cascade_count = 0

    dists = (
        [(100, 0.0035), (50, 0.0070), (25, 0.0140)]
        if is_gold
        else [(100, 0.0100), (50, 0.0200), (25, 0.0400)]
    )
    dist10 = 0.0300 if is_gold else 0.0950

    for i in range(start_idx, n):
        half_h = max(0.5 * zone_atr * atr14[i], 1e-6)

        # Confirmed swing pivot at i - pivot_len (causal) — only for leveraged markets
        p_idx = i - pivot_len
        if enable_liq and p_idx >= pivot_len and p_idx + pivot_len < n:
            left_h = max(candles[j].high for j in range(p_idx - pivot_len, p_idx))
            right_h = max(candles[j].high for j in range(p_idx + 1, p_idx + pivot_len + 1))
            if candles[p_idx].high >= left_h and candles[p_idx].high >= right_h:
                ph = candles[p_idx].high
                ph25 = max(candles[j].high for j in range(max(0, p_idx - 25), p_idx + 1))
                tiers = list(dists) + ([(10, dist10)] if ph >= ph25 else [])
                for lev, d in tiers:
                    if len(clusters) >= max_clusters:
                        clusters.pop(0)
                    lvl = round(ph * (1.0 + d), 5)
                    clusters.append({
                        "price": lvl,
                        "half_h": round(half_h, 5),
                        "side": -1,
                        "leverage": lev,
                        "start_ts": candles[p_idx].timestamp,
                        "color": _liq_color(lev),
                        "label": f"{lev}x S-LIQ {_fmt_px(lvl)}",
                    })

            left_l = min(candles[j].low for j in range(p_idx - pivot_len, p_idx))
            right_l = min(candles[j].low for j in range(p_idx + 1, p_idx + pivot_len + 1))
            if candles[p_idx].low <= left_l and candles[p_idx].low <= right_l:
                pl = candles[p_idx].low
                pl25 = min(candles[j].low for j in range(max(0, p_idx - 25), p_idx + 1))
                tiers = list(dists) + ([(10, dist10)] if pl <= pl25 else [])
                for lev, d in tiers:
                    if len(clusters) >= max_clusters:
                        clusters.pop(0)
                    lvl = round(pl * (1.0 - d), 5)
                    clusters.append({
                        "price": lvl,
                        "half_h": round(half_h, 5),
                        "side": 1,
                        "leverage": lev,
                        "start_ts": candles[p_idx].timestamp,
                        "color": _liq_color(lev),
                        "label": f"{lev}x L-LIQ {_fmt_px(lvl)}",
                    })

        # Track ICT Order Blocks & Breaker Blocks (matching Pine Section 6)
        if i >= 2:
            if candles[i].low > candles[i - 2].high and (candles[i].low - candles[i - 2].high) > 0.12 * atr14[i]:
                for k in (i - 2, i - 1):
                    if candles[k].close < candles[k].open:
                        ob_zones.append({
                            "dir": 1, "low": round(candles[k].low, 4), "high": round(candles[k].high, 4),
                            "start_ts": candles[k].timestamp, "breaker": False, "label": "OB+",
                        })
                        if len(ob_zones) > 8:
                            ob_zones.pop(0)
                        break
            elif candles[i].high < candles[i - 2].low and (candles[i - 2].low - candles[i].high) > 0.12 * atr14[i]:
                for k in (i - 2, i - 1):
                    if candles[k].close > candles[k].open:
                        ob_zones.append({
                            "dir": -1, "low": round(candles[k].low, 4), "high": round(candles[k].high, 4),
                            "start_ts": candles[k].timestamp, "breaker": False, "label": "OB-",
                        })
                        if len(ob_zones) > 8:
                            ob_zones.pop(0)
                        break
            kept_obs: list[dict] = []
            for ob in ob_zones:
                viol_b = ob["dir"] == 1 and candles[i].close < ob["low"]
                viol_s = ob["dir"] == -1 and candles[i].close > ob["high"]
                if (viol_b or viol_s) and not ob["breaker"]:
                    ob["dir"] = -1 if viol_b else 1
                    ob["breaker"] = True
                    ob["label"] = "BB+" if ob["dir"] == 1 else "BB-"
                    kept_obs.append(ob)
                elif (viol_b or viol_s) and ob["breaker"]:
                    continue
                else:
                    kept_obs.append(ob)
            ob_zones = kept_obs

        # Resolve pending sweeps after 3 bars
        if enable_liq:
            still_pending: list[dict] = []
            for ps in pending_sweeps:
                if i - ps["bar_idx"] >= 3:
                    is_bounce = (
                        candles[i].close > ps["price"] + half_h
                        if ps["side"] == 1
                        else candles[i].close < ps["price"] - half_h
                    )
                    total_sweeps += 1
                    if is_bounce:
                        bounce_count += 1
                    else:
                        cascade_count += 1
                    res = "BOUNCE" if is_bounce else "CASCADE"
                    ps["log_ref"]["result"] = res
                else:
                    still_pending.append(ps)
            pending_sweeps = still_pending

            # Detect cluster sweeps on bar i
            kept: list[dict] = []
            top_hit: dict | None = None
            for cl in clusters:
                hit = (
                    (cl["side"] == -1 and candles[i].high >= cl["price"])
                    or (cl["side"] == 1 and candles[i].low <= cl["price"])
                )
                if hit:
                    if top_hit is None or cl["leverage"] >= top_hit["leverage"]:
                        top_hit = cl
                    entry = {
                        "side": "LONG LIQ" if cl["side"] == 1 else "SHORT LIQ",
                        "side_int": cl["side"],
                        "leverage": cl["leverage"],
                        "color": cl["color"],
                        "price": cl["price"],
                        "timestamp": candles[i].timestamp,
                        "result": "PENDING",
                    }
                    sweep_log.append(entry)
                    if len(sweep_log) > 8:
                        sweep_log.pop(0)
                    pending_sweeps.append({
                        "bar_idx": i,
                        "side": cl["side"],
                        "price": cl["price"],
                        "log_ref": entry,
                    })
                else:
                    kept.append(cl)
            clusters = kept

            if top_hit is not None:
                sweep_markers.append({
                    "timestamp": candles[i].timestamp,
                    "price": top_hit["price"],
                    "leverage": top_hit["leverage"],
                    "side": top_hit["side"],
                    "color": top_hit["color"],
                })

    # Summary stats matching Pine HUD + Color Key (+ Real Binance Futures OI & Orderbook Walls)
    last_close = closes[-1]
    last_atr = max(atr14[-1], 1e-6)
    counts = {100: 0, 50: 0, 25: 0, 10: 0}
    nearest_by_tier: dict[int, dict | None] = {100: None, 50: None, 25: None, 10: None}
    n_long = 0
    n_short = 0
    w_above = 0.0
    w_below = 0.0
    nearest_any: dict | None = None
    min_dist_any = float("inf")

    if enable_liq and real_liq and real_liq.get("oi_usd", 0.0) > 0:
        oi_usd = float(real_liq["oi_usd"])
        l_share = float(real_liq.get("long_pct", 50.0)) / 100.0
        s_share = float(real_liq.get("short_pct", 50.0)) / 100.0
        tier_w = {100: 0.06, 50: 0.14, 25: 0.28, 10: 0.42}
        for cl in clusters:
            share = l_share if cl["side"] == 1 else s_share
            est_usd = (oi_usd * share * tier_w.get(cl["leverage"], 0.10)) / max(1.0, len(clusters) * 0.5)
            cl["usd"] = round(est_usd, 0)
            cl["label"] = f"{cl['leverage']}x {'L' if cl['side'] == 1 else 'S'}-LIQ {_fmt_px(cl['price'])} ({_fmt_usd_compact(est_usd)})"

        wall_ts = candles[max(0, n - 45)].timestamp
        for w in real_liq.get("walls", []):
            is_bid = w["side"] == 1
            clusters.append({
                "price": w["price"],
                "half_h": round(max(0.35 * zone_atr * last_atr, 1e-6), 5),
                "side": w["side"],
                "leverage": 0,
                "is_wall": True,
                "usd": w["usd"],
                "start_ts": wall_ts,
                "color": "#00bfa5" if is_bid else "#ab47bc",
                "label": f"{'BID' if is_bid else 'ASK'} WALL {_fmt_usd_compact(w['usd'])} @ {_fmt_px(w['price'])}",
            })

    for cl in clusters:
        lev = cl["leverage"]
        d = abs(last_close - cl["price"])
        weight = (1.0 + min(3.0, cl.get("usd", 0.0) / 5e6)) if real_liq else 1.0
        if cl["side"] == 1:
            n_long += 1
            w_below += weight / max(last_atr, d)
        else:
            n_short += 1
            w_above += weight / max(last_atr, d)
        if cl.get("is_wall"):
            continue
        counts[lev] = counts.get(lev, 0) + 1
        if d < min_dist_any:
            min_dist_any = d
            nearest_any = {
                "leverage": lev,
                "price": cl["price"],
                "atr_dist": round(d / last_atr, 2),
                "side": "S" if cl["side"] == -1 else "L",
            }
        prev = nearest_by_tier[lev]
        if prev is None or d < prev["dist"]:
            nearest_by_tier[lev] = {
                "dist": d,
                "price": cl["price"],
                "prefix": "S" if cl["side"] == -1 else "L",
            }

    if w_above > w_below * 1.15:
        imb = "BULL MAGNET"
    elif w_below > w_above * 1.15:
        imb = "BEAR MAGNET"
    else:
        imb = "BALANCED"

    bnc_pct = round((bounce_count / total_sweeps) * 100.0, 1) if total_sweeps > 0 else 0.0

    liq_summary = {
        "enabled": enable_liq,
        "source": (f"BINANCE FUTURES ({real_liq['fapi_symbol']})" if (enable_liq and real_liq) else ("SWING PROXY" if enable_liq else "OFF")),
        "fapi_symbol": real_liq["fapi_symbol"] if (enable_liq and real_liq) else None,
        "oi_usd": real_liq["oi_usd"] if (enable_liq and real_liq) else 0,
        "oi_text": _fmt_usd_compact(real_liq["oi_usd"]) if (enable_liq and real_liq and real_liq.get("oi_usd")) else "",
        "long_pct": real_liq["long_pct"] if (enable_liq and real_liq) else 50.0,
        "short_pct": real_liq["short_pct"] if (enable_liq and real_liq) else 50.0,
        "funding_pct": real_liq["funding_pct"] if (enable_liq and real_liq) else 0.0,
        "counts": counts,
        "nearest_by_tier": {
            str(k): (f"{v['prefix']} {_fmt_px(v['price'])}" if v else "-")
            for k, v in nearest_by_tier.items()
        },
        "n_long": n_long,
        "n_short": n_short,
        "imbalance": imb,
        "bounce_pct": bnc_pct,
        "total_sweeps": total_sweeps,
        "nearest": nearest_any,
    }

    return {
        "ema21": ema21,
        "ema50": ema50,
        "ema200": ema200,
        "atr14": atr14,
        "supertrend": st_val,
        "st_dir": st_dir,
        "clusters": clusters,
        "ob_zones": ob_zones,
        "sweep_markers": sweep_markers[-40:],
        "sweep_log": list(reversed(sweep_log[-5:])),
        "liq_summary": liq_summary,
    }
