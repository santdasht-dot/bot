"""APEX v2: Institutional Confluence Engine (ICT/SMC + Trap Trading + Volume Profile + Trend/Squeeze)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from data_fetcher import Candle

AssetProfile = Literal["BTC", "GOLD"]


@dataclass
class AssetConfig:
    profile: AssetProfile
    sl_atr_mult: float
    sweep_min_pierce_atr: float
    chop_max_trend: float
    adx_trend_min: float
    min_score_standard: int
    min_score_strong: int
    cooldown_bars: int
    fee_bps_roundtrip: float


BTC_CONFIG = AssetConfig(
    profile="BTC",
    sl_atr_mult=1.65,
    sweep_min_pierce_atr=0.18,
    chop_max_trend=55.0,
    adx_trend_min=18.0,
    min_score_standard=75,
    min_score_strong=80,
    cooldown_bars=5,
    fee_bps_roundtrip=10.0,
)

GOLD_CONFIG = AssetConfig(
    profile="GOLD",
    sl_atr_mult=1.45,
    sweep_min_pierce_atr=0.18,
    chop_max_trend=55.0,
    adx_trend_min=18.0,
    min_score_standard=68,
    min_score_strong=80,
    cooldown_bars=5,
    fee_bps_roundtrip=4.0,
)


@dataclass
class OrderBlock:
    direction: int  # +1 Bullish OB, -1 Bearish OB
    low: float
    high: float
    is_breaker: bool = False


@dataclass
class SignalBar:
    index: int
    timestamp: int
    close: float
    atr: float
    adx: float
    chop: float
    regime: str  # "TREND", "RANGE", "CHOP"
    htf_bias: int  # +1, -1, 0
    long_score: int
    short_score: int
    signal: int  # +2 Strong Buy, +1 Buy, 0 None, -1 Sell, -2 Strong Sell
    setup_type: str  # "ICT-OB", "TRAP", "TREND", "SQUEEZE", ""
    sl_price: float
    tp1_price: float
    tp2_price: float
    tp3_price: float
    poc: float = 0.0
    vah: float = 0.0
    val: float = 0.0
    reasons: list[str] = field(default_factory=list)


def _ema(values: list[float], period: int) -> list[float]:
    out = [0.0] * len(values)
    if not values:
        return out
    alpha = 2.0 / (period + 1.0)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _sma(values: list[float], period: int) -> list[float]:
    out = [0.0] * len(values)
    running = 0.0
    for i, v in enumerate(values):
        running += v
        if i >= period:
            running -= values[i - period]
        out[i] = running / min(i + 1, period)
    return out


def _rma(values: list[float], period: int) -> list[float]:
    out = [0.0] * len(values)
    if not values:
        return out
    alpha = 1.0 / period
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _stdev(values: list[float], period: int) -> list[float]:
    out = [0.0] * len(values)
    for i in range(len(values)):
        start = max(0, i - period + 1)
        window = values[start : i + 1]
        n = len(window)
        mean = sum(window) / n
        var = sum((x - mean) ** 2 for x in window) / n
        out[i] = math.sqrt(var)
    return out


def _compute_tr(candles: list[Candle]) -> list[float]:
    tr = [0.0] * len(candles)
    for i, c in enumerate(candles):
        if i == 0:
            tr[i] = c.high - c.low
        else:
            prev_c = candles[i - 1].close
            tr[i] = max(c.high - c.low, abs(c.high - prev_c), abs(c.low - prev_c))
    return tr


def _compute_rsi(closes: list[float], period: int = 14) -> list[float]:
    n = len(closes)
    rsi = [50.0] * n
    gains = [0.0] * n
    losses = [0.0] * n
    for i in range(1, n):
        diff = closes[i] - closes[i - 1]
        gains[i] = max(diff, 0.0)
        losses[i] = max(-diff, 0.0)
    avg_g = _rma(gains, period)
    avg_l = _rma(losses, period)
    for i in range(n):
        if avg_l[i] == 0:
            rsi[i] = 100.0 if avg_g[i] > 0 else 50.0
        else:
            rs = avg_g[i] / avg_l[i]
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def _compute_dmi_adx(candles: list[Candle], period: int = 14) -> tuple[list[float], list[float], list[float]]:
    n = len(candles)
    tr = _compute_tr(candles)
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    for i in range(1, n):
        up = candles[i].high - candles[i - 1].high
        down = candles[i - 1].low - candles[i].low
        plus_dm[i] = up if (up > down and up > 0) else 0.0
        minus_dm[i] = down if (down > up and down > 0) else 0.0

    atr_w = _rma(tr, period)
    sm_plus = _rma(plus_dm, period)
    sm_minus = _rma(minus_dm, period)

    plus_di = [0.0] * n
    minus_di = [0.0] * n
    dx = [0.0] * n
    for i in range(n):
        if atr_w[i] > 0:
            plus_di[i] = 100.0 * sm_plus[i] / atr_w[i]
            minus_di[i] = 100.0 * sm_minus[i] / atr_w[i]
        denom = plus_di[i] + minus_di[i]
        dx[i] = 100.0 * abs(plus_di[i] - minus_di[i]) / denom if denom > 0 else 0.0

    adx = _rma(dx, period)
    return adx, plus_di, minus_di


def _compute_chop(candles: list[Candle], tr: list[float], period: int = 14) -> list[float]:
    n = len(candles)
    chop = [50.0] * n
    log_p = math.log10(period)
    for i in range(period, n):
        sum_tr = sum(tr[i - period + 1 : i + 1])
        hh = max(candles[j].high for j in range(i - period + 1, i + 1))
        ll = min(candles[j].low for j in range(i - period + 1, i + 1))
        rng = hh - ll
        if rng > 0 and sum_tr > 0:
            val = 100.0 * math.log10(sum_tr / rng) / log_p
            chop[i] = max(0.0, min(100.0, val))
    return chop


def _compute_supertrend(
    candles: list[Candle], atr: list[float], factor: float = 3.0
) -> tuple[list[int], list[float]]:
    n = len(candles)
    direction = [1] * n
    st_line = [0.0] * n
    upper = [0.0] * n
    lower = [0.0] * n

    for i, c in enumerate(candles):
        hl2 = 0.5 * (c.high + c.low)
        basic_upper = hl2 + factor * atr[i]
        basic_lower = hl2 - factor * atr[i]
        if i == 0:
            upper[i] = basic_upper
            lower[i] = basic_lower
            direction[i] = 1
            st_line[i] = lower[i]
            continue

        upper[i] = (
            basic_upper
            if (basic_upper < upper[i - 1] or candles[i - 1].close > upper[i - 1])
            else upper[i - 1]
        )
        lower[i] = (
            basic_lower
            if (basic_lower > lower[i - 1] or candles[i - 1].close < lower[i - 1])
            else lower[i - 1]
        )

        if direction[i - 1] == 1:
            if c.close < lower[i]:
                direction[i] = -1
                st_line[i] = upper[i]
            else:
                direction[i] = 1
                st_line[i] = lower[i]
        else:
            if c.close > upper[i]:
                direction[i] = 1
                st_line[i] = lower[i]
            else:
                direction[i] = -1
                st_line[i] = upper[i]

    return direction, st_line


def _compute_vwap(candles: list[Candle], weekly: bool = False) -> tuple[list[float], list[float]]:
    n = len(candles)
    vwap = [0.0] * n
    vwap_std = [0.0] * n

    cum_pv = 0.0
    cum_v = 0.0
    cum_p2v = 0.0
    last_bucket: tuple[int, int] | None = None

    for i, c in enumerate(candles):
        dt = c.dt_utc
        if weekly:
            iso = dt.isocalendar()
            bucket = (iso.year, iso.week)
        else:
            bucket = (dt.year, dt.timetuple().tm_yday)

        if bucket != last_bucket:
            cum_pv = 0.0
            cum_v = 0.0
            cum_p2v = 0.0
            last_bucket = bucket

        tp = (c.high + c.low + c.close) / 3.0
        vol = c.volume if c.volume > 0 else 1.0
        cum_pv += tp * vol
        cum_v += vol
        cum_p2v += (tp * tp) * vol

        mean = cum_pv / cum_v
        var = max(0.0, (cum_p2v / cum_v) - (mean * mean))
        vwap[i] = mean
        vwap_std[i] = math.sqrt(var)

    return vwap, vwap_std


def _compute_rolling_vp(
    candles: list[Candle], i: int, lookback: int = 60, num_bins: int = 24
) -> tuple[float, float, float]:
    """Compute Rolling Volume Profile POC, VAH, VAL (70% Value Area)."""
    start = max(0, i - lookback + 1)
    window = candles[start : i + 1]
    if not window:
        c = candles[i]
        return c.close, c.high, c.low

    hi = max(b.high for b in window)
    lo = min(b.low for b in window)
    if hi <= lo:
        return hi, hi, lo

    bin_size = (hi - lo) / num_bins
    bins = [0.0] * num_bins
    total_vol = 0.0
    for b in window:
        mid = 0.5 * (b.high + b.low)
        vol = b.volume if b.volume > 0 else 1.0
        idx = int((mid - lo) / bin_size)
        idx = max(0, min(num_bins - 1, idx))
        bins[idx] += vol
        total_vol += vol

    poc_idx = max(range(num_bins), key=lambda k: bins[k])
    poc = lo + (poc_idx + 0.5) * bin_size

    target_va = total_vol * 0.70
    acc_vol = bins[poc_idx]
    up = poc_idx
    dn = poc_idx
    while acc_vol < target_va and (up < num_bins - 1 or dn > 0):
        u_vol = bins[up + 1] if up < num_bins - 1 else -1.0
        d_vol = bins[dn - 1] if dn > 0 else -1.0
        if u_vol >= d_vol and up < num_bins - 1:
            up += 1
            acc_vol += u_vol
        elif dn > 0:
            dn -= 1
            acc_vol += d_vol
        else:
            break

    vah = lo + (up + 1) * bin_size
    val = lo + dn * bin_size
    return poc, vah, val


def _build_htf_bias_series(
    ltf_candles: list[Candle],
    htf_candles: list[Candle] | None,
    htf_duration_sec: int,
) -> list[int]:
    """Map each LTF bar to the latest *closed* HTF bar (zero look-ahead bias)."""
    n = len(ltf_candles)
    if not htf_candles:
        return [0] * n

    htf_closes = [c.close for c in htf_candles]
    htf_ema21 = _ema(htf_closes, 21)
    htf_ema50 = _ema(htf_closes, 50)
    htf_tr = _compute_tr(htf_candles)
    htf_atr = _rma(htf_tr, 10)
    htf_st_dir, _ = _compute_supertrend(htf_candles, htf_atr, 3.0)
    htf_rsi = _compute_rsi(htf_closes, 14)

    htf_bias_vals: list[int] = []
    for i, c in enumerate(htf_candles):
        bull_pts = (
            (1 if htf_ema21[i] > htf_ema50[i] else 0)
            + (1 if c.close > htf_ema50[i] else 0)
            + (1 if htf_st_dir[i] == 1 else 0)
            + (1 if htf_rsi[i] > 50 else 0)
        )
        bear_pts = (
            (1 if htf_ema21[i] < htf_ema50[i] else 0)
            + (1 if c.close < htf_ema50[i] else 0)
            + (1 if htf_st_dir[i] == -1 else 0)
            + (1 if htf_rsi[i] < 50 else 0)
        )
        if bull_pts >= 3:
            htf_bias_vals.append(1)
        elif bear_pts >= 3:
            htf_bias_vals.append(-1)
        else:
            htf_bias_vals.append(0)

    out = [0] * n
    h_idx = -1
    for i, lc in enumerate(ltf_candles):
        while h_idx + 1 < len(htf_candles) and (
            htf_candles[h_idx + 1].timestamp + htf_duration_sec <= lc.timestamp
        ):
            h_idx += 1
        out[i] = htf_bias_vals[h_idx] if h_idx >= 0 else 0
    return out


def compute_signals(
    candles: list[Candle],
    cfg: AssetConfig,
    htf_candles: list[Candle] | None = None,
    htf_duration_sec: int = 14400,
    weekly_vwap: bool = False,
    swing_lookback: int = 18,
    dxy_candles: list[Candle] | None = None,
    strict_weinstein: bool = False,
) -> list[SignalBar]:
    """Evaluate APEX v4: Minervini VCP + Weinstein Stage 2/4 + ICT/SMC + Trap + Volume Profile."""
    n = len(candles)
    bar_dt_sec = (candles[1].timestamp - candles[0].timestamp) if n >= 2 else 3600
    is_scalp_tf = bar_dt_sec <= 900
    closes = [c.close for c in candles]
    vols = [c.volume if c.volume > 0 else 1.0 for c in candles]

    ema21 = _ema(closes, 21)
    ema50 = _ema(closes, 50)
    ema200 = _ema(closes, 200)

    tr = _compute_tr(candles)
    atr5 = _rma(tr, 5)
    atr10 = _rma(tr, 10)
    atr14 = _rma(tr, 14)
    atr20 = _rma(tr, 20)
    atr_sma50 = _sma(atr14, 50)
    st_dir, _ = _compute_supertrend(candles, atr10, 3.0)

    adx, _, _ = _compute_dmi_adx(candles, 14)
    chop = _compute_chop(candles, tr, 14)
    vwap, vwap_std = _compute_vwap(candles, weekly=weekly_vwap)

    rsi = _compute_rsi(closes, 14)
    ema12 = _ema(closes, 12)
    ema26 = _ema(closes, 26)
    macd_line = [ema12[i] - ema26[i] for i in range(n)]
    macd_sig = _ema(macd_line, 9)
    macd_hist = [macd_line[i] - macd_sig[i] for i in range(n)]

    # TTM Squeeze
    bb_basis = _sma(closes, 20)
    bb_dev = _stdev(closes, 20)
    kc_atr = _rma(tr, 20)
    sqz_on = [
        (bb_basis[i] - 2.0 * bb_dev[i] > bb_basis[i] - 1.5 * kc_atr[i])
        and (bb_basis[i] + 2.0 * bb_dev[i] < bb_basis[i] + 1.5 * kc_atr[i])
        for i in range(n)
    ]

    vol_sma = _sma(vols, 20)
    spreads = [c.high - c.low for c in candles]
    spread_sma = _sma(spreads, 20)

    # Synthetic Bar Delta & Smoothed CVD Flow
    bar_deltas = []
    for i, c in enumerate(candles):
        rng = max(c.high - c.low, 1e-9)
        pos = (c.close - c.low) / rng
        bar_deltas.append(vols[i] * (2.0 * pos - 1.0))
    delta_ema = _ema(bar_deltas, 5)

    htf_bias = _build_htf_bias_series(candles, htf_candles, htf_duration_sec)

    # Optional DXY trend alignment for Gold
    dxy_bias = [0] * n
    if dxy_candles and cfg.profile == "GOLD":
        dxy_c = [c.close for c in dxy_candles]
        dxy_e21 = _ema(dxy_c, 21)
        dxy_e50 = _ema(dxy_c, 50)
        di = -1
        for i, lc in enumerate(candles):
            while di + 1 < len(dxy_candles) and dxy_candles[di + 1].timestamp <= lc.timestamp:
                di += 1
            if di >= 0:
                if dxy_c[di] < dxy_e21[di] and dxy_e21[di] < dxy_e50[di]:
                    dxy_bias[i] = 1
                elif dxy_c[di] > dxy_e21[di] and dxy_e21[di] > dxy_e50[di]:
                    dxy_bias[i] = -1

    results: list[SignalBar] = []
    cur_day: tuple[int, int] | None = None
    day_high = -1e18
    day_low = 1e18
    pdh: float | None = None
    pdl: float | None = None

    asian_high: float | None = None
    asian_low: float | None = None
    cur_asian_high = -1e18
    cur_asian_low = 1e18

    bull_fvgs: list[tuple[float, float]] = []
    bear_fvgs: list[tuple[float, float]] = []
    order_blocks: list[OrderBlock] = []

    last_pivot_high: float | None = None
    last_pivot_low: float | None = None
    struct_bias = 0
    pivot_len = 5
    last_signal_bar = -999

    for i, c in enumerate(candles):
        dt = c.dt_utc
        day_key = (dt.year, dt.timetuple().tm_yday)
        if day_key != cur_day:
            if cur_day is not None and day_high > -1e17:
                pdh = day_high
                pdl = day_low
            cur_day = day_key
            day_high = c.high
            day_low = c.low
            cur_asian_high = -1e18
            cur_asian_low = 1e18
            asian_high = None
            asian_low = None
        else:
            day_high = max(day_high, c.high)
            day_low = min(day_low, c.low)

        if 0 <= dt.hour < 6:
            cur_asian_high = max(cur_asian_high, c.high)
            cur_asian_low = min(cur_asian_low, c.low)
        elif dt.hour >= 6 and cur_asian_high > -1e17:
            asian_high = cur_asian_high
            asian_low = cur_asian_low

        # Confirmed Pivots (BOS / MSS)
        if i >= 2 * pivot_len:
            center = i - pivot_len
            ch = candles[center].high
            cl = candles[center].low
            if all(candles[j].high <= ch for j in range(center - pivot_len, i + 1)):
                last_pivot_high = ch
            if all(candles[j].low >= cl for j in range(center - pivot_len, i + 1)):
                last_pivot_low = cl

        if last_pivot_high is not None and c.close > last_pivot_high:
            struct_bias = 1
        elif last_pivot_low is not None and c.close < last_pivot_low:
            struct_bias = -1

        # ICT Fair Value Gaps & Order Blocks / Breaker Blocks
        if i >= 2:
            c1 = candles[i - 1]
            c2 = candles[i - 2]
            # Bullish FVG + Displacement -> Create Bullish OB from last down candle
            if c.low > c2.high and (c.low - c2.high) > 0.12 * atr14[i]:
                bull_fvgs.append((c2.high, c.low))
                if len(bull_fvgs) > 10:
                    bull_fvgs.pop(0)
                if c2.close < c2.open:
                    order_blocks.append(OrderBlock(1, c2.low, c2.high, False))
                elif c1.close < c1.open:
                    order_blocks.append(OrderBlock(1, c1.low, c1.high, False))

            # Bearish FVG + Displacement -> Create Bearish OB from last up candle
            if c.high < c2.low and (c2.low - c.high) > 0.12 * atr14[i]:
                bear_fvgs.append((c.high, c2.low))
                if len(bear_fvgs) > 10:
                    bear_fvgs.pop(0)
                if c2.close > c2.open:
                    order_blocks.append(OrderBlock(-1, c2.low, c2.high, False))
                elif c1.close > c1.open:
                    order_blocks.append(OrderBlock(-1, c1.low, c1.high, False))

            if len(order_blocks) > 14:
                order_blocks = order_blocks[-14:]

        in_bull_fvg = any(c.low <= top and c.close >= bot for bot, top in bull_fvgs)
        in_bear_fvg = any(c.high >= bot and c.close <= top for bot, top in bear_fvgs)
        bull_fvgs = [(b, t) for b, t in bull_fvgs if c.low > b]
        bear_fvgs = [(b, t) for b, t in bear_fvgs if c.high < t]

        in_bull_ob = any(
            ob.direction == 1 and c.low <= ob.high and c.close >= ob.low
            for ob in order_blocks
        )
        in_bear_ob = any(
            ob.direction == -1 and c.high >= ob.low and c.close <= ob.high
            for ob in order_blocks
        )

        # Update / Flip Broken Order Blocks into Breaker Blocks
        updated_obs: list[OrderBlock] = []
        for ob in order_blocks:
            if ob.direction == 1 and c.close < ob.low:
                if not ob.is_breaker:
                    # Bullish OB violated -> becomes Bearish Breaker Block
                    updated_obs.append(OrderBlock(-1, ob.low, ob.high, True))
            elif ob.direction == -1 and c.close > ob.high:
                if not ob.is_breaker:
                    # Bearish OB violated -> becomes Bullish Breaker Block
                    updated_obs.append(OrderBlock(1, ob.low, ob.high, True))
            else:
                updated_obs.append(ob)
        order_blocks = updated_obs

        if i < 205:
            results.append(
                SignalBar(
                    i, c.timestamp, c.close, atr14[i], adx[i], chop[i], "WARMUP",
                    htf_bias[i], 0, 0, 0, "", c.close, c.close, c.close, c.close
                )
            )
            continue

        # Rolling Volume Profile (POC, VAH, VAL)
        poc, vah, val = _compute_rolling_vp(candles, i, lookback=60, num_bins=24)

        # ICT Dealing Range Equilibrium (50%) & OTE Zone (0.618 - 0.786 retracement)
        dr_high = max(candles[j].high for j in range(i - 40, i + 1))
        dr_low = min(candles[j].low for j in range(i - 40, i + 1))
        dr_rng = max(dr_high - dr_low, 1e-9)
        equilibrium = dr_low + 0.50 * dr_rng
        bull_ote = (dr_low + 0.214 * dr_rng) <= c.close <= (dr_low + 0.382 * dr_rng)  # 61.8%-78.6% pullback from high
        bear_ote = (dr_high - 0.382 * dr_rng) <= c.close <= (dr_high - 0.214 * dr_rng)
        in_discount = c.close <= equilibrium
        in_premium = c.close >= equilibrium

        # Regime classification
        atr_ratio = atr14[i] / atr_sma50[i] if atr_sma50[i] > 0 else 1.0
        rvol = vols[i] / vol_sma[i] if vol_sma[i] > 0 else 1.0

        if atr_ratio < 0.65 and adx[i] < 16.0:
            regime = "CHOP"
        elif adx[i] >= cfg.adx_trend_min and chop[i] < cfg.chop_max_trend:
            regime = "TREND"
        else:
            regime = "RANGE"

        ema_spread_ok = abs(ema21[i] - ema50[i]) >= 0.20 * atr14[i]
        ema_slope_ok = abs(ema21[i] - ema21[i - 5]) >= 0.15 * atr14[i]
        trend_structure_ok = ema_spread_ok and ema_slope_ok and (chop[i] < 58.0)

        # Volume & VSA Absorption Metrics
        vsa_absorption = (rvol >= 1.35) and (spreads[i] <= 1.25 * spread_sma[i])
        delta_bull = delta_ema[i] > 0 and bar_deltas[i] > 0
        delta_bear = delta_ema[i] < 0 and bar_deltas[i] < 0

        # Liquidity Levels (Swing + PDL/PDH + Asian Range + Volume Profile VAL/VAH)
        lb = max(20, swing_lookback)
        prev_swing_low = min(candles[j].low for j in range(i - lb, i))
        prev_swing_high = max(candles[j].high for j in range(i - lb, i))
        min_pierce = cfg.sweep_min_pierce_atr * atr14[i]

        bar_range = max(c.high - c.low, 1e-9)
        body = abs(c.close - c.open)
        lower_wick = min(c.open, c.close) - c.low
        upper_wick = c.high - max(c.open, c.close)
        close_pos = (c.close - c.low) / bar_range

        bull_levels = [prev_swing_low, val]
        if pdl is not None:
            bull_levels.append(pdl)
        if asian_low is not None:
            bull_levels.append(asian_low)

        bear_levels = [prev_swing_high, vah]
        if pdh is not None:
            bear_levels.append(pdh)
        if asian_high is not None:
            bear_levels.append(asian_high)

        # 1) TRAP TRADING: Single-bar Stop Hunt OR 2-bar Failed Breakout Trap
        single_bull_trap = any((lvl - c.low >= min_pierce) and (c.close > lvl) for lvl in bull_levels)
        prev_bar = candles[i - 1]
        two_bar_bull_trap = any(
            (prev_bar.close < lvl) and (lvl - prev_bar.low >= min_pierce) and (c.close > lvl) and (c.close > prev_bar.high)
            for lvl in bull_levels
        )
        bull_trap = (
            (single_bull_trap or two_bar_bull_trap)
            and htf_bias[i] == 1
            and c.close > c.open
            and close_pos >= 0.58
            and (lower_wick >= 0.85 * body or two_bar_bull_trap or vsa_absorption)
            and (c.close > ema21[i] or c.close > vwap[i] or st_dir[i] == 1)
        )

        single_bear_trap = any((c.high - lvl >= min_pierce) and (c.close < lvl) for lvl in bear_levels)
        two_bar_bear_trap = any(
            (prev_bar.close > lvl) and (prev_bar.high - lvl >= min_pierce) and (c.close < lvl) and (c.close < prev_bar.low)
            for lvl in bear_levels
        )
        bear_trap = (
            (single_bear_trap or two_bar_bear_trap)
            and htf_bias[i] == -1
            and c.close < c.open
            and close_pos <= 0.42
            and (upper_wick >= 0.85 * body or two_bar_bear_trap or vsa_absorption)
            and (c.close < ema21[i] or c.close < vwap[i] or st_dir[i] == -1)
        )

        # 2) ICT ORDER BLOCK / BREAKER / FVG SETUP (Intraday <=2H only; disabled on 4H/1D swing to cut fakeouts)
        macd_rising = macd_hist[i] > macd_hist[i - 1]
        macd_falling = macd_hist[i] < macd_hist[i - 1]
        not_overextended_long = (c.close - ema21[i]) <= 1.8 * atr14[i]
        not_overextended_short = (ema21[i] - c.close) <= 1.8 * atr14[i]
        allow_ict_ob = not weekly_vwap

        ict_bull_setup = (
            allow_ict_ob
            and trend_structure_ok
            and htf_bias[i] == 1
            and (in_bull_ob or in_bull_fvg)
            and (in_discount or bull_ote or regime == "TREND")
            and st_dir[i] == 1
            and c.close > c.open
            and close_pos >= 0.58
            and macd_rising
            and rsi[i] >= 44.0
            and not_overextended_long
        )
        ict_bear_setup = (
            allow_ict_ob
            and trend_structure_ok
            and htf_bias[i] == -1
            and (in_bear_ob or in_bear_fvg)
            and (in_premium or bear_ote or regime == "TREND")
            and st_dir[i] == -1
            and c.close < c.open
            and close_pos <= 0.42
            and macd_falling
            and rsi[i] <= 56.0
            and not_overextended_short
        )

        # 3) INSTITUTIONAL TREND PULLBACK (EMA21/50 + VWAP + POC)
        touched_bull_zone = (
            c.low <= ema21[i] * 1.0025
            or prev_bar.low <= ema21[i - 1] * 1.0025
            or c.low <= ema50[i] * 1.0025
            or c.low <= vwap[i] * 1.001
            or c.low <= poc * 1.0015
        )
        touched_bear_zone = (
            c.high >= ema21[i] * 0.9975
            or prev_bar.high >= ema21[i - 1] * 0.9975
            or c.high >= ema50[i] * 0.9975
            or c.high >= vwap[i] * 0.999
            or c.high >= poc * 0.9985
        )

        bull_pullback = (
            regime == "TREND"
            and trend_structure_ok
            and htf_bias[i] == 1
            and st_dir[i] == 1
            and ema21[i] > ema50[i]
            and touched_bull_zone
            and c.close > ema21[i]
            and c.close > ema50[i]
            and c.close > c.open
            and close_pos >= 0.58
            and (weekly_vwap or c.close > ema200[i])
            and rsi[i] >= 50.0
            and macd_rising
            and not_overextended_long
        )
        bear_pullback = (
            regime == "TREND"
            and trend_structure_ok
            and htf_bias[i] == -1
            and st_dir[i] == -1
            and ema21[i] < ema50[i]
            and touched_bear_zone
            and c.close < ema21[i]
            and c.close < ema50[i]
            and c.close < c.open
            and close_pos <= 0.42
            and (weekly_vwap or c.close < ema200[i])
            and rsi[i] <= 50.0
            and macd_falling
            and not_overextended_short
        )

        # 4) VOLATILITY SQUEEZE EXPANSION
        sqz_fired = (not sqz_on[i]) and all(sqz_on[j] for j in range(i - 4, i))
        bull_sqz = (
            sqz_fired
            and htf_bias[i] == 1
            and adx[i] > adx[i - 1]
            and rvol >= 1.15
            and c.close > bb_basis[i]
            and c.close > vwap[i]
            and st_dir[i] == 1
            and not_overextended_long
        )
        bear_sqz = (
            sqz_fired
            and htf_bias[i] == -1
            and adx[i] > adx[i - 1]
            and rvol >= 1.15
            and c.close < bb_basis[i]
            and c.close < vwap[i]
            and st_dir[i] == -1
            and not_overextended_short
        )

        # 5) MARK MINERVINI VCP + STAN WEINSTEIN STAGE 2/4 BREAKOUT
        stage2 = (ema200[i] > ema200[i - 10]) and (c.close > ema50[i]) and (ema50[i] > ema200[i])
        stage4 = (ema200[i] < ema200[i - 10]) and (c.close < ema50[i]) and (ema50[i] < ema200[i])
        vcp_contraction = (atr5[i - 1] < 0.82 * atr20[i - 1]) and (atr14[i] > 0)
        hh20 = max(candles[j].high for j in range(i - 20, i))
        ll20 = min(candles[j].low for j in range(i - 20, i))
        has_vol_series = any(candles[j].volume > 1.0 for j in range(max(0, i - 10), i + 1))
        vcp_vol_ok = (rvol >= 1.25) if has_vol_series else (close_pos >= 0.65 or close_pos <= 0.35)

        bull_vcp = (
            vcp_contraction
            and c.close > hh20
            and vcp_vol_ok
            and close_pos >= 0.58
            and c.close > ema50[i] > ema200[i]
            and htf_bias[i] == 1
            and (weekly_vwap or (stage2 and adx[i] >= 20.0))
        )
        bear_vcp = (
            vcp_contraction
            and c.close < ll20
            and vcp_vol_ok
            and close_pos <= 0.42
            and c.close < ema50[i] < ema200[i]
            and htf_bias[i] == -1
            and (weekly_vwap or (stage4 and adx[i] >= 20.0))
        )

        # 100-Point Institutional Confluence Scoring
        long_score = 0
        short_score = 0
        l_reasons: list[str] = []
        s_reasons: list[str] = []

        # 1. HTF Bias (20 pts)
        if htf_bias[i] == 1:
            long_score += 20
            l_reasons.append("HTF Bullish")
        elif htf_bias[i] == -1:
            short_score += 20
            s_reasons.append("HTF Bearish")
        else:
            long_score += 8
            short_score += 8

        # 2. Trend & Structure (15 pts)
        if ema21[i] > ema50[i] and c.close > ema200[i]:
            long_score += 10
            l_reasons.append("EMA21>50>200")
        elif ema21[i] > ema50[i]:
            long_score += 5
        if struct_bias == 1 or st_dir[i] == 1:
            long_score += 5

        if ema21[i] < ema50[i] and c.close < ema200[i]:
            short_score += 10
            s_reasons.append("EMA21<50<200")
        elif ema21[i] < ema50[i]:
            short_score += 5
        if struct_bias == -1 or st_dir[i] == -1:
            short_score += 5

        # 3. VWAP + Volume Profile POC/VAL/VAH (15 pts)
        vwap_upper_2 = vwap[i] + 2.0 * vwap_std[i]
        vwap_lower_2 = vwap[i] - 2.0 * vwap_std[i]
        if bull_trap and (c.close <= vwap[i] + 0.5 * vwap_std[i] or c.close >= val):
            long_score += 15
            l_reasons.append("Trap Reclaim VAL/VWAP")
        elif c.close > vwap[i] and c.close < vwap_upper_2:
            long_score += 12
            if c.close >= poc:
                long_score += 3
                l_reasons.append("Above VWAP & POC")

        if bear_trap and (c.close >= vwap[i] - 0.5 * vwap_std[i] or c.close <= vah):
            short_score += 15
            s_reasons.append("Trap Reject VAH/VWAP")
        elif c.close < vwap[i] and c.close > vwap_lower_2:
            short_score += 12
            if c.close <= poc:
                short_score += 3
                s_reasons.append("Below VWAP & POC")

        # 4. ICT PD Arrays (OB / FVG / OTE) + Trap Trigger (20 pts)
        if bull_trap:
            long_score += 15
            l_reasons.append("Retail Bear Trap")
        if in_bull_ob:
            long_score += 10
            l_reasons.append("Bullish OB/Breaker")
        if in_bull_fvg:
            long_score += 8
            l_reasons.append("Bullish FVG")
        elif bull_pullback:
            long_score += 12
            l_reasons.append("Trend Pullback")
        if bull_ote:
            long_score += 4
            l_reasons.append("ICT OTE Zone")

        if bear_trap:
            short_score += 15
            s_reasons.append("Retail Bull Trap")
        if in_bear_ob:
            short_score += 10
            s_reasons.append("Bearish OB/Breaker")
        if in_bear_fvg:
            short_score += 8
            s_reasons.append("Bearish FVG")
        elif bear_pullback:
            short_score += 12
            s_reasons.append("Trend Pullback")
        if bear_ote:
            short_score += 4
            s_reasons.append("ICT OTE Zone")

        # 5. Momentum & Squeeze (15 pts)
        if 44 <= rsi[i] <= 66 and macd_rising:
            long_score += 12
        elif macd_rising or rsi[i] > 50:
            long_score += 6
        if bull_sqz:
            long_score += 5
            l_reasons.append("TTM Squeeze Up")

        if 34 <= rsi[i] <= 56 and macd_falling:
            short_score += 12
        elif macd_falling or rsi[i] < 50:
            short_score += 6
        if bear_sqz:
            short_score += 5
            s_reasons.append("TTM Squeeze Down")

        # 6. Volume Profile / RVOL / VSA Absorption / Delta (10 pts)
        if (rvol >= 1.10 or vsa_absorption) and delta_bull:
            long_score += 10
            l_reasons.append("Volume + Bull Delta")
        elif close_pos >= 0.60:
            long_score += 6

        if (rvol >= 1.10 or vsa_absorption) and delta_bear:
            short_score += 10
            s_reasons.append("Volume + Bear Delta")
        elif close_pos <= 0.40:
            short_score += 6

        # 7. ICT Silver Bullet / Session Killzone / DXY Macro (5 pts)
        silver_bullet = dt.hour in (8, 15, 19)
        in_killzone = (7 <= dt.hour <= 16) if cfg.profile == "GOLD" else (13 <= dt.hour <= 21 or 0 <= dt.hour <= 2)
        if silver_bullet:
            long_score += 4
            short_score += 4
            l_reasons.append("ICT Silver Bullet")
            s_reasons.append("ICT Silver Bullet")
        elif in_killzone:
            long_score += 3
            short_score += 3

        if cfg.profile == "GOLD":
            if dxy_bias[i] == 1:
                long_score += 5
                l_reasons.append("DXY Weak")
            elif dxy_bias[i] == -1:
                short_score += 5
                s_reasons.append("DXY Strong")

        if bull_vcp:
            long_score += 15
            l_reasons.append("Minervini VCP Breakout")
        if stage2:
            long_score += 5
            l_reasons.append("Weinstein Stage 2")

        if bear_vcp:
            short_score += 15
            s_reasons.append("Minervini VCP Breakdown")
        if stage4:
            short_score += 5
            s_reasons.append("Weinstein Stage 4")

        long_score = min(100, long_score)
        short_score = min(100, short_score)

        session_ok = True
        if cfg.profile == "GOLD" and not weekly_vwap:
            session_ok = (6 <= dt.hour <= 19)

        signal = 0
        setup_type = ""
        reasons: list[str] = []
        sl_price = c.close
        tp1 = c.close
        tp2 = c.close
        tp3 = c.close

        can_fire = (regime != "CHOP") and (weekly_vwap or adx[i] >= 17.5) and session_ok and ((i - last_signal_bar) >= cfg.cooldown_bars)
        weinstein_long_ok = (not strict_weinstein) or stage2
        weinstein_short_ok = (not strict_weinstein) or stage4
        chop_ok_trend = weekly_vwap or (chop[i] <= 56.0)
        chop_ok_trap = weekly_vwap or (chop[i] <= (56.0 if is_scalp_tf else 61.0))
        long_trigger = (((bull_vcp or ict_bull_setup or bull_pullback or bull_sqz) and chop_ok_trend) or (bull_trap and chop_ok_trap)) and weinstein_long_ok
        short_trigger = (((bear_vcp or ict_bear_setup or bear_pullback or bear_sqz) and chop_ok_trend) or (bear_trap and chop_ok_trap)) and weinstein_short_ok

        if can_fire:
            if long_trigger and ((bull_vcp and weekly_vwap) or (long_score >= cfg.min_score_standard and long_score > short_score + 10)):
                signal = 2 if (long_score >= cfg.min_score_strong or bull_vcp) else 1
                setup_type = (
                    "VCP" if bull_vcp
                    else ("TRAP" if bull_trap
                          else ("ICT-OB" if ict_bull_setup
                                else ("SQUEEZE" if bull_sqz else "TREND")))
                )
                reasons = l_reasons
                if bull_vcp:
                    risk = max(0.70 * atr14[i], min(1.50 * atr14[i], c.close - min(c.low, prev_bar.low) + 0.25 * atr14[i]))
                else:
                    struct_sl = min(c.low, prev_bar.low) - 0.30 * atr14[i]
                    atr_sl = c.close - cfg.sl_atr_mult * atr14[i]
                    sl_price = max(min(struct_sl, atr_sl), c.close - 2.1 * atr14[i])
                    risk = max(c.close - sl_price, 0.70 * atr14[i], (0.006 * c.close) if (not weekly_vwap and cfg.profile == "BTC") else 0.0)
                sl_price = c.close - risk
                tp1 = c.close + 1.5 * risk
                tp2 = c.close + 3.0 * risk
                tp3 = c.close + 5.0 * risk
                last_signal_bar = i
            elif short_trigger and ((bear_vcp and weekly_vwap) or (short_score >= cfg.min_score_standard and short_score > long_score + 10)):
                signal = -2 if (short_score >= cfg.min_score_strong or bear_vcp) else -1
                setup_type = (
                    "VCP" if bear_vcp
                    else ("TRAP" if bear_trap
                          else ("ICT-OB" if ict_bear_setup
                                else ("SQUEEZE" if bear_sqz else "TREND")))
                )
                reasons = s_reasons
                if bear_vcp:
                    risk = max(0.70 * atr14[i], min(1.50 * atr14[i], max(c.high, prev_bar.high) - c.close + 0.25 * atr14[i]))
                else:
                    struct_sl = max(c.high, prev_bar.high) + 0.30 * atr14[i]
                    atr_sl = c.close + cfg.sl_atr_mult * atr14[i]
                    sl_price = min(max(struct_sl, atr_sl), c.close + 2.1 * atr14[i])
                    risk = max(sl_price - c.close, 0.70 * atr14[i], (0.006 * c.close) if (not weekly_vwap and cfg.profile == "BTC") else 0.0)
                sl_price = c.close + risk
                tp1 = c.close - 1.5 * risk
                tp2 = c.close - 3.0 * risk
                tp3 = c.close - 5.0 * risk
                last_signal_bar = i

        results.append(
            SignalBar(
                index=i,
                timestamp=c.timestamp,
                close=c.close,
                atr=atr14[i],
                adx=adx[i],
                chop=chop[i],
                regime=regime,
                htf_bias=htf_bias[i],
                long_score=long_score,
                short_score=short_score,
                signal=signal,
                setup_type=setup_type,
                sl_price=sl_price,
                tp1_price=tp1,
                tp2_price=tp2,
                tp3_price=tp3,
                poc=poc,
                vah=vah,
                val=val,
                reasons=reasons,
            )
        )

    return results
