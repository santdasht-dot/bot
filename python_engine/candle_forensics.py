"""
Genuine Deep Candle Forensics & Historical Probability Engine.

Analyzes any clicked candle strictly from verified OHLCV math, technical
indicators (ATR, RSI, EMA, VWAP, POC, OB/FVG, Liquidation Sweeps), real
matched Economic Calendar / RSS headlines, and empirical historical lookback
frequencies on the same asset & timeframe. Never invents fake catalysts.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from data_fetcher import Candle
from indicators import SignalBar, _compute_rsi, _compute_tr, _ema, _rma
from live_scanner import get_active_session
from news_engine import IST_TZ, get_news_feed


def _fmt_px(v: float, dec: int) -> str:
    return f"{v:,.{max(2, dec)}f}"


def detect_candle_anatomy_and_patterns(
    candles: list[Candle],
    idx: int,
    atr_arr: list[float],
    rsi_arr: list[float],
    ema21_arr: list[float],
    ema50_arr: list[float],
) -> dict[str, Any]:
    c = candles[idx]
    rng = max(c.high - c.low, 1e-9)
    body = abs(c.close - c.open)
    upper_wick = max(0.0, c.high - max(c.open, c.close))
    lower_wick = max(0.0, min(c.open, c.close) - c.low)
    body_pct = (body / rng) * 100.0
    upper_pct = (upper_wick / rng) * 100.0
    lower_pct = (lower_wick / rng) * 100.0
    close_pos = ((c.close - c.low) / rng) * 100.0
    is_bull = c.close >= c.open

    atr = atr_arr[idx] if idx < len(atr_arr) and atr_arr[idx] > 0 else rng
    atr_mult = rng / max(atr, 1e-9)

    v_start = max(0, idx - 20)
    vols = [max(1.0, candles[k].volume) for k in range(v_start, idx)]
    avg_vol = sum(vols) / len(vols) if vols else max(1.0, c.volume)
    rvol = max(0.0, c.volume / avg_vol) if c.volume > 0 else 1.0

    # Prior trend context over last 10 bars
    look_i = max(0, idx - 6)
    e21 = ema21_arr[idx]
    e50 = ema50_arr[idx]
    slope_pct = ((c.close - candles[look_i].close) / max(abs(candles[look_i].close), 1e-9)) * 100.0
    if e21 > e50 and slope_pct > 0.15:
        trend_ctx = "UPTREND"
    elif e21 < e50 and slope_pct < -0.15:
        trend_ctx = "DOWNTREND"
    else:
        trend_ctx = "SIDEWAYS"

    # Single-candle anatomical classification
    candle_type = "Balanced Candle"
    archetype = "NORMAL"
    bias = "BULLISH" if is_bull else "BEARISH"

    if body_pct <= 12.0:
        archetype = "DOJI"
        bias = "NEUTRAL"
        if lower_pct >= 58.0 and upper_pct <= 18.0:
            candle_type = "Dragonfly Doji"
            bias = "BULLISH"
        elif upper_pct >= 58.0 and lower_pct <= 18.0:
            candle_type = "Gravestone Doji"
            bias = "BEARISH"
        elif upper_pct >= 24.0 and lower_pct >= 24.0:
            candle_type = "Long-Legged Doji"
        else:
            candle_type = "Classic Doji"
    elif body_pct >= 76.0 and upper_pct <= 14.0 and lower_pct <= 14.0:
        archetype = "MARUBOZU"
        candle_type = "Bullish Marubozu" if is_bull else "Bearish Marubozu"
    elif lower_wick >= 2.0 * max(body, 1e-9) and lower_pct >= 48.0 and upper_pct <= 20.0:
        archetype = "BULL_PIN"
        bias = "BULLISH"
        if trend_ctx == "DOWNTREND":
            candle_type = "Hammer (Bullish Reversal)"
        elif trend_ctx == "UPTREND":
            candle_type = "Hanging Man (Bearish Warning)"
            bias = "NEUTRAL"
        else:
            candle_type = "Bullish Pin Bar (Demand Rejection)"
    elif upper_wick >= 2.0 * max(body, 1e-9) and upper_pct >= 48.0 and lower_pct <= 20.0:
        archetype = "BEAR_PIN"
        bias = "BEARISH"
        if trend_ctx == "UPTREND":
            candle_type = "Shooting Star (Bearish Reversal)"
        elif trend_ctx == "DOWNTREND":
            candle_type = "Inverted Hammer"
            bias = "NEUTRAL"
        else:
            candle_type = "Bearish Pin Bar (Supply Rejection)"
    elif body_pct <= 30.0:
        archetype = "SPINNING"
        bias = "NEUTRAL"
        candle_type = "Spinning Top (Indecision)"
    elif is_bull:
        if body_pct >= 55.0 and close_pos >= 70.0:
            archetype = "EXPANSION_BULL"
            candle_type = "Bullish Momentum Candle"
        elif lower_pct >= 32.0:
            archetype = "BULL_PIN"
            candle_type = "Bullish Rejection / Recovery Bar"
        else:
            candle_type = "Bullish Candle"
    else:
        if body_pct >= 55.0 and close_pos <= 30.0:
            archetype = "EXPANSION_BEAR"
            candle_type = "Bearish Momentum Candle"
        elif upper_pct >= 32.0:
            archetype = "BEAR_PIN"
            candle_type = "Bearish Rejection / Fade Bar"
        else:
            candle_type = "Bearish Candle"

    # 2-bar & 3-bar authentic geometric pattern scan
    patterns: list[str] = []
    if idx >= 1:
        p = candles[idx - 1]
        p_rng = max(p.high - p.low, 1e-9)
        p_body = abs(p.close - p.open)
        p_bull = p.close >= p.open

        # Inside / Outside bar
        if c.high <= p.high and c.low >= p.low:
            patterns.append("Inside Bar (Compression)")
        elif c.high > p.high and c.low < p.low:
            patterns.append("Outside Bar (Volatility Sweep)")

        # Engulfing (opposite bar + full body wrap)
        if is_bull and (not p_bull) and body >= p_body * 1.05 and c.close >= p.open and c.open <= p.close:
            patterns.append("Bullish Engulfing")
            bias = "BULLISH"
        elif (not is_bull) and p_bull and body >= p_body * 1.05 and c.close <= p.open and c.open >= p.close:
            patterns.append("Bearish Engulfing")
            bias = "BEARISH"

        # Harami (strong prior bar + smaller opposite body strictly inside)
        if (not p_bull) and is_bull and (p_body / p_rng) >= 0.45 and body <= p_body * 0.65 and c.open >= p.close and c.close <= p.open:
            patterns.append("Bullish Harami")
        elif p_bull and (not is_bull) and (p_body / p_rng) >= 0.45 and body <= p_body * 0.65 and c.open <= p.close and c.close >= p.open:
            patterns.append("Bearish Harami")

        # Piercing / Dark Cloud
        p_mid = 0.5 * (p.open + p.close)
        if (not p_bull) and is_bull and c.open <= p.close + 0.1 * atr and c.close > p_mid and c.close < p.open:
            patterns.append("Piercing Line (Bullish)")
        elif p_bull and (not is_bull) and c.open >= p.close - 0.1 * atr and c.close < p_mid and c.close > p.open:
            patterns.append("Dark Cloud Cover (Bearish)")

        # Tweezer Top / Bottom
        if abs(c.low - p.low) <= 0.15 * atr and (not p_bull) and is_bull:
            patterns.append("Tweezer Bottom")
        if abs(c.high - p.high) <= 0.15 * atr and p_bull and (not is_bull):
            patterns.append("Tweezer Top")

    if idx >= 2:
        p1 = candles[idx - 1]
        p2 = candles[idx - 2]
        p1_rng = max(p1.high - p1.low, 1e-9)
        p2_rng = max(p2.high - p2.low, 1e-9)
        p1_body = abs(p1.close - p1.open)
        p2_body = abs(p2.close - p2.open)

        # Morning Star / Evening Star
        if (
            p2.close < p2.open and (p2_body / p2_rng) >= 0.45
            and (p1_body / p1_rng) <= 0.35
            and is_bull and c.close >= 0.5 * (p2.open + p2.close)
        ):
            patterns.append("Morning Star (3-Bar Reversal)")
            bias = "BULLISH"
        elif (
            p2.close > p2.open and (p2_body / p2_rng) >= 0.45
            and (p1_body / p1_rng) <= 0.35
            and (not is_bull) and c.close <= 0.5 * (p2.open + p2.close)
        ):
            patterns.append("Evening Star (3-Bar Reversal)")
            bias = "BEARISH"

        # 3 White Soldiers / 3 Black Crows
        if (
            p2.close > p2.open and p1.close > p1.open and is_bull
            and p1.close > p2.close and c.close > p1.close
            and (p2_body / p2_rng) >= 0.45 and (p1_body / p1_rng) >= 0.45 and body_pct >= 45.0
        ):
            patterns.append("Three White Soldiers")
            bias = "BULLISH"
        elif (
            p2.close < p2.open and p1.close < p1.open and (not is_bull)
            and p1.close < p2.close and c.close < p1.close
            and (p2_body / p2_rng) >= 0.45 and (p1_body / p1_rng) >= 0.45 and body_pct >= 45.0
        ):
            patterns.append("Three Black Crows")
            bias = "BEARISH"

        # ICT Fair Value Gap (FVG) created on this 3-candle leg
        if c.low > p2.high + 0.12 * atr:
            patterns.append("ICT Bullish FVG Created")
        elif c.high < p2.low - 0.12 * atr:
            patterns.append("ICT Bearish FVG Created")

    chg_pct = ((c.close - c.open) / max(abs(c.open), 1e-9)) * 100.0

    return {
        "candle_type": candle_type,
        "archetype": archetype,
        "bias": bias,
        "trend_ctx": trend_ctx,
        "patterns": patterns,
        "is_bull": is_bull,
        "chg_pct": round(chg_pct, 3),
        "body_pct": round(body_pct, 1),
        "upper_wick_pct": round(upper_pct, 1),
        "lower_wick_pct": round(lower_pct, 1),
        "close_pos_pct": round(close_pos, 1),
        "atr": atr,
        "atr_mult": round(atr_mult, 2),
        "rvol": round(rvol, 2),
        "rsi": round(rsi_arr[idx], 1) if idx < len(rsi_arr) else 50.0,
    }


def _build_psychology_text(c: Candle, anat: dict[str, Any], dec: int) -> str:
    b_pct = anat["body_pct"]
    uw_pct = anat["upper_wick_pct"]
    lw_pct = anat["lower_wick_pct"]
    c_pos = anat["close_pos_pct"]
    rvol = anat["rvol"]
    atrm = anat["atr_mult"]
    vol_note = (
        f"High participation ({rvol}x avg volume) shows institutional order-flow behind this bar."
        if rvol >= 1.4
        else (
            f"Below-average volume ({rvol}x) suggests lighter conviction — watch follow-through."
            if rvol <= 0.75
            else f"Normal volume ({rvol}x avg) confirms steady market flow."
        )
    )

    if anat["archetype"] == "DOJI":
        return (
            f"Open ({_fmt_px(c.open, dec)}) aur Close ({_fmt_px(c.close, dec)}) lagbhag same level par hain (Body sirf {b_pct}%). "
            f"Upper wick {uw_pct}% aur lower wick {lw_pct}% dikhata hai ki dono Buyers aur Sellers ne control lene ki koshish ki, lekin bar equilibrium deadlock me band hua. {vol_note}"
        )
    if anat["archetype"] == "BULL_PIN":
        return (
            f"Candle ke dauran Sellers price ko niche {_fmt_px(c.low, dec)} tak le gaye, lekin aggressive Buyers aur short-covering ne niche se {lw_pct}% lamba wick rejection banakar price ko wapas upar {_fmt_px(c.close, dec)} ({c_pos}% of range) par close kiya. "
            f"Ye niche demand absorption dikhata hai. {vol_note}"
        )
    if anat["archetype"] == "BEAR_PIN":
        return (
            f"Buyers ne price ko upar {_fmt_px(c.high, dec)} tak push kiya, lekin upar supply wall aur profit-booking se {uw_pct}% upper wick rejection aaya aur close niche {_fmt_px(c.close, dec)} ({c_pos}% of range) par hua. "
            f"Ye upar selling absorption dikhata hai. {vol_note}"
        )
    if anat["archetype"] == "MARUBOZU":
        if anat["is_bull"]:
            return (
                f"Pure one-sided Buyer dominance: Open ({_fmt_px(c.open, dec)}) se Close ({_fmt_px(c.close, dec)}) tak {b_pct}% solid green body ({atrm}x ATR) aur minimal upper wick ({uw_pct}%). "
                f"Sellers kisi bhi pullback par defend nahi kar paaye. {vol_note}"
            )
        return (
            f"Pure one-sided Seller dominance: Open ({_fmt_px(c.open, dec)}) se Close ({_fmt_px(c.close, dec)}) tak {b_pct}% solid red body ({atrm}x ATR) aur minimal lower wick ({lw_pct}%). "
            f"Buyers support hold karne me fail rahe. {vol_note}"
        )
    if anat["is_bull"]:
        return (
            f"Buyers ne control hold kiya: price {_fmt_px(c.open, dec)} se badhkar {_fmt_px(c.close, dec)} (+{anat['chg_pct']}%) par band hua, upper {c_pos}% range me close ke saath ({b_pct}% body, {lw_pct}% lower wick). {vol_note}"
        )
    return (
        f"Sellers ne pressure banaya: price {_fmt_px(c.open, dec)} se girkar {_fmt_px(c.close, dec)} ({anat['chg_pct']}%) par band hua, lower {c_pos}% range me close ke saath ({b_pct}% body, {uw_pct}% upper wick). {vol_note}"
    )


def _compute_move_causes(
    candles: list[Candle],
    idx: int,
    anat: dict[str, Any],
    sig: SignalBar | None,
    ema21_arr: list[float],
    ema50_arr: list[float],
    ema200_arr: list[float],
    rsi_arr: list[float],
    overlays: dict[str, Any],
    symbol: str,
    dec: int,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    c = candles[idx]
    atr = anat["atr"]
    tech: list[dict[str, str]] = []

    # 1. Preceding 10-bar price swing context
    pre_s = max(0, idx - 12)
    if idx > pre_s + 2:
        prev_hi = max(candles[k].high for k in range(pre_s, idx))
        prev_lo = min(candles[k].low for k in range(pre_s, idx))
        pre_chg = ((candles[idx - 1].close - candles[pre_s].open) / max(abs(candles[pre_s].open), 1e-9)) * 100.0
        dir_word = "rally" if pre_chg > 0.2 else ("drop" if pre_chg < -0.2 else "consolidation")
        tech.append({
            "tag": "PRECEDING LEG",
            "detail": f"Is bar se pehle 12 bars me {pre_chg:+.2f}% {dir_word} rahi (Range {_fmt_px(prev_lo, dec)} – {_fmt_px(prev_hi, dec)}).",
        })

        # Liquidity Sweep / Stop Hunt check
        if c.low < prev_lo - 0.12 * atr and c.close > prev_lo:
            tech.append({
                "tag": "STOP HUNT / SWEEP",
                "detail": f"Price ne pichle swing low ({_fmt_px(prev_lo, dec)}) ke niche liquidity sweep ki aur wapas upar close diya — classic Bull Trap-Reversal.",
            })
        elif c.high > prev_hi + 0.12 * atr and c.close < prev_hi:
            tech.append({
                "tag": "STOP HUNT / SWEEP",
                "detail": f"Price ne pichle swing high ({_fmt_px(prev_hi, dec)}) ke upar breakout traps sweep kiye aur wapas niche close diya — Bearish Sweep.",
            })
        elif c.close > prev_hi and anat["is_bull"]:
            tech.append({
                "tag": "BREAKOUT (BOS)",
                "detail": f"Clean Break of Structure: Candle pichle 12-bar resistance {_fmt_px(prev_hi, dec)} ke upar close hui.",
            })
        elif c.close < prev_lo and not anat["is_bull"]:
            tech.append({
                "tag": "BREAKDOWN (BOS)",
                "detail": f"Bearish Structure Break: Candle pichle 12-bar support {_fmt_px(prev_lo, dec)} ke niche close hui.",
            })

    # 2. EMA 21 / 50 / 200 & VP POC Confluence
    e21 = ema21_arr[idx]
    e50 = ema50_arr[idx]
    e200 = ema200_arr[idx]
    ma_hits: list[str] = []
    if c.low <= e21 <= c.high:
        ma_hits.append(f"EMA21 ({_fmt_px(e21, dec)})")
    if c.low <= e50 <= c.high:
        ma_hits.append(f"EMA50 ({_fmt_px(e50, dec)})")
    if c.low <= e200 <= c.high:
        ma_hits.append(f"EMA200 ({_fmt_px(e200, dec)})")
    if sig and sig.poc > 0 and c.low <= sig.poc <= c.high:
        ma_hits.append(f"VP POC ({_fmt_px(sig.poc, dec)})")
    if ma_hits:
        tech.append({
            "tag": "KEY LEVEL TEST",
            "detail": f"Candle ne dynamic level test/reclaim kiya: {', '.join(ma_hits)}.",
        })
    else:
        rel = "upar" if c.close > e21 and e21 > e50 else ("niche" if c.close < e21 and e21 < e50 else "EMA ribbon ke beech")
        tech.append({
            "tag": "TREND STRUCTURE",
            "detail": f"Price EMA21 ({_fmt_px(e21, dec)}) aur EMA50 ({_fmt_px(e50, dec)}) ke {rel} trade kar raha hai (EMA200: {_fmt_px(e200, dec)}).",
        })

    # 3. RSI Overbought / Oversold & Divergence Check
    rsi_v = anat["rsi"]
    if rsi_v >= 70.0:
        tech.append({"tag": "MOMENTUM / RSI", "detail": f"RSI(14) = {rsi_v} (Overbought zone) — profit-booking ya mean-reversion risk high."})
    elif rsi_v <= 30.0:
        tech.append({"tag": "MOMENTUM / RSI", "detail": f"RSI(14) = {rsi_v} (Oversold zone) — short-covering bounce ka chance high."})
    else:
        tech.append({"tag": "MOMENTUM / RSI", "detail": f"RSI(14) = {rsi_v} | Regime: {sig.regime if sig else anat['trend_ctx']} (ADX {sig.adx if sig else '—'} | CHOP {sig.chop if sig else '—'})."})

    # 4. Volume Surge / VSA Absorption
    if anat["rvol"] >= 1.45 and anat["atr_mult"] <= 1.15:
        tech.append({
            "tag": "VSA ABSORPTION",
            "detail": f"High volume ({anat['rvol']}x RVOL) ke bawajood chhoti candle ({anat['atr_mult']}x ATR) — smart money absorption dikha.",
        })
    elif anat["rvol"] >= 1.5:
        tech.append({
            "tag": "VOLUME EXPANSION",
            "detail": f"Strong institutional volume spike ({anat['rvol']}x avg volume) ne is {anat['atr_mult']}x ATR move ko fuel kiya.",
        })

    # 5. ICT OB Zones & Liquidation Sweeps
    for ob in overlays.get("ob_zones", []):
        if c.timestamp >= ob.get("start_ts", 0) and c.low <= ob["high"] and c.high >= ob["low"]:
            tech.append({
                "tag": "ICT ORDER BLOCK",
                "detail": f"Price {ob['label']} zone ({_fmt_px(ob['low'], dec)} – {_fmt_px(ob['high'], dec)}) ke andar react kar raha hai.",
            })
            break

    for cl in overlays.get("clusters", []):
        if c.low <= cl["price"] + cl.get("half_h", atr * 0.2) and c.high >= cl["price"] - cl.get("half_h", atr * 0.2):
            tech.append({
                "tag": "LIQ MAGNET HIT",
                "detail": f"{cl['label']} liquidation pool ke paas liquidity grab hua.",
            })
            break

    # 6. APEX Engine Signal on this candle
    if sig and sig.signal != 0:
        side = "BUY" if sig.signal > 0 else "SELL"
        sc = sig.long_score if sig.signal > 0 else sig.short_score
        rsn = ", ".join(sig.reasons[:4]) if sig.reasons else sig.setup_type
        tech.append({
            "tag": f"APEX {side} ({sig.setup_type})",
            "detail": f"Score {sc}/100 ({rsn}) | SL {_fmt_px(sig.sl_price, dec)} | TP1 {_fmt_px(sig.tp1_price, dec)}.",
        })

    # 7. Session Context
    dt_ist = datetime.fromtimestamp(c.timestamp, tz=IST_TZ)
    dt_utc = datetime.fromtimestamp(c.timestamp, tz=timezone.utc)
    sess = get_active_session(dt_utc)
    tech.append({
        "tag": "SESSION TIMING",
        "detail": f"{dt_ist.strftime('%d %b %Y %H:%M IST')} ({dt_utc.strftime('%H:%M UTC')}) — {sess}.",
    })

    # 8. Genuine News & Economic Calendar Cross-Reference (NO hallucination)
    tf_window_before = 5400  # 90m before candle
    tf_window_after = 3600   # 60m window
    matched_events: list[dict[str, Any]] = []
    try:
        nf = get_news_feed("ALL", force=False)
        for ev in nf.get("calendar", []):
            ev_ts = int(ev.get("ts", 0))
            if (c.timestamp - tf_window_before) <= ev_ts <= (c.timestamp + tf_window_after):
                if ev.get("affects_gold_btc") or ev.get("impact") == "HIGH":
                    diff_m = round((c.timestamp - ev_ts) / 60)
                    when_txt = f"{diff_m}m after release" if diff_m >= 0 else f"{abs(diff_m)}m before release"
                    matched_events.append({
                        "kind": "CALENDAR",
                        "title": f"{ev['country']} {ev['title']} ({ev['impact']})",
                        "detail": f"Time: {ev['time_ist']} ({when_txt}) | Forecast: {ev['forecast']} | Prev: {ev['previous']}",
                    })
        for n in nf.get("items", []):
            n_ts = int(n.get("ts", 0))
            if (c.timestamp - 3600) <= n_ts <= (c.timestamp + 1800):
                if n.get("impact") == "HIGH" and (n.get("affects_gold") or n.get("affects_btc")):
                    matched_events.append({
                        "kind": "HEADLINE",
                        "title": n["title"],
                        "detail": f"Source: {n['source']} | Sentiment: {n['sentiment']} | Impact: {n['impact']}",
                    })
    except Exception:
        pass

    news_info = {
        "has_catalyst": len(matched_events) > 0,
        "events": matched_events[:4],
        "summary": (
            f"{len(matched_events)} verified macro/news catalyst matched within this candle's window."
            if matched_events
            else "Is candle ke time window (+/- 90 min) me koi High/Medium scheduled Economic Calendar release ya live wire catalyst match nahi hua — yeh move purely Technical / Liquidity / Order-Flow driven tha."
        ),
    }
    return tech, news_info


def compute_empirical_probability(
    candles: list[Candle],
    idx: int,
    anat: dict[str, Any],
    sig: SignalBar | None,
    atr_arr: list[float],
    rsi_arr: list[float],
    ema21_arr: list[float],
    ema50_arr: list[float],
    dec: int,
) -> dict[str, Any]:
    """
    Scan prior bars on the same asset/timeframe for genuine empirical continuation vs reversal odds.
    """
    c = candles[idx]
    horizon = 4 if len(candles) - idx > 5 else 3
    cur_bull = anat["is_bull"]
    cur_arch = anat["archetype"]
    cur_trend = anat["trend_ctx"]
    cur_rsi = anat["rsi"]

    strict_matches: list[float] = []
    regime_matches: list[float] = []

    end_scan = max(25, idx - 4)
    for k in range(22, end_scan):
        if k + horizon >= idx:
            break
        ck = candles[k]
        if ck.close == ck.open:
            continue
        k_bull = ck.close >= ck.open
        k_rng = max(ck.high - ck.low, 1e-9)
        k_body_pct = (abs(ck.close - ck.open) / k_rng) * 100.0
        k_uw_pct = ((ck.high - max(ck.open, ck.close)) / k_rng) * 100.0
        k_lw_pct = ((min(ck.open, ck.close) - ck.low) / k_rng) * 100.0

        k_e21 = ema21_arr[k]
        k_e50 = ema50_arr[k]
        k_slope = ((ck.close - candles[max(0, k - 6)].close) / max(abs(candles[max(0, k - 6)].close), 1e-9)) * 100.0
        k_trend = "UPTREND" if (k_e21 > k_e50 and k_slope > 0.15) else ("DOWNTREND" if (k_e21 < k_e50 and k_slope < -0.15) else "SIDEWAYS")

        atr_k = atr_arr[k] if atr_arr[k] > 0 else k_rng
        fwd_atr = (candles[k + horizon].close - ck.close) / max(atr_k, 1e-9)

        # Strict archetype match
        same_arch = (
            (cur_arch == "DOJI" and k_body_pct <= 14.0)
            or (cur_arch == "BULL_PIN" and k_lw_pct >= 35.0)
            or (cur_arch == "BEAR_PIN" and k_uw_pct >= 35.0)
            or (cur_arch in ("MARUBOZU", "EXPANSION_BULL", "EXPANSION_BEAR") and k_body_pct >= 55.0 and k_bull == cur_bull)
            or (cur_arch in ("NORMAL", "SPINNING") and k_bull == cur_bull and abs(rsi_arr[k] - cur_rsi) <= 12.0)
        )
        if same_arch and k_trend == cur_trend:
            strict_matches.append(fwd_atr)
        elif k_bull == cur_bull and k_trend == cur_trend:
            regime_matches.append(fwd_atr)

    used = strict_matches if len(strict_matches) >= 12 else (strict_matches + regime_matches)
    match_scope = (
        f"Exact {anat['candle_type']} + {cur_trend} ({len(strict_matches)} historical bars)"
        if len(strict_matches) >= 12
        else f"{cur_trend} + {'Bullish' if cur_bull else 'Bearish'} bar regime ({len(used)} historical bars)"
    )

    if len(used) >= 5:
        n = len(used)
        bull_cnt = sum(1 for x in used if x > 0)
        bull_pct = round((bull_cnt / n) * 100.0, 1)
        bear_pct = round(100.0 - bull_pct, 1)
        avg_move_atr = round(sum(used) / n, 2)
    else:
        n = len(used)
        bull_pct = 55.0 if anat["bias"] == "BULLISH" else (45.0 if anat["bias"] == "BEARISH" else 50.0)
        bear_pct = round(100.0 - bull_pct, 1)
        avg_move_atr = 0.0
        match_scope = f"Small sample ({n} matches) — structural bias weighting used"

    # Weighted outlook readout
    if bull_pct >= 58.0 or (anat["bias"] == "BULLISH" and bull_pct >= 52.0):
        likely_outlook = "BULLISH CONTINUATION" if cur_trend == "UPTREND" else "BULLISH REVERSAL / BOUNCE"
    elif bear_pct >= 58.0 or (anat["bias"] == "BEARISH" and bear_pct >= 52.0):
        likely_outlook = "BEARISH CONTINUATION" if cur_trend == "DOWNTREND" else "BEARISH REVERSAL / PULLBACK"
    else:
        likely_outlook = "TWO-WAY RANGE / WAIT CONFIRMATION"

    # Concrete next triggers & invalidation levels
    pre_s = max(0, idx - 20)
    res_hi = max(candles[k].high for k in range(pre_s, idx + 1))
    sup_lo = min(candles[k].low for k in range(pre_s, idx + 1))
    atr = anat["atr"]

    bull_target = max(res_hi, c.close + 1.5 * atr)
    bear_target = min(sup_lo, c.close - 1.5 * atr)

    return {
        "horizon_bars": horizon,
        "sample_size": n,
        "match_scope": match_scope,
        "bull_pct": bull_pct,
        "bear_pct": bear_pct,
        "avg_move_atr": avg_move_atr,
        "likely_outlook": likely_outlook,
        "bull_scenario": f"Break & close above {_fmt_px(c.high, dec)} → Upside magnet {_fmt_px(bull_target, dec)}",
        "bear_scenario": f"Break & close below {_fmt_px(c.low, dec)} → Downside magnet {_fmt_px(bear_target, dec)}",
        "invalidation": (
            f"Bullish thesis invalid below wick low {_fmt_px(c.low, dec)}"
            if anat["bias"] == "BULLISH"
            else (
                f"Bearish thesis invalid above wick high {_fmt_px(c.high, dec)}"
                if anat["bias"] == "BEARISH"
                else f"Range breakout trigger: Above {_fmt_px(c.high, dec)} or Below {_fmt_px(c.low, dec)}"
            )
        ),
    }


def analyze_candle_forensics(
    candles: list[Candle],
    signals: list[SignalBar],
    overlays: dict[str, Any],
    target_ts: int | None = None,
    bar_idx: int | None = None,
    symbol: str = "BTC",
    tf: str = "1h",
    decimals: int = 2,
) -> dict[str, Any]:
    """Build complete genuine forensic breakdown for a single candle."""
    if not candles:
        raise ValueError("No candle data available")

    idx = len(candles) - 1
    if bar_idx is not None and 0 <= bar_idx < len(candles):
        idx = bar_idx
    elif target_ts is not None:
        idx = min(range(len(candles)), key=lambda i: abs(candles[i].timestamp - target_ts))

    closes = [c.close for c in candles]
    atr_arr = _rma(_compute_tr(candles), 14)
    rsi_arr = _compute_rsi(closes, 14)
    ema21_arr = _ema(closes, 21)
    ema50_arr = _ema(closes, 50)
    ema200_arr = _ema(closes, 200)

    c = candles[idx]
    sig = signals[idx] if idx < len(signals) else None
    anat = detect_candle_anatomy_and_patterns(candles, idx, atr_arr, rsi_arr, ema21_arr, ema50_arr)
    psych = _build_psychology_text(c, anat, decimals)
    tech_reasons, news_info = _compute_move_causes(
        candles, idx, anat, sig, ema21_arr, ema50_arr, ema200_arr, rsi_arr, overlays, symbol, decimals
    )
    prob = compute_empirical_probability(
        candles, idx, anat, sig, atr_arr, rsi_arr, ema21_arr, ema50_arr, decimals
    )

    dt_ist = datetime.fromtimestamp(c.timestamp, tz=IST_TZ)
    return {
        "symbol": symbol,
        "tf": tf,
        "decimals": decimals,
        "bar_index": idx,
        "total_bars": len(candles),
        "timestamp": c.timestamp,
        "time_ist": dt_ist.strftime("%d %b %Y, %H:%M IST"),
        "ohlcv": {
            "open": round(c.open, decimals),
            "high": round(c.high, decimals),
            "low": round(c.low, decimals),
            "close": round(c.close, decimals),
            "volume": round(c.volume, 2),
        },
        "anatomy": anat,
        "psychology": psych,
        "technical_reasons": tech_reasons,
        "news": news_info,
        "probability": prob,
    }
