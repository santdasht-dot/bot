"""APEX Master Trade Admin Supervisor.

Evaluates every candidate signal across 5 institutional pillars before approving a final trade:
  1. Technicals & HTF Confluence (30 pts)
  2. Volume, RVOL & Delta Flow (20 pts)
  3. Candle Psychology & Wick Conviction (20 pts)
  4. Classic Chart Pattern Alignment (15 pts)
  5. News & Volatility Macro Guard (15 pts)
"""

from __future__ import annotations

from data_fetcher import Candle
from indicators import SignalBar


def evaluate_admin_verdict(
    candles: list[Candle],
    signals: list[SignalBar],
    chart_patterns: list[dict],
    news_feed: dict | None = None,
    min_admin_score: int = 68,
) -> tuple[list[SignalBar], dict]:
    """Filter candidate signals through the 5-pillar Admin and return (filtered_signals, admin_summary)."""
    n = len(candles)
    if n == 0 or len(signals) != n:
        return signals, {"status": "IDLE", "score": 0, "pillars": {}, "veto_reason": ""}

    # Precompute 20-bar volume SMA & EMA21/EMA50 for local trend veto
    closes = [c.close for c in candles]
    ema21 = [closes[0]] * n
    ema50 = [closes[0]] * n
    a21 = 2.0 / 22.0
    a50 = 2.0 / 51.0
    for i in range(1, n):
        ema21[i] = a21 * closes[i] + (1.0 - a21) * ema21[i - 1]
        ema50[i] = a50 * closes[i] + (1.0 - a50) * ema50[i - 1]

    vols = [c.volume if c.volume > 0 else 1.0 for c in candles]
    has_vol_series = any(v > 1.0 for v in vols[-min(n, 30):])
    vol_sma = [1.0] * n
    run_v = 0.0
    for i, v in enumerate(vols):
        run_v += v
        if i >= 20:
            run_v -= vols[i - 20]
        vol_sma[i] = run_v / min(i + 1, 20)

    # Check high-impact news catalyst for live/latest bar
    news_risk = False
    news_note = "Clear"
    if news_feed:
        alerts = news_feed.get("volatility_alerts") or []
        if alerts:
            news_risk = True
            news_note = str(alerts[0].get("title", "High-Impact Macro Event"))[:48]

    filtered: list[SignalBar] = []
    approved_cnt = 0
    vetoed_cnt = 0
    last_verdict = {"status": "SCANNING", "score": 0, "pillars": {}, "veto_reason": "", "news": news_note}

    for i, sig in enumerate(signals):
        if sig.signal == 0:
            filtered.append(sig)
            continue

        c = candles[i]
        d = 1 if sig.signal > 0 else -1
        rng = max(c.high - c.low, 1e-9)
        body = abs(c.close - c.open)
        close_pos = (c.close - c.low) / rng
        upper_wick = c.high - max(c.open, c.close)
        lower_wick = min(c.open, c.close) - c.low
        rvol = vols[i] / vol_sma[i] if vol_sma[i] > 0 else 1.0

        veto_reasons: list[str] = []

        # 1. Technicals & HTF (30 pts)
        base_sc = sig.long_score if d == 1 else sig.short_score
        p_tech = min(30, round((base_sc / 100.0) * 30))
        if sig.htf_bias != 0 and sig.htf_bias != d:
            veto_reasons.append("HTF Bias Opposing")
        if d == -1 and ema21[i] > ema50[i] and c.close > ema50[i]:
            veto_reasons.append("Local Uptrend (EMA21>EMA50)")
        elif d == 1 and ema21[i] < ema50[i] and c.close < ema50[i]:
            veto_reasons.append("Local Downtrend (EMA21<EMA50)")

        # 2. Volume & Flow (20 pts)
        if not has_vol_series:
            p_vol = 16
        elif rvol >= 1.20:
            p_vol = 20
        elif rvol >= 0.85:
            p_vol = 15
        elif rvol >= 0.65:
            p_vol = 10
        else:
            p_vol = 4
            veto_reasons.append(f"Weak Volume (RVOL {rvol:.2f}x)")

        # 3. Candle Psychology (20 pts)
        p_candle = 14
        if d == 1:
            if upper_wick > 1.6 * max(body, rng * 0.08) and close_pos < 0.45:
                p_candle = 4
                veto_reasons.append("Bearish Rejection Wick")
            elif close_pos >= 0.62 and c.close > c.open:
                p_candle = 20
        else:
            if lower_wick > 1.6 * max(body, rng * 0.08) and close_pos > 0.55:
                p_candle = 4
                veto_reasons.append("Bullish Rejection Wick")
            elif close_pos <= 0.38 and c.close < c.open:
                p_candle = 20

        # 4. Chart Pattern Alignment (15 pts)
        p_pat = 10
        pat_note = "Neutral"
        for pat in chart_patterns:
            if pat["start_idx"] <= i <= pat["end_idx"] + 12:
                pb = pat.get("bias", "NEUTRAL")
                if (d == 1 and pb == "BULLISH") or (d == -1 and pb == "BEARISH"):
                    p_pat = 15
                    pat_note = pat["name"]
                    break
                if (d == 1 and pb == "BEARISH") or (d == -1 and pb == "BULLISH"):
                    p_pat = 3
                    pat_note = f"Opposing {pat['name']}"
                    if pat.get("status") in ("BREAKOUT", "BREAKDOWN"):
                        veto_reasons.append(f"Opposing {pat['name']}")
                    break

        # 5. News & Macro Risk (15 pts)
        is_recent = i >= n - 6
        p_news = 8 if (is_recent and news_risk) else 15

        admin_score = p_tech + p_vol + p_candle + p_pat + p_news
        approved = (len(veto_reasons) == 0) and (admin_score >= min_admin_score)

        # HedgeAgents-style dynamic risk multiplier (0.5x defensive, 1.0x standard, 1.5x A+ conviction)
        if admin_score >= 88 and rvol >= 1.20 and not (is_recent and news_risk):
            risk_mult = 1.5
        elif admin_score < 76 or (is_recent and news_risk) or sig.chop > 52.0:
            risk_mult = 0.5
        else:
            risk_mult = 1.0

        verdict = {
            "status": "APPROVED" if approved else "VETOED",
            "direction": d,
            "setup": sig.setup_type,
            "score": admin_score,
            "risk_mult": risk_mult,
            "pillars": {
                "technicals": p_tech,
                "volume": p_vol,
                "candle": p_candle,
                "pattern": p_pat,
                "news": p_news,
            },
            "pattern_note": pat_note,
            "rvol": round(rvol, 2),
            "news": news_note,
            "veto_reason": ", ".join(veto_reasons) if veto_reasons else ("" if approved else f"Score {admin_score} < {min_admin_score}"),
        }
        last_verdict = verdict

        if approved:
            approved_cnt += 1
            filtered.append(sig)
        else:
            vetoed_cnt += 1
            # Suppress unapproved signal from firing as a trade
            filtered.append(
                SignalBar(
                    sig.index, sig.timestamp, sig.close, sig.atr, sig.adx, sig.chop,
                    sig.regime, sig.htf_bias, sig.long_score, sig.short_score,
                    0, "", sig.close, sig.close, sig.close, sig.close,
                    sig.poc, sig.vah, sig.val, sig.reasons,
                )
            )

    last_verdict["approved_count"] = approved_cnt
    last_verdict["vetoed_count"] = vetoed_cnt
    return filtered, last_verdict
