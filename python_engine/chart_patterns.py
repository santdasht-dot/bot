"""Automatic Classic Chart Pattern Detector (Reversal, Continuation, Neutral).

Detects all 15 classic price-action chart patterns using ATR-normalized swing pivots
and trendline boundary regression, outputting exact Trendlines, ZigZag vertices,
Necklines, Entry, Stop, and Measured-Move Targets:
  Reversal (6): Double Bottom, Double Top, Head & Shoulders, Inv. Head & Shoulders,
                Falling Wedge, Rising Wedge
  Continuation (6): Bullish/Bearish Flag, Bullish/Bearish Rectangle, Bullish/Bearish Pennant
  Neutral (3): Ascending Triangle, Descending Triangle, Symmetrical Triangle
"""

from __future__ import annotations

from dataclasses import dataclass

from data_fetcher import Candle


@dataclass
class SwingPt:
    idx: int
    ts: int
    price: float
    kind: str  # "H" or "L"


def _compute_atr14(candles: list[Candle]) -> list[float]:
    n = len(candles)
    atr = [0.0] * n
    if n == 0:
        return atr
    tr = [0.0] * n
    tr[0] = max(1e-9, candles[0].high - candles[0].low)
    for i in range(1, n):
        pc = candles[i - 1].close
        tr[i] = max(candles[i].high - candles[i].low, abs(candles[i].high - pc), abs(candles[i].low - pc))
    atr[0] = tr[0]
    alpha = 1.0 / 14.0
    for i in range(1, n):
        atr[i] = alpha * tr[i] + (1.0 - alpha) * atr[i - 1]
    return atr


def _extract_pivots(candles: list[Candle], left: int = 3, right: int = 3) -> list[SwingPt]:
    n = len(candles)
    raw: list[SwingPt] = []
    for i in range(left, n - right):
        hi = candles[i].high
        lo = candles[i].low
        if all(hi >= candles[i - k].high and hi > candles[i + k].high for k in range(1, left + 1)) and all(
            hi >= candles[i + k].high for k in range(1, right + 1)
        ):
            raw.append(SwingPt(i, candles[i].timestamp, hi, "H"))
        if all(lo <= candles[i - k].low and lo < candles[i + k].low for k in range(1, left + 1)) and all(
            lo <= candles[i + k].low for k in range(1, right + 1)
        ):
            raw.append(SwingPt(i, candles[i].timestamp, lo, "L"))

    # Add trailing unconfirmed extremum if significant
    if n > left + right + 2 and raw:
        tail_start = max(raw[-1].idx + 1, n - right)
        if tail_start < n:
            if raw[-1].kind == "H":
                lo_idx = min(range(tail_start, n), key=lambda k: candles[k].low)
                raw.append(SwingPt(lo_idx, candles[lo_idx].timestamp, candles[lo_idx].low, "L"))
            else:
                hi_idx = max(range(tail_start, n), key=lambda k: candles[k].high)
                raw.append(SwingPt(hi_idx, candles[hi_idx].timestamp, candles[hi_idx].high, "H"))

    # Enforce alternating H / L sequence keeping more extreme points
    alt: list[SwingPt] = []
    for pt in sorted(raw, key=lambda p: (p.idx, 0 if p.kind == "L" else 1)):
        if not alt:
            alt.append(pt)
            continue
        if alt[-1].kind == pt.kind:
            if (pt.kind == "H" and pt.price >= alt[-1].price) or (pt.kind == "L" and pt.price <= alt[-1].price):
                alt[-1] = pt
        else:
            alt.append(pt)
    return alt


def _ols_line(pts: list[tuple[int, float]]) -> tuple[float, float]:
    k = len(pts)
    mx = sum(p[0] for p in pts) / k
    my = sum(p[1] for p in pts) / k
    denom = sum((p[0] - mx) ** 2 for p in pts)
    if denom <= 1e-9:
        return 0.0, my
    m = sum((p[0] - mx) * (p[1] - my) for p in pts) / denom
    b = my - m * mx
    return m, b


def _fmt_status(candles: list[Candle], end_idx: int, entry: float, bias: str) -> str:
    n = len(candles)
    if end_idx >= n - 2:
        return "FORMING"
    post = candles[end_idx + 1 : n]
    if bias == "BULLISH":
        return "BREAKOUT" if any(b.close > entry for b in post) else "FORMING"
    if bias == "BEARISH":
        return "BREAKDOWN" if any(b.close < entry for b in post) else "FORMING"
    if any(b.close > entry for b in post):
        return "BREAKOUT"
    return "ACTIVE"


def _make_pattern(
    name: str,
    category: str,
    bias: str,
    start_idx: int,
    end_idx: int,
    candles: list[Candle],
    zigzag: list[dict],
    upper_line: dict | None,
    lower_line: dict | None,
    neckline: dict | None,
    entry: float,
    stop: float,
    target: float,
    score: float,
    status: str | None = None,
    target_alt: float | None = None,
) -> dict:
    st = status or _fmt_status(candles, end_idx, entry, bias)
    return {
        "name": name,
        "category": category,
        "bias": bias,
        "status": st,
        "start_idx": start_idx,
        "end_idx": end_idx,
        "start_ts": candles[start_idx].timestamp,
        "end_ts": candles[end_idx].timestamp,
        "zigzag": zigzag,
        "upper": upper_line,
        "lower": lower_line,
        "neckline": neckline,
        "entry": round(entry, 4),
        "stop": round(stop, 4),
        "target": round(target, 4),
        "target_alt": round(target_alt, 4) if target_alt is not None else None,
        "score": round(score, 2),
    }


def detect_chart_patterns(candles: list[Candle], lookback_bars: int = 140, max_patterns: int = 2) -> list[dict]:
    """Scan recent bars for Reversal, Continuation, and Neutral classic chart patterns."""
    n = len(candles)
    if n < 35:
        return []

    atr = _compute_atr14(candles)
    pivots = _extract_pivots(candles, left=3, right=3)
    min_bar = max(14, n - lookback_bars)
    candidates: list[dict] = []

    # ------------------------------------------------------------------
    # 1. REVERSAL SWING PATTERNS (Double Bottom/Top, H&S, Inv H&S)
    # ------------------------------------------------------------------
    for i in range(len(pivots)):
        # Double Bottom: H0 -> L1 -> H1 -> L2
        if i + 3 < len(pivots):
            p0, p1, p2, p3 = pivots[i], pivots[i + 1], pivots[i + 2], pivots[i + 3]
            if p0.kind == "H" and p1.kind == "L" and p2.kind == "H" and p3.kind == "L" and p3.idx >= min_bar:
                span = p3.idx - p1.idx
                a = max(1e-9, atr[p3.idx])
                h_neck = p2.price
                bot = min(p1.price, p3.price)
                height = h_neck - bot
                diff_bot = abs(p1.price - p3.price)
                if 8 <= span <= 70 and height >= 2.0 * a and diff_bot <= max(0.45 * a, 0.14 * height) and p0.price >= h_neck:
                    entry = h_neck
                    stop = bot - 0.30 * a
                    target = entry + height
                    zz = [{"ts": p.ts, "price": p.price} for p in (p0, p1, p2, p3)]
                    neck = {"t1": p1.ts, "p1": entry, "t2": candles[min(n - 1, p3.idx + 6)].timestamp, "p2": entry}
                    sc = 80.0 - (diff_bot / max(a, 1e-9)) * 8.0 + (p3.idx / n) * 16.0
                    candidates.append(_make_pattern(
                        "DOUBLE BOTTOM", "REVERSAL", "BULLISH", p0.idx, p3.idx, candles,
                        zz, None, None, neck, entry, stop, target, sc,
                    ))

            # Double Top: L0 -> H1 -> L1 -> H2
            if p0.kind == "L" and p1.kind == "H" and p2.kind == "L" and p3.kind == "H" and p3.idx >= min_bar:
                span = p3.idx - p1.idx
                a = max(1e-9, atr[p3.idx])
                l_neck = p2.price
                top = max(p1.price, p3.price)
                height = top - l_neck
                diff_top = abs(p1.price - p3.price)
                if 8 <= span <= 70 and height >= 2.0 * a and diff_top <= max(0.45 * a, 0.14 * height) and p0.price <= l_neck:
                    entry = l_neck
                    stop = top + 0.30 * a
                    target = entry - height
                    zz = [{"ts": p.ts, "price": p.price} for p in (p0, p1, p2, p3)]
                    neck = {"t1": p1.ts, "p1": entry, "t2": candles[min(n - 1, p3.idx + 6)].timestamp, "p2": entry}
                    sc = 80.0 - (diff_top / max(a, 1e-9)) * 8.0 + (p3.idx / n) * 16.0
                    candidates.append(_make_pattern(
                        "DOUBLE TOP", "REVERSAL", "BEARISH", p0.idx, p3.idx, candles,
                        zz, None, None, neck, entry, stop, target, sc,
                    ))

        # Head & Shoulders / Inv. Head & Shoulders (5 pivots)
        if i + 4 < len(pivots):
            p1, p2, p3, p4, p5 = pivots[i], pivots[i + 1], pivots[i + 2], pivots[i + 3], pivots[i + 4]
            a = max(1e-9, atr[p5.idx])
            span = p5.idx - p1.idx
            # Head & Shoulders: H1 -> L1 -> H2 -> L2 -> H3
            if p1.kind == "H" and p2.kind == "L" and p3.kind == "H" and p4.kind == "L" and p5.kind == "H" and p5.idx >= min_bar:
                neck_mid = 0.5 * (p2.price + p4.price)
                head_h = p3.price - neck_mid
                if (
                    16 <= span <= 95
                    and head_h >= 2.0 * a
                    and p3.price > p1.price + 0.45 * a
                    and p3.price > p5.price + 0.45 * a
                    and abs(p1.price - p5.price) <= 0.38 * head_h
                    and abs(p2.price - p4.price) <= 0.35 * head_h
                ):
                    slope_n = (p4.price - p2.price) / max(1, p4.idx - p2.idx)
                    end_ext = min(n - 1, p5.idx + 6)
                    entry = p4.price + slope_n * (p5.idx - p4.idx)
                    stop = p5.price + 0.25 * a
                    target = entry - head_h
                    zz = [{"ts": p.ts, "price": p.price} for p in (p1, p2, p3, p4, p5)]
                    neck = {"t1": p2.ts, "p1": p2.price, "t2": candles[end_ext].timestamp, "p2": p2.price + slope_n * (end_ext - p2.idx)}
                    sc = 80.5 + (p5.idx / n) * 18.0
                    candidates.append(_make_pattern(
                        "HEAD & SHOULDERS", "REVERSAL", "BEARISH", p1.idx, p5.idx, candles,
                        zz, None, None, neck, entry, stop, target, sc,
                    ))

            # Inv. Head & Shoulders: L1 -> H1 -> L2 -> H2 -> L3
            if p1.kind == "L" and p2.kind == "H" and p3.kind == "L" and p4.kind == "H" and p5.kind == "L" and p5.idx >= min_bar:
                neck_mid = 0.5 * (p2.price + p4.price)
                head_h = neck_mid - p3.price
                if (
                    16 <= span <= 95
                    and head_h >= 2.0 * a
                    and p3.price < p1.price - 0.45 * a
                    and p3.price < p5.price - 0.45 * a
                    and abs(p1.price - p5.price) <= 0.38 * head_h
                    and abs(p2.price - p4.price) <= 0.35 * head_h
                ):
                    slope_n = (p4.price - p2.price) / max(1, p4.idx - p2.idx)
                    end_ext = min(n - 1, p5.idx + 6)
                    entry = p4.price + slope_n * (p5.idx - p4.idx)
                    stop = p5.price - 0.25 * a
                    target = entry + head_h
                    zz = [{"ts": p.ts, "price": p.price} for p in (p1, p2, p3, p4, p5)]
                    neck = {"t1": p2.ts, "p1": p2.price, "t2": candles[end_ext].timestamp, "p2": p2.price + slope_n * (end_ext - p2.idx)}
                    sc = 80.5 + (p5.idx / n) * 18.0
                    candidates.append(_make_pattern(
                        "INV. HEAD & SHOULDERS", "REVERSAL", "BULLISH", p1.idx, p5.idx, candles,
                        zz, None, None, neck, entry, stop, target, sc,
                    ))

    # ------------------------------------------------------------------
    # 2. GEOMETRIC TRENDLINE ENVELOPE PATTERNS (Wedges, Flags, Rectangles, Pennants, Triangles)
    # ------------------------------------------------------------------
    for w_start in range(min_bar, n - 12, 4):
        for w_len in (14, 22, 32, 44):
            w_end = min(n - 1, w_start + w_len)
            if w_end - w_start < 12:
                continue
            win_piv = [p for p in pivots if w_start <= p.idx <= w_end]
            hi_pts = [(p.idx, p.price) for p in win_piv if p.kind == "H"]
            lo_pts = [(p.idx, p.price) for p in win_piv if p.kind == "L"]
            if len(win_piv) < 5 or len(hi_pts) < 2 or len(lo_pts) < 2:
                continue

            m_u, b_u = _ols_line(hi_pts)
            m_l, b_l = _ols_line(lo_pts)
            a = max(1e-9, sum(atr[w_start : w_end + 1]) / (w_end - w_start + 1))

            u0 = m_u * w_start + b_u
            l0 = m_l * w_start + b_l
            u1 = m_u * w_end + b_u
            l1 = m_l * w_end + b_l
            w0 = u0 - l0
            w1 = u1 - l1
            if w0 <= 1.0 * a or w1 <= 0.15 * w0:
                continue

            # Containment check: >=90% of closes stay inside tight boundary + pivots touch lines
            pad = 0.40 * a
            inside = 0
            for k in range(w_start, w_end + 1):
                uk = m_u * k + b_u + pad
                lk = m_l * k + b_l - pad
                if lk <= candles[k].close <= uk:
                    inside += 1
            if inside / (w_end - w_start + 1) < 0.90:
                continue
            hi_touch = sum(1 for px, py in hi_pts if abs(py - (m_u * px + b_u)) <= 0.45 * a)
            lo_touch = sum(1 for px, py in lo_pts if abs(py - (m_l * px + b_l)) <= 0.45 * a)
            if hi_touch < 2 or lo_touch < 2:
                continue

            su = m_u / a  # ATR change per bar
            sl = m_l / a
            ratio = w1 / w0

            # Pole context (8..18 bars prior to w_start)
            pole_i = max(0, w_start - 14)
            pole_move = (candles[w_start].close - candles[pole_i].close) / a

            zz = [{"ts": p.ts, "price": p.price} for p in win_piv]
            up_l = {"t1": candles[w_start].timestamp, "p1": u0, "t2": candles[w_end].timestamp, "p2": u1}
            lo_l = {"t1": candles[w_start].timestamp, "p1": l0, "t2": candles[w_end].timestamp, "p2": l1}
            recency_bonus = (w_end / n) * 18.0

            # Flags (strong pole + parallel counter-sloping channel)
            if abs(su - sl) <= 0.045 and 0.72 <= ratio <= 1.28 and w_len <= 24:
                if pole_move >= 1.8 and su <= -0.015 and sl <= -0.015:
                    candidates.append(_make_pattern(
                        "BULLISH FLAG", "CONTINUATION", "BULLISH", w_start, w_end, candles,
                        zz, up_l, lo_l, None, u1, l1 - 0.2 * a, u1 + max(w0, abs(pole_move) * a * 0.75), 84.0 + recency_bonus,
                    ))
                    continue
                if pole_move <= -1.8 and su >= 0.015 and sl >= 0.015:
                    candidates.append(_make_pattern(
                        "BEARISH FLAG", "CONTINUATION", "BEARISH", w_start, w_end, candles,
                        zz, up_l, lo_l, None, l1, u1 + 0.2 * a, l1 - max(w0, abs(pole_move) * a * 0.75), 84.0 + recency_bonus,
                    ))
                    continue

            # Pennants (strong pole + short converging symmetric triangle)
            if w_len <= 22 and ratio <= 0.68 and su <= -0.02 and sl >= 0.02:
                if pole_move >= 1.9:
                    candidates.append(_make_pattern(
                        "BULLISH PENNANT", "CONTINUATION", "BULLISH", w_start, w_end, candles,
                        zz, up_l, lo_l, None, u1, l1 - 0.2 * a, u1 + max(w0, abs(pole_move) * a * 0.75), 83.0 + recency_bonus,
                    ))
                    continue
                if pole_move <= -1.9:
                    candidates.append(_make_pattern(
                        "BEARISH PENNANT", "CONTINUATION", "BEARISH", w_start, w_end, candles,
                        zz, up_l, lo_l, None, l1, u1 + 0.2 * a, l1 - max(w0, abs(pole_move) * a * 0.75), 83.0 + recency_bonus,
                    ))
                    continue

            # Rectangles (flat upper & lower)
            if abs(su) <= 0.018 and abs(sl) <= 0.018 and 0.80 <= ratio <= 1.22 and len(hi_pts) >= 2 and len(lo_pts) >= 2:
                if pole_move >= 0:
                    candidates.append(_make_pattern(
                        "BULLISH RECTANGLE", "CONTINUATION", "BULLISH", w_start, w_end, candles,
                        zz, up_l, lo_l, None, u1, l1, u1 + w0, 76.0 + recency_bonus,
                    ))
                else:
                    candidates.append(_make_pattern(
                        "BEARISH RECTANGLE", "CONTINUATION", "BEARISH", w_start, w_end, candles,
                        zz, up_l, lo_l, None, l1, u1, l1 - w0, 76.0 + recency_bonus,
                    ))
                continue

            # Wedges (both lines slope same direction & converge)
            if su <= -0.025 and sl <= -0.010 and su < sl and ratio <= 0.76:
                candidates.append(_make_pattern(
                    "FALLING WEDGE", "REVERSAL", "BULLISH", w_start, w_end, candles,
                    zz, up_l, lo_l, None, u1, l1 - 0.2 * a, u1 + w0, 81.0 + recency_bonus,
                ))
                continue
            if su >= 0.010 and sl >= 0.025 and sl > su and ratio <= 0.76:
                candidates.append(_make_pattern(
                    "RISING WEDGE", "REVERSAL", "BEARISH", w_start, w_end, candles,
                    zz, up_l, lo_l, None, l1, u1 + 0.2 * a, l1 - w0, 81.0 + recency_bonus,
                ))
                continue

            # Neutral / Breakout Triangles
            if abs(su) <= 0.018 and sl >= 0.025 and ratio <= 0.78:
                candidates.append(_make_pattern(
                    "ASCENDING TRIANGLE", "NEUTRAL", "BULLISH", w_start, w_end, candles,
                    zz, up_l, lo_l, None, u1, l1, u1 + w0, 79.0 + recency_bonus, target_alt=l1 - w0,
                ))
            elif abs(sl) <= 0.018 and su <= -0.025 and ratio <= 0.78:
                candidates.append(_make_pattern(
                    "DESCENDING TRIANGLE", "NEUTRAL", "BEARISH", w_start, w_end, candles,
                    zz, up_l, lo_l, None, l1, u1, l1 - w0, 79.0 + recency_bonus, target_alt=u1 + w0,
                ))
            elif su <= -0.022 and sl >= 0.022 and 0.18 <= ratio <= 0.72:
                candidates.append(_make_pattern(
                    "SYMMETRICAL TRIANGLE", "NEUTRAL", "NEUTRAL", w_start, w_end, candles,
                    zz, up_l, lo_l, None, u1, l1, u1 + w0, 77.0 + recency_bonus, target_alt=l1 - w0,
                ))

    # Deduplicate overlapping windows, keeping highest-scored non-overlapping patterns
    candidates.sort(key=lambda p: p["score"], reverse=True)
    selected: list[dict] = []
    for p in candidates:
        overlaps = False
        for s in selected:
            ov = min(p["end_idx"], s["end_idx"]) - max(p["start_idx"], s["start_idx"])
            if ov > 2:
                overlaps = True
                break
        if not overlaps:
            selected.append(p)
        if len(selected) >= max_patterns:
            break

    selected.sort(key=lambda p: p["end_idx"])
    return selected
