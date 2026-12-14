"""Realistic walk-forward backtester for the APEX Institutional Confluence Engine."""

from __future__ import annotations

import math
from dataclasses import dataclass

from data_fetcher import Candle, load_candles
from indicators import BTC_CONFIG, GOLD_CONFIG, AssetConfig, SignalBar, _compute_supertrend, _compute_tr, _rma, compute_signals


@dataclass
class Trade:
    entry_idx: int
    exit_idx: int
    direction: int  # +1 Long, -1 Short
    setup_type: str
    score: int
    entry_price: float
    sl_price: float
    tp1_price: float
    tp2_price: float
    tp3_price: float
    exit_price: float
    pnl_r: float
    pnl_pct: float
    exit_reason: str


@dataclass
class BacktestReport:
    name: str
    total_bars: int
    trades: int
    win_rate: float
    profit_factor: float
    expectancy_r: float
    total_return_pct: float
    max_drawdown_pct: float
    sharpe_approx: float
    sweep_trades: int
    sweep_wr: float
    trend_trades: int
    trend_wr: float
    strong_trades: int
    strong_wr: float
    max_trade_r: float = 0.0


def run_backtest(
    name: str,
    candles: list[Candle],
    signals: list[SignalBar],
    cfg: AssetConfig,
    risk_per_trade_pct: float = 1.0,
) -> tuple[BacktestReport, list[Trade]]:
    """Simulate trades: tight SL, 50% TP1 (1.5R)->BE, 50% uncapped Supertrend Runner."""
    trades: list[Trade] = []
    equity = 100.0
    peak_equity = 100.0
    max_dd = 0.0
    returns_r: list[float] = []

    tr = _compute_tr(candles)
    atr10 = _rma(tr, 10)
    st_dir, st_line = _compute_supertrend(candles, atr10, 3.0)

    i = 0
    n = len(candles)
    fee_pct = cfg.fee_bps_roundtrip / 10000.0
    bar_dt_sec = (candles[1].timestamp - candles[0].timestamp) if n >= 2 else 3600
    allow_pyr = not (cfg.profile == "BTC" and bar_dt_sec <= 900)

    while i < n - 2:
        sig = signals[i]
        if sig.signal == 0:
            i += 1
            continue

        # Enter at next bar's open (zero look-ahead)
        entry_idx = i + 1
        entry_price = candles[entry_idx].open
        direction = 1 if sig.signal > 0 else -1

        # Re-anchor tight SL distance from actual next-bar open
        risk_dist = abs(sig.close - sig.sl_price)
        if risk_dist <= 0:
            i += 1
            continue

        sl = entry_price - risk_dist if direction == 1 else entry_price + risk_dist
        tp1 = entry_price + 1.5 * risk_dist if direction == 1 else entry_price - 1.5 * risk_dist
        tp2 = entry_price + 3.0 * risk_dist if direction == 1 else entry_price - 3.0 * risk_dist
        tp3 = entry_price + 5.0 * risk_dist if direction == 1 else entry_price - 5.0 * risk_dist

        # Position scaling: 50% at TP1 (1.5R -> moves SL to BE), 50% uncapped Supertrend Runner + risk-protected +0.5x Turtle Pyramid
        remaining = 1.0
        realized_r = 0.0
        tp1_hit = False
        pyr_added = False
        pyr_active = False
        pyr_entry = 0.0
        pyr_sl = sl
        current_sl = sl
        exit_idx = entry_idx
        exit_price = entry_price
        exit_reason = "EOD"

        for j in range(entry_idx, n):
            bar = candles[j]
            exit_idx = j

            if direction == 1:
                if pyr_active and bar.low <= pyr_sl:
                    realized_r += 0.50 * ((pyr_sl - pyr_entry) / risk_dist)
                    pyr_active = False
                if bar.low <= current_sl:
                    r_mult = (current_sl - entry_price) / risk_dist
                    realized_r += remaining * r_mult
                    if pyr_active:
                        realized_r += 0.50 * ((current_sl - pyr_entry) / risk_dist)
                        pyr_active = False
                    exit_price = current_sl
                    exit_reason = "RUNNER" if tp1_hit else ("BE_LOCK" if current_sl > entry_price else "SL")
                    remaining = 0.0
                    break
                mfe_r = (bar.high - entry_price) / risk_dist
                if mfe_r >= 1.10:
                    be_lock = entry_price + 0.25 * risk_dist
                    if be_lock > current_sl:
                        current_sl = be_lock
                if mfe_r >= 2.40:
                    profit_lock = entry_price + 1.00 * risk_dist
                    if profit_lock > current_sl:
                        current_sl = profit_lock
                if not tp1_hit and bar.high >= tp1:
                    realized_r += 0.50 * 1.5
                    remaining -= 0.50
                    tp1_hit = True
                    current_sl = max(current_sl, entry_price + 0.15 * risk_dist)  # Fee-safe breakeven
                if allow_pyr and tp1_hit and not pyr_added and j > entry_idx + 1 and current_sl >= entry_price + 0.50 * risk_dist:
                    hh10 = max(candles[k].high for k in range(max(0, j - 10), j))
                    if bar.close > hh10:
                        pyr_added = True
                        pyr_active = True
                        pyr_entry = bar.close
                        pyr_sl = max(current_sl, pyr_entry - 0.75 * risk_dist)
                if tp1_hit:
                    if st_dir[j] == 1 and st_line[j] > current_sl:
                        current_sl = st_line[j]
                        if pyr_active and current_sl > pyr_sl:
                            pyr_sl = current_sl
                    elif st_dir[j] == -1 and j > entry_idx + 2:
                        r_mult = (bar.close - entry_price) / risk_dist
                        realized_r += remaining * r_mult
                        if pyr_active:
                            realized_r += 0.50 * ((bar.close - pyr_entry) / risk_dist)
                            pyr_active = False
                        exit_price = bar.close
                        exit_reason = "RUNNER"
                        remaining = 0.0
                        break
            else:
                if pyr_active and bar.high >= pyr_sl:
                    realized_r += 0.50 * ((pyr_entry - pyr_sl) / risk_dist)
                    pyr_active = False
                if bar.high >= current_sl:
                    r_mult = (entry_price - current_sl) / risk_dist
                    realized_r += remaining * r_mult
                    if pyr_active:
                        realized_r += 0.50 * ((pyr_entry - current_sl) / risk_dist)
                        pyr_active = False
                    exit_price = current_sl
                    exit_reason = "RUNNER" if tp1_hit else ("BE_LOCK" if current_sl < entry_price else "SL")
                    remaining = 0.0
                    break
                mfe_r = (entry_price - bar.low) / risk_dist
                if mfe_r >= 1.10:
                    be_lock = entry_price - 0.25 * risk_dist
                    if be_lock < current_sl:
                        current_sl = be_lock
                if mfe_r >= 2.40:
                    profit_lock = entry_price - 1.00 * risk_dist
                    if profit_lock < current_sl:
                        current_sl = profit_lock
                if not tp1_hit and bar.low <= tp1:
                    realized_r += 0.50 * 1.5
                    remaining -= 0.50
                    tp1_hit = True
                    current_sl = min(current_sl, entry_price - 0.15 * risk_dist)
                if allow_pyr and tp1_hit and not pyr_added and j > entry_idx + 1 and current_sl <= entry_price - 0.50 * risk_dist:
                    ll10 = min(candles[k].low for k in range(max(0, j - 10), j))
                    if bar.close < ll10:
                        pyr_added = True
                        pyr_active = True
                        pyr_entry = bar.close
                        pyr_sl = min(current_sl, pyr_entry + 0.75 * risk_dist)
                if tp1_hit:
                    if st_dir[j] == -1 and st_line[j] < current_sl:
                        current_sl = st_line[j]
                        if pyr_active and current_sl < pyr_sl:
                            pyr_sl = current_sl
                    elif st_dir[j] == 1 and j > entry_idx + 2:
                        r_mult = (entry_price - bar.close) / risk_dist
                        realized_r += remaining * r_mult
                        if pyr_active:
                            realized_r += 0.50 * ((pyr_entry - bar.close) / risk_dist)
                            pyr_active = False
                        exit_price = bar.close
                        exit_reason = "RUNNER"
                        remaining = 0.0
                        break

        if remaining > 0:
            last_c = candles[-1].close
            r_mult = ((last_c - entry_price) / risk_dist) if direction == 1 else ((entry_price - last_c) / risk_dist)
            realized_r += remaining * r_mult
            if pyr_active:
                p_mult = ((last_c - pyr_entry) / risk_dist) if direction == 1 else ((pyr_entry - last_c) / risk_dist)
                realized_r += 0.50 * p_mult
            exit_price = last_c

        # Subtract friction in R terms (including 0.5x pyramid fee if triggered)
        fee_r = ((fee_pct * entry_price) / risk_dist) * (1.5 if pyr_added else 1.0)
        net_r = realized_r - fee_r
        trade_ret_pct = net_r * risk_per_trade_pct

        equity *= 1.0 + (trade_ret_pct / 100.0)
        peak_equity = max(peak_equity, equity)
        dd = (peak_equity - equity) / peak_equity * 100.0
        max_dd = max(max_dd, dd)
        returns_r.append(net_r)

        trades.append(
            Trade(
                entry_idx=entry_idx,
                exit_idx=exit_idx,
                direction=direction,
                setup_type=sig.setup_type,
                score=sig.long_score if direction == 1 else sig.short_score,
                entry_price=entry_price,
                sl_price=sl,
                tp1_price=tp1,
                tp2_price=tp2,
                tp3_price=tp3,
                exit_price=exit_price,
                pnl_r=net_r,
                pnl_pct=trade_ret_pct,
                exit_reason=exit_reason,
            )
        )
        # Advance past exit to simulate single-position discipline
        i = exit_idx + 1

    total = len(trades)
    wins = [t for t in trades if t.pnl_r > 0]
    losses = [t for t in trades if t.pnl_r <= 0]
    gross_win = sum(t.pnl_r for t in wins)
    gross_loss = abs(sum(t.pnl_r for t in losses))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (gross_win if gross_win > 0 else 0.0)
    wr = (len(wins) / total * 100.0) if total > 0 else 0.0
    exp_r = (sum(returns_r) / total) if total > 0 else 0.0

    if len(returns_r) > 1:
        mean_r = sum(returns_r) / len(returns_r)
        std_r = math.sqrt(sum((x - mean_r) ** 2 for x in returns_r) / len(returns_r))
        sharpe = (mean_r / std_r) * math.sqrt(len(returns_r)) if std_r > 0 else 0.0
    else:
        sharpe = 0.0

    sweeps = [t for t in trades if t.setup_type in ("SWEEP", "TRAP")]
    trends = [t for t in trades if t.setup_type in ("TREND", "ICT-OB")]
    strongs = [t for t in trades if t.score >= cfg.min_score_strong]

    report = BacktestReport(
        name=name,
        total_bars=n,
        trades=total,
        win_rate=wr,
        profit_factor=pf,
        expectancy_r=exp_r,
        total_return_pct=equity - 100.0,
        max_drawdown_pct=max_dd,
        sharpe_approx=sharpe,
        sweep_trades=len(sweeps),
        sweep_wr=(sum(1 for t in sweeps if t.pnl_r > 0) / len(sweeps) * 100.0) if sweeps else 0.0,
        trend_trades=len(trends),
        trend_wr=(sum(1 for t in trends if t.pnl_r > 0) / len(trends) * 100.0) if trends else 0.0,
        strong_trades=len(strongs),
        strong_wr=(sum(1 for t in strongs if t.pnl_r > 0) / len(strongs) * 100.0) if strongs else 0.0,
        max_trade_r=max(returns_r) if returns_r else 0.0,
    )
    return report, trades


def main() -> None:
    btc_15m = load_candles("btc_15m")
    btc_1h = load_candles("btc_1h")
    btc_4h = load_candles("btc_4h")
    btc_1d = load_candles("btc_1d")

    gold_15m = load_candles("gold_15m")
    gold_1h = load_candles("gold_1h")
    gold_1d = load_candles("gold_1d")
    dxy_1h = load_candles("dxy_1h")

    benchmarks = [
        ("BTC 15m (HTF 4H)", btc_15m, BTC_CONFIG, btc_4h, 14400, False, 15, None),
        ("BTC 1H (HTF 1D)", btc_1h, BTC_CONFIG, btc_1d, 86400, False, 18, None),
        ("BTC 4H (HTF 1D)", btc_4h, BTC_CONFIG, btc_1d, 86400, True, 20, None),
        ("GOLD 15m (HTF 1H + DXY)", gold_15m, GOLD_CONFIG, gold_1h, 3600, False, 15, dxy_1h),
        ("GOLD 1H (HTF 1D + DXY)", gold_1h, GOLD_CONFIG, gold_1d, 86400, False, 18, dxy_1h),
    ]

    print("=" * 106)
    print(f"{'Dataset':<26} | {'Trades':>6} | {'Win%':>6} | {'PF':>5} | {'Exp(R)':>6} | {'Ret%':>7} | {'MaxDD%':>6} | {'BestR':>6} | {'TrapWR':>10}")
    print("-" * 106)
    for title, data, cfg, htf, htf_sec, w_vwap, sw_lb, dxy in benchmarks:
        sigs = compute_signals(
            data, cfg, htf_candles=htf, htf_duration_sec=htf_sec,
            weekly_vwap=w_vwap, swing_lookback=sw_lb, dxy_candles=dxy
        )
        rep, _ = run_backtest(title, data, sigs, cfg)
        print(
            f"{rep.name:<26} | {rep.trades:>6} | {rep.win_rate:>5.1f}% | {rep.profit_factor:>5.2f} | "
            f"{rep.expectancy_r:>+6.2f} | {rep.total_return_pct:>+6.1f}% | {rep.max_drawdown_pct:>5.1f}% | "
            f"{rep.max_trade_r:>+5.1f}R | {rep.sweep_wr:>5.1f}%({rep.sweep_trades})"
        )
    print("=" * 106)


if __name__ == "__main__":
    main()
