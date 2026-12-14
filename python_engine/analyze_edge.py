"""Diagnostic script to inspect edge by setup type, HTF alignment, and score bucket."""

from data_fetcher import load_candles
from indicators import BTC_CONFIG, GOLD_CONFIG, compute_signals
from backtester import run_backtest

def inspect_dataset(name, data, cfg, htf, htf_sec, w_vwap, sw_lb, dxy=None):
    sigs = compute_signals(data, cfg, htf_candles=htf, htf_duration_sec=htf_sec,
                           weekly_vwap=w_vwap, swing_lookback=sw_lb, dxy_candles=dxy)
    rep, trades = run_backtest(name, data, sigs, cfg)
    print(f"\n=== {name} (Total: {rep.trades}, WR: {rep.win_rate:.1f}%, PF: {rep.profit_factor:.2f}) ===")
    for st in ["VCP", "TRAP", "ICT-OB", "TREND", "SQUEEZE"]:
        sub = [t for t in trades if t.setup_type == st]
        if not sub:
            continue
        aligned = [t for t in sub if sigs[t.entry_idx - 1].htf_bias == t.direction]
        counter = [t for t in sub if sigs[t.entry_idx - 1].htf_bias != t.direction]
        wr_all = sum(1 for t in sub if t.pnl_r > 0) / len(sub) * 100
        wr_al = sum(1 for t in aligned if t.pnl_r > 0) / len(aligned) * 100 if aligned else 0
        wr_ct = sum(1 for t in counter if t.pnl_r > 0) / len(counter) * 100 if counter else 0
        avg_r_al = sum(t.pnl_r for t in aligned) / len(aligned) if aligned else 0
        avg_r_ct = sum(t.pnl_r for t in counter) / len(counter) if counter else 0
        print(f"  {st:<8}: n={len(sub):>2} WR={wr_all:>5.1f}% | HTF-Aligned: n={len(aligned):>2} WR={wr_al:>5.1f}% AvgR={avg_r_al:+.2f} | Counter/Neutral: n={len(counter):>2} WR={wr_ct:>5.1f}% AvgR={avg_r_ct:+.2f}")

    for lo, hi in [(68, 75), (75, 82), (82, 101)]:
        sub = [t for t in trades if lo <= t.score < hi]
        if sub:
            wr = sum(1 for t in sub if t.pnl_r > 0) / len(sub) * 100
            avg_r = sum(t.pnl_r for t in sub) / len(sub)
            print(f"  Score {lo}-{hi-1}: n={len(sub):>2} WR={wr:>5.1f}% AvgR={avg_r:+.2f}")

if __name__ == "__main__":
    btc_15m, btc_1h, btc_4h, btc_1d = load_candles("btc_15m"), load_candles("btc_1h"), load_candles("btc_4h"), load_candles("btc_1d")
    gold_15m, gold_1h, gold_1d, dxy_1h = load_candles("gold_15m"), load_candles("gold_1h"), load_candles("gold_1d"), load_candles("dxy_1h")
    inspect_dataset("BTC 15m", btc_15m, BTC_CONFIG, btc_4h, 14400, False, 15)
    inspect_dataset("BTC 1H", btc_1h, BTC_CONFIG, btc_1d, 86400, False, 18)
    inspect_dataset("BTC 4H", btc_4h, BTC_CONFIG, btc_1d, 86400, True, 20)
    inspect_dataset("GOLD 15m", gold_15m, GOLD_CONFIG, gold_1h, 3600, False, 15, dxy_1h)
    inspect_dataset("GOLD 1H", gold_1h, GOLD_CONFIG, gold_1d, 86400, False, 18, dxy_1h)
