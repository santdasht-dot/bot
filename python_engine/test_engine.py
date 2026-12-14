"""Automated tests verifying non-repainting behavior, risk geometry, and Pine v6 sanity."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_fetcher import Candle, load_candles
from indicators import BTC_CONFIG, GOLD_CONFIG, _build_htf_bias_series, compute_signals
from backtester import run_backtest


def test_htf_zero_lookahead_bias():
    btc_15m = load_candles("btc_15m")[:400]
    btc_4h = load_candles("btc_4h")[:200]

    base_bias = _build_htf_bias_series(btc_15m, btc_4h, 14400)

    # Corrupt the last 20 HTF candles drastically; earlier LTF bars must remain identical
    mutated_htf = list(btc_4h)
    cutoff_ts = mutated_htf[-20].timestamp
    for k in range(len(mutated_htf) - 20, len(mutated_htf)):
        c = mutated_htf[k]
        mutated_htf[k] = Candle(c.timestamp, c.open * 0.5, c.high * 0.5, c.low * 0.5, c.close * 0.5, c.volume)

    mutated_bias = _build_htf_bias_series(btc_15m, mutated_htf, 14400)
    for i, lc in enumerate(btc_15m):
        if lc.timestamp < cutoff_ts:
            assert base_bias[i] == mutated_bias[i], f"Look-ahead leak at LTF index {i}"


def test_signal_risk_geometry_and_positive_expectancy():
    btc_15m = load_candles("btc_15m")
    btc_4h = load_candles("btc_4h")
    sigs = compute_signals(btc_15m, BTC_CONFIG, htf_candles=btc_4h, htf_duration_sec=14400)

    for s in sigs:
        if s.regime != "WARMUP":
            assert s.val <= s.poc <= s.vah
        if s.signal > 0:
            assert s.sl_price < s.close < s.tp1_price < s.tp2_price < s.tp3_price
            assert s.long_score >= BTC_CONFIG.min_score_standard or s.setup_type == "VCP"
            assert s.setup_type in ("VCP", "TRAP", "ICT-OB", "TREND", "SQUEEZE")
        elif s.signal < 0:
            assert s.sl_price > s.close > s.tp1_price > s.tp2_price > s.tp3_price
            assert s.short_score >= BTC_CONFIG.min_score_standard or s.setup_type == "VCP"
            assert s.setup_type in ("VCP", "TRAP", "ICT-OB", "TREND", "SQUEEZE")

    # Verify positive expectancy on intraday 1H and 10-year 1D BTC datasets
    btc_1h = load_candles("btc_1h")
    btc_1d = load_candles("btc_1d")
    sigs_1h = compute_signals(btc_1h, BTC_CONFIG, htf_candles=btc_1d, htf_duration_sec=86400)
    rep_1h, _ = run_backtest("BTC 1H", btc_1h, sigs_1h, BTC_CONFIG)
    assert rep_1h.trades >= 15
    assert rep_1h.profit_factor > 1.2

    btc_1d_10y = load_candles("btc_1d_10y")
    from backtest_10y import resample_to_higher_tf
    btc_1w_10y = resample_to_higher_tf(btc_1d_10y, "W")
    sigs_10y = compute_signals(btc_1d_10y, BTC_CONFIG, htf_candles=btc_1w_10y, htf_duration_sec=604800, weekly_vwap=True, swing_lookback=20)
    rep_10y, _ = run_backtest("BTC 1D 10Y", btc_1d_10y, sigs_10y, BTC_CONFIG)
    assert rep_10y.trades >= 50
    assert rep_10y.profit_factor > 1.4


def test_gold_backtest_positive_expectancy():
    gold_15m = load_candles("gold_15m")
    gold_1h = load_candles("gold_1h")
    dxy_1h = load_candles("dxy_1h")
    sigs = compute_signals(gold_15m, GOLD_CONFIG, htf_candles=gold_1h, htf_duration_sec=3600, dxy_candles=dxy_1h)
    rep, _ = run_backtest("GOLD 15m", gold_15m, sigs, GOLD_CONFIG)
    assert rep.trades >= 10
    assert rep.profit_factor > 1.0


def test_pine_script_v6_compliance():
    pine_path = Path(__file__).resolve().parent.parent / "tradingview" / "APEX_Institutional_BTC_Gold.pine"
    text = pine_path.read_text(encoding="utf-8")
    assert text.startswith("//@version=6")
    assert "lookahead=barmerge.lookahead_off" in text
    assert "transp=" not in text
    assert "plot.style_dotted" not in text
    assert "alertcondition(" in text


def test_mt5_mq5_structural_sanity():
    mq5_path = Path(__file__).resolve().parent.parent / "mt5" / "APEX_v4_Institutional_BTC_Gold.mq5"
    text = mq5_path.read_text(encoding="utf-8")
    assert "#property indicator_chart_window" in text
    assert "int OnInit()" in text
    assert "int OnCalculate(" in text
    assert "void OnDeinit(" in text
    assert "IndicatorRelease(" in text
    assert text.count("{") == text.count("}")


def test_pine_strategy_v6_compliance():
    strat_path = Path(__file__).resolve().parent.parent / "tradingview" / "APEX_v4_Strategy_Paper_Backtest.pine"
    text = strat_path.read_text(encoding="utf-8")
    assert text.startswith("//@version=6")
    assert "strategy(" in text
    assert "margin_long=0" in text
    assert "margin_short=0" in text
    assert "lookahead=barmerge.lookahead_off" in text
    assert "when=" not in text
    assert "transp=" not in text
    assert "plot.style_dotted" not in text
    assert "strategy.entry(" in text
    assert "strategy.exit(" in text


def test_liquidation_overlay_and_demo_broker(tmp_path):
    from data_fetcher import Candle, load_candles
    from liq_engine import compute_chart_overlays
    from paper_broker import DemoPaperBroker
    from web_dashboard import build_chart_payload

    gold = load_candles("gold_15m")
    ov = compute_chart_overlays(gold, is_gold=True)
    assert len(ov["ema21"]) == len(gold)
    assert "liq_summary" in ov
    assert set(ov["liq_summary"]["counts"].keys()) == {100, 50, 25, 10}

    broker = DemoPaperBroker(state_path=tmp_path / "demo.json")
    broker.reset(balance=100.0, risk_pct=1.0)
    pos = broker.open_trade("GOLD", 1, 3800.0, 3780.0, 3830.0, 3860.0, 3900.0, "TRAP", entry_ts=100)
    assert pos is not None
    assert pos["risk_usd"] == 1.0  # 1% of $100 without $10 floor bug

    # Simulate TP1 hit -> 50% booked + SL moved to BE
    broker.update_positions_with_bar("GOLD", Candle(160, 3805.0, 3835.0, 3802.0, 3832.0, 100.0), 3810.0, 1)
    snap = broker.get_snapshot({"GOLD": 3832.0})
    assert len(snap["open_positions"]) == 1
    assert snap["open_positions"][0]["tp1_hit"] is True
    assert snap["open_positions"][0]["trail_sl"] == 3810.0
    assert snap["balance"] > 100.0

    payload = build_chart_payload(symbol="GOLD", tf="15m", use_live=False)
    assert payload["symbol"] == "GOLD"
    assert len(payload["candles"]) > 100
    assert payload["backtest_summary"]["trades"] > 0
    assert "nearest_by_tier" in payload["liq_summary"]
    assert "ob_zones" in payload

    for tf_check in ("1m", "5m", "1w", "1M"):
        p_tf = build_chart_payload(symbol="BTC", tf=tf_check, use_live=False)
        assert p_tf["tf"] == tf_check
        assert len(p_tf["candles"]) > 0

    from symbol_catalog import get_asset_config, resolve_symbol, search_symbols, supports_leverage_liq

    fx = resolve_symbol("EURUSD")
    assert fx.key == "EURUSD=X" and fx.decimals == 5 and supports_leverage_liq(fx) is True
    nifty = resolve_symbol("NIFTY")
    assert nifty.key == "^NSEI" and nifty.category == "Indices" and supports_leverage_liq(nifty) is False
    rel = resolve_symbol("RELIANCE.NS")
    assert rel.category == "India NSE" and rel.feed_type == "yahoo" and supports_leverage_liq(rel) is False
    assert supports_leverage_liq(resolve_symbol("GOLD")) is True
    assert supports_leverage_liq(resolve_symbol("BTC")) is True
    eth = resolve_symbol("ETHUSDT")
    assert eth.feed_type == "binance" and get_asset_config(eth).profile == "BTC"
    assert len(search_symbols("NVDA", allow_remote=False)) >= 1

    ov_noliq = compute_chart_overlays(gold, is_gold=True, enable_liq=False)
    assert ov_noliq["clusters"] == [] and ov_noliq["sweep_markers"] == []
    assert ov_noliq["liq_summary"]["enabled"] is False
    assert len(ov_noliq["ema21"]) == len(gold)

    from liq_engine import resolve_fapi_symbol

    assert resolve_fapi_symbol("BTCUSDT") == "BTCUSDT"
    assert resolve_fapi_symbol("GC=F") == "XAUUSDT"
    assert resolve_fapi_symbol("^NSEI") is None
    ov_real = compute_chart_overlays(
        gold,
        is_gold=True,
        enable_liq=True,
        real_liq={
            "fapi_symbol": "XAUUSDT",
            "mark_price": 3800.0,
            "oi_usd": 375_000_000.0,
            "long_pct": 60.0,
            "short_pct": 40.0,
            "funding_pct": 0.005,
            "walls": [{"price": 3790.0, "usd": 5_000_000.0, "side": 1}, {"price": 3820.0, "usd": 4_500_000.0, "side": -1}],
        },
    )
    assert ov_real["liq_summary"]["fapi_symbol"] == "XAUUSDT"
    assert ov_real["liq_summary"]["oi_text"] == "$375.0M"
    assert any(cl.get("is_wall") for cl in ov_real["clusters"])


def test_pine_runner_and_broker_connector(tmp_path):
    from broker_connector import BrokerConnector
    from data_fetcher import load_candles
    from pine_runner import PRESET_SCRIPTS, PineCompileError, run_pine_script

    btc = load_candles("btc_1h")[-300:]
    for name, code in PRESET_SCRIPTS.items():
        res = run_pine_script(code, btc, decimals=2)
        assert len(res["plots"]) >= 1, name
        assert res["backtest_summary"]["trades"] > 0, name

    try:
        run_pine_script("import os\nos.system('echo nope')", btc)
        assert False, "Should block unsafe statements"
    except PineCompileError:
        pass

    conn = BrokerConnector(config_path=tmp_path / "broker.json")
    st = conn.update_config({"broker_type": "BINANCE_TESTNET", "api_key": "testkey123456", "api_secret": "sec1234567890", "armed": False})
    assert st["broker_type"] == "BINANCE_TESTNET"
    assert st["api_key_masked"] == "test****3456"
    assert st["has_secret"] is True
    try:
        conn.dispatch_order("BTCUSDT", "BUY", 50000.0)
        assert False, "Must refuse live order when disarmed"
    except RuntimeError as exc:
        assert "DISARMED" in str(exc)


def test_news_engine_gold_btc_volatility_alerts() -> None:
    from datetime import datetime, timezone, timedelta
    from news_engine import build_gold_btc_volatility_alert, classify_news_item, parse_calendar_events

    m_gold_btc = classify_news_item("FOMC rate cut sparks surge in Gold XAUUSD and Bitcoin BTC", "Fed dovish shift", "")
    assert m_gold_btc["affects_gold"] is True
    assert m_gold_btc["affects_btc"] is True
    assert m_gold_btc["impact"] == "HIGH"
    assert m_gold_btc["sentiment"] == "BULLISH"

    m_general = classify_news_item("Local retail earnings beat quarterly expectations", "", "")
    assert m_general["affects_gold"] is False
    assert m_general["affects_btc"] is False
    assert m_general["assets"] == ["TRADING"]

    now_ts = 1796960000
    dt_soon = datetime.fromtimestamp(now_ts + 1500, tz=timezone.utc).isoformat()
    dt_live = datetime.fromtimestamp(now_ts - 300, tz=timezone.utc).isoformat()

    ev_soon = parse_calendar_events(
        [{"title": "US CPI m/m", "country": "USD", "date": dt_soon, "impact": "High", "forecast": "0.3%", "previous": "0.2%"}],
        now_ts=now_ts,
    )
    assert len(ev_soon) == 1
    assert ev_soon[0]["status"] == "UPCOMING_SOON"
    alert_soon = build_gold_btc_volatility_alert([], ev_soon, now_ts=now_ts)
    assert alert_soon["level"] == "CRITICAL"
    assert "PRE-NEWS" in alert_soon["title"]
    assert "GOLD" in alert_soon["affected"] and "BTC" in alert_soon["affected"]

    ev_live = parse_calendar_events(
        [{"title": "Federal Funds Rate", "country": "USD", "date": dt_live, "impact": "High", "forecast": "4.25%", "previous": "4.50%"}],
        now_ts=now_ts,
    )
    alert_live = build_gold_btc_volatility_alert([], ev_live, now_ts=now_ts)
    assert alert_live["level"] == "CRITICAL"
    assert "LIVE NEWS VOLATILITY" in alert_live["title"]

    alert_calm = build_gold_btc_volatility_alert([], [], now_ts=now_ts)
    assert alert_calm["level"] == "CALM"


def test_candle_forensics_patterns_and_probability() -> None:
    from candle_forensics import analyze_candle_forensics
    from data_fetcher import Candle, load_candles
    from indicators import BTC_CONFIG, compute_signals
    from liq_engine import compute_chart_overlays

    # 1. Exact pattern checks on constructed historical candles
    base_ts = 1700000000
    candles = [
        Candle(base_ts + i * 3600, 100.0, 101.0, 99.0, 100.2, 100.0)
        for i in range(40)
    ]
    # Add Bearish bar followed by Bullish Engulfing bar
    candles.append(Candle(base_ts + 40 * 3600, 100.0, 100.5, 98.5, 99.0, 120.0))
    candles.append(Candle(base_ts + 41 * 3600, 98.8, 101.8, 98.4, 101.4, 240.0))
    # Add Bearish bar followed by Bullish Harami bar
    candles.append(Candle(base_ts + 42 * 3600, 102.0, 102.2, 97.5, 98.0, 150.0))
    candles.append(Candle(base_ts + 43 * 3600, 99.0, 100.4, 98.6, 100.1, 110.0))
    # Add Dragonfly Doji
    candles.append(Candle(base_ts + 44 * 3600, 100.0, 100.2, 96.0, 100.05, 180.0))

    sig_bars = []
    ov = {"ob_zones": [], "clusters": []}

    eng_res = analyze_candle_forensics(candles, sig_bars, ov, bar_idx=41, symbol="BTC", tf="1h", decimals=2)
    assert "Bullish Engulfing" in eng_res["anatomy"]["patterns"]
    assert eng_res["anatomy"]["rvol"] >= 1.8

    har_res = analyze_candle_forensics(candles, sig_bars, ov, bar_idx=43, symbol="BTC", tf="1h", decimals=2)
    assert "Bullish Harami" in har_res["anatomy"]["patterns"]

    doji_res = analyze_candle_forensics(candles, sig_bars, ov, bar_idx=44, symbol="BTC", tf="1h", decimals=2)
    assert doji_res["anatomy"]["candle_type"] == "Dragonfly Doji"
    assert abs(doji_res["probability"]["bull_pct"] + doji_res["probability"]["bear_pct"] - 100.0) <= 0.2

    # 2. Genuine real dataset check on BTC 1h
    btc = load_candles("btc_1h")[-250:]
    sigs = compute_signals(btc, BTC_CONFIG)
    ov_real = compute_chart_overlays(btc, is_gold=False, enable_liq=True)
    res_real = analyze_candle_forensics(btc, sigs, ov_real, bar_idx=220, symbol="BTC", tf="1h", decimals=2)
    assert res_real["technical_reasons"]
    assert res_real["probability"]["sample_size"] >= 1
    assert res_real["news"]["has_catalyst"] is False


def test_classic_chart_patterns_detector():
    from chart_patterns import detect_chart_patterns

    # Construct clear Double Bottom (W) pattern
    base_ts = 1700000000
    pts = [110, 109, 108, 106, 103, 100, 102, 104, 106, 107.5, 106, 104, 102, 100.2, 102, 105, 108, 110, 112]
    prices = [110.0] * 18 + pts + [113.0] * 6
    candles = []
    for i, p in enumerate(prices):
        candles.append(Candle(base_ts + i * 3600, p - 0.3, p + 0.6, p - 0.6, p, 100.0))

    pats = detect_chart_patterns(candles, lookback_bars=80, max_patterns=4)
    assert any(p["name"] == "DOUBLE BOTTOM" and p["bias"] == "BULLISH" for p in pats)

    btc = load_candles("btc_1h")[-480:]
    btc_pats = detect_chart_patterns(btc, lookback_bars=260, max_patterns=4)
    assert len(btc_pats) >= 1
    for p in btc_pats:
        assert {"name", "category", "bias", "status", "entry", "stop", "target"} <= set(p.keys())



