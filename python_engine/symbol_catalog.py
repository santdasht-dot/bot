"""Universal Multi-Asset Symbol Catalog, Alias Resolver & Yahoo/Binance Search."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import httpx

from indicators import AssetConfig, BTC_CONFIG, GOLD_CONFIG


@dataclass
class AssetSpec:
    key: str          # Canonical ticker used across API (e.g., BTCUSDT, GC=F, EURUSD=X, ^NSEI, NVDA)
    display: str      # TradingView-friendly label (e.g., BTCUSD, XAUUSD, EURUSD, NIFTY50, NVDA)
    name: str
    category: str     # Crypto | Metals | Forex | Indices | US Stocks | India NSE
    feed_type: str    # "binance" | "yahoo"
    decimals: int     # Price display precision (4-5 for FX, 2 for Gold/Stocks, 1-2 for BTC)
    tight_liq: bool   # True = scaled 0.35%-3.0% clusters (FX/Metals/Stocks), False = 1%-9.5% (Crypto)


CATALOG: list[AssetSpec] = [
    # Crypto (Binance Spot + 1s Live WebSocket)
    AssetSpec("BTCUSDT", "BTCUSD", "Bitcoin / US Dollar", "Crypto", "binance", 2, False),
    AssetSpec("ETHUSDT", "ETHUSD", "Ethereum / US Dollar", "Crypto", "binance", 2, False),
    AssetSpec("SOLUSDT", "SOLUSD", "Solana / US Dollar", "Crypto", "binance", 2, False),
    AssetSpec("BNBUSDT", "BNBUSD", "BNB / US Dollar", "Crypto", "binance", 2, False),
    AssetSpec("XRPUSDT", "XRPUSD", "XRP / US Dollar", "Crypto", "binance", 4, False),
    AssetSpec("DOGEUSDT", "DOGEUSD", "Dogecoin / US Dollar", "Crypto", "binance", 5, False),
    AssetSpec("ADAUSDT", "ADAUSD", "Cardano / US Dollar", "Crypto", "binance", 4, False),
    AssetSpec("AVAXUSDT", "AVAXUSD", "Avalanche / US Dollar", "Crypto", "binance", 2, False),
    AssetSpec("LINKUSDT", "LINKUSD", "Chainlink / US Dollar", "Crypto", "binance", 3, False),
    AssetSpec("SUIUSDT", "SUIUSD", "Sui / US Dollar", "Crypto", "binance", 4, False),

    # Metals & Commodities (Yahoo Finance)
    AssetSpec("GC=F", "XAUUSD", "Gold Futures / Spot Proxy", "Metals", "yahoo", 2, True),
    AssetSpec("SI=F", "XAGUSD", "Silver Futures", "Metals", "yahoo", 3, True),
    AssetSpec("CL=F", "USOIL", "WTI Crude Oil", "Metals", "yahoo", 2, True),
    AssetSpec("NG=F", "NATGAS", "Natural Gas", "Metals", "yahoo", 3, True),
    AssetSpec("HG=F", "COPPER", "High Grade Copper", "Metals", "yahoo", 3, True),

    # Major & INR Forex Pairs (Yahoo Finance)
    AssetSpec("EURUSD=X", "EURUSD", "Euro / US Dollar", "Forex", "yahoo", 5, True),
    AssetSpec("GBPUSD=X", "GBPUSD", "British Pound / US Dollar", "Forex", "yahoo", 5, True),
    AssetSpec("USDJPY=X", "USDJPY", "US Dollar / Japanese Yen", "Forex", "yahoo", 3, True),
    AssetSpec("USDINR=X", "USDINR", "US Dollar / Indian Rupee", "Forex", "yahoo", 3, True),
    AssetSpec("AUDUSD=X", "AUDUSD", "Australian Dollar / US Dollar", "Forex", "yahoo", 5, True),
    AssetSpec("USDCAD=X", "USDCAD", "US Dollar / Canadian Dollar", "Forex", "yahoo", 5, True),
    AssetSpec("USDCHF=X", "USDCHF", "US Dollar / Swiss Franc", "Forex", "yahoo", 5, True),
    AssetSpec("EURJPY=X", "EURJPY", "Euro / Japanese Yen", "Forex", "yahoo", 3, True),
    AssetSpec("GBPJPY=X", "GBPJPY", "British Pound / Japanese Yen", "Forex", "yahoo", 3, True),
    AssetSpec("DX-Y.NYB", "DXY", "US Dollar Index", "Forex", "yahoo", 3, True),

    # Global & Indian Indices (Yahoo Finance)
    AssetSpec("^NSEI", "NIFTY", "NSE Nifty 50 Index (India)", "Indices", "yahoo", 2, True),
    AssetSpec("^NSEBANK", "BANKNIFTY", "NSE Bank Nifty Index (India)", "Indices", "yahoo", 2, True),
    AssetSpec("^BSESN", "SENSEX", "BSE Sensex 30 (India)", "Indices", "yahoo", 2, True),
    AssetSpec("^GSPC", "SPX500", "S&P 500 Index (US)", "Indices", "yahoo", 2, True),
    AssetSpec("^NDX", "NAS100", "Nasdaq 100 Index (US)", "Indices", "yahoo", 2, True),
    AssetSpec("^DJI", "US30", "Dow Jones 30 (US)", "Indices", "yahoo", 2, True),

    # Top US Stocks (Yahoo Finance)
    AssetSpec("NVDA", "NVDA", "NVIDIA Corp.", "US Stocks", "yahoo", 2, True),
    AssetSpec("AAPL", "AAPL", "Apple Inc.", "US Stocks", "yahoo", 2, True),
    AssetSpec("TSLA", "TSLA", "Tesla Inc.", "US Stocks", "yahoo", 2, True),
    AssetSpec("MSFT", "MSFT", "Microsoft Corp.", "US Stocks", "yahoo", 2, True),
    AssetSpec("GOOGL", "GOOGL", "Alphabet Inc.", "US Stocks", "yahoo", 2, True),
    AssetSpec("AMZN", "AMZN", "Amazon.com Inc.", "US Stocks", "yahoo", 2, True),
    AssetSpec("META", "META", "Meta Platforms Inc.", "US Stocks", "yahoo", 2, True),
    AssetSpec("AMD", "AMD", "Advanced Micro Devices", "US Stocks", "yahoo", 2, True),

    # Top Indian NSE Stocks (Yahoo Finance)
    AssetSpec("RELIANCE.NS", "RELIANCE", "Reliance Industries (NSE)", "India NSE", "yahoo", 2, True),
    AssetSpec("TCS.NS", "TCS", "Tata Consultancy Services (NSE)", "India NSE", "yahoo", 2, True),
    AssetSpec("HDFCBANK.NS", "HDFCBANK", "HDFC Bank Ltd (NSE)", "India NSE", "yahoo", 2, True),
    AssetSpec("INFY.NS", "INFY", "Infosys Ltd (NSE)", "India NSE", "yahoo", 2, True),
    AssetSpec("ICICIBANK.NS", "ICICIBANK", "ICICI Bank Ltd (NSE)", "India NSE", "yahoo", 2, True),
    AssetSpec("SBIN.NS", "SBIN", "State Bank of India (NSE)", "India NSE", "yahoo", 2, True),
    AssetSpec("TATAMOTORS.NS", "TATAMOTORS", "Tata Motors Ltd (NSE)", "India NSE", "yahoo", 2, True),
    AssetSpec("ITC.NS", "ITC", "ITC Ltd (NSE)", "India NSE", "yahoo", 2, True),
]

_ALIASES: dict[str, AssetSpec] = {}
for _item in CATALOG:
    _ALIASES[_item.key.upper()] = _item
    _ALIASES[_item.display.upper()] = _item

# Friendly TradingView / Broker aliases
_EXTRA_ALIAS_MAP = {
    "GOLD": "GC=F",
    "XAUUSD": "GC=F",
    "XAU": "GC=F",
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SOL": "SOLUSDT",
    "SILVER": "SI=F",
    "CRUDE": "CL=F",
    "CRUDEOIL": "CL=F",
    "WTI": "CL=F",
    "NIFTY50": "^NSEI",
    "NIFTY 50": "^NSEI",
    "SP500": "^GSPC",
    "US500": "^GSPC",
    "NASDAQ": "^NDX",
    "DOW": "^DJI",
}
for _alias, _target in _EXTRA_ALIAS_MAP.items():
    if _target.upper() in _ALIASES:
        _ALIASES[_alias.upper()] = _ALIASES[_target.upper()]


def resolve_symbol(raw: str) -> AssetSpec:
    """Resolve friendly TradingView names, broker pairs, or custom Yahoo/Binance tickers."""
    q = (raw or "GC=F").strip()
    up = q.upper()
    if up in _ALIASES:
        return _ALIASES[up]

    # Auto-detect 6-letter Forex pairs like NZDUSD, EURGBP, EURINR
    if len(up) == 6 and up.isalpha() and any(c in up for c in ("USD", "EUR", "GBP", "JPY", "INR", "AUD", "CAD", "CHF", "NZD")):
        return AssetSpec(f"{up}=X", up, f"{up[:3]} / {up[3:]}", "Forex", "yahoo", 3 if "JPY" in up or "INR" in up else 5, True)

    # Crypto pairs ending in USDT/BUSD/USDC
    if up.endswith(("USDT", "BUSD", "USDC")):
        return AssetSpec(up, up.replace("USDT", "USD"), f"{up} (Binance)", "Crypto", "binance", 4, False)

    # Arbitrary Yahoo equity / index / NSE / BSE / ETF ticker (e.g. TATAPOWER.NS, SPY, ^N225)
    cat = "India NSE" if up.endswith((".NS", ".BO")) else ("Indices" if up.startswith("^") else "US Stocks")
    return AssetSpec(up, up.replace(".NS", "").replace(".BO", ""), up, cat, "yahoo", 2, True)


def supports_leverage_liq(spec: AssetSpec) -> bool:
    """Return True only for leveraged derivatives/FX/Commodities where 10x-100x liquidation hunts apply."""
    return spec.category in ("Crypto", "Metals", "Forex") and spec.key != "DX-Y.NYB"


def get_asset_config(spec: AssetSpec) -> AssetConfig:
    """Build tuned APEX v4 AssetConfig for Crypto, Metals, Forex, Indices, or Stocks."""
    if spec.key in ("GC=F", "SI=F") or "XAU" in spec.display:
        return GOLD_CONFIG
    if spec.feed_type == "binance":
        return BTC_CONFIG
    # Generic institutional config for Forex, Indices, Commodities & Stocks (no Gold-hour lock)
    return AssetConfig(
        profile=spec.category.upper(),
        sl_atr_mult=1.50,
        sweep_min_pierce_atr=0.18,
        chop_max_trend=55.0,
        adx_trend_min=18.0,
        min_score_standard=68,
        min_score_strong=80,
        cooldown_bars=5,
        fee_bps_roundtrip=3.0,
    )


def list_catalog(category: str = "ALL") -> list[dict]:
    items = CATALOG if category.upper() == "ALL" else [x for x in CATALOG if x.category.upper() == category.upper()]
    out = []
    for x in items:
        d = asdict(x)
        d["supports_liq"] = supports_leverage_liq(x)
        out.append(d)
    return out


def search_symbols(query: str = "", allow_remote: bool = True) -> list[dict]:
    """Search local multi-market catalog plus optional Yahoo Finance autocomplete."""
    q = query.strip()
    if not q:
        return list_catalog("ALL")

    up = q.upper()
    matches = [
        asdict(x)
        for x in CATALOG
        if up in x.key.upper() or up in x.display.upper() or up in x.name.upper() or up in x.category.upper()
    ]
    seen = {m["key"] for m in matches}

    # Include direct resolved ticker at top if custom
    resolved = resolve_symbol(q)
    if resolved.key not in seen:
        matches.insert(0, asdict(resolved))
        seen.add(resolved.key)

    if allow_remote and len(q) >= 2:
        try:
            url = "https://query1.finance.yahoo.com/v1/finance/search"
            with httpx.Client(timeout=4.0) as client:
                r = client.get(url, params={"q": q, "quotesCount": 8, "newsCount": 0}, headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code == 200:
                    for item in r.json().get("quotes", []):
                        sym = str(item.get("symbol", "")).strip()
                        if not sym or sym in seen:
                            continue
                        qtype = str(item.get("quoteType", "EQUITY")).upper()
                        cat = (
                            "Forex" if qtype == "CURRENCY"
                            else ("Indices" if qtype == "INDEX"
                            else ("Metals" if qtype == "FUTURE"
                            else ("Crypto" if qtype == "CRYPTOCURRENCY"
                            else ("India NSE" if sym.endswith((".NS", ".BO")) else "US Stocks"))))
                        )
                        matches.append(
                            asdict(
                                AssetSpec(
                                    key=sym,
                                    display=sym.replace(".NS", "").replace("=X", ""),
                                    name=str(item.get("shortname") or item.get("longname") or sym),
                                    category=cat,
                                    feed_type="yahoo",
                                    decimals=5 if "=X" in sym and "JPY" not in sym and "INR" not in sym else 2,
                                    tight_liq=qtype != "CRYPTOCURRENCY",
                                )
                            )
                        )
                        seen.add(sym)
        except Exception:
            pass

    return matches[:25]
