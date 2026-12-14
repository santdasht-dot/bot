"""Secure Multi-Broker Execution & Webhook Bridge Connector."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import httpx

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_BROKER_PATH = DATA_DIR / "broker_config.json"

SUPPORTED_BROKERS = ("PAPER", "BINANCE_TESTNET", "BINANCE_LIVE", "DHAN_HQ", "WEBHOOK")


def _mask(secret: str) -> str:
    s = (secret or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return s[:4] + "****" + s[-4:]


class BrokerConnector:
    """Manages broker credentials safely and dispatches test/live orders when explicitly armed."""

    def __init__(self, config_path: Path = DEFAULT_BROKER_PATH) -> None:
        self.config_path = config_path
        self.state: dict = {
            "broker_type": "PAPER",  # PAPER | BINANCE_TESTNET | BINANCE_LIVE | DHAN_HQ | WEBHOOK
            "armed": False,          # Must be explicitly True before any non-PAPER live order is transmitted
            "api_key": "",
            "api_secret": "",
            "client_id": "",         # Used by DhanHQ / broker account IDs
            "webhook_url": "",
            "webhook_secret": "",
            "order_usd": 100.0,
            "last_status": "PAPER MODE (Safe Simulation)",
            "connected": True,
            "account_info": {"mode": "PAPER", "balance": "Use Demo Wallet"},
            "order_log": [],
        }
        self._load()

    def _load(self) -> None:
        if not self.config_path.exists():
            return
        try:
            saved = json.loads(self.config_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                self.state.update(saved)
        except Exception:
            pass

    def _save(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    def get_public_status(self) -> dict:
        return {
            "broker_type": self.state["broker_type"],
            "armed": bool(self.state["armed"]),
            "api_key_masked": _mask(self.state.get("api_key", "")),
            "has_secret": bool(self.state.get("api_secret")),
            "client_id": self.state.get("client_id", ""),
            "webhook_url": self.state.get("webhook_url", ""),
            "has_webhook_secret": bool(self.state.get("webhook_secret")),
            "order_usd": float(self.state.get("order_usd", 100.0)),
            "last_status": self.state.get("last_status", ""),
            "connected": bool(self.state.get("connected", False)),
            "account_info": self.state.get("account_info", {}),
            "order_log": list(self.state.get("order_log", []))[:15],
        }

    def update_config(self, cfg: dict) -> dict:
        btype = str(cfg.get("broker_type", self.state["broker_type"])).upper()
        if btype not in SUPPORTED_BROKERS:
            raise ValueError(f"Unsupported broker type: {btype}")
        self.state["broker_type"] = btype
        if "armed" in cfg:
            self.state["armed"] = bool(cfg["armed"]) if btype != "PAPER" else False
        if cfg.get("api_key"):
            self.state["api_key"] = str(cfg["api_key"]).strip()
        if cfg.get("api_secret"):
            self.state["api_secret"] = str(cfg["api_secret"]).strip()
        if "client_id" in cfg:
            self.state["client_id"] = str(cfg["client_id"]).strip()
        if "webhook_url" in cfg:
            self.state["webhook_url"] = str(cfg["webhook_url"]).strip()
        if cfg.get("webhook_secret"):
            self.state["webhook_secret"] = str(cfg["webhook_secret"]).strip()
        if cfg.get("order_usd") is not None:
            self.state["order_usd"] = max(5.0, float(cfg["order_usd"]))
        if btype == "PAPER":
            self.state["connected"] = True
            self.state["last_status"] = "PAPER MODE (Safe Simulation)"
        else:
            self.state["last_status"] = f"{btype} configured — click Test Connection"
        self._save()
        return self.get_public_status()

    def _binance_base(self) -> str:
        return "https://testnet.binance.vision" if self.state["broker_type"] == "BINANCE_TESTNET" else "https://api.binance.com"

    def _sign_binance(self, params: dict) -> str:
        params["timestamp"] = int(time.time() * 1000)
        qs = urlencode(params)
        sig = hmac.new(self.state["api_secret"].encode("utf-8"), qs.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{qs}&signature={sig}"

    def test_connection(self) -> dict:
        btype = self.state["broker_type"]
        if btype == "PAPER":
            self.state["connected"] = True
            self.state["last_status"] = "PAPER Wallet Connected (Ready)"
            self.state["account_info"] = {"mode": "PAPER", "status": "Active"}
            self._save()
            return self.get_public_status()

        try:
            if btype in ("BINANCE_TESTNET", "BINANCE_LIVE"):
                if not self.state["api_key"] or not self.state["api_secret"]:
                    raise RuntimeError("Enter Binance API Key and Secret first")
                qs = self._sign_binance({"recvWindow": 5000})
                url = f"{self._binance_base()}/api/v3/account?{qs}"
                with httpx.Client(timeout=10.0) as client:
                    r = client.get(url, headers={"X-MBX-APIKEY": self.state["api_key"]})
                if r.status_code != 200:
                    raise RuntimeError(f"Binance HTTP {r.status_code}: {r.text[:140]}")
                data = r.json()
                usdt = next((b["free"] for b in data.get("balances", []) if b.get("asset") == "USDT"), "0.0")
                self.state["connected"] = True
                self.state["last_status"] = f"Connected to {btype} | Free USDT: {usdt}"
                self.state["account_info"] = {"exchange": btype, "usdt_free": usdt, "can_trade": data.get("canTrade", True)}
                self._save()
                return self.get_public_status()

            if btype == "DHAN_HQ":
                if not self.state["api_key"] or not self.state["client_id"]:
                    raise RuntimeError("Enter DhanHQ Client ID & Access Token")
                with httpx.Client(timeout=10.0) as client:
                    r = client.get(
                        "https://api.dhan.co/v2/fundlimit",
                        headers={"access-token": self.state["api_key"], "client-id": self.state["client_id"]},
                    )
                if r.status_code != 200:
                    raise RuntimeError(f"DhanHQ HTTP {r.status_code}: {r.text[:140]}")
                d = r.json()
                bal = d.get("availabelBalance", d.get("availableBalance", 0))
                self.state["connected"] = True
                self.state["last_status"] = f"Connected to DhanHQ | Balance: INR {bal}"
                self.state["account_info"] = {"exchange": "DhanHQ India", "balance_inr": bal}
                self._save()
                return self.get_public_status()

            if btype == "WEBHOOK":
                url = self.state.get("webhook_url", "")
                if not url.startswith(("http://", "https://")):
                    raise RuntimeError("Enter valid http:// or https:// Webhook URL")
                payload = {
                    "action": "PING",
                    "secret": self.state.get("webhook_secret", ""),
                    "source": "APEX_v4_PRO",
                    "ts": datetime.now(timezone.utc).isoformat(),
                }
                with httpx.Client(timeout=8.0) as client:
                    r = client.post(url, json=payload)
                if r.status_code >= 400:
                    raise RuntimeError(f"Webhook HTTP {r.status_code}: {r.text[:120]}")
                self.state["connected"] = True
                self.state["last_status"] = f"Webhook Reachable (HTTP {r.status_code})"
                self.state["account_info"] = {"webhook": url, "status": f"HTTP {r.status_code}"}
                self._save()
                return self.get_public_status()
        except Exception as exc:
            self.state["connected"] = False
            self.state["last_status"] = f"Error: {exc}"
            self._save()
        return self.get_public_status()

    def dispatch_order(
        self,
        symbol: str,
        side: str,
        price: float,
        sl: float | None = None,
        tp1: float | None = None,
    ) -> dict:
        """Send an order to the active external broker if ARMED, otherwise raise/report safely."""
        btype = self.state["broker_type"]
        if btype == "PAPER":
            return {"ok": False, "status": "Handled by built-in Paper Wallet"}
        if not self.state.get("armed"):
            raise RuntimeError("Live broker is DISARMED. Turn ON 'LIVE ARMED' switch to transmit real orders.")

        side_up = side.upper()
        usd = float(self.state.get("order_usd", 100.0))
        ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        if btype in ("BINANCE_TESTNET", "BINANCE_LIVE"):
            pair = symbol.upper()
            if pair in ("BTC", "BTCUSD"):
                pair = "BTCUSDT"
            elif not pair.endswith("USDT"):
                raise RuntimeError(f"Binance supports USDT crypto pairs (got '{symbol}')")
            qty = round(usd / max(price, 1e-8), 5)
            if qty <= 0:
                raise RuntimeError("Calculated quantity <= 0")
            qs = self._sign_binance({"symbol": pair, "side": side_up, "type": "MARKET", "quantity": qty, "recvWindow": 5000})
            url = f"{self._binance_base()}/api/v3/order?{qs}"
            with httpx.Client(timeout=10.0) as client:
                r = client.post(url, headers={"X-MBX-APIKEY": self.state["api_key"]})
            if r.status_code != 200:
                raise RuntimeError(f"Binance Order Rejected ({r.status_code}): {r.text[:140]}")
            res = r.json()
            rec = {"time": ts_str, "broker": btype, "symbol": pair, "side": side_up, "qty": qty, "status": res.get("status", "FILLED"), "order_id": str(res.get("orderId", ""))}
            self.state["order_log"].insert(0, rec)
            self.state["order_log"] = self.state["order_log"][:25]
            self.state["last_status"] = f"{btype}: {side_up} {qty} {pair} ({rec['status']})"
            self._save()
            return rec

        if btype == "WEBHOOK":
            url = self.state.get("webhook_url", "")
            if not url.startswith(("http://", "https://")):
                raise RuntimeError("Webhook URL is missing")
            payload = {
                "secret": self.state.get("webhook_secret", ""),
                "action": side_up,
                "symbol": symbol,
                "price": price,
                "sl": sl,
                "tp1": tp1,
                "order_usd": usd,
                "source": "APEX_v4_PRO",
            }
            with httpx.Client(timeout=10.0) as client:
                r = client.post(url, json=payload)
            if r.status_code >= 400:
                raise RuntimeError(f"Webhook Rejected ({r.status_code}): {r.text[:120]}")
            rec = {"time": ts_str, "broker": "WEBHOOK", "symbol": symbol, "side": side_up, "qty": usd, "status": f"HTTP {r.status_code}", "order_id": "webhook"}
            self.state["order_log"].insert(0, rec)
            self.state["order_log"] = self.state["order_log"][:25]
            self.state["last_status"] = f"Webhook Sent: {side_up} {symbol}"
            self._save()
            return rec

        if btype == "DHAN_HQ":
            raise RuntimeError("DhanHQ live order requires numeric exchange securityId — use Webhook Bridge (AlgoTest/Tradetron/NextLevelBot) or test balance first.")

        raise RuntimeError(f"Unsupported broker: {btype}")
