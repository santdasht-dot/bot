"""Persistent Demo Paper Trading & Auto-Bot Execution Engine for APEX v4."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from data_fetcher import DATA_DIR, Candle
from indicators import SignalBar

DEFAULT_STATE_PATH = DATA_DIR / "demo_account.json"


@dataclass
class DemoPosition:
    id: str
    symbol: str
    direction: int  # +1 Long, -1 Short
    setup_type: str
    entry_price: float
    entry_ts: int
    qty: float
    initial_qty: float
    sl_price: float
    trail_sl: float
    tp1_price: float
    tp2_price: float
    tp3_price: float
    tp1_hit: bool = False
    risk_usd: float = 10.0
    realized_pnl: float = 0.0


@dataclass
class DemoTradeRecord:
    id: str
    symbol: str
    direction: int
    setup_type: str
    entry_price: float
    exit_price: float
    entry_ts: int
    exit_ts: int
    qty: float
    pnl_usd: float
    reason: str


class DemoPaperBroker:
    """Thread-safe JSON-backed Demo Paper Trading simulator + Auto-Bot."""

    def __init__(self, state_path: Path = DEFAULT_STATE_PATH) -> None:
        self.state_path = state_path
        self.state = self._load_or_init()

    def _default_state(self, initial_balance: float = 1000.0, risk_pct: float = 1.0) -> dict:
        return {
            "initial_balance": initial_balance,
            "balance": initial_balance,
            "risk_pct": risk_pct,
            "auto_bot": True,
            "last_signal_ts": {},
            "positions": [],
            "history": [],
            "trade_seq": 0,
        }

    def _load_or_init(self) -> dict:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "balance" in data:
                    return data
            except (json.JSONDecodeError, OSError):
                pass
        state = self._default_state()
        self._save(state)
        return state

    def _save(self, state: dict | None = None) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        target = state if state is not None else self.state
        self.state_path.write_text(json.dumps(target, indent=2), encoding="utf-8")

    def reset(self, balance: float = 1000.0, risk_pct: float | None = None) -> dict:
        keep_auto = bool(self.state.get("auto_bot", True))
        rp = float(risk_pct if risk_pct is not None else self.state.get("risk_pct", 1.0))
        self.state = self._default_state(initial_balance=max(10.0, float(balance)), risk_pct=max(0.1, min(10.0, rp)))
        self.state["auto_bot"] = keep_auto
        self._save()
        return self.get_snapshot()

    def set_config(self, auto_bot: bool | None = None, risk_pct: float | None = None) -> dict:
        if auto_bot is not None:
            self.state["auto_bot"] = bool(auto_bot)
        if risk_pct is not None:
            self.state["risk_pct"] = max(0.1, min(10.0, float(risk_pct)))
        self._save()
        return self.get_snapshot()

    def _calc_unrealized(self, pos: dict, mark_price: float) -> float:
        d = pos["direction"]
        return (mark_price - pos["entry_price"]) * d * pos["qty"]

    def get_snapshot(self, marks: dict[str, float] | None = None) -> dict:
        marks = marks or {}
        unrealized_total = 0.0
        enriched_pos = []
        for pos in self.state["positions"]:
            m = marks.get(pos["symbol"], pos["entry_price"])
            upnl = self._calc_unrealized(pos, m)
            unrealized_total += upnl
            enriched_pos.append({**pos, "mark_price": round(m, 4), "unrealized_pnl": round(upnl, 2)})

        bal = float(self.state["balance"])
        init_bal = float(self.state["initial_balance"])
        eq = bal + unrealized_total
        hist = self.state["history"]
        wins = sum(1 for h in hist if h["pnl_usd"] > 0)
        return {
            "initial_balance": round(init_bal, 2),
            "balance": round(bal, 2),
            "equity": round(eq, 2),
            "total_pnl": round(eq - init_bal, 2),
            "total_pnl_pct": round(((eq - init_bal) / init_bal) * 100.0, 2) if init_bal > 0 else 0.0,
            "risk_pct": self.state["risk_pct"],
            "auto_bot": self.state["auto_bot"],
            "open_positions": enriched_pos,
            "history": list(reversed(hist[-30:])),
            "total_trades": len(hist),
            "win_rate": round((wins / len(hist)) * 100.0, 1) if hist else 0.0,
        }

    def open_trade(
        self,
        symbol: str,
        direction: int,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        tp2_price: float,
        tp3_price: float,
        setup_type: str = "MANUAL",
        entry_ts: int | None = None,
    ) -> dict | None:
        # Close opposite positions cleanly first
        self.close_symbol_positions(symbol, entry_price, reason="REVERSAL", exit_ts=entry_ts)
        # Skip if already holding same direction
        if any(p["symbol"] == symbol and p["direction"] == direction for p in self.state["positions"]):
            return None

        risk_dist = abs(entry_price - sl_price)
        if risk_dist <= 0 or entry_price <= 0:
            return None

        eq = float(self.state["balance"])
        risk_usd = max(0.10, eq * (float(self.state["risk_pct"]) / 100.0))
        raw_qty = risk_usd / risk_dist
        max_qty = (eq * 10.0) / entry_price
        qty = round(min(raw_qty, max_qty), 6)
        if qty <= 0:
            return None

        self.state["trade_seq"] += 1
        ts = entry_ts or int(datetime.now(timezone.utc).timestamp())
        pos = asdict(
            DemoPosition(
                id=f"APEX-{self.state['trade_seq']}",
                symbol=symbol,
                direction=direction,
                setup_type=setup_type,
                entry_price=round(entry_price, 4),
                entry_ts=ts,
                qty=qty,
                initial_qty=qty,
                sl_price=round(sl_price, 4),
                trail_sl=round(sl_price, 4),
                tp1_price=round(tp1_price, 4),
                tp2_price=round(tp2_price, 4),
                tp3_price=round(tp3_price, 4),
                risk_usd=round(risk_usd, 2),
            )
        )
        self.state["positions"].append(pos)
        self._save()
        return pos

    def close_symbol_positions(
        self,
        symbol: str | None,
        exit_price: float,
        reason: str = "MANUAL",
        exit_ts: int | None = None,
    ) -> int:
        ts = exit_ts or int(datetime.now(timezone.utc).timestamp())
        kept = []
        closed = 0
        for pos in self.state["positions"]:
            if symbol is None or pos["symbol"] == symbol:
                pnl = self._calc_unrealized(pos, exit_price)
                self.state["balance"] = round(float(self.state["balance"]) + pnl, 4)
                self.state["history"].append(
                    asdict(
                        DemoTradeRecord(
                            id=pos["id"],
                            symbol=pos["symbol"],
                            direction=pos["direction"],
                            setup_type=pos["setup_type"],
                            entry_price=pos["entry_price"],
                            exit_price=round(exit_price, 4),
                            entry_ts=pos["entry_ts"],
                            exit_ts=ts,
                            qty=pos["qty"],
                            pnl_usd=round(pnl + float(pos.get("realized_pnl", 0.0)), 2),
                            reason=reason,
                        )
                    )
                )
                closed += 1
            else:
                kept.append(pos)
        self.state["positions"] = kept
        if closed > 0:
            self._save()
        return closed

    def update_positions_with_bar(
        self,
        symbol: str,
        bar: Candle,
        st_val: float,
        st_dir: int,
    ) -> None:
        """Manage open Demo positions: SL check, 50% TP1 partial -> BE, and Supertrend Runner trail."""
        kept = []
        changed = False
        for pos in self.state["positions"]:
            if pos["symbol"] != symbol or bar.timestamp <= pos["entry_ts"]:
                kept.append(pos)
                continue

            d = pos["direction"]
            risk_dist = abs(float(pos["entry_price"]) - float(pos["sl_price"]))

            hit_sl = (bar.low <= pos["trail_sl"]) if d == 1 else (bar.high >= pos["trail_sl"])
            if hit_sl:
                pnl = self._calc_unrealized(pos, pos["trail_sl"])
                self.state["balance"] = round(float(self.state["balance"]) + pnl, 4)
                be_protected = (pos["trail_sl"] > pos["entry_price"]) if d == 1 else (pos["trail_sl"] < pos["entry_price"])
                self.state["history"].append(
                    asdict(
                        DemoTradeRecord(
                            id=pos["id"],
                            symbol=pos["symbol"],
                            direction=d,
                            setup_type=pos["setup_type"],
                            entry_price=pos["entry_price"],
                            exit_price=pos["trail_sl"],
                            entry_ts=pos["entry_ts"],
                            exit_ts=bar.timestamp,
                            qty=pos["qty"],
                            pnl_usd=round(pnl + float(pos.get("realized_pnl", 0.0)), 2),
                            reason="TRAIL_BE" if pos["tp1_hit"] else ("BE_LOCK" if be_protected else "STOP_LOSS"),
                        )
                    )
                )
                changed = True
                continue

            if risk_dist > 0:
                mfe_r = ((bar.high - pos["entry_price"]) / risk_dist) if d == 1 else ((pos["entry_price"] - bar.low) / risk_dist)
                if not pos["tp1_hit"] and mfe_r >= 1.10:
                    be_lvl = round(pos["entry_price"] + d * 0.25 * risk_dist, 4)
                    if (d == 1 and be_lvl > pos["trail_sl"]) or (d == -1 and be_lvl < pos["trail_sl"]):
                        pos["trail_sl"] = be_lvl
                        changed = True
                if mfe_r >= 2.40:
                    lock_lvl = round(pos["entry_price"] + d * 1.00 * risk_dist, 4)
                    if (d == 1 and lock_lvl > pos["trail_sl"]) or (d == -1 and lock_lvl < pos["trail_sl"]):
                        pos["trail_sl"] = lock_lvl
                        changed = True

            if not pos["tp1_hit"]:
                hit_tp1 = (bar.high >= pos["tp1_price"]) if d == 1 else (bar.low <= pos["tp1_price"])
                if hit_tp1:
                    half_qty = round(pos["qty"] * 0.5, 6)
                    part_pnl = (pos["tp1_price"] - pos["entry_price"]) * d * half_qty
                    self.state["balance"] = round(float(self.state["balance"]) + part_pnl, 4)
                    pos["qty"] = round(pos["qty"] - half_qty, 6)
                    pos["realized_pnl"] = round(float(pos.get("realized_pnl", 0.0)) + part_pnl, 4)
                    pos["tp1_hit"] = True
                    be_floor = round(pos["entry_price"] + d * 0.15 * risk_dist, 4)
                    if (d == 1 and be_floor > pos["trail_sl"]) or (d == -1 and be_floor < pos["trail_sl"]):
                        pos["trail_sl"] = be_floor
                    changed = True

            if pos["tp1_hit"]:
                if d == 1 and st_dir == 1 and st_val > pos["trail_sl"]:
                    pos["trail_sl"] = round(st_val, 4)
                    changed = True
                elif d == -1 and st_dir == -1 and st_val < pos["trail_sl"]:
                    pos["trail_sl"] = round(st_val, 4)
                    changed = True

            kept.append(pos)

        if changed:
            self.state["positions"] = kept
            self._save()

    def sync_auto_bot(
        self,
        symbol: str,
        candles: list[Candle],
        signals: list[SignalBar],
        st_vals: list[float],
        st_dirs: list[int],
    ) -> None:
        if len(candles) < 2 or len(signals) < 2:
            return
        last_bar = candles[-1]
        self.update_positions_with_bar(symbol, last_bar, st_vals[-1], st_dirs[-1])

        if not self.state.get("auto_bot", True):
            return

        closed_sig = signals[-2]
        last_ts_map = self.state.setdefault("last_signal_ts", {})
        prev_ts = int(last_ts_map.get(symbol, 0))
        if closed_sig.timestamp > prev_ts and closed_sig.signal != 0:
            last_ts_map[symbol] = closed_sig.timestamp
            direction = 1 if closed_sig.signal > 0 else -1
            self.open_trade(
                symbol=symbol,
                direction=direction,
                entry_price=closed_sig.close,
                sl_price=closed_sig.sl_price,
                tp1_price=closed_sig.tp1_price,
                tp2_price=closed_sig.tp2_price,
                tp3_price=closed_sig.tp3_price,
                setup_type=closed_sig.setup_type or "APEX",
                entry_ts=closed_sig.timestamp,
            )
            self._save()
