"""Safe Pine Script v5/v6 Subset Evaluator & Strategy Tester Engine."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass

from data_fetcher import Candle


PRESET_SCRIPTS: dict[str, str] = {
    "EMA 9/21 Crossover Strategy": """//@version=6
strategy("EMA 9/21 Crossover", overlay=true)
fast = ta.ema(close, 9)
slow = ta.ema(close, 21)
plot(fast, title="EMA 9", color=#00e5ff)
plot(slow, title="EMA 21", color=#ff9800)

buyCond = ta.crossover(fast, slow)
sellCond = ta.crossunder(fast, slow)

if buyCond
    strategy.entry("Long", strategy.long)
if sellCond
    strategy.entry("Short", strategy.short)
""",
    "Supertrend + RSI Momentum": """//@version=6
strategy("Supertrend + RSI", overlay=true)
[stVal, stDir] = ta.supertrend(3.0, 10)
r = ta.rsi(close, 14)
plot(stVal, title="Supertrend", color=#00e676)

buyCond = (stDir < 0) and (stDir[1] > 0) and (r > 48)
sellCond = (stDir > 0) and (stDir[1] < 0) and (r < 52)

if buyCond
    strategy.entry("ST Long", strategy.long)
if sellCond
    strategy.entry("ST Short", strategy.short)
""",
    "Bollinger Band Breakout": """//@version=6
strategy("Bollinger Breakout", overlay=true)
[bbMid, bbUp, bbDn] = ta.bb(close, 20, 2.0)
plot(bbUp, title="BB Upper", color=#2962ff)
plot(bbMid, title="BB Mid", color=#ff9800)
plot(bbDn, title="BB Lower", color=#2962ff)

buyCond = ta.crossover(close, bbDn)
sellCond = ta.crossunder(close, bbUp)

if buyCond
    strategy.entry("BB Long", strategy.long)
if sellCond
    strategy.entry("BB Short", strategy.short)
""",
    "Donchian Turtle Breakout": """//@version=6
strategy("Donchian 20 Turtle", overlay=true)
hh = ta.highest(high[1], 20)
ll = ta.lowest(low[1], 20)
plot(hh, title="Donchian High", color=#00bfa5)
plot(ll, title="Donchian Low", color=#ff5252)

if close > hh
    strategy.entry("Turtle Long", strategy.long)
if close < ll
    strategy.entry("Turtle Short", strategy.short)
""",
}


class PineCompileError(ValueError):
    """Raised when Pine Script syntax or expression contains unsupported/invalid constructs."""


class _Series:
    """1D numeric/boolean series over chart bars supporting Pine history indexing `s[n]`."""

    def __init__(self, values: list):
        self.values = values

    def __len__(self) -> int:
        return len(self.values)

    def shift(self, n: int) -> "_Series":
        if n <= 0:
            return self
        if n >= len(self.values):
            return _Series([None] * len(self.values))
        return _Series([None] * n + self.values[:-n])

    def at(self, idx: int):
        if 0 <= idx < len(self.values):
            return self.values[idx]
        return None


def _to_list(val, n: int) -> list:
    if isinstance(val, _Series):
        return val.values
    return [val] * n


def _is_true(v) -> bool:
    return bool(v) if v is not None else False


def _ema(vals: list[float | None], length: int) -> list[float | None]:
    n = len(vals)
    out: list[float | None] = [None] * n
    k = 2.0 / (max(1, int(length)) + 1.0)
    prev: float | None = None
    for i, v in enumerate(vals):
        if v is None:
            continue
        fv = float(v)
        prev = fv if prev is None else (fv * k + prev * (1.0 - k))
        if i >= length - 1:
            out[i] = prev
    return out


def _sma(vals: list[float | None], length: int) -> list[float | None]:
    length = max(1, int(length))
    out: list[float | None] = [None] * len(vals)
    win: list[float] = []
    for i, v in enumerate(vals):
        if v is None:
            win.clear()
            continue
        win.append(float(v))
        if len(win) > length:
            win.pop(0)
        if len(win) == length:
            out[i] = sum(win) / length
    return out


def _rma(vals: list[float | None], length: int) -> list[float | None]:
    length = max(1, int(length))
    out: list[float | None] = [None] * len(vals)
    alpha = 1.0 / length
    prev: float | None = None
    for i, v in enumerate(vals):
        if v is None:
            continue
        fv = float(v)
        prev = fv if prev is None else (alpha * fv + (1.0 - alpha) * prev)
        if i >= length - 1:
            out[i] = prev
    return out


def _atr(candles: list[Candle], length: int) -> list[float | None]:
    trs: list[float | None] = []
    for i, c in enumerate(candles):
        if i == 0:
            trs.append(c.high - c.low)
        else:
            pc = candles[i - 1].close
            trs.append(max(c.high - c.low, abs(c.high - pc), abs(c.low - pc)))
    return _rma(trs, length)


def _rsi(vals: list[float | None], length: int) -> list[float | None]:
    length = max(1, int(length))
    gains: list[float | None] = [None] * len(vals)
    losses: list[float | None] = [None] * len(vals)
    for i in range(1, len(vals)):
        if vals[i] is None or vals[i - 1] is None:
            continue
        ch = float(vals[i]) - float(vals[i - 1])
        gains[i] = ch if ch > 0 else 0.0
        losses[i] = -ch if ch < 0 else 0.0
    ag = _rma(gains, length)
    al = _rma(losses, length)
    out: list[float | None] = [None] * len(vals)
    for i in range(len(vals)):
        if ag[i] is None or al[i] is None:
            continue
        out[i] = 100.0 if al[i] == 0 else (100.0 - 100.0 / (1.0 + ag[i] / al[i]))
    return out


def _convert_ternary(expr: str) -> str:
    """Convert flat or nested Pine `cond ? a : b` into Python `(a if cond else b)` outside quotes."""
    if "?" not in expr:
        return expr
    # Tokenize respecting strings and parens
    in_str: str | None = None
    depth = 0
    q_idx = -1
    for i, ch in enumerate(expr):
        if ch in ('"', "'") and (i == 0 or expr[i - 1] != "\\"):
            in_str = None if in_str == ch else (ch if in_str is None else in_str)
            continue
        if in_str:
            continue
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "?" and depth == 0 and q_idx == -1:
            q_idx = i
        elif ch == ":" and depth == 0 and q_idx != -1:
            cond = expr[:q_idx].strip()
            t_part = expr[q_idx + 1:i].strip()
            f_part = expr[i + 1:].strip()
            return f"({_convert_ternary(t_part)} if {_convert_ternary(cond)} else {_convert_ternary(f_part)})"
    return expr


def _preprocess_line(raw_line: str) -> str:
    # Strip trailing // comments outside quotes
    in_str: str | None = None
    clean_chars: list[str] = []
    i = 0
    while i < len(raw_line):
        ch = raw_line[i]
        if ch in ('"', "'") and (i == 0 or raw_line[i - 1] != "\\"):
            in_str = None if in_str == ch else (ch if in_str is None else in_str)
        if not in_str and raw_line[i:i + 2] == "//":
            break
        clean_chars.append(ch)
        i += 1
    line = "".join(clean_chars).rstrip()
    if not line.strip():
        return ""

    # Replace hex colors `#rrggbb` outside strings with string literals
    def _hex_repl(m: re.Match) -> str:
        return f'"{m.group(0)}"'

    line = re.sub(r"#[0-9a-fA-F]{6}\b", _hex_repl, line)
    line = line.replace(":=", "=")
    line = re.sub(r"\btrue\b", "True", line)
    line = re.sub(r"\bfalse\b", "False", line)
    line = re.sub(r"\bna\b", "None", line)
    line = line.replace("&&", " and ").replace("||", " or ")

    stripped = line.lstrip()
    indent = line[:len(line) - len(stripped)]
    # Strip type keywords (`var `, `float `, `int `, `bool `, `string `) on declarations
    stripped = re.sub(r"^(?:var\s+)?(?:float|int|bool|string|color)\s+(?=[A-Za-z_]\w*\s*=)", "", stripped)
    stripped = re.sub(r"^var\s+(?=[A-Za-z_]\w*\s*=)", "", stripped)

    if stripped.startswith("if "):
        cond = _convert_ternary(stripped[3:].strip())
        return f"{indent}if {cond}:"
    if stripped.startswith("else if "):
        cond = _convert_ternary(stripped[8:].strip())
        return f"{indent}elif {cond}:"
    if stripped == "else":
        return f"{indent}else:"

    if "=" in stripped and not re.match(r"^[^=]*[<>!=]=", stripped):
        lhs, rhs = stripped.split("=", 1)
        return f"{indent}{lhs.strip()} = {_convert_ternary(rhs.strip())}"

    return f"{indent}{_convert_ternary(stripped)}"


_ALLOWED_NODES = (
    ast.Module,
    ast.Assign,
    ast.Expr,
    ast.If,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Subscript,
    ast.Name,
    ast.Attribute,
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.keyword,
    ast.Load,
    ast.Store,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)


def _eval_node(node: ast.AST, env: dict, n: int):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise PineCompileError(f"Unknown identifier '{node.id}'")
        return env[node.id]
    if isinstance(node, ast.Attribute):
        base = _eval_node(node.value, env, n)
        if isinstance(base, dict) and node.attr in base:
            return base[node.attr]
        raise PineCompileError(f"Unknown property '.{node.attr}'")
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval_node(el, env, n) for el in node.elts]
    if isinstance(node, ast.Subscript):
        target = _eval_node(node.value, env, n)
        idx = _eval_node(node.slice, env, n)
        if isinstance(target, _Series):
            return target.shift(int(idx or 0))
        raise PineCompileError("Indexing `[n]` is only supported on chart/indicator series")
    if isinstance(node, ast.UnaryOp):
        v = _eval_node(node.operand, env, n)
        vals = _to_list(v, n)
        if isinstance(node.op, ast.USub):
            out = [(-float(x) if x is not None else None) for x in vals]
        elif isinstance(node.op, ast.UAdd):
            out = vals
        else:
            out = [(not _is_true(x)) for x in vals]
        return _Series(out) if isinstance(v, _Series) else out[0]
    if isinstance(node, ast.BinOp):
        lv = _eval_node(node.left, env, n)
        rv = _eval_node(node.right, env, n)
        is_ser = isinstance(lv, _Series) or isinstance(rv, _Series)
        la, ra = _to_list(lv, n), _to_list(rv, n)
        out = []
        for a, b in zip(la, ra):
            if a is None or b is None:
                out.append(None)
            elif isinstance(node.op, ast.Add):
                out.append(a + b)
            elif isinstance(node.op, ast.Sub):
                out.append(a - b)
            elif isinstance(node.op, ast.Mult):
                out.append(a * b)
            elif isinstance(node.op, ast.Div):
                out.append(a / b if b != 0 else None)
            elif isinstance(node.op, ast.Mod):
                out.append(a % b if b != 0 else None)
        return _Series(out) if is_ser else out[0]
    if isinstance(node, ast.Compare):
        left_v = _eval_node(node.left, env, n)
        is_ser = isinstance(left_v, _Series) or any(isinstance(c, _Series) for c in [])
        cur = _to_list(left_v, n)
        res = [True] * n
        for op, comp in zip(node.ops, node.comparators):
            rv = _eval_node(comp, env, n)
            is_ser = is_ser or isinstance(rv, _Series)
            rlist = _to_list(rv, n)
            for i in range(n):
                if not res[i]:
                    continue
                a, b = cur[i], rlist[i]
                if a is None or b is None:
                    res[i] = False
                elif isinstance(op, ast.Lt):
                    res[i] = a < b
                elif isinstance(op, ast.LtE):
                    res[i] = a <= b
                elif isinstance(op, ast.Gt):
                    res[i] = a > b
                elif isinstance(op, ast.GtE):
                    res[i] = a >= b
                elif isinstance(op, ast.Eq):
                    res[i] = a == b
                elif isinstance(op, ast.NotEq):
                    res[i] = a != b
            cur = rlist
        return _Series(res) if is_ser else res[0]
    if isinstance(node, ast.BoolOp):
        vals = [_eval_node(v, env, n) for v in node.values]
        is_ser = any(isinstance(v, _Series) for v in vals)
        lists = [_to_list(v, n) for v in vals]
        out = []
        for i in range(n):
            if isinstance(node.op, ast.And):
                out.append(all(_is_true(arr[i]) for arr in lists))
            else:
                out.append(any(_is_true(arr[i]) for arr in lists))
        return _Series(out) if is_ser else out[0]
    if isinstance(node, ast.IfExp):
        cv = _eval_node(node.test, env, n)
        tv = _eval_node(node.body, env, n)
        fv = _eval_node(node.orelse, env, n)
        if not isinstance(cv, _Series) and not isinstance(tv, _Series) and not isinstance(fv, _Series):
            return tv if _is_true(cv) else fv
        ca, ta_l, fa_l = _to_list(cv, n), _to_list(tv, n), _to_list(fv, n)
        return _Series([ta_l[i] if _is_true(ca[i]) else fa_l[i] for i in range(n)])
    if isinstance(node, ast.Call):
        fn = _eval_node(node.func, env, n)
        if not callable(fn):
            raise PineCompileError("Target is not callable")
        args = [_eval_node(a, env, n) for a in node.args]
        kwargs = {kw.arg: _eval_node(kw.value, env, n) for kw in node.keywords if kw.arg}
        return fn(*args, **kwargs)
    raise PineCompileError(f"Unsupported expression node: {type(node).__name__}")


def run_pine_script(code: str, candles: list[Candle], decimals: int = 2) -> dict:
    """Safely compile & execute a Pine Script v5/v6 subset against OHLCV candles."""
    if not candles:
        raise PineCompileError("No candle data available")
    n = len(candles)
    lines_py = [_preprocess_line(ln) for ln in (code or "").splitlines()]
    py_src = "\n".join(ln for ln in lines_py if ln != "")
    if not py_src.strip():
        raise PineCompileError("Script is empty")

    try:
        tree = ast.parse(py_src)
    except SyntaxError as exc:
        raise PineCompileError(f"Syntax error near line {exc.lineno}: {exc.msg}") from exc

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise PineCompileError(f"Unsupported statement or syntax: {type(node).__name__}")

    closes = _Series([c.close for c in candles])
    opens = _Series([c.open for c in candles])
    highs = _Series([c.high for c in candles])
    lows = _Series([c.low for c in candles])
    vols = _Series([c.volume for c in candles])
    hl2 = _Series([(c.high + c.low) * 0.5 for c in candles])
    hlc3 = _Series([(c.high + c.low + c.close) / 3.0 for c in candles])
    ohlc4 = _Series([(c.open + c.high + c.low + c.close) * 0.25 for c in candles])
    bar_idx = _Series(list(range(n)))

    plots: list[dict] = []
    markers_raw: list[dict] = []
    entries: list[dict] = []  # {"idx": i, "dir": 1|-1, "tag": id}
    exits: list[int] = []
    meta_title = "Custom Pine Script"
    cond_stack: list[_Series] = []

    def _active_cond() -> _Series:
        if not cond_stack:
            return _Series([True] * n)
        res = [True] * n
        for cs in cond_stack:
            for i in range(n):
                if res[i] and not _is_true(cs.values[i]):
                    res[i] = False
        return _Series(res)

    def _ta_ema(src, length=14):
        return _Series(_ema(_to_list(src, n), int(length)))

    def _ta_sma(src, length=14):
        return _Series(_sma(_to_list(src, n), int(length)))

    def _ta_rma(src, length=14):
        return _Series(_rma(_to_list(src, n), int(length)))

    def _ta_rsi(src, length=14):
        return _Series(_rsi(_to_list(src, n), int(length)))

    def _ta_atr(length=14):
        return _Series(_atr(candles, int(length)))

    def _ta_highest(src, length=20):
        arr = _to_list(src, n)
        length = max(1, int(length))
        out: list[float | None] = [None] * n
        for i in range(n):
            seg = [float(x) for x in arr[max(0, i - length + 1):i + 1] if x is not None]
            if len(seg) == length:
                out[i] = max(seg)
        return _Series(out)

    def _ta_lowest(src, length=20):
        arr = _to_list(src, n)
        length = max(1, int(length))
        out: list[float | None] = [None] * n
        for i in range(n):
            seg = [float(x) for x in arr[max(0, i - length + 1):i + 1] if x is not None]
            if len(seg) == length:
                out[i] = min(seg)
        return _Series(out)

    def _ta_bb(src, length=20, mult=2.0):
        arr = _to_list(src, n)
        length = max(1, int(length))
        mid = _sma(arr, length)
        up: list[float | None] = [None] * n
        dn: list[float | None] = [None] * n
        for i in range(length - 1, n):
            seg = [x for x in arr[i - length + 1:i + 1] if x is not None]
            if len(seg) == length and mid[i] is not None:
                sd = math.sqrt(sum((float(x) - mid[i]) ** 2 for x in seg) / length)
                up[i] = mid[i] + float(mult) * sd
                dn[i] = mid[i] - float(mult) * sd
        return _Series(mid), _Series(up), _Series(dn)

    def _ta_macd(src, fast=12, slow=26, sig=9):
        arr = _to_list(src, n)
        ef = _ema(arr, int(fast))
        es = _ema(arr, int(slow))
        ml = [(ef[i] - es[i]) if (ef[i] is not None and es[i] is not None) else None for i in range(n)]
        sl = _ema(ml, int(sig))
        hist = [(ml[i] - sl[i]) if (ml[i] is not None and sl[i] is not None) else None for i in range(n)]
        return _Series(ml), _Series(sl), _Series(hist)

    def _ta_supertrend(factor=3.0, atr_len=10):
        atr = _atr(candles, int(atr_len))
        st_val: list[float | None] = [None] * n
        st_dir: list[int | None] = [None] * n
        upper = 0.0
        lower = 0.0
        direction = -1  # Pine convention: -1 = bullish, +1 = bearish
        for i, c in enumerate(candles):
            a = atr[i]
            if a is None:
                continue
            hl2v = 0.5 * (c.high + c.low)
            bu = hl2v + float(factor) * a
            bl = hl2v - float(factor) * a
            upper = bu if (bu < upper or candles[i - 1].close > upper) else upper
            lower = bl if (bl > lower or candles[i - 1].close < lower) else lower
            if direction == -1 and c.close < lower:
                direction = 1
            elif direction == 1 and c.close > upper:
                direction = -1
            st_dir[i] = direction
            st_val[i] = lower if direction == -1 else upper
        return _Series(st_val), _Series(st_dir)

    def _ta_crossover(a, b):
        la, lb = _to_list(a, n), _to_list(b, n)
        out = [False] * n
        for i in range(1, n):
            if None not in (la[i], lb[i], la[i - 1], lb[i - 1]):
                out[i] = la[i - 1] <= lb[i - 1] and la[i] > lb[i]
        return _Series(out)

    def _ta_crossunder(a, b):
        la, lb = _to_list(a, n), _to_list(b, n)
        out = [False] * n
        for i in range(1, n):
            if None not in (la[i], lb[i], la[i - 1], lb[i - 1]):
                out[i] = la[i - 1] >= lb[i - 1] and la[i] < lb[i]
        return _Series(out)

    def _ta_vwap(src=None):
        arr = _to_list(src if src is not None else hlc3, n)
        out: list[float | None] = [None] * n
        cpv = 0.0
        cv = 0.0
        last_d = -1
        for i, c in enumerate(candles):
            day = c.timestamp // 86400
            if day != last_d:
                cpv, cv, last_d = 0.0, 0.0, day
            v = max(c.volume, 1.0)
            cpv += float(arr[i] or c.close) * v
            cv += v
            out[i] = cpv / cv
        return _Series(out)

    def _plot(series, title="Plot", color="#2962ff", linewidth=2, **kwargs):
        arr = _to_list(series, n)
        rows = [
            {"time": candles[i].timestamp, "value": round(float(arr[i]), max(4, decimals))}
            for i in range(n)
            if arr[i] is not None
        ]
        plots.append({
            "title": str(title),
            "color": str(color) if str(color).startswith("#") else "#2962ff",
            "lineWidth": int(linewidth or 2),
            "data": rows,
        })

    def _plotshape(cond, title="Shape", color="#089981", text="", location=None, style=None, **kwargs):
        ca = _to_list(cond, n)
        act = _active_cond().values
        is_bear = str(location or "").lower().endswith("abovebar") or str(color or "").lower() in ("#ff5252", "#f23645")
        for i in range(n):
            if _is_true(ca[i]) and _is_true(act[i]):
                markers_raw.append({
                    "idx": i,
                    "signal": -1 if is_bear else 1,
                    "setup_type": str(text or title or ("SELL" if is_bear else "BUY"))[:16],
                })

    def _strategy_entry(entry_id="Order", direction=1, when=True, **kwargs):
        act = _active_cond().values
        wa = _to_list(when, n)
        d = 1 if int(direction or 1) > 0 else -1
        for i in range(n):
            if _is_true(act[i]) and _is_true(wa[i]):
                entries.append({"idx": i, "dir": d, "tag": str(entry_id)})

    def _strategy_close(entry_id="Order", when=True, **kwargs):
        act = _active_cond().values
        wa = _to_list(when, n)
        for i in range(n):
            if _is_true(act[i]) and _is_true(wa[i]):
                exits.append(i)

    def _indicator_decl(title="Custom Script", *args, **kwargs):
        nonlocal meta_title
        meta_title = str(title)

    env: dict = {
        "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols,
        "hl2": hl2, "hlc3": hlc3, "ohlc4": ohlc4, "bar_index": bar_idx,
        "indicator": _indicator_decl, "strategy": _indicator_decl,
        "plot": _plot, "plotshape": _plotshape,
        "nz": lambda x, d=0.0: _Series([float(v) if v is not None else float(d) for v in _to_list(x, n)]) if isinstance(x, _Series) else (x if x is not None else d),
        "ta": {
            "ema": _ta_ema, "sma": _ta_sma, "rma": _ta_rma, "rsi": _ta_rsi, "atr": _ta_atr,
            "highest": _ta_highest, "lowest": _ta_lowest, "bb": _ta_bb, "macd": _ta_macd,
            "supertrend": _ta_supertrend, "crossover": _ta_crossover, "crossunder": _ta_crossunder,
            "vwap": _ta_vwap,
        },
        "math": {
            "abs": lambda x: _Series([abs(float(v)) if v is not None else None for v in _to_list(x, n)]) if isinstance(x, _Series) else abs(x),
            "max": lambda a, b: _Series([max(x, y) if (x is not None and y is not None) else None for x, y in zip(_to_list(a, n), _to_list(b, n))]),
            "min": lambda a, b: _Series([min(x, y) if (x is not None and y is not None) else None for x, y in zip(_to_list(a, n), _to_list(b, n))]),
            "round": lambda x, d=2: _Series([round(float(v), int(d)) if v is not None else None for v in _to_list(x, n)]) if isinstance(x, _Series) else round(x, int(d)),
        },
        "input": {
            "int": lambda v=14, *a, **k: int(v),
            "float": lambda v=1.0, *a, **k: float(v),
            "bool": lambda v=True, *a, **k: bool(v),
            "source": lambda v=closes, *a, **k: v,
        },
        "color": {
            "green": "#089981", "red": "#f23645", "blue": "#2962ff", "orange": "#ff9800",
            "aqua": "#00e5ff", "yellow": "#ffd54f", "purple": "#ab47bc", "white": "#ffffff",
            "new": lambda c, t=0: c,
        },
        "location": {"belowbar": "belowbar", "abovebar": "abovebar"},
        "shape": {"triangleup": "triangleup", "triangledown": "triangledown", "circle": "circle"},
        "strategy_ns": {
            "long": 1, "short": -1,
            "entry": _strategy_entry, "close": _strategy_close, "exit": lambda *a, **k: None,
        },
    }
    # Allow both `strategy("title")` AND `strategy.entry(...)` cleanly!
    class _StrategyProxy(dict):
        def __call__(self, *args, **kwargs):
            return _indicator_decl(*args, **kwargs)

    sp = _StrategyProxy(env["strategy_ns"])
    env["strategy"] = sp

    def _exec_stmts(stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, ast.Assign):
                val = _eval_node(st.value, env, n)
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        env[tgt.id] = val
                    elif isinstance(tgt, (ast.Tuple, ast.List)):
                        if not isinstance(val, (list, tuple)) or len(val) != len(tgt.elts):
                            raise PineCompileError("Tuple unpack length mismatch")
                        for sub_t, sub_v in zip(tgt.elts, val):
                            if isinstance(sub_t, ast.Name):
                                env[sub_t.id] = sub_v
            elif isinstance(st, ast.Expr):
                _eval_node(st.value, env, n)
            elif isinstance(st, ast.If):
                cv = _eval_node(st.test, env, n)
                c_ser = cv if isinstance(cv, _Series) else _Series(_to_list(cv, n))
                cond_stack.append(c_ser)
                _exec_stmts(st.body)
                cond_stack.pop()
                if st.orelse:
                    inv = _Series([not _is_true(x) for x in c_ser.values])
                    cond_stack.append(inv)
                    _exec_stmts(st.orelse)
                    cond_stack.pop()

    _exec_stmts(tree.body)

    # Walk-forward strategy simulation (1% risk ATR SL, next-bar open execution)
    atr14 = _atr(candles, 14)
    prec = max(4, decimals)
    entries_by_bar: dict[int, dict] = {}
    for e in entries:
        entries_by_bar[e["idx"]] = e
    exits_set = set(exits)

    bt_trades: list[dict] = []
    markers: list[dict] = []
    pos: dict | None = None
    eq = 100.0
    peak = 100.0
    max_dd = 0.0

    for i in range(1, n):
        c = candles[i]
        sig = entries_by_bar.get(i - 1)  # Causal: signal on bar i-1 executes on bar i open
        if pos is not None:
            hit_sl = (pos["dir"] == 1 and c.low <= pos["sl"]) or (pos["dir"] == -1 and c.high >= pos["sl"])
            flip_sig = sig is not None and sig["dir"] != pos["dir"]
            close_sig = (i - 1) in exits_set
            if hit_sl or flip_sig or close_sig or i == n - 1:
                exit_px = pos["sl"] if hit_sl else (c.close if i == n - 1 else c.open)
                pnl_r = ((exit_px - pos["entry"]) * pos["dir"]) / max(pos["risk"], 1e-8)
                eq *= (1.0 + 0.01 * pnl_r)
                peak = max(peak, eq)
                max_dd = max(max_dd, (peak - eq) / peak * 100.0)
                bt_trades.append({
                    "dir": "LONG" if pos["dir"] == 1 else "SHORT",
                    "setup": pos["tag"],
                    "score": 85,
                    "entry": round(pos["entry"], prec),
                    "exit": round(exit_px, prec),
                    "pnl_r": round(pnl_r, 2),
                    "reason": "SL" if hit_sl else ("EOD" if i == n - 1 else "REVERSE"),
                    "entry_ts": pos["entry_ts"],
                    "exit_ts": c.timestamp,
                })
                pos = None

        if pos is None and sig is not None:
            a = float(atr14[i - 1] or (c.open * 0.01))
            rdist = max(1.5 * a, c.open * 0.001)
            sl_p = c.open - sig["dir"] * rdist
            pos = {
                "dir": sig["dir"],
                "tag": sig["tag"],
                "entry": c.open,
                "sl": sl_p,
                "risk": rdist,
                "entry_ts": c.timestamp,
            }
            markers.append({
                "timestamp": candles[i - 1].timestamp,
                "signal": 2 if sig["dir"] == 1 else -2,
                "setup_type": sig["tag"][:12],
                "score": 85,
                "price": round(candles[i - 1].close, prec),
                "sl": round(sl_p, prec),
                "tp1": round(c.open + sig["dir"] * 1.5 * rdist, prec),
                "tp2": round(c.open + sig["dir"] * 3.0 * rdist, prec),
            })

    if not markers and markers_raw:
        for m in markers_raw[-60:]:
            idx = m["idx"]
            markers.append({
                "timestamp": candles[idx].timestamp,
                "signal": m["signal"],
                "setup_type": m["setup_type"],
                "score": 80,
                "price": round(candles[idx].close, prec),
            })

    wins = [t for t in bt_trades if t["pnl_r"] > 0]
    losses = [t for t in bt_trades if t["pnl_r"] <= 0]
    gp = sum(t["pnl_r"] for t in wins)
    gl = abs(sum(t["pnl_r"] for t in losses))
    total_tr = len(bt_trades)
    pf = round(gp / gl, 2) if gl > 0 else (round(gp, 2) if gp > 0 else 0.0)
    wr = round(len(wins) / total_tr * 100.0, 1) if total_tr > 0 else 0.0
    exp_r = round(sum(t["pnl_r"] for t in bt_trades) / total_tr, 2) if total_tr > 0 else 0.0
    ret_pct = round(eq - 100.0, 1)

    return {
        "title": meta_title,
        "plots": plots,
        "signal_markers": markers[-80:],
        "backtest_summary": {
            "trades": total_tr,
            "win_rate": wr,
            "profit_factor": pf,
            "expectancy_r": exp_r,
            "total_return_pct": ret_pct,
            "max_drawdown_pct": round(max_dd, 1),
        },
        "backtest_trades": list(reversed(bt_trades[-30:])),
    }
