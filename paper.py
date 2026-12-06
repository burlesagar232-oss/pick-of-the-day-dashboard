"""Local paper-trading simulator. NEVER sends anything to a broker.

Order types:
  MARKET  fills at the current price
  LIMIT   BUY fills when price <= limit, SELL when price >= limit
  SL      stop-limit: triggers when price crosses trigger, then fills as LIMIT at `price`
  SL-M    stop-market: triggers when price crosses trigger, fills at current price
  GTT     single-leg good-till-triggered: when price crosses trigger, places a LIMIT at `price`
  OCO     GTT two-leg (target + stop-loss) attached to an open position; whichever hits first
          fills and the other is cancelled

Every order rests until `process(prices)` is called with fresh prices (the app calls it on
each refresh with Upstox LTPs, or with prices you type in). State is saved to paper_trades.json.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

STATE_FILE = Path(__file__).with_name("paper_trades.json")
DEFAULT_CAPITAL = 1_000_000.0


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class PaperBook:
    def __init__(self, path: Path = STATE_FILE):
        self.path = path
        if path.exists():
            self.s = json.loads(path.read_text())
        else:
            self.s = {"cash": DEFAULT_CAPITAL, "start_capital": DEFAULT_CAPITAL,
                      "orders": [], "trades": [], "positions": {}}

    # ---------- persistence ----------
    def save(self):
        self.path.write_text(json.dumps(self.s, indent=1))

    def reset(self, capital: float = DEFAULT_CAPITAL):
        self.s = {"cash": capital, "start_capital": capital, "orders": [], "trades": [], "positions": {}}
        self.save()

    # ---------- orders ----------
    def place(self, symbol: str, side: str, qty: int, otype: str, price: float | None = None,
              trigger: float | None = None, target: float | None = None, stop: float | None = None,
              ref_price: float | None = None, note: str = "", then_target: float | None = None,
              then_stop: float | None = None) -> dict:
        """then_target / then_stop: optional bracket. When this entry order fills, an OCO exit with these
        levels is attached automatically (used by the trader-strategy setups)."""
        side, otype, symbol = side.upper(), otype.upper(), symbol.upper().strip()
        if qty <= 0:
            raise ValueError("Quantity must be positive.")
        if otype in ("LIMIT", "SL") and not price:
            raise ValueError(f"{otype} needs a limit price.")
        if otype in ("SL", "SL-M", "GTT") and not trigger:
            raise ValueError(f"{otype} needs a trigger price.")
        if otype == "GTT" and not price:
            raise ValueError("GTT needs a limit price to place when triggered.")
        if otype == "OCO":
            if not (target and stop):
                raise ValueError("OCO needs both a target and a stop-loss price.")
            if side == "SELL" and stop >= target:
                raise ValueError("For a SELL OCO (exiting a long), the stop must be below the target.")
            if side == "BUY" and stop <= target:
                raise ValueError("For a BUY OCO (exiting a short), the stop must be above the target.")
        # Sanity checks on stop direction relative to current price
        if otype in ("SL", "SL-M") and ref_price:
            if side == "SELL" and trigger >= ref_price:
                raise ValueError("A SELL stop-loss trigger must be below the current price.")
            if side == "BUY" and trigger <= ref_price:
                raise ValueError("A BUY stop-loss trigger must be above the current price.")
        o = {"id": uuid.uuid4().hex[:8], "time": _now(), "symbol": symbol, "side": side, "qty": int(qty),
             "type": otype, "price": price, "trigger": trigger, "target": target, "stop": stop,
             "status": "OPEN", "triggered": False, "fill_price": None, "fill_time": None, "note": note,
             # direction a GTT trigger must cross, decided from the price when placed
             "cross": None, "then_target": then_target, "then_stop": then_stop}
        if otype == "GTT" and ref_price:
            o["cross"] = "up" if trigger > ref_price else "down"
        self.s["orders"].append(o)
        self.save()
        return o

    def cancel(self, oid: str):
        for o in self.s["orders"]:
            if o["id"] == oid and o["status"] == "OPEN":
                o["status"] = "CANCELLED"
        self.save()

    # ---------- matching ----------
    def _fill(self, o: dict, px: float):
        qty = o["qty"] * (1 if o["side"] == "BUY" else -1)
        cost = qty * px
        pos = self.s["positions"].get(o["symbol"], {"qty": 0, "avg": 0.0, "realised": 0.0})
        realised = 0.0
        if pos["qty"] == 0 or (pos["qty"] > 0) == (qty > 0):
            new_qty = pos["qty"] + qty
            pos["avg"] = (pos["avg"] * pos["qty"] + px * qty) / new_qty if new_qty else 0.0
            pos["qty"] = new_qty
        else:
            closing = min(abs(qty), abs(pos["qty"]))
            sign = 1 if pos["qty"] > 0 else -1
            realised = closing * (px - pos["avg"]) * sign
            pos["realised"] += realised
            new_qty = pos["qty"] + qty
            if new_qty == 0:
                pos["avg"] = 0.0
            elif (new_qty > 0) != (pos["qty"] > 0):  # flipped
                pos["avg"] = px
            pos["qty"] = new_qty
        self.s["positions"][o["symbol"]] = pos
        self.s["cash"] -= cost
        o.update(status="FILLED", fill_price=round(px, 2), fill_time=_now())
        self.s["trades"].append({"time": o["fill_time"], "order_id": o["id"], "symbol": o["symbol"],
                                 "side": o["side"], "qty": o["qty"], "price": round(px, 2),
                                 "type": o["type"], "realised_pnl": round(realised, 2)})
        if o.get("then_target") and o.get("then_stop") and o["type"] != "OCO":
            exit_side = "SELL" if o["side"] == "BUY" else "BUY"
            self.s["orders"].append({
                "id": uuid.uuid4().hex[:8], "time": _now(), "symbol": o["symbol"], "side": exit_side,
                "qty": o["qty"], "type": "OCO", "price": None, "trigger": None, "target": o["then_target"],
                "stop": o["then_stop"], "status": "OPEN", "triggered": False, "fill_price": None,
                "fill_time": None, "note": f"bracket exit for {o['id']}", "cross": None,
                "then_target": None, "then_stop": None})

    def process(self, prices: dict[str, float]) -> list[str]:
        """Match resting orders against current prices. Returns event messages."""
        events = []
        for o in self.s["orders"]:
            if o["status"] != "OPEN":
                continue
            px = prices.get(o["symbol"])
            if px is None:
                continue
            t, side = o["type"], o["side"]
            if t == "MARKET":
                self._fill(o, px)
            elif t == "LIMIT":
                if (side == "BUY" and px <= o["price"]) or (side == "SELL" and px >= o["price"]):
                    self._fill(o, o["price"] if side == "BUY" and px < o["price"] else px)
            elif t in ("SL", "SL-M"):
                if not o["triggered"]:
                    hit = (side == "SELL" and px <= o["trigger"]) or (side == "BUY" and px >= o["trigger"])
                    if hit:
                        o["triggered"] = True
                        events.append(f"{t} {o['id']} {o['symbol']} triggered at {px}")
                if o["triggered"]:
                    if t == "SL-M":
                        self._fill(o, px)
                    elif (side == "BUY" and px <= o["price"]) or (side == "SELL" and px >= o["price"]):
                        self._fill(o, px)
            elif t == "GTT":
                if not o["triggered"]:
                    cross = o["cross"] or ("down" if side == "BUY" else "up")
                    hit = px <= o["trigger"] if cross == "down" else px >= o["trigger"]
                    if hit:
                        o["triggered"] = True
                        events.append(f"GTT {o['id']} {o['symbol']} triggered at {px}")
                if o["triggered"]:
                    if (side == "BUY" and px <= o["price"]) or (side == "SELL" and px >= o["price"]):
                        self._fill(o, px)
            elif t == "OCO":
                # side is the exit side: SELL for a long position, BUY for a short
                if side == "SELL":
                    if px >= o["target"]:
                        self._fill(o, px); o["note"] = "target hit"
                    elif px <= o["stop"]:
                        self._fill(o, px); o["note"] = "stop-loss hit"
                else:
                    if px <= o["target"]:
                        self._fill(o, px); o["note"] = "target hit"
                    elif px >= o["stop"]:
                        self._fill(o, px); o["note"] = "stop-loss hit"
            if o["status"] == "FILLED":
                events.append(f"Filled {o['side']} {o['qty']} {o['symbol']} @ {o['fill_price']} ({t})")
        self.save()
        return events

    # ---------- views ----------
    def positions(self, prices: dict[str, float]) -> list[dict]:
        rows = []
        for sym, p in self.s["positions"].items():
            ltp = prices.get(sym)
            unreal = (ltp - p["avg"]) * p["qty"] if (ltp is not None and p["qty"]) else 0.0
            rows.append({"symbol": sym, "qty": p["qty"], "avg_price": round(p["avg"], 2),
                         "ltp": ltp, "unrealised": round(unreal, 2), "realised": round(p["realised"], 2)})
        return rows

    def summary(self, prices: dict[str, float]) -> dict:
        pos = self.positions(prices)
        mtm = sum((r["ltp"] or r["avg_price"]) * r["qty"] for r in pos)
        equity = self.s["cash"] + mtm
        return {"cash": round(self.s["cash"], 2), "equity": round(equity, 2),
                "pnl": round(equity - self.s["start_capital"], 2),
                "realised": round(sum(r["realised"] for r in pos), 2),
                "unrealised": round(sum(r["unrealised"] for r in pos), 2)}
