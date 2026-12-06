"""Demo orders on an OANDA PRACTICE account. The practice host is hard-checked; a live host is refused.

Optional (OANDA does not serve every country). Each order is a market order with the stop-loss and take-profit
attached on fill, and our idempotent client order id as the broker's client id, so OANDA itself refuses a repeat.
"""

from __future__ import annotations

import math
from datetime import datetime

import httpx
import pandas as pd
from sqlalchemy.orm import Session, sessionmaker

from app.domain.enums import INSTRUMENT, ExitReason, OrderStatus, Side
from app.domain.errors import BrokerError
from app.domain.schemas import OrderRequest, OrderResult, PositionView, Quote
from app.execution.base import Executor, require_demo, require_enabled
from app.market_data.oanda_adapter import practice_client
from app.settings import Settings
from app.storage.database import session_scope
from app.storage.repositories import PositionRepository

TAG = "gold-app"


class OandaPracticeExecutor(Executor):
    name = "oanda_practice"

    def __init__(self, settings: Settings, sessions: sessionmaker[Session], client: httpx.Client | None = None,
                 price_digits: int = 2) -> None:
        super().__init__(settings)
        self.sessions, self.digits = sessions, price_digits
        self.client = client or practice_client(settings.oanda_practice_api_url,
                                                settings.oanda_demo_token.get_secret_value())
        self.account = settings.oanda_demo_account_id

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        r = self.client.request(method, f"/v3/accounts/{self.account}{path}", json=body)
        data = r.json() if r.content else {}
        if r.status_code >= 400:
            raise BrokerError(f"OANDA practice {r.status_code}: {data.get('errorMessage', '')[:200]}")
        return data

    def submit(self, order: OrderRequest, quote: Quote) -> tuple[OrderResult, PositionView | None]:
        require_demo(self.settings)
        require_enabled(self.settings)
        d = self.digits
        whole = math.floor(order.units + 1e-9)     # OANDA gold trades whole ounces: round DOWN, never up (more risk)
        if whole < 1:
            return OrderResult(client_order_id=order.client_order_id, status=OrderStatus.REJECTED,
                               reason=f"OANDA trades whole ounces; {order.units:g} oz is below 1"), None
        body = {"order": {
            "type": "MARKET", "instrument": INSTRUMENT, "units": str(order.side.sign * whole),
            "timeInForce": "FOK", "positionFill": "OPEN_ONLY",
            "stopLossOnFill": {"price": f"{order.stop_loss:.{d}f}"},
            **({"takeProfitOnFill": {"price": f"{order.take_profit:.{d}f}"}} if order.take_profit else {}),
            "clientExtensions": {"id": order.client_order_id, "tag": TAG},
            "tradeClientExtensions": {"id": order.client_order_id, "tag": TAG}}}
        try:
            res = self._call("POST", "/orders", body)
        except BrokerError as exc:
            return OrderResult(client_order_id=order.client_order_id, status=OrderStatus.REJECTED,
                               reason=str(exc)), None
        fill = res.get("orderFillTransaction") or {}
        opened = fill.get("tradeOpened")
        if not opened:
            why = (res.get("orderCancelTransaction") or {}).get("reason", "not filled")
            return OrderResult(client_order_id=order.client_order_id, status=OrderStatus.REJECTED, reason=why), None
        price = float(opened.get("price") or fill.get("price") or 0)
        pos = PositionView(position_id=str(opened["tradeID"]), client_order_id=order.client_order_id, side=order.side,
                           units=abs(float(opened["units"])), entry_price=price, stop_loss=order.stop_loss,
                           take_profit=order.take_profit, opened_at=quote.time)
        with session_scope(self.sessions) as s:
            PositionRepository(s).add(pos, self.name)
        return OrderResult(client_order_id=order.client_order_id, status=OrderStatus.FILLED,
                           broker_order_id=pos.position_id, fill_price=price, units=pos.units), pos

    def broker_trades(self) -> list[dict]:
        trades = self._call("GET", "/openTrades").get("trades", [])
        return [t for t in trades if t.get("instrument") == INSTRUMENT
                and (t.get("clientExtensions") or {}).get("tag") == TAG]

    def open_positions(self) -> list[PositionView]:
        out = []
        for t in self.broker_trades():
            units = float(t["currentUnits"])
            out.append(PositionView(position_id=str(t["id"]), client_order_id=(t.get("clientExtensions") or {}).get(
                "id", ""), side=Side.BUY if units > 0 else Side.SELL, units=abs(units), entry_price=float(t["price"]),
                stop_loss=float((t.get("stopLossOrder") or {}).get("price", 0) or 0) or float(t["price"]) * 0.5,
                take_profit=(float((t.get("takeProfitOrder") or {}).get("price") or 0)
                             if t.get("takeProfitOrder") else None),
                opened_at=pd.Timestamp(t["openTime"]).tz_convert("UTC").to_pydatetime(),
                unrealized_pnl=float(t.get("unrealizedPL", 0))))
        return out

    def update(self, quote: Quote, high: float | None = None, low: float | None = None,
               when: datetime | None = None) -> list[tuple[PositionView, float, ExitReason]]:
        """OANDA runs the stops itself; here we copy its closes into our database."""
        closed = []
        with session_scope(self.sessions) as s:
            repo = PositionRepository(s)
            for p in repo.open():
                t = self._call("GET", f"/trades/{p.position_id}").get("trade", {})
                if t.get("state") == "OPEN":
                    repo.mark(p.position_id, float(t.get("unrealizedPL", 0)))
                    continue
                result = float(t.get("realizedPL", 0)) + float(t.get("financing", 0))
                price = float(t.get("averageClosePrice") or quote.mid)
                reason = ExitReason.STOP if t.get("stopLossOrder", {}).get("state") == "FILLED" else ExitReason.TARGET
                when_closed = pd.Timestamp(t["closeTime"]).tz_convert("UTC").to_pydatetime() if t.get("closeTime") \
                    else quote.time
                repo.close(p.position_id, price, reason, when_closed, round(result, 2))
                closed.append((p, round(result, 2), reason))
        return closed

    def flatten(self, quote: Quote, reason: ExitReason = ExitReason.FLATTEN) -> list[tuple[PositionView, float]]:
        require_demo(self.settings)
        out = []
        with session_scope(self.sessions) as s:
            repo = PositionRepository(s)
            for p in repo.open():
                res = self._call("PUT", f"/trades/{p.position_id}/close")
                fill = res.get("orderFillTransaction") or {}
                result = round(float(fill.get("pl", 0)) + float(fill.get("financing", 0)), 2)
                repo.close(p.position_id, float(fill.get("price") or quote.mid), reason, quote.time, result)
                out.append((p, result))
        return out
