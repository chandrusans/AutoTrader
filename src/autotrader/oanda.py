"""OANDA practice-account adapter. Virtual money only.

This talks to OANDA's fxTrade Practice host and to nothing else: the host is a
constant, there is no setting that changes it, and a live-account token does
not authenticate there. So orders sent through this module can only ever move
practice funds.

It needs two values in the environment (put them in .env yourself):
    OANDA_API_TOKEN    a personal access token from a practice account
    OANDA_ACCOUNT_ID   that practice account's id, like 101-001-1234567-001

Request and response shapes follow OANDA's v20 REST documentation. Anything
unexpected raises ``OandaError`` rather than being guessed at.
"""

from __future__ import annotations

import os

import pandas as pd

from .rule_backtest import FxCosts

PRACTICE_HOST = "https://api-fxpractice.oanda.com"
MAX_CANDLES = 5000
_GRANULARITY = {"1m": "M1", "5m": "M5", "15m": "M15", "30m": "M30", "1h": "H1"}


class OandaError(RuntimeError):
    """OANDA refused a request, or answered in a shape this adapter does not recognise."""


def instrument(symbol: str) -> str:
    """EURUSD -> EUR_USD."""
    symbol = symbol.upper().replace("_", "")
    if len(symbol) != 6:
        raise OandaError(f"{symbol!r} is not a six-letter currency pair")
    return f"{symbol[:3]}_{symbol[3:]}"


def price_digits(symbol: str) -> int:
    return 3 if symbol.upper().replace("_", "").endswith("JPY") else 5


class OandaPractice:
    """A thin client for the handful of calls the deployment needs."""

    def __init__(self, token: str | None = None, account_id: str | None = None, session=None) -> None:
        self.token = token or os.environ.get("OANDA_API_TOKEN")
        self.account_id = account_id or os.environ.get("OANDA_ACCOUNT_ID")
        if not self.token or not self.account_id:
            raise OandaError("OANDA practice credentials are missing: set OANDA_API_TOKEN and OANDA_ACCOUNT_ID in .env")
        self._session = session

    def _http(self):
        if self._session is None:
            import requests

            self._session = requests.Session()
        return self._session

    def _call(self, method: str, path: str, params: dict | None = None, body: dict | None = None) -> dict:
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json", "Accept-Datetime-Format": "RFC3339"}
        try:
            response = self._http().request(method, PRACTICE_HOST + path, headers=headers, params=params, json=body, timeout=20)
        except Exception as error:
            raise OandaError(f"could not reach OANDA's practice server: {error}") from error
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        if response.status_code in (401, 403):
            raise OandaError("OANDA rejected the token for the practice server; check OANDA_API_TOKEN belongs to a practice account")
        if response.status_code >= 400:
            message = payload.get("errorMessage") or payload.get("errorCode") or "no error message given"
            error = OandaError(f"OANDA answered {response.status_code}: {message}")
            error.payload, error.status = payload, response.status_code
            raise error
        return payload

    def _account(self, suffix: str) -> str:
        return f"/v3/accounts/{self.account_id}{suffix}"

    # ---- read-only ----

    def account(self) -> dict:
        data = self._call("GET", self._account("/summary")).get("account")
        if not data or "NAV" not in data or "currency" not in data:
            raise OandaError("OANDA's account summary did not contain NAV and currency")
        return {"id": data.get("id"), "alias": data.get("alias"), "currency": data["currency"], "nav": float(data["NAV"]),
                "balance": float(data.get("balance", data["NAV"])), "open_trades": int(data.get("openTradeCount", 0)),
                "margin_rate": float(data["marginRate"]) if data.get("marginRate") else None}

    def price(self, symbol: str) -> dict:
        prices = self._call("GET", self._account("/pricing"), params={"instruments": instrument(symbol)}).get("prices") or []
        quote = next((p for p in prices if p.get("instrument") == instrument(symbol)), None)
        if not quote or not quote.get("bids") or not quote.get("asks"):
            raise OandaError(f"OANDA returned no price for {instrument(symbol)}")
        return {"bid": float(quote["bids"][0]["price"]), "ask": float(quote["asks"][0]["price"]),
                "tradeable": quote.get("status", "tradeable" if quote.get("tradeable") else "") == "tradeable", "time": quote.get("time")}

    def position(self, symbol: str) -> float:
        """Net open units for the pair: positive long, negative short, zero flat."""
        positions = self._call("GET", self._account("/openPositions")).get("positions")
        if positions is None:
            raise OandaError("OANDA's open-positions answer had no 'positions' list")
        for item in positions:
            if item.get("instrument") == instrument(symbol):
                return float(item.get("long", {}).get("units", 0)) + float(item.get("short", {}).get("units", 0))
        return 0.0

    def candles(self, symbol: str, start: pd.Timestamp, timeframe: str = "1m") -> pd.DataFrame:
        """Completed bid candles from ``start`` (exclusive) to now, as bars indexed by UTC timestamp."""
        rows, cursor = [], pd.Timestamp(start)
        for _ in range(20):                                   # at most 100,000 candles: about ten weeks of minutes
            params = {"price": "B", "granularity": _GRANULARITY[timeframe], "from": cursor.strftime("%Y-%m-%dT%H:%M:%SZ"),
                      "count": MAX_CANDLES, "includeFirst": "false"}
            batch = self._call("GET", self._account(f"/instruments/{instrument(symbol)}/candles"), params=params).get("candles")
            if batch is None:
                raise OandaError("OANDA's candle answer had no 'candles' list")
            for candle in batch:
                bid = candle.get("bid")
                if not bid or "time" not in candle:
                    raise OandaError("an OANDA candle was missing its time or bid prices")
                if candle.get("complete"):
                    rows.append((pd.Timestamp(candle["time"]), float(bid["o"]), float(bid["h"]), float(bid["l"]), float(bid["c"]), float(candle.get("volume", 0))))
            if len(batch) < MAX_CANDLES:
                break
            cursor = pd.Timestamp(batch[-1]["time"])
        frame = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).set_index("ts")
        frame.index = pd.DatetimeIndex(frame.index).tz_convert("UTC") if len(frame) else pd.DatetimeIndex([], tz="UTC", name="ts")
        return frame[~frame.index.duplicated(keep="last")].sort_index()

    # ---- orders (practice funds) ----

    def market_order(self, symbol: str, units: int, stop: float | None = None, target: float | None = None) -> dict:
        """Buy (positive units) or sell (negative) at market, fill-or-kill, with a stop and optional target attached."""
        if int(units) == 0:
            raise OandaError("refusing to send an order for zero units")
        digits = price_digits(symbol)
        order = {"type": "MARKET", "instrument": instrument(symbol), "units": str(int(units)), "timeInForce": "FOK", "positionFill": "DEFAULT"}
        if stop is not None:
            order["stopLossOnFill"] = {"price": f"{stop:.{digits}f}", "timeInForce": "GTC"}
        if target is not None:
            order["takeProfitOnFill"] = {"price": f"{target:.{digits}f}", "timeInForce": "GTC"}
        answer = self._call("POST", self._account("/orders"), body={"order": order})
        return self._outcome(answer, answer.get("orderFillTransaction"), answer.get("orderCancelTransaction"), answer.get("orderCreateTransaction"))

    def close_position(self, symbol: str, direction: int) -> dict:
        """Close the whole long (direction > 0) or short position in a pair."""
        body = {"longUnits": "ALL", "shortUnits": "NONE"} if direction > 0 else {"longUnits": "NONE", "shortUnits": "ALL"}
        answer = self._call("PUT", self._account(f"/positions/{instrument(symbol)}/close"), body=body)
        side = "long" if direction > 0 else "short"
        return self._outcome(answer, answer.get(f"{side}OrderFillTransaction"), answer.get(f"{side}OrderCancelTransaction"), answer.get(f"{side}OrderCreateTransaction"))

    @staticmethod
    def _outcome(answer: dict, fill: dict | None, cancel: dict | None, created: dict | None) -> dict:
        order_id = (created or {}).get("id")
        if fill:
            opened = fill.get("tradeOpened") or {}
            price = fill.get("price") or opened.get("price")
            if price is None:
                raise OandaError("OANDA reported a fill without a price")
            return {"status": "filled", "price": float(price), "units": float(fill.get("units", 0)), "trade_id": opened.get("tradeID"),
                    "pl": float(fill["pl"]) if fill.get("pl") is not None else None, "order_id": order_id}
        if cancel:
            return {"status": "cancelled", "reason": cancel.get("reason", "no reason given"), "order_id": order_id}
        raise OandaError("OANDA accepted the request but reported neither a fill nor a cancellation")


class OandaPracticeBroker:
    """The practice account as a broker for paper deployments. Not a live broker: stage 07 still refuses it."""

    name, live, practice = "oanda_practice", False, True

    def __init__(self, costs: FxCosts, client: OandaPractice | None = None) -> None:
        self.costs = costs
        self.client = client or OandaPractice()

    def fill(self, trade) -> dict:
        """Costs charged in the simulated ledger. The practice account's own statement is the record of real fills."""
        costs = self.costs
        return {"spread_bps": costs.spread_bps, "commission_bps": 2 * costs.commission_bps_per_side, "slippage_bps": 2 * costs.slippage_bps_per_side}

    def submit(self, intent: dict) -> str:
        raise OandaError("practice orders are placed by the deployment's reconciliation step, not through submit()")

    def account(self) -> dict:
        return self.client.account()

    def position(self, symbol: str) -> float:
        return self.client.position(symbol)

    def recent_bars(self, symbol: str, after: pd.Timestamp) -> pd.DataFrame:
        return self.client.candles(symbol, after, "1m")

    def enter(self, symbol: str, direction: int, size: float, stop_distance: float, target_distance: float | None) -> dict:
        """Open a position worth ``size`` times the account's value, with the stop and target measured from the live quote."""
        if direction not in (1, -1) or size <= 0 or stop_distance <= 0:
            return {"status": "rejected", "reason": "the order had no direction, size or stop distance"}
        account, quote = self.client.account(), self.client.price(symbol)
        if not quote["tradeable"]:
            return {"status": "rejected", "reason": "OANDA reports the market is not tradeable right now"}
        entry = quote["ask"] if direction > 0 else quote["bid"]
        base, counter = symbol.upper()[:3], symbol.upper()[3:6]
        if account["currency"] == counter:
            units = size * account["nav"] / entry
        elif account["currency"] == base:
            units = size * account["nav"]
        else:
            return {"status": "rejected", "reason": f"the practice account is in {account['currency']}; sizing {symbol} needs an account in {base} or {counter}"}
        units = int(units)
        if units < 1:
            return {"status": "rejected", "reason": "the position works out at less than one unit"}
        stop = entry - direction * stop_distance
        target = entry + direction * target_distance if target_distance else None
        outcome = self.client.market_order(symbol, direction * units, stop, target)
        return {**outcome, "requested_units": direction * units, "quote": entry, "stop": round(stop, price_digits(symbol)),
                "target": round(target, price_digits(symbol)) if target else None, "spread": quote["ask"] - quote["bid"]}

    def close(self, symbol: str, direction: int) -> dict:
        return self.client.close_position(symbol, direction)
