"""OANDA practice adapter and the reconciliation that drives it. No network: a stand-in HTTP session answers."""

import inspect
import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from autotrader import deployment as deploy
from autotrader import oanda
from autotrader.cli import main
from autotrader.config import DeployConfig, Settings, kill_switch_path
from autotrader.deployment import DeploymentBlocked, DeploymentBook
from autotrader.oanda import OandaError, OandaPractice, OandaPracticeBroker
from autotrader.rule_backtest import FxCosts
from autotrader.rule_monitor import review_deployment
from tests.test_experiments import breakout_spec, make_bars, make_desk

S = Settings(deploy=DeployConfig(paper_counts_replay=True))
QUIET = lambda _: None
ACCOUNT = {"account": {"id": "101-001-1234567-001", "alias": "Practice", "currency": "USD", "NAV": "100000.0000", "balance": "100000.0000",
                       "openTradeCount": 0, "marginRate": "0.02"}, "lastTransactionID": "10"}
PRICE = {"prices": [{"instrument": "EUR_USD", "status": "tradeable", "time": "2024-06-12T09:15:01.000000000Z",
                     "bids": [{"price": "1.07990", "liquidity": 10000000}], "asks": [{"price": "1.08000", "liquidity": 10000000}]}], "time": "x"}
FILL = {"orderCreateTransaction": {"id": "6367", "type": "MARKET_ORDER"}, "relatedTransactionIDs": ["6367", "6368"], "lastTransactionID": "6368",
        "orderFillTransaction": {"type": "ORDER_FILL", "units": "9259", "price": "1.08002", "pl": "0.0000", "tradeOpened": {"tradeID": "6368", "units": "9259"}}}


class Response:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    """Answers by method and path ending; records everything it was asked."""

    def __init__(self, routes=None):
        self.calls = []
        self.routes = {("GET", "/summary"): (200, ACCOUNT), ("GET", "/pricing"): (200, PRICE), ("GET", "/openPositions"): (200, {"positions": []}),
                       ("POST", "/orders"): (201, FILL), **(routes or {})}

    def request(self, method, url, headers=None, params=None, json=None, timeout=None):
        self.calls.append({"method": method, "url": url, "headers": headers, "params": params, "body": json})
        for (verb, ending), answer in self.routes.items():
            if verb == method and url.endswith(ending):
                answer = answer(self.calls[-1]) if callable(answer) else answer
                return Response(*answer)
        return Response(404, {"errorMessage": f"no route for {method} {url}"})


def client(routes=None):
    session = FakeSession(routes)
    return OandaPractice(token="practice-token", account_id="101-001-1234567-001", session=session), session


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADER_HOME", str(tmp_path / "home"))
    return tmp_path


# ---- the client ----------------------------------------------------------

def test_it_can_only_talk_to_the_practice_server(monkeypatch):
    assert oanda.PRACTICE_HOST == "https://api-fxpractice.oanda.com" and "fxtrade" not in inspect.getsource(oanda).replace("fxTrade Practice", "")
    assert set(inspect.signature(OandaPractice.__init__).parameters) == {"self", "token", "account_id", "session"}        # no way to pass another host
    api, session = client()
    api.account(), api.price("EURUSD"), api.position("EURUSD"), api.market_order("EURUSD", 100, 1.07, 1.09)
    assert len(session.calls) == 4 and all(call["url"].startswith("https://api-fxpractice.oanda.com/v3/accounts/101-001-1234567-001/") for call in session.calls)
    assert all(call["headers"]["Authorization"] == "Bearer practice-token" and call["headers"]["Content-Type"] == "application/json" for call in session.calls)
    assert not OandaPracticeBroker.live and OandaPracticeBroker.practice

    monkeypatch.delenv("OANDA_API_TOKEN", raising=False)
    monkeypatch.delenv("OANDA_ACCOUNT_ID", raising=False)
    with pytest.raises(OandaError, match="OANDA_API_TOKEN and OANDA_ACCOUNT_ID"):
        OandaPractice()


def test_reading_the_account_price_and_position():
    short = {"positions": [{"instrument": "GBP_USD", "long": {"units": "500"}, "short": {"units": "0"}},
                           {"instrument": "EUR_USD", "long": {"units": "0"}, "short": {"units": "-350", "averagePrice": "1.13032"}}]}
    api, session = client({("GET", "/openPositions"): (200, short)})
    account = api.account()
    assert (account["currency"], account["nav"], account["open_trades"], account["margin_rate"]) == ("USD", 100000.0, 0, 0.02)
    quote = api.price("eurusd")
    assert quote == {"bid": 1.0799, "ask": 1.08, "tradeable": True, "time": "2024-06-12T09:15:01.000000000Z"}
    assert session.calls[1]["params"] == {"instruments": "EUR_USD"}
    assert api.position("EURUSD") == -350.0 and client()[0].position("EURUSD") == 0.0
    halted = {"prices": [{**PRICE["prices"][0], "status": "non-tradeable"}]}
    assert client({("GET", "/pricing"): (200, halted)})[0].price("EURUSD")["tradeable"] is False
    with pytest.raises(OandaError, match="six-letter"):
        oanda.instrument("EUR")


def test_recent_candles_are_parsed_and_incomplete_ones_dropped():
    candle = lambda minute, complete=True: {"time": f"2024-06-12T09:{minute:02d}:00.000000000Z", "complete": complete, "volume": 12,
                                            "bid": {"o": "1.07990", "h": "1.08010", "l": "1.07980", "c": "1.08000"}}
    api, session = client({("GET", "/candles"): (200, {"instrument": "EUR_USD", "granularity": "M1", "candles": [candle(1), candle(2), candle(3, complete=False)]})})
    bars = api.candles("EURUSD", pd.Timestamp("2024-06-12 09:00", tz="UTC"))
    assert list(bars.index) == [pd.Timestamp("2024-06-12 09:01", tz="UTC"), pd.Timestamp("2024-06-12 09:02", tz="UTC")]       # the forming candle is left out
    assert bars.iloc[0].to_dict() == {"open": 1.0799, "high": 1.0801, "low": 1.0798, "close": 1.08, "volume": 12.0}
    request = session.calls[0]
    assert request["url"].endswith("/instruments/EUR_USD/candles")
    assert request["params"] == {"price": "B", "granularity": "M1", "from": "2024-06-12T09:00:00Z", "count": 5000, "includeFirst": "false"}
    empty = client({("GET", "/candles"): (200, {"candles": []})})[0].candles("EURUSD", pd.Timestamp("2024-06-12 09:00", tz="UTC"))
    assert len(empty) == 0 and str(empty.index.tz) == "UTC"
    with pytest.raises(OandaError, match="missing its time or bid"):
        client({("GET", "/candles"): (200, {"candles": [{"time": "2024-06-12T09:01:00Z", "complete": True, "mid": {}}]})})[0].candles("EURUSD", pd.Timestamp("2024-06-12", tz="UTC"))


def test_market_order_request_and_outcomes():
    api, session = client()
    filled = api.market_order("EURUSD", -9259, stop=1.0820049, target=1.0760051)
    assert session.calls[0]["method"] == "POST" and session.calls[0]["url"].endswith("/orders")
    assert session.calls[0]["body"] == {"order": {"type": "MARKET", "instrument": "EUR_USD", "units": "-9259", "timeInForce": "FOK", "positionFill": "DEFAULT",
                                                  "stopLossOnFill": {"price": "1.08200", "timeInForce": "GTC"}, "takeProfitOnFill": {"price": "1.07601", "timeInForce": "GTC"}}}
    assert filled == {"status": "filled", "price": 1.08002, "units": 9259.0, "trade_id": "6368", "pl": 0.0, "order_id": "6367"}

    api, session = client()
    api.market_order("USDJPY", 100, stop=156.12345)
    assert session.calls[0]["body"]["order"]["stopLossOnFill"]["price"] == "156.123" and "takeProfitOnFill" not in session.calls[0]["body"]["order"]

    cancelled = {"orderCreateTransaction": {"id": "7"}, "orderCancelTransaction": {"reason": "MARKET_HALTED"}}
    assert client({("POST", "/orders"): (201, cancelled)})[0].market_order("EURUSD", 100) == {"status": "cancelled", "reason": "MARKET_HALTED", "order_id": "7"}
    with pytest.raises(OandaError, match="400: Insufficient margin") as refused:
        client({("POST", "/orders"): (400, {"errorMessage": "Insufficient margin", "orderRejectTransaction": {}})})[0].market_order("EURUSD", 100)
    assert refused.value.status == 400
    with pytest.raises(OandaError, match="neither a fill nor a cancellation"):
        client({("POST", "/orders"): (201, {"orderCreateTransaction": {"id": "7"}})})[0].market_order("EURUSD", 100)
    with pytest.raises(OandaError, match="zero units"):
        client()[0].market_order("EURUSD", 0)
    with pytest.raises(OandaError, match="rejected the token"):
        client({("GET", "/summary"): (401, {"errorMessage": "Insufficient authorization"})})[0].account()
    with pytest.raises(OandaError, match="did not contain NAV"):
        client({("GET", "/summary"): (200, {"account": {}})})[0].account()


def test_closing_a_position_names_both_sides_explicitly():
    done = {"longOrderCreateTransaction": {"id": "9"}, "longOrderFillTransaction": {"units": "-9259", "price": "1.08100", "pl": "9.07"}}
    api, session = client({("PUT", "/close"): (200, done)})
    assert api.close_position("EURUSD", 1) == {"status": "filled", "price": 1.081, "units": -9259.0, "trade_id": None, "pl": 9.07, "order_id": "9"}
    assert session.calls[0]["url"].endswith("/positions/EUR_USD/close") and session.calls[0]["body"] == {"longUnits": "ALL", "shortUnits": "NONE"}
    short = {"shortOrderFillTransaction": {"units": "100", "price": "1.08"}}
    api, session = client({("PUT", "/close"): (200, short)})
    assert api.close_position("EURUSD", -1)["status"] == "filled" and session.calls[0]["body"] == {"longUnits": "NONE", "shortUnits": "ALL"}


# ---- sizing --------------------------------------------------------------

def broker_with(routes=None):
    api, session = client(routes)
    return OandaPracticeBroker(FxCosts(), client=api), session


def test_orders_are_sized_from_the_account_and_priced_from_the_live_quote():
    broker, session = broker_with()
    long = broker.enter("EURUSD", 1, size=0.5, stop_distance=0.0020, target_distance=0.0040)
    body = session.calls[-1]["body"]["order"]
    assert body["units"] == str(int(0.5 * 100000 / 1.08)) == "46296"              # half the account, bought at the ask
    assert body["stopLossOnFill"]["price"] == "1.07800" and body["takeProfitOnFill"]["price"] == "1.08400"
    assert long["status"] == "filled" and long["quote"] == 1.08 and long["requested_units"] == 46296 and long["spread"] == pytest.approx(0.0001)

    broker, session = broker_with()
    broker.enter("EURUSD", -1, size=0.5, stop_distance=0.0020, target_distance=None)
    body = session.calls[-1]["body"]["order"]
    assert body["units"] == str(-int(0.5 * 100000 / 1.0799)) and body["stopLossOnFill"]["price"] == "1.08190" and "takeProfitOnFill" not in body   # sold at the bid

    euro = {"account": {**ACCOUNT["account"], "currency": "EUR"}}
    broker, session = broker_with({("GET", "/summary"): (200, euro)})
    broker.enter("EURUSD", 1, 0.5, 0.002, None)
    assert session.calls[-1]["body"]["order"]["units"] == "50000"                 # an account in the base currency needs no conversion

    posts = lambda s: [c for c in s.calls if c["method"] == "POST"]
    swiss, s1 = broker_with({("GET", "/summary"): (200, {"account": {**ACCOUNT["account"], "currency": "CHF"}})})
    assert "needs an account in EUR or USD" in swiss.enter("EURUSD", 1, 0.5, 0.002, None)["reason"] and posts(s1) == []
    shut, s2 = broker_with({("GET", "/pricing"): (200, {"prices": [{**PRICE["prices"][0], "status": "non-tradeable"}]})})
    assert shut.enter("EURUSD", 1, 0.5, 0.002, None)["status"] == "rejected" and posts(s2) == []
    tiny, s3 = broker_with()
    assert "less than one unit" in tiny.enter("EURUSD", 1, 0.000001, 0.002, None)["reason"] and posts(s3) == []
    assert broker_with()[0].enter("EURUSD", 1, 0.5, 0.0, None)["status"] == "rejected"
    with pytest.raises(OandaError):
        broker_with()[0].submit({})


# ---- reconciliation ------------------------------------------------------

class FakeBroker:
    def __init__(self, units=0.0, fail=None):
        self.units, self.fail, self.calls = units, fail, []

    def recent_bars(self, symbol, after):
        if self.fail == "bars":
            raise OandaError("timeout")
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"], index=pd.DatetimeIndex([], tz="UTC"))

    def position(self, symbol):
        return self.units

    def enter(self, symbol, direction, size, stop_distance, target_distance):
        self.calls.append(("enter", direction, round(size, 4), round(stop_distance, 6), target_distance and round(target_distance, 6)))
        if self.fail == "enter":
            raise OandaError("400: Insufficient margin")
        return {"status": "filled", "price": 1.08002, "units": direction * 46296.0, "requested_units": direction * 46296, "stop": 1.078, "target": 1.084}

    def close(self, symbol, direction):
        self.calls.append(("close", direction))
        return {"status": "filled", "price": 1.081, "units": -direction * 46296.0}


BAR = pd.Timestamp("2024-06-12 09:00", tz="UTC")                      # a 15-minute bar that closes at 09:15 UTC (10:15 London)
JUST_AFTER = pd.Timestamp("2024-06-12 09:15:20", tz="UTC")


def scene(home, monkeypatch, state, units=0.0, fail=None, now=JUST_AFTER, status="active", spec=None, killed=False):
    """Run one reconciliation with the strategy's state forced to ``state``."""
    dbook = DeploymentBook(home / "db.sqlite")
    run = dbook.create_deployment(1, "paper", "oanda_practice", "Chandru", "2024-06-01 00:00:00+00:00", 100000.0)
    if status != "active":
        dbook.update_deployment(run, status=status)
    full = {"bar": BAR, "position": 0, "entry_time": None, "enter_next_open": 0, "exit_next_open": False, "close": 1.08, "atr": 0.001, "bars_held": 0, "size": None, **state}
    monkeypatch.setattr(deploy, "build_dataset", lambda *args: None)
    monkeypatch.setattr(deploy, "run_rules", lambda spec, dataset, state=None: state.update(full))
    bars = pd.DataFrame({"open": 1.08, "high": 1.08, "low": 1.08, "close": 1.08, "volume": 1.0}, index=pd.date_range("2024-06-12 08:00", "2024-06-12 08:59", freq="1min", tz="UTC"))
    broker = FakeBroker(units, fail)
    row = {"id": 1, "symbol": "EURUSD", "timeframe": "15m", "spec": spec or breakout_spec()}
    go = lambda: deploy._mirror_practice(dbook.deployment(run), row, bars, broker, dbook, S, killed, False, now, QUIET)
    return go, broker, dbook, run


def test_a_fresh_entry_signal_is_sent_once(home, monkeypatch):
    go, broker, dbook, run = scene(home, monkeypatch, {"enter_next_open": 1})
    first = go()
    assert broker.calls == [("enter", 1, 1.0, 0.002, 0.004)]                 # 2 ATR stop, 2R target, capped at 1x
    assert first["status"] == "filled" and first["action"] == "enter" and first["fresh"]
    go(), go()                                                                # stepping again on the same bar sends nothing more
    assert len(broker.calls) == 1 and len(dbook.orders(run)) == 1
    order = dbook.orders(run)[0]
    assert (order["action"], order["direction"], order["status"], order["bar_ts"]) == ("enter", 1, "filled", str(BAR))
    assert json.loads(order["detail"])["reference_close"] == 1.08 and order["stop"] == 1.078


@pytest.mark.parametrize("change, reason", [
    ({"now": pd.Timestamp("2024-06-12 09:40", tz="UTC")}, "signal is 25 minutes old"),
    ({"killed": True}, "kill switch on"),
    ({"status": "paused"}, "deployment paused"),
    ({"spec": breakout_spec(risk={"stop": {"type": "atr", "value": 0.2}, "time_exit": "16:00", "max_leverage": 5.0})}, "exceeds the 1x limit"),
])
def test_entries_that_must_not_be_sent_are_recorded_not_sent(home, monkeypatch, change, reason):
    go, broker, dbook, run = scene(home, monkeypatch, {"enter_next_open": -1}, **change)
    result = go()
    assert broker.calls == [] and reason in result["status"] and result["status"].startswith("not sent")
    assert reason in dbook.orders(run)[0]["status"]
    go()
    assert len(dbook.orders(run)) == 1                                        # and it is not reconsidered for that bar


def test_the_account_is_closed_when_the_strategy_is_flat_or_about_to_exit(home, monkeypatch):
    go, broker, dbook, run = scene(home, monkeypatch, {"position": 0}, units=46296.0)
    assert go()["action"] == "exit" and broker.calls == [("close", 1)]

    held = {"position": -1, "entry_time": pd.Timestamp("2024-06-12 08:15", tz="UTC"), "size": 1.0}
    for extra, why in (({"exit_next_open": True}, "signal"), ({"bars_held": 99}, "bar limit")):
        other = home / why.replace(" ", "")
        other.mkdir()
        spec = breakout_spec(risk={"stop": {"type": "atr", "value": 2.0}, "max_bars": 8})
        go, broker, _, _ = scene(other, monkeypatch, {**held, **extra}, units=-46296.0, spec=spec)
        assert go()["action"] == "exit" and broker.calls == [("close", -1)], why

    late = home / "late"
    late.mkdir()                                                              # 15:45 London bar: the next one opens at the 16:00 time exit
    go, broker, _, _ = scene(late, monkeypatch, {**held, "bar": pd.Timestamp("2024-06-12 14:45", tz="UTC")}, units=-46296.0, now=pd.Timestamp("2024-06-12 15:00:10", tz="UTC"))
    assert broker.calls == [] and go()["action"] == "exit" and broker.calls == [("close", -1)]

    paused = home / "paused"
    paused.mkdir()
    go, broker, _, _ = scene(paused, monkeypatch, {"position": 0}, units=46296.0, status="paused")
    go()
    assert broker.calls == [("close", 1)]                                     # closing reduces risk, so a pause does not stop it
    killed = home / "killed"
    killed.mkdir()
    go, broker, dbook, run = scene(killed, monkeypatch, {"position": 0}, units=46296.0, killed=True)
    go()
    assert broker.calls == [] and any("kill switch on" in a["message"] for a in dbook.alerts(run))


def test_matching_positions_need_no_order_and_a_missing_one_is_not_chased(home, monkeypatch):
    held = {"position": 1, "entry_time": pd.Timestamp("2024-06-12 08:15", tz="UTC"), "size": 1.0}
    go, broker, dbook, run = scene(home, monkeypatch, held, units=46296.0)
    assert go()["action"] is None and broker.calls == [] and dbook.orders(run) == []

    other = home / "flat"
    other.mkdir()
    go, broker, dbook, run = scene(other, monkeypatch, held, units=0.0)        # stopped out at the broker, or the entry was never sent
    result = go()
    assert broker.calls == [] and "practice account does not" in result["status"] and dbook.alerts(run)[0]["severity"] == "info"


def test_broker_trouble_is_reported_and_never_retried_blindly(home, monkeypatch):
    go, broker, dbook, run = scene(home, monkeypatch, {"enter_next_open": 1}, fail="enter")
    result = go()
    assert result["status"] == "error" and "Insufficient margin" in dbook.orders(run)[0]["status"]
    assert any(a["severity"] == "critical" and "practice order failed" in a["message"] for a in dbook.alerts(run))
    go()
    assert len(broker.calls) == 1                                             # one attempt for that bar

    other = home / "down"
    other.mkdir()
    go, broker, dbook, run = scene(other, monkeypatch, {"enter_next_open": 1}, fail="bars")
    assert "broker unreachable" in go()["status"] and broker.calls == [] and dbook.alerts(run)[0]["severity"] == "critical"

    stale = home / "stale"
    stale.mkdir()
    go, broker, dbook, run = scene(stale, monkeypatch, {"enter_next_open": 1}, now=pd.Timestamp("2024-07-01", tz="UTC"))
    assert go()["status"].startswith("stale data") and broker.calls == []


# ---- in the pipeline -----------------------------------------------------

def test_practice_deployments_start_only_when_connected_and_supported(home, monkeypatch):
    bars = make_bars(0.04)
    store, catalog, book = make_desk(home, bars)
    dbook = DeploymentBook(home / "db.sqlite")
    deploy.check_pipeline(1, store, catalog, book, dbook, S, log=QUIET)
    monkeypatch.delenv("OANDA_API_TOKEN", raising=False)
    monkeypatch.delenv("OANDA_ACCOUNT_ID", raising=False)
    with pytest.raises(DeploymentBlocked, match="could not connect to the practice account"):
        deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S, broker="oanda_practice")
    with pytest.raises(DeploymentBlocked, match="not a paper broker"):
        deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S, broker="some_live_broker")

    api, session = client({("GET", "/candles"): (200, {"candles": []})})
    monkeypatch.setitem(deploy.BROKERS, "oanda_practice", type("Connected", (OandaPracticeBroker,), {"__init__": lambda self, costs, client=None: OandaPracticeBroker.__init__(self, costs, client=api)}))
    with pytest.raises(DeploymentBlocked, match="cannot replay history"):
        deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S, broker="oanda_practice", from_day="2022-03-01")
    run = deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S, broker="oanda_practice")
    assert dbook.deployment(run)["broker"] == "oanda_practice" and "value 100,000.00 USD" in dbook.alerts(run)[0]["message"]

    result = deploy.step(run, store, catalog, book, dbook, S, log=QUIET, now=bars.index[-1] + pd.Timedelta(minutes=2))
    assert result["filled"] == 0 and result["order"]["broker_position"] == 0.0
    assert not any(c["method"] in ("POST", "PUT") for c in session.calls)      # nothing to do, so nothing was sent
    report = review_deployment(run, store, catalog, book, dbook, S, now=datetime(2022, 7, 1, tzinfo=timezone.utc), log=QUIET)
    assert report["execution"]["broker"] == {"name": "oanda_practice", "orders": 0, "filled": 0, "not_sent": 0, "failed": 0, "entry_slippage_bps_vs_signal_close": None}
    with pytest.raises(DeploymentBlocked):
        deploy.go_live(1, "Chandru", "oanda_practice", store, catalog, book, dbook, S)      # a practice account is not a live broker


def test_trailing_stop_strategies_are_refused_on_the_practice_account(home, monkeypatch):
    store, catalog, book = make_desk(home, make_bars(0.04))
    dbook = DeploymentBook(home / "db.sqlite")
    monkeypatch.setattr(deploy, "_require", lambda *args: None)
    from autotrader.review import ReviewReport
    trailing = book.save(breakout_spec(name="Trailing", risk={"stop": {"type": "atr", "value": 2.0}, "trail_atr": 2.0, "time_exit": "16:00"}), "x" * 12, "backtest_ready", ReviewReport(), [])
    with pytest.raises(DeploymentBlocked, match="trailing stop"):
        deploy.start_paper(trailing, "Chandru", store, catalog, book, dbook, S, broker="oanda_practice")


def test_monitoring_reports_practice_fills_and_failures(home, monkeypatch):
    go, broker, dbook, run = scene(home, monkeypatch, {"enter_next_open": 1})
    go()
    failed = dbook.claim_order(run, "2024-06-12 10:00:00+00:00", "enter", -1)
    dbook.finish_order(failed, "error: 400: Insufficient margin", {"reason": "400: Insufficient margin"})
    monkeypatch.undo()
    monkeypatch.setenv("AUTOTRADER_HOME", str(home / "home"))
    store, catalog, book = make_desk(home, make_bars(0.0))
    report = review_deployment(run, store, catalog, book, dbook, S, now=datetime(2022, 7, 1, tzinfo=timezone.utc), log=QUIET)
    broker_block = report["execution"]["broker"]
    assert (broker_block["orders"], broker_block["filled"], broker_block["failed"]) == (2, 1, 1)
    assert broker_block["entry_slippage_bps_vs_signal_close"] == pytest.approx((1.08002 - 1.08) / 1.08 * 1e4, abs=0.01)
    assert any("practice orders were rejected" in a["message"] for a in report["alerts"])


# ---- command line --------------------------------------------------------

def test_cli_connection_check_only_reads(capsys, monkeypatch):
    monkeypatch.delenv("OANDA_API_TOKEN", raising=False)
    monkeypatch.delenv("OANDA_ACCOUNT_ID", raising=False)
    assert main(["deploy", "broker"]) == 1 and "OANDA_API_TOKEN and OANDA_ACCOUNT_ID" in capsys.readouterr().err

    session = FakeSession()
    monkeypatch.setattr(oanda, "OandaPractice", lambda: OandaPractice(token="practice-token", account_id="101-001-1234567-001", session=session))
    assert main(["deploy", "broker"]) == 0
    out = capsys.readouterr().out
    assert "places no orders" in out and "value 100,000.00 USD" in out and "bid 1.0799, ask 1.08" in out and "tradeable" in out and "+0 units" in out
    assert {call["method"] for call in session.calls} == {"GET"}
    assert not kill_switch_path().exists()
