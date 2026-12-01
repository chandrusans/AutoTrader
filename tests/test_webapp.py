"""The local dashboard: what it will run, who it answers, and hand orders on the practice account. No network."""

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from autotrader import webapp
from autotrader.cli import build_parser
from autotrader.config import home, kill_switch_path
from autotrader.webapp import ActionError, Jobs, build_command, practice_close, practice_order, practice_view
from tests.test_oanda import client as practice_client

LONG = {"positions": [{"instrument": "EUR_USD", "long": {"units": "1000"}, "short": {"units": "0"}}]}
CLOSED = {"longOrderCreateTransaction": {"id": "9"}, "longOrderFillTransaction": {"units": "-1000", "price": "1.08100", "pl": "1.00"}}
ORDER = {"symbol": "EURUSD", "side": "buy", "units": 1000, "stop_pips": 20, "confirm": True}


# ---- the fixed list of actions -------------------------------------------------

def test_every_action_builds_a_command_the_cli_accepts():
    parser = build_parser()
    requests = [
        ("kill_switch", {"state": "on"}), ("data_update", {}), ("data_ingest", {"symbol": "gbpusd"}),
        ("etf_research", {"iterations": 2, "proposer": "claude"}), ("etf_approve", {"id": 37, "by": "Chandra", "note": "looks fine"}),
        ("etf_deploy", {"id": 37}), ("etf_step", {"id": 1}), ("etf_resume", {"id": 1, "by": "Chandra"}), ("etf_stop", {"id": 1, "reason": "done testing"}),
        ("etf_monitor", {}), ("fx_study", {"symbol": "EURUSD", "timeframe": "1h", "question": "Do moves persist?"}),
        ("fx_develop", {"symbol": "EURUSD", "hypothesis": "Breakouts continue", "family": "breakout", "agents": "claude"}),
        ("fx_backtest", {"ids": [75, 76], "vary": True, "spread_bps": 1.5, "symbol": "EURUSD"}), ("fx_improve", {"id": 75, "iterations": 1}),
        ("fx_check", {"id": 75}), ("fx_paper", {"id": 75, "by": "Chandra", "broker": "oanda_practice"}), ("fx_step", {}), ("fx_monitor", {}),
        ("fx_pause", {"id": 1, "by": "Chandra", "reason": "holiday"}), ("fx_resume", {"id": 1, "by": "Chandra"}), ("fx_stop", {"id": 1, "by": "Chandra"}),
        ("fx_approve", {"id": 75, "by": "Chandra"}), ("broker_check", {"symbol": "EURUSD"}),
    ]
    for action, params in requests:
        label, argv = build_command(action, params)
        assert label and parser.parse_args(argv).func                      # argparse exits if the dashboard built something the CLI rejects
    assert build_command("fx_backtest", {"ids": [75], "vary": True})[1][-1] == "--vary"
    assert build_command("etf_approve", {"id": 37, "by": "  Chandra  "})[1] == ["approve", "37", "--by", "Chandra"]


def test_nothing_outside_the_list_can_be_run_and_text_cannot_become_an_option():
    assert not any("live" in argv for _, argv in [build_command("fx_approve", {"id": 1, "by": "x"})])
    for action, params in [("deploy_live", {"id": 1, "by": "x"}), ("fx_live", {"id": 1}), ("shell", {"cmd": "ls"}), ("", {}),
                           ("etf_approve", {"id": 37, "by": "--note"}), ("etf_approve", {"id": 37, "by": ""}), ("etf_approve", {"id": "37; rm", "by": "x"}),
                           ("etf_step", {"id": True}), ("etf_step", {}), ("kill_switch", {"state": "maybe"}), ("fx_backtest", {"ids": []}),
                           ("fx_backtest", {"ids": ["--vary"]}), ("fx_develop", {"symbol": "EURUSD", "hypothesis": "x" * 601}),
                           ("data_ingest", {"symbol": "../etc"}), ("fx_paper", {"id": 1, "by": "x", "broker": "live"}),
                           ("fx_improve", {"id": 1, "spread_bps": float("nan")})]:
        with pytest.raises(ActionError):
            build_command(action, params)


# ---- running commands ------------------------------------------------------------

def wait_for(jobs, job_id, seconds=30):
    deadline = time.time() + seconds
    while time.time() < deadline:
        job = jobs.get(job_id)
        if job["status"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("the job did not finish")


def test_jobs_keep_output_and_do_not_run_the_same_command_twice_at_once():
    release, runs = threading.Event(), []

    def runner(argv, emit):
        runs.append(argv)
        emit("line one\n")
        release.wait(5)
        emit("line two\n")
        return 0 if argv[0] == "monitor" else 3

    jobs = Jobs(runner)
    first = jobs.start("Check", ["monitor"])
    assert jobs.start("Check", ["monitor"])["id"] == first["id"]           # a double click
    other = jobs.start("Other", ["nope"])
    release.set()
    done, failed = wait_for(jobs, first["id"]), wait_for(jobs, other["id"])
    assert (done["status"], done["returncode"], done["output"]) == ("done", 0, "line one\nline two\n") and done["command"] == "autotrader monitor"
    assert (failed["status"], failed["returncode"]) == ("failed", 3) and sorted(runs) == [["monitor"], ["nope"]]
    assert [j["id"] for j in jobs.recent()] == [other["id"], first["id"]] and "output" not in jobs.recent()[0]
    broken = Jobs(lambda argv, emit: 1 / 0)
    assert "could not run the command" in wait_for(broken, broken.start("x", ["x"])["id"])["output"]


def test_an_action_really_runs_the_command_line_tool():
    jobs = Jobs()                                                           # the real runner: a separate process, as the dashboard uses
    job = wait_for(jobs, jobs.start(*build_command("kill_switch", {"state": "on"}))["id"])
    assert job["status"] == "done" and "Kill switch ON" in job["output"] and kill_switch_path().exists()
    assert wait_for(jobs, jobs.start(*build_command("kill_switch", {"state": "off"}))["id"])["status"] == "done" and not kill_switch_path().exists()
    assert wait_for(jobs, jobs.start(*build_command("etf_step", {"id": 999}))["id"])["status"] == "failed"      # the CLI's own refusal is shown


# ---- the web server ----------------------------------------------------------------

@pytest.fixture
def served():
    calls = []
    api, session = practice_client()
    server = webapp.create_server(0, Jobs(lambda argv, emit: (calls.append(argv), emit("ok\n"), 0)[2]), practice_client=api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, calls, session
    server.shutdown()
    server.server_close()


def call(server, path, body=None, token=True, headers=None):
    request = urllib.request.Request(f"http://127.0.0.1:{server.app.port}{path}", data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **({"X-AutoTrader-Token": server.app.token} if token else {}), **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read().decode(), response.headers
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode(), error.headers


def test_the_server_listens_on_this_computer_only_and_serves_the_page(served):
    server, _, _ = served
    assert server.server_address[0] == "127.0.0.1"
    status, page, headers = call(server, "/", token=False)
    assert status == 200 and server.app.token in page and "__TOKEN__" not in page and "__NONCE__" not in page
    assert f"'nonce-{server.app.nonce}'" in headers["Content-Security-Policy"] and headers["X-Frame-Options"] == "DENY"
    assert "onclick=" not in page and "http://" not in page.replace("http://www.w3.org/2000/svg", "") and "https://" not in page     # nothing loaded from elsewhere


def test_requests_without_the_token_or_from_elsewhere_are_refused(served):
    server, calls, _ = served
    assert call(server, "/api/state", token=False)[0] == 403
    assert call(server, "/api/state", token=False, headers={"X-AutoTrader-Token": "guess"})[0] == 403
    assert call(server, "/api/action", {"action": "kill_switch", "params": {"state": "on"}}, token=False)[0] == 403
    assert call(server, "/api/state", headers={"Host": "evil.example"})[0] == 403                    # another name pointed at this machine
    assert call(server, "/", token=False, headers={"Host": "evil.example"})[0] == 403
    assert call(server, "/api/action", {"action": "kill_switch", "params": {"state": "on"}}, headers={"Origin": "https://evil.example"})[0] == 403
    assert calls == [] and not kill_switch_path().exists()


def test_state_actions_and_reports_over_http(served):
    server, calls, _ = served
    status, body, _ = call(server, "/api/state")
    state = json.loads(body)
    assert status == 200 and state["safety"] == {"kill_switch": False, "anthropic_key": False, "oanda_keys": False, "live_broker": False}
    assert state["etf"] == {"leaderboard": [], "deployments": []} and state["fx"]["strategies"] == [] and state["jobs"] == []

    status, body, _ = call(server, "/api/action", {"action": "etf_approve", "params": {"id": 37, "by": "Chandra"}})
    job_id = json.loads(body)["job"]
    assert status == 200 and wait_for(server.app.jobs, job_id)["status"] == "done" and calls == [["approve", "37", "--by", "Chandra"]]
    assert json.loads(call(server, f"/api/job?id={job_id}")[1])["output"] == "ok\n" and call(server, "/api/job?id=999")[0] == 404
    assert json.loads(call(server, "/api/state")[1])["jobs"][0]["label"] == "Approve ETF strategy 37 for paper trading"

    for bad in [{"action": "deploy_live", "params": {}}, {"action": "etf_step"}, {"params": {}}, ["kill_switch"]]:
        status, body, _ = call(server, "/api/action", bad)
        assert status == 400 and json.loads(body)["error"]
    assert call(server, "/api/other")[0] == 404 and len(calls) == 1

    (home() / "reports").mkdir()
    (home() / "reports" / "run-0001.md").write_text("# A report\n")
    (home() / "secret.md").write_text("not a report")
    assert json.loads(call(server, "/api/state")[1])["reports"][0]["name"] == "run-0001.md"
    assert json.loads(call(server, "/api/report?name=run-0001.md")[1])["text"] == "# A report\n"
    for name in ["../secret.md", "..%2Fsecret.md", "missing.md", "run-0001.txt", ""]:
        assert call(server, f"/api/report?name={name}")[0] == 400


def test_numbers_a_browser_cannot_read_become_null():
    assert webapp._finite({"a": float("inf"), "b": [float("nan"), 1.5, "x"], "c": {"d": -float("inf")}}) == {"a": None, "b": [None, 1.5, "x"], "c": {"d": None}}


# ---- hand orders on the practice account ---------------------------------------------

def test_practice_view_reads_only_and_hides_the_account_number():
    api, session = practice_client()
    view = practice_view(["EURUSD"], api)
    assert view["account"]["id"] == "…001" and view["account"]["nav"] == 100000.0 and "1234567" not in json.dumps(view)
    assert view["pairs"][0]["bid"] == 1.0799 and view["pairs"][0]["position"] == 0.0 and round(view["pairs"][0]["spread_bps"], 2) == 0.93
    assert {c["method"] for c in session.calls} == {"GET"}


def test_a_hand_order_goes_to_the_practice_account_with_a_stop_and_is_logged():
    api, session = practice_client()
    result = practice_order({**ORDER, "target_pips": 40}, api)
    order = session.calls[-1]["body"]["order"]
    assert session.calls[-1]["url"].startswith("https://api-fxpractice.oanda.com/") and session.calls[-1]["method"] == "POST"
    assert (order["units"], order["stopLossOnFill"]["price"], order["takeProfitOnFill"]["price"]) == ("1000", "1.07800", "1.08400")      # from the 1.08000 ask
    assert result["status"] == "filled" and result["price"] == 1.08002 and (result["stop"], result["target"]) == (1.078, 1.084)
    sell = practice_order({**ORDER, "side": "sell", "units": 500}, api)
    assert session.calls[-1]["body"]["order"]["units"] == "-500" and session.calls[-1]["body"]["order"]["stopLossOnFill"]["price"] == "1.08190"      # above the 1.07990 bid
    assert "takeProfitOnFill" not in session.calls[-1]["body"]["order"] and sell["target"] is None
    logged = webapp.manual_orders()
    assert [row["side"] for row in logged] == ["sell", "buy"] and logged[1]["units"] == 1000 and logged[0]["status"] == "filled"


def test_hand_orders_are_refused_before_anything_is_sent():
    api, session = practice_client()
    posts = lambda: [c for c in session.calls if c["method"] == "POST"]
    for params, reason in [({**ORDER, "confirm": False}, "not confirmed"), ({k: v for k, v in ORDER.items() if k != "stop_pips"}, "stop_pips"),
                           ({**ORDER, "stop_pips": 0}, "stop_pips"), ({**ORDER, "units": 0}, "units"), ({**ORDER, "units": 1.5e9}, "units"),
                           ({**ORDER, "side": "hold"}, "side"), ({**ORDER, "symbol": "EUR"}, "six letters"),
                           ({**ORDER, "units": 100_000}, "above the desk's limit")]:
        with pytest.raises(ActionError, match=reason):
            practice_order(params, api)
    yen, yen_session = practice_client({("GET", "/pricing"): (200, {"prices": [{"instrument": "GBP_JPY", "status": "tradeable", "bids": [{"price": "190.100"}], "asks": [{"price": "190.120"}]}]})})
    with pytest.raises(ActionError, match="needs an account in GBP or JPY"):          # a dollar account cannot size a pair with no dollars in it
        practice_order({**ORDER, "symbol": "GBPJPY"}, yen)
    assert [c for c in yen_session.calls if c["method"] == "POST"] == []
    kill_switch_path().write_text("blocked")
    with pytest.raises(ActionError, match="kill switch is on"):
        practice_order(ORDER, api)
    kill_switch_path().unlink()
    closed_market, shut = practice_client({("GET", "/pricing"): (200, {"prices": [{"instrument": "EUR_USD", "status": "non-tradeable", "bids": [{"price": "1.0799"}], "asks": [{"price": "1.0800"}]}]})})
    with pytest.raises(ActionError, match="not tradeable"):
        practice_order(ORDER, closed_market)
    assert posts() == [] and [c for c in shut.calls if c["method"] == "POST"] == [] and webapp.manual_orders() == []


def test_closing_a_position_by_hand(served):
    api, session = practice_client({("GET", "/openPositions"): (200, LONG), ("PUT", "/positions/EUR_USD/close"): (200, CLOSED)})
    with pytest.raises(ActionError, match="not confirmed"):
        practice_close({"symbol": "EURUSD"}, api)
    kill_switch_path().write_text("blocked")                                # closing only reduces risk, so the kill switch does not stop it
    result = practice_close({"symbol": "EURUSD", "confirm": True}, api)
    assert session.calls[-1]["body"] == {"longUnits": "ALL", "shortUnits": "NONE"} and (result["status"], result["pl"], result["units"]) == ("filled", 1.0, 1000.0)
    flat, quiet = practice_client()
    with pytest.raises(ActionError, match="no open EURUSD position"):
        practice_close({"symbol": "EURUSD", "confirm": True}, flat)
    assert [c["method"] for c in quiet.calls] == ["GET"]
    kill_switch_path().unlink()

    server, calls, http_session = served                                    # and through the page's own route, with the stand-in account
    status, body, _ = call(server, "/api/action", {"action": "practice_order", "params": ORDER})
    assert status == 200 and json.loads(body)["result"]["status"] == "filled" and http_session.calls[-1]["body"]["order"]["units"] == "1000" and calls == []
    status, body, _ = call(server, "/api/action", {"action": "practice_order", "params": {**ORDER, "confirm": False}})
    assert status == 400 and "not confirmed" in json.loads(body)["error"]
    assert json.loads(call(server, "/api/practice?symbols=EURUSD")[1])["account"]["id"] == "…001"


def test_no_real_money_control_exists_anywhere():
    page = webapp.PAGE.read_text()
    assert "fx_live" not in page and "deploy_live" not in page and '"live"' not in page
    assert "api-fxtrade" not in page + (webapp.PAGE.parent / "webapp.py").read_text() + (webapp.PAGE.parent / "oanda.py").read_text()
    assert webapp.snapshot()["safety"]["live_broker"] is False
