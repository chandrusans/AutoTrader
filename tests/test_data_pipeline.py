"""Market data pipeline: sources, cleaning, validation, storage, research dataset, studies."""

import json
import lzma
import struct
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autotrader import agents as roles
from autotrader.calendars import DailyCalendar, FxCalendar
from autotrader.clean import clean_bars, find_spikes
from autotrader.cli import main
from autotrader.data import MarketData
from autotrader.dataset import build_dataset, resample
from autotrader.llm import StructuredLLM
from autotrader.pipeline import ingest, load_validated, update_all
from autotrader.quality import QualityReport, summarize_reports, validate_bars, validate_market_data
from autotrader.sources import CsvSource, DukascopySource, SourceError, SyntheticFxSource
from autotrader.store import BarStore, Catalog
from autotrader.studies import STUDIES, breakout_events, breakout_study, difference_test, mean_test, run_studies
from autotrader.study_desk import render_study_report, run_study, save_study_report
from tests.test_research import FakeStream

FX = FxCalendar()
START, END = date(2021, 1, 4), date(2022, 12, 30)
QUESTION = "Analyze EURUSD historical data and identify whether London-session breakouts behave differently during high-volatility and low-volatility periods."


@pytest.fixture(scope="module")
def noise_bars():
    return clean_bars(SyntheticFxSource(seed=5).fetch("EURUSD", START, END), "1m", FX)[0]


@pytest.fixture(scope="module")
def edge_bars():
    return clean_bars(SyntheticFxSource(seed=5, breakout_edge=0.04).fetch("EURUSD", START, END), "1m", FX)[0]


@pytest.fixture
def stores(tmp_path):
    store, catalog = BarStore(tmp_path / "store"), Catalog(tmp_path / "catalog.db")
    yield store, catalog
    catalog.close()


def minute_bars(closes, start="2024-06-12 09:00", volume=10.0) -> pd.DataFrame:
    index = pd.date_range(start, periods=len(closes), freq="1min", tz="UTC", name="ts")
    closes = np.asarray(closes, dtype=float)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    return pd.DataFrame({"open": opens, "high": np.maximum(opens, closes), "low": np.minimum(opens, closes), "close": closes, "volume": volume}, index=index)


# ---- sources ------------------------------------------------------------

def dukascopy_file(rows) -> bytes:
    """Rows of (seconds, open, close, low, high, volume), as the feed encodes them."""
    return lzma.compress(b"".join(struct.pack(">IIIIIf", *row) for row in rows))


def test_dukascopy_file_is_decoded_correctly(tmp_path):
    calls = []

    def fetcher(url):
        calls.append(url)
        return dukascopy_file([(0, 107398, 107386, 107380, 107399, 277.5), (60, 107386, 107377, 107376, 107387, 284.25)])

    source = DukascopySource(tmp_path, fetcher=fetcher)
    bars = source.fetch("eurusd", date(2024, 6, 12), date(2024, 6, 12))
    assert calls == ["https://datafeed.dukascopy.com/datafeed/EURUSD/2024/05/12/BID_candles_min_1.bi5"]   # months are 0-based
    assert list(bars.index) == [pd.Timestamp("2024-06-12 00:00", tz="UTC"), pd.Timestamp("2024-06-12 00:01", tz="UTC")]
    first = bars.iloc[0]
    assert (first["open"], first["close"], first["low"], first["high"]) == pytest.approx((1.07398, 1.07386, 1.07380, 1.07399))
    assert first["volume"] == pytest.approx(277.5)

    source.fetch("EURUSD", date(2024, 6, 12), date(2024, 6, 12))
    assert len(calls) == 1 and source.downloaded == 1                      # second read came from the raw cache


def test_dukascopy_scales_yen_pairs_and_skips_saturdays(tmp_path):
    calls = []
    source = DukascopySource(tmp_path, fetcher=lambda url: calls.append(url) or dukascopy_file([(0, 157111, 157124, 157101, 157129, 1.0)]))
    bars = source.fetch("USDJPY", date(2024, 6, 14), date(2024, 6, 16))    # Friday to Sunday
    assert bars["open"].iloc[0] == pytest.approx(157.111)
    assert len(calls) == 2 and not any("/05/15/" in url for url in calls)


def test_dukascopy_failures_are_resumable(tmp_path):
    def flaky(url):
        if "/05/12/" in url:
            raise ConnectionError("reset by peer")
        return dukascopy_file([(0, 107398, 107386, 107380, 107399, 1.0)])

    source = DukascopySource(tmp_path, fetcher=flaky, retries=1, passes=2)
    with pytest.raises(SourceError, match="run the same command again to resume"):
        source.fetch("EURUSD", date(2024, 6, 10), date(2024, 6, 13))
    assert source.downloaded == 3                                          # the other days were kept
    healthy = DukascopySource(tmp_path, fetcher=lambda url: dukascopy_file([(0, 107398, 107386, 107380, 107399, 1.0)]))
    assert len(healthy.fetch("EURUSD", date(2024, 6, 10), date(2024, 6, 13))) == 4 and healthy.downloaded == 1


def test_dukascopy_rejects_a_corrupt_file(tmp_path):
    with pytest.raises(SourceError, match="corrupt"):
        DukascopySource(tmp_path, fetcher=lambda url: b"not lzma").fetch("EURUSD", date(2024, 6, 12), date(2024, 6, 12))
    assert len(DukascopySource(tmp_path / "empty", fetcher=lambda url: b"").fetch("EURUSD", date(2024, 6, 12), date(2024, 6, 12))) == 0


def test_csv_source_reads_and_validates_columns(tmp_path):
    (tmp_path / "EURUSD.csv").write_text("Time,Open,High,Low,Close\n2024-06-12 09:00,1.1,1.2,1.0,1.15\n2024-06-12 09:01,1.15,1.16,1.14,1.15\n")
    bars = CsvSource(tmp_path).fetch("EURUSD", date(2024, 6, 1), date(2024, 6, 30))
    assert len(bars) == 2 and bars.index.tz is not None and bars["volume"].sum() == 0
    (tmp_path / "BAD.csv").write_text("time,open,close\n2024-06-12,1,1\n")
    with pytest.raises(SourceError, match="high"):
        CsvSource(tmp_path).fetch("BAD", date(2024, 1, 1), date(2024, 12, 31))
    with pytest.raises(SourceError, match="no CSV"):
        CsvSource(tmp_path).fetch("GBPUSD", date(2024, 1, 1), date(2024, 12, 31))


# ---- calendar -----------------------------------------------------------

@pytest.mark.parametrize("stamp, is_open", [
    ("2024-01-12 21:59", True),      # Friday 16:59 New York, winter
    ("2024-01-12 22:00", False),     # Friday 17:00 New York: closed for the weekend
    ("2024-01-14 21:59", False),     # Sunday 16:59 New York
    ("2024-01-14 22:00", True),      # Sunday 17:00 New York: open
    ("2024-07-12 20:59", True),      # summer: New York is an hour closer to UTC
    ("2024-07-12 21:00", False),
    ("2024-07-13 12:00", False),     # Saturday
    ("2024-07-17 03:00", True),      # midweek night
])
def test_fx_week_follows_new_york_time(stamp, is_open):
    assert bool(FX.is_open(pd.DatetimeIndex([pd.Timestamp(stamp, tz="UTC")]))[0]) is is_open


# ---- cleaning -----------------------------------------------------------

def test_cleaning_fixes_and_counts_every_planted_defect():
    raw = SyntheticFxSource(seed=5, defects=True).fetch("EURUSD", date(2023, 1, 2), date(2023, 3, 31))
    bars, log = clean_bars(raw, "1m", FX)
    assert (log.duplicates, log.impossible_prices, log.bad_ticks_removed) == (25, 3, 6)
    assert log.repaired_ohlc >= 8 and log.outside_market_hours > 0 and 40 <= log.short_gaps_filled <= 60
    assert bars.index.is_monotonic_increasing and bars.index.is_unique and FX.is_open(bars.index).all()
    assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all() and (bars["low"] <= bars[["open", "close"]].min(axis=1)).all()
    assert (bars[["open", "high", "low", "close"]] > 0).all().all()
    filled = bars[bars["filled"]]
    assert len(filled) == log.short_gaps_filled and (filled["volume"] == 0).all() and (filled["high"] == filled["low"]).all()
    missing = FX.expected(bars.index[0], bars.index[-1], "1m").difference(bars.index)
    assert len(missing) == 180                                             # the three-hour hole is left open, not invented


def test_cleaning_leaves_good_data_alone_and_is_idempotent(noise_bars):
    again, log = clean_bars(noise_bars, "1m", FX)
    assert log.changes() == {} and log.rows_out == len(noise_bars)
    pd.testing.assert_frame_equal(again[["open", "high", "low", "close", "volume"]], noise_bars[["open", "high", "low", "close", "volume"]])


def test_a_shock_that_holds_is_news_not_a_bad_tick():
    rng = np.random.default_rng(0)
    quiet = 1.10 * np.exp(np.cumsum(rng.normal(0, 0.0001, 600)))
    spike = quiet.copy()
    spike[300] *= 1.02                                                     # jumps and comes straight back
    shock = quiet.copy()
    shock[300:] *= 1.02                                                    # jumps and stays
    assert list(find_spikes(pd.Series(spike))) == [300]
    thin, heavy = pd.Series(50.0, index=range(600)), pd.Series(50.0, index=range(600))
    thin[300], heavy[300] = 2.0, 400.0
    assert list(find_spikes(pd.Series(spike), thin)) == [300]              # a spike on almost no volume is a bad tick
    assert len(find_spikes(pd.Series(spike), heavy)) == 0                  # the same spike on heavy volume is a news release
    assert len(find_spikes(pd.Series(shock))) == 0
    assert len(find_spikes(pd.Series(quiet))) == 0


def test_timestamps_are_normalised_to_the_grid():
    raw = minute_bars([1.1, 1.2, 1.3])
    raw.index = raw.index + pd.Timedelta(seconds=17)
    raw.index = raw.index.tz_convert("Asia/Tokyo")
    bars, _ = clean_bars(raw, "1m", FX)
    assert str(bars.index.tz) == "UTC" and list(bars.index.second) == [0, 0, 0]


# ---- validation ---------------------------------------------------------

def test_clean_data_passes_every_check(noise_bars):
    report = validate_bars(noise_bars, "1m", FX, "EURUSD")
    assert report.verdict == "pass" and [c.name for c in report.checks] == ["price_integrity", "timestamps", "coverage", "gaps", "outliers", "activity"]
    assert QualityReport.from_dict(json.loads(json.dumps(report.to_dict()))).verdict == "pass"


def test_validation_catches_what_cleaning_would_have_fixed(noise_bars):
    sample = noise_bars.iloc[:50_000]
    broken = sample.copy()
    broken.iloc[100, broken.columns.get_loc("high")] = broken.iloc[100]["low"] * 0.99
    assert {c.name: c.status for c in validate_bars(broken, "1m", FX, "X").checks}["price_integrity"] == "fail"

    spiked = sample.copy()
    spiked.iloc[[200, 900, 1500, 4000], spiked.columns.get_loc("close")] *= 1.05
    spiked.iloc[[200, 900, 1500, 4000], spiked.columns.get_loc("volume")] = 1.0
    assert {c.name: c.status for c in validate_bars(spiked, "1m", FX, "X").checks}["outliers"] == "fail"

    holed = sample.drop(sample.index[1000:1400])                           # 0.8% missing in one block
    statuses = {c.name: c.status for c in validate_bars(holed, "1m", FX, "X").checks}
    assert statuses["gaps"] == "warn" and statuses["coverage"] == "warn"
    assert validate_bars(sample.iloc[::3], "1m", FX, "X").verdict == "fail"          # two thirds missing
    assert validate_bars(sample.iloc[:1], "1m", FX, "X").verdict == "fail"


def test_daily_universe_is_checked_symbol_by_symbol(data):
    reports = validate_market_data(data)
    assert set(reports) == set(data.symbols) and summarize_reports(reports)[0] == "pass"

    close = data.close.copy()
    close.iloc[500:1500, 2] = np.nan                                       # one symbol loses four years
    damaged = MarketData(data.open, data.high, data.low, close, data.volume)
    verdict, lines = summarize_reports(validate_market_data(damaged))
    assert verdict == "fail" and all(line.startswith(data.symbols[2]) for line in lines)


def test_holidays_are_not_counted_as_gaps_in_a_daily_universe(data):
    holiday = data.dates[400]
    frames = {f: getattr(data, f).drop(index=holiday) for f in ("open", "high", "low", "close", "volume")}
    report = validate_market_data(MarketData(**frames))[data.symbols[0]]
    assert {c.name: c.status for c in report.checks}["gaps"] == "pass" and report.verdict == "pass"
    assert DailyCalendar().coverage_pass < 1


# ---- storage and the pipeline -------------------------------------------

def test_store_round_trip_and_range_reads(stores, noise_bars):
    store, _ = stores
    sample = noise_bars.loc["2021-12-20":"2022-01-10"]
    store.write("eurusd", "1m", sample)
    back = store.read("EURUSD", "1m")
    pd.testing.assert_frame_equal(back, sample, check_freq=False, check_names=False)
    assert sorted(p.name for p in (store.root / "EURUSD" / "1m").glob("*.parquet")) == ["2021.parquet", "2022.parquet"]
    assert store.read("EURUSD", "1m", start="2022-01-03", end="2022-01-04").index[0] == pd.Timestamp("2022-01-03 00:00", tz="UTC")
    with pytest.raises(FileNotFoundError):
        store.read("GBPUSD", "1m")


def test_ingest_cleans_validates_stores_and_extends(stores):
    store, catalog = stores
    source = SyntheticFxSource(seed=5, defects=True)
    lines = []
    first = ingest(source, "eurusd", date(2023, 2, 1), date(2023, 2, 28), store, catalog, log=lines.append)
    assert first.quality.verdict == "warn" and first.cleaning.duplicates == 25
    assert any("verdict: WARN" in line for line in lines)
    entry = catalog.get("EURUSD")
    assert entry["source"] == "synthetic_fx" and entry["rows"] == len(store.read("EURUSD", "1m")) and entry["cleaning"]["duplicates"] == 25

    ingest(SyntheticFxSource(seed=5), "EURUSD", date(2023, 3, 1), date(2023, 3, 31), store, catalog, log=lambda _: None)
    extended = catalog.get("EURUSD")
    assert extended["first_ts"][:10] == "2023-02-01" and extended["last_ts"][:10] == "2023-03-31"     # earlier history kept
    assert update_all(store, catalog, log=lambda _: None) == []            # generated data cannot be refreshed


def test_research_refuses_data_that_failed_validation(stores, noise_bars):
    store, catalog = stores
    with pytest.raises(SourceError, match="no data held"):
        load_validated("EURUSD", store, catalog)
    thin = noise_bars.iloc[:60_000:3]
    store.write("EURUSD", "1m", thin)
    catalog.record("EURUSD", "1m", "csv", "fx", thin, validate_bars(thin, "1m", FX, "EURUSD"), clean_bars(thin, "1m", FX)[1])
    with pytest.raises(SourceError, match="failed data validation"):
        load_validated("EURUSD", store, catalog)
    with pytest.raises(SourceError, match="failed data validation"):
        run_study(QUESTION, "EURUSD", "15m", store, catalog, roles_settings(), log=lambda _: None)


def roles_settings():
    from autotrader.config import Settings
    return Settings()


# ---- research dataset ---------------------------------------------------

def test_resample_aggregates_ohlcv():
    bars = minute_bars([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], start="2024-06-12 09:00")
    bars["filled"] = False
    out = resample(bars, "5m")
    assert len(out) == 2
    first = out.iloc[0]
    assert (first["open"], first["high"], first["low"], first["close"], first["volume"], first["bars"]) == (1.0, 5.0, 1.0, 4.0, 50.0, 5)
    assert out.index[0] == pd.Timestamp("2024-06-12 09:00", tz="UTC")


def test_sessions_follow_local_clocks_through_daylight_saving(noise_bars):
    ds = build_dataset(noise_bars.loc["2021-01-04":"2021-07-30"], "EURUSD", "15m")
    winter, summer = pd.Timestamp("2021-01-13", tz="UTC"), pd.Timestamp("2021-07-14", tz="UTC")
    at = lambda day, clock: ds.bars.loc[day + pd.Timedelta(clock)]
    assert at(winter, "08:00:00")["minute"] == 480 and at(winter, "08:00:00")["in_london"]            # London is UTC in winter
    assert at(summer, "07:00:00")["minute"] == 480 and at(summer, "07:00:00")["in_london"]            # and UTC+1 in summer
    assert not at(summer, "06:45:00")["in_london"]
    assert at(winter, "03:00:00")["session"] == "asia" and at(winter, "10:00:00")["session"] == "london"
    assert at(winter, "14:00:00")["session"] == "overlap" and at(winter, "19:00:00")["session"] == "new_york"
    assert set(ds.bars["session"]) <= {"asia", "london", "overlap", "new_york", "off"}


def test_regime_labels_use_only_earlier_days(noise_bars):
    full = build_dataset(noise_bars, "EURUSD", "15m").days
    cut = full.index[300]
    early = build_dataset(noise_bars.loc[: str(cut.date())], "EURUSD", "15m").days
    shared = early.index[:-1]
    assert list(early.loc[shared, "vol_regime"]) == list(full.loc[shared, "vol_regime"])
    assert list(early.loc[shared, "trend"]) == list(full.loc[shared, "trend"])
    assert {"high", "low", "unknown"} >= set(full["vol_regime"]) and (full["vol_regime"] != "unknown").sum() > 200


def test_split_puts_the_holdout_after_the_training_days(noise_bars):
    ds = build_dataset(noise_bars, "EURUSD", "15m")
    train, holdout = ds.split(0.25)
    assert train.days.index[-1] < holdout.days.index[0]
    assert len(holdout.days) == pytest.approx(0.25 * len(ds.days), abs=1)
    assert train.bars["day"].max() == train.days.index[-1] and holdout.bars["day"].min() == holdout.days.index[0]


# ---- studies ------------------------------------------------------------

def test_statistics_helpers():
    assert mean_test([1.0] * 10)["t"] is None                              # no variance, no test
    rng = np.random.default_rng(0)
    drifting = mean_test(rng.normal(0.5, 1.0, 400))
    assert drifting["n"] == 400 and drifting["t"] > 5 and drifting["p"] < 0.001
    gap = difference_test(rng.normal(1.0, 1.0, 300), rng.normal(0.0, 1.0, 300))
    assert gap["t"] > 5 and gap["ci_low"] < gap["difference"] < gap["ci_high"] and gap["ci_low"] > 0
    assert difference_test([1.0, 2.0], [1.0, 2.0])["difference"] is None   # too few to compare


def test_breakout_is_measured_exactly_on_a_hand_built_day():
    index = pd.date_range("2024-01-08 22:00", "2024-01-10 21:45", freq="15min", tz="UTC", name="ts")
    close = pd.Series(1.1000, index=index)
    day = "2024-01-10"
    close[f"{day} 00:00":f"{day} 03:45"] = 1.1010                           # overnight range: 1.1000 to 1.1010
    close[f"{day} 08:00":f"{day} 08:45"] = 1.1005                           # inside the range
    close[f"{day} 09:00":f"{day} 15:30"] = 1.1030                           # first close above the range at 09:00
    close[f"{day} 15:45":] = 1.1052                                         # last bar before 16:00
    opens = close.shift(1).fillna(close.iloc[0])
    bars = pd.DataFrame({"open": opens, "high": np.maximum(opens, close), "low": np.minimum(opens, close), "close": close, "volume": 5.0, "filled": False})
    events = breakout_events(build_dataset(bars, "TEST", "15m"))
    event = events.loc[pd.Timestamp(day)]
    assert event["direction"] == 1 and event["entry_minute"] == 540
    assert event["follow_bps"] == pytest.approx(np.log(1.1052 / 1.1030) * 1e4)
    assert event["range_bps"] == pytest.approx((1.1010 - 1.1000) / 1.1005 * 1e4, rel=1e-3)
    assert not event["came_back_inside"] and event["follow_in_ranges"] == pytest.approx(event["follow_bps"] / event["range_bps"])


def test_studies_find_nothing_in_noise(noise_bars):
    train, _ = build_dataset(noise_bars, "EURUSD", "15m").split(0.25)
    results = run_studies(train, list(STUDIES))
    assert list(results) == list(STUDIES)
    json.dumps(results)
    breakout = results["breakout"]
    assert breakout["all_days"]["breakouts"] > 200
    assert abs(breakout["all_days"]["follow_through_bps"]["t"]) < 3
    assert abs(breakout["high_minus_low"]["follow_through_in_range_widths"]["t"]) < 3
    assert abs(results["momentum"]["asia_into_london_morning"]["t"]) < 3
    findings = roles.study_findings_by_rules(QUESTION, results, {"first_day": "a", "last_day": "b", "holdout_days": 1, "tests": 30})
    assert findings.answer.startswith(("Not established", "Only in scale"))
    assert any("does not support" in h for h in findings.hypotheses_to_test)


def test_studies_find_a_planted_breakout_effect(edge_bars):
    train, _ = build_dataset(edge_bars, "EURUSD", "15m").split(0.25)
    breakout = breakout_study(train)
    assert breakout["high_volatility"]["follow_through_bps"]["t"] > 4
    assert breakout["high_minus_low"]["follow_through_bps"]["t"] > 3
    assert breakout["high_volatility"]["follow_through_bps"]["mean"] > breakout["low_volatility"]["follow_through_bps"]["mean"]
    findings = roles.study_findings_by_rules(QUESTION, {"breakout": breakout}, {"first_day": "a", "last_day": "b", "holdout_days": 1, "tests": 9})
    assert findings.answer.startswith(("Yes", "Only in scale")) and "95% interval" in findings.answer
    assert any("above its one-year median" in h for h in findings.hypotheses_to_test)


def test_volatility_regimes_separate_calm_from_turbulent_days(noise_bars):
    train, _ = build_dataset(noise_bars, "EURUSD", "15m").split(0.25)
    results = run_studies(train, ["volatility", "regime", "session"])
    regimes = results["volatility"]["by_regime"]
    assert regimes["high"]["average_volatility"] > 1.2 * regimes["low"]["average_volatility"]       # the label predicts the day
    assert results["volatility"]["clustering"]["next_day"]["reading"] == "continuation"
    assert results["regime"]["regime_changes"] >= 1 and results["regime"]["regime_now"] in {"high", "low"}
    shares = [results["session"][name]["share_of_daily_price_movement"] for name in ("asia", "london", "overlap", "new_york")]
    assert sum(shares) <= 1.01                                             # segments do not overlap


# ---- the investigation --------------------------------------------------

def held(stores, bars):
    store, catalog = stores
    store.write("EURUSD", "1m", bars)
    catalog.record("EURUSD", "1m", "synthetic_fx", "fx", bars, validate_bars(bars, "1m", FX, "EURUSD"), clean_bars(bars, "1m", FX)[1])
    return store, catalog


def test_plan_picks_the_studies_the_question_needs():
    plan = roles.study_plan_by_rules(QUESTION, "EURUSD", "15m")
    assert plan.studies == ["volatility", "session", "breakout", "regime"] and len(plan.tasks) == 5
    assert roles.study_plan_by_rules("How does it behave?", "EURUSD", "15m").studies == list(STUDIES)
    assert any("event calendar" in item for item in roles.study_plan_by_rules("Do breakouts work around ECB news?", "EURUSD", "15m").unsupported)


def test_investigation_runs_end_to_end_and_writes_a_report(stores, edge_bars, tmp_path):
    store, catalog = held(stores, edge_bars)
    lines = []
    result = run_study(QUESTION, "eurusd", "15m", store, catalog, roles_settings(), log=lines.append)
    assert list(result.results) == ["volatility", "session", "breakout", "regime"]
    assert result.holdout_days > 100 and result.credits["Market Analyst"] == "rules"
    assert any("held back unseen" in line for line in lines) and any("data quality PASS" in line for line in lines)

    text = save_study_report(result, tmp_path).read_text()
    order = [text.index(h) for h in ("## Answer", "## 1. Data quality", "## 2. Findings", "## 3. Evidence", "## 4. Hypotheses to test", "## 5. Reasons for caution")]
    assert order == sorted(order)
    assert "Breakouts by volatility regime" in text and "High minus low" in text and "not a backtest" in text
    assert "held back unseen" in text and "statistical tests were run" in text


def test_studies_never_touch_the_holdout_days(stores, noise_bars):
    store, catalog = held(stores, noise_bars)
    result = run_study(QUESTION, "EURUSD", "15m", store, catalog, roles_settings(), log=lambda _: None)
    full = build_dataset(noise_bars, "EURUSD", "15m")
    train, holdout = full.split(0.25)
    assert result.train.days.index[-1] == train.days.index[-1] < holdout.days.index[0]

    # Changing every price after the split must leave the results untouched.
    shocked = noise_bars.copy()
    later = shocked.index >= pd.Timestamp(holdout.days.index[0], tz="Europe/London").tz_convert("UTC")
    shocked.loc[later, ["open", "high", "low", "close"]] *= 1.25
    store.write("EURUSD", "1m", shocked)
    again = run_study(QUESTION, "EURUSD", "15m", store, catalog, roles_settings(), log=lambda _: None)
    assert again.results == result.results


class ScriptedStudyClient:
    def __init__(self, fail=()):
        self.fail, self.calls = set(fail), []
        self.messages = SimpleNamespace(stream=self._stream)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **params):
        fields = set(params["output_config"]["format"]["schema"]["properties"])
        if "studies" in fields:
            role, payload = "plan", {"interpretation": "Compare breakouts across volatility regimes.", "studies": ["breakout", "volatility"],
                                     "unsupported": [], "tasks": ["Load.", "Measure.", "Report."]}
        else:
            role, payload = "analyst", {"answer": "Not established.", "findings": ["Volatility clusters."],
                                        "hypotheses_to_test": ["None supported."], "cautions": ["One sample."]}
        self.calls.append((role, params))
        text = "not json" if role in self.fail else json.dumps(payload)
        return FakeStream(SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn", model="fake",
                                          usage=SimpleNamespace(input_tokens=10, output_tokens=5)))


def test_claude_plans_and_interprets_the_investigation(stores, noise_bars):
    store, catalog = held(stores, noise_bars)
    client = ScriptedStudyClient()
    llm = StructuredLLM(model="claude-fable-5-2", client=client)
    result = run_study(QUESTION, "EURUSD", "15m", store, catalog, roles_settings(), llm=llm, log=lambda _: None)
    assert [role for role, _ in client.calls] == ["plan", "analyst"]
    assert list(result.results) == ["volatility", "breakout"] and result.findings.answer == "Not established."
    assert result.credits == {"Lead Orchestrator": "claude-fable-5-2", "Studies": "calculation", "Market Analyst": "claude-fable-5-2"}
    analyst_prompt = client.calls[1][1]["messages"][0]["content"]
    assert '"data_quality"' in analyst_prompt and '"high_minus_low"' in analyst_prompt
    assert "Not established." in render_study_report(result)

    failing = StructuredLLM(model="claude-fable-5-2", client=ScriptedStudyClient(fail={"analyst"}))
    fallback = run_study(QUESTION, "EURUSD", "15m", store, catalog, roles_settings(), llm=failing, log=lambda _: None)
    assert fallback.credits["Market Analyst"] == "rules (model call failed)" and "London-morning breakouts" in fallback.findings.answer


# ---- command line -------------------------------------------------------

def test_cli_pipeline_and_study(capsys):
    assert main(["data", "status"]) == 0 and "No series held" in capsys.readouterr().out
    assert main(["study", "EURUSD", "--agents", "rules"]) == 1 and "no data held" in capsys.readouterr().err
    assert main(["data", "ingest", "EURUSD", "--source", "synthetic_fx", "--start", "2022-01-03", "--end", "2022-12-30"]) == 0
    assert "verdict: PASS" in capsys.readouterr().out
    assert main(["data", "status"]) == 0
    status = capsys.readouterr().out
    assert "EURUSD" in status and "synthetic_fx" in status and "quality PASS" in status
    assert main(["data", "quality", "eurusd"]) == 0 and "price_integrity" in capsys.readouterr().out
    assert main(["data", "update"]) == 0 and "cannot be refreshed automatically" in capsys.readouterr().out
    assert main(["study", "EURUSD", "--agents", "rules", "--question", QUESTION]) == 0
    out = capsys.readouterr().out
    assert "Lead Orchestrator: choosing the studies" in out and "Study report:" in out
    assert main(["data", "ingest", "EURUSD", "--source", "csv"]) == 1 and "--csv-folder" in capsys.readouterr().err


def test_cli_research_stops_on_bad_data(capsys, monkeypatch):
    from autotrader import cli
    from autotrader.data import SyntheticProvider

    def damaged(dataset, refresh=False):
        good = SyntheticProvider(seed=3).fetch(dataset["symbols"], "2012-01-01", "2021-12-31")
        close = good.close.copy()
        close.iloc[300:1800, 1] = np.nan
        return MarketData(good.open, good.high, good.low, close, good.volume)

    monkeypatch.setattr(cli, "_load", damaged)
    assert main(["research", "--provider", "synthetic", "--proposer", "baseline", "--iterations", "1", "--per-iteration", "2"]) == 1
    captured = capsys.readouterr()
    assert "Data quality: FAIL" in captured.out and "failed validation" in captured.err
    assert "Lead Orchestrator" not in captured.out                         # research never started
