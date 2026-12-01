import pytest

from autotrader.config import Settings
from autotrader.data import SyntheticProvider
from autotrader.registry import Registry
from autotrader.spec import StrategySpec

SYMBOLS = ["SPY"] + [f"S{i:02d}" for i in range(1, 10)]


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Keep the database, cache and kill switch out of the real project state."""
    monkeypatch.setenv("AUTOTRADER_HOME", str(tmp_path / "home"))
    # Tests must never pick up real keys from .env: that would spend money on Claude and reach a real OANDA account.
    monkeypatch.setattr("autotrader.cli.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("AUTOTRADER_NO_DOTENV", "1")            # also covers commands started as separate processes
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OANDA_API_TOKEN", "OANDA_ACCOUNT_ID"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def data():
    return SyntheticProvider(seed=3).fetch(SYMBOLS, "2012-01-01", "2021-12-31")


@pytest.fixture(scope="session")
def noise():
    return SyntheticProvider(seed=11, structure=False).fetch(SYMBOLS, "2012-01-01", "2021-12-31")


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def registry(tmp_path):
    reg = Registry(tmp_path / "test.db")
    yield reg
    reg.close()


def make_spec(**overrides) -> StrategySpec:
    base = {
        "name": "Momentum rotation",
        "hypothesis": "Recent winners keep winning for a few months.",
        "entry": [{"left": {"name": "close"}, "op": ">", "right": {"name": "sma", "window": 100}}],
        "exit": [],
        "ranking": {"by": {"name": "roc", "window": 90}, "descending": True},
        "regime_filter": None,
        "rebalance": "monthly",
        "max_positions": 4,
    }
    base.update(overrides)
    return StrategySpec.model_validate(base)


@pytest.fixture
def spec():
    return make_spec()
