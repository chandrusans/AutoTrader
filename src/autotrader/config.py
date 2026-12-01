"""Settings shared by every engine. Plain dataclasses, no hidden globals."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

# Liquid US-listed ETFs across asset classes. ETFs keep survivorship bias small:
# none of these were picked because they did well, and none has been delisted.
DEFAULT_UNIVERSE: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "EFA", "EEM",          # equities
    "TLT", "IEF", "LQD", "HYG",                 # bonds and credit
    "GLD", "SLV", "DBC", "VNQ",                 # real assets
    "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB",  # US sectors
)
DEFAULT_BENCHMARK = "SPY"
DEFAULT_START = "2008-01-01"
TRADING_DAYS = 252


@dataclass(frozen=True)
class CostConfig:
    """Trading frictions, charged on every unit of turnover."""

    commission_bps: float = 1.0
    slippage_bps: float = 4.0

    @property
    def rate(self) -> float:
        return (self.commission_bps + self.slippage_bps) / 1e4

    def scaled(self, multiple: float) -> "CostConfig":
        return CostConfig(self.commission_bps * multiple, self.slippage_bps * multiple)


@dataclass(frozen=True)
class RiskConfig:
    """Exposure limits. Applied identically in backtests and in paper trading."""

    max_position_weight: float = 0.25
    max_gross_exposure: float = 1.0       # 1.0 means no leverage
    vol_target: float | None = None       # annualised; None disables vol targeting
    vol_lookback: int = 20
    drawdown_halt: float = 0.25           # go flat when drawdown from peak exceeds this
    halt_cooloff_days: int = 21
    max_order_weight: float = 0.30        # paper pre-trade check: largest single order
    daily_loss_halt: float = 0.06         # paper: pause the deployment after a day this bad


@dataclass(frozen=True)
class ValidationConfig:
    """Gates a strategy must clear before a human is asked to approve it."""

    holdout_fraction: float = 0.25
    # Screening, on the training period
    min_sharpe: float = 0.5
    max_drawdown: float = 0.35
    min_trades: int = 20
    min_exposure: float = 0.05
    # Consistency across consecutive sub-periods
    n_folds: int = 5
    min_fold_pass_fraction: float = 0.6
    # Sensitivity to its own parameters
    n_perturbations: int = 8
    perturbation_jitter: float = 0.2
    min_perturbation_pass_fraction: float = 0.6
    perturbation_keep_fraction: float = 0.5
    # Sensitivity to trading costs
    cost_stress_multiple: float = 3.0
    # Sampling uncertainty
    bootstrap_samples: int = 400
    bootstrap_block: int = 20
    bootstrap_quantile: float = 0.05
    # Luck: probability the Sharpe beats the best expected from this many trials
    min_deflated_sharpe: float = 0.5
    # Out-of-sample holdout, looked at only after everything above passes
    min_holdout_sharpe: float = 0.3


@dataclass(frozen=True)
class RuleRiskLimits:
    """Hard limits every single-instrument rule strategy must respect before it is backtest-ready."""

    max_risk_per_trade: float = 0.01      # fraction of equity lost at the stop
    max_leverage: float = 1.0             # position notional as a multiple of equity
    max_trades_per_day: int = 5
    min_trades_to_judge: int = 30         # fewer than this in the review run is too few to test


@dataclass(frozen=True)
class EvaluationConfig:
    """What a backtested rule strategy must show before it is called a candidate."""

    min_trades: int = 100
    min_profit_factor: float = 1.10
    max_drawdown: float = 0.15
    folds: int = 5
    min_positive_folds: float = 0.6          # share of consecutive stretches with positive expectancy
    cost_stress_multiple: float = 2.0        # must still have positive expectancy at this multiple of costs
    min_neighbours_holding: float = 0.6      # share of nearby parameter settings that keep at least half the edge
    family_error_rate: float = 0.05          # chance of one false positive across everything compared at once
    min_t_stat: float = 2.0


@dataclass(frozen=True)
class Settings:
    costs: CostConfig = CostConfig()
    risk: RiskConfig = RiskConfig()
    validation: ValidationConfig = ValidationConfig()
    rule_limits: RuleRiskLimits = RuleRiskLimits()
    evaluation: EvaluationConfig = EvaluationConfig()
    benchmark: str = DEFAULT_BENCHMARK

    def to_dict(self) -> dict:
        return asdict(self)


def home() -> Path:
    """Directory for local state (data cache, database, kill switch)."""
    path = Path(os.environ.get("AUTOTRADER_HOME", "var")).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path() -> Path:
    return home() / "autotrader.db"


def cache_dir() -> Path:
    path = home() / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def kill_switch_path() -> Path:
    return home() / "KILL_SWITCH"


def load_dotenv(path: str | Path = ".env") -> None:
    """Read KEY=VALUE lines from .env into the environment, without overriding it."""
    file = Path(path)
    if not file.is_file():
        return
    for raw in file.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value
