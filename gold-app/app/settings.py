"""Settings from the environment (and .env). Startup fails closed on anything unsafe.

Rules enforced here (docs/safety.md has the full list):
- the default mode is research: no order code can run;
- TRADING_MODE=live is always refused ("Live trading is intentionally disabled in Version 1.");
- TRADING_MODE=paper needs DEMO_TRADING to be exactly the text "true";
- the OANDA executor only ever talks to OANDA's practice host;
- TRADING_ENABLED is the kill switch; it defaults to false.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.domain.enums import Granularity, TradingMode
from app.domain.errors import ConfigurationError, LiveTradingDisabledError, SafetyError

ROOT = Path(__file__).resolve().parents[1]
OANDA_PRACTICE_HOST = "api-fxpractice.oanda.com"
OANDA_PRACTICE_URL = f"https://{OANDA_PRACTICE_HOST}"


def _read_env(path: Path) -> dict[str, str]:
    """KEY=value lines of another .env (comments and quotes stripped). Missing file: empty."""
    out: dict[str, str] = {}
    try:
        for line in Path(path).read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                v = v.split(" #", 1)[0].strip().strip('"').strip("'")
                out[k.strip()] = v
    except OSError:
        pass
    return out


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore",
                                      case_sensitive=False)

    trading_mode: str = Field(default="research", alias="TRADING_MODE")
    demo_trading: str = Field(default="", alias="DEMO_TRADING")        # kept as text: only "true" counts
    trading_enabled: bool = Field(default=False, alias="TRADING_ENABLED")

    database_url: str = Field(default="postgresql+psycopg://gold:gold@localhost:5432/gold", alias="DATABASE_URL")
    # twelvedata = spot XAU/USD from Twelve Data (free key): the main price from Rwanda, where Deriv and OANDA are
    # blocked (2026-12-07). deriv = Deriv's public price service (market data only), kept for other locations.
    market_data_source: Literal["yahoo", "oanda", "csv", "deriv", "twelvedata"] = Field(
        default="yahoo", alias="MARKET_DATA_SOURCE")
    deriv_app_id: str = Field(default="1089", alias="DERIV_APP_ID")
    market_data_csv: str = Field(default="", alias="MARKET_DATA_CSV")
    # Optional second price source, used only to cross-check the first. Empty = single-source mode (research only,
    # no demo orders). twelvedata = spot XAU/USD (free key in TWELVEDATA_API_KEY); stooq = daily spot gold (often
    # blocks automated downloads); csv = SECONDARY_MARKET_DATA_CSV.
    secondary_market_data_source: Literal["", "twelvedata", "stooq", "csv"] = Field(
        default="", alias="SECONDARY_MARKET_DATA_SOURCE")
    secondary_market_data_csv: str = Field(default="", alias="SECONDARY_MARKET_DATA_CSV")
    executor: Literal["paper", "oanda_practice"] = Field(default="paper", alias="EXECUTOR")
    granularity: Granularity = Field(default=Granularity.D, alias="GRANULARITY")

    oanda_practice_api_url: str = Field(default=OANDA_PRACTICE_URL, alias="OANDA_PRACTICE_API_URL")
    oanda_demo_token: SecretStr = Field(default=SecretStr(""), alias="OANDA_DEMO_TOKEN")
    oanda_demo_account_id: str = Field(default="", alias="OANDA_DEMO_ACCOUNT_ID")

    paper_starting_balance: float = Field(default=10_000.0, alias="PAPER_STARTING_BALANCE")
    risk_config: Path = Field(default=ROOT / "config" / "risk.yaml", alias="RISK_CONFIG")
    instruments_config: Path = Field(default=ROOT / "config" / "instruments.yaml", alias="INSTRUMENTS_CONFIG")
    news_blackouts_config: Path = Field(default=ROOT / "config" / "news_blackouts.yaml", alias="NEWS_BLACKOUTS_CONFIG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_json: bool = Field(default=True, alias="LOG_JSON")

    # dashboard access and phone alerts. Empty values fall back to the pairs-bot .env next door (same laptop).
    dashboard_password: SecretStr = Field(default=SecretStr(""), alias="GOLD_APP_PASSWORD")
    ntfy_topic: SecretStr = Field(default=SecretStr(""), alias="NTFY_TOPIC")
    ntfy_server: str = Field(default="https://ntfy.sh", alias="NTFY_SERVER")
    # optional: Claude for written explanations (weekly report, referee explanation, data incidents). Never per candle.
    anthropic_api_key: SecretStr = Field(default=SecretStr(""), alias="ANTHROPIC_API_KEY")
    twelvedata_api_key: SecretStr = Field(default=SecretStr(""), alias="TWELVEDATA_API_KEY")
    # Independent reference prices for the GREEN/YELLOW/RED check (never used for orders): twelvedata,alphavantage
    reference_sources: str = Field(default="", alias="REFERENCE_SOURCES")
    alphavantage_api_key: SecretStr = Field(default=SecretStr(""), alias="ALPHAVANTAGE_API_KEY")
    # Public sentiment (observational context only): stocktwits,reddit. Reddit needs a free script app's id/secret.
    sentiment_sources: str = Field(default="", alias="SENTIMENT_SOURCES")
    reddit_client_id: SecretStr = Field(default=SecretStr(""), alias="REDDIT_CLIENT_ID")
    reddit_client_secret: SecretStr = Field(default=SecretStr(""), alias="REDDIT_CLIENT_SECRET")
    sibling_env: Path = Field(default=ROOT.parent / "pairs-bot" / ".env", alias="SIBLING_ENV")

    def model_post_init(self, __context: object) -> None:
        """Borrow the dashboard password and ntfy topic from pairs-bot/.env when this app's .env has none."""
        if self.dashboard_password.get_secret_value() and self.ntfy_topic.get_secret_value():
            return
        other = _read_env(self.sibling_env)
        if not self.dashboard_password.get_secret_value() and other.get("DASHBOARD_PASSWORD"):
            object.__setattr__(self, "dashboard_password", SecretStr(other["DASHBOARD_PASSWORD"]))
        if not self.ntfy_topic.get_secret_value() and other.get("NTFY_TOPIC"):
            object.__setattr__(self, "ntfy_topic", SecretStr(other["NTFY_TOPIC"]))
            if other.get("NTFY_SERVER"):
                object.__setattr__(self, "ntfy_server", other["NTFY_SERVER"])

    # -- derived, after validation -----------------------------------------------------------------
    @property
    def mode(self) -> TradingMode:
        try:
            return TradingMode(self.trading_mode.strip().lower())
        except ValueError as exc:
            raise ConfigurationError(f"TRADING_MODE must be research or paper, not {self.trading_mode!r}") from exc

    @property
    def demo_confirmed(self) -> bool:
        return self.demo_trading == "true"

    @property
    def orders_allowed(self) -> bool:
        """True only in paper mode, with DEMO_TRADING=true and the kill switch off."""
        return self.mode is TradingMode.PAPER and self.demo_confirmed and self.trading_enabled

    def safe_summary(self) -> dict[str, object]:
        """What the health check and logs may show. Never a token, password or full database URL."""
        db = urlparse(self.database_url)
        return {"mode": self.mode.value, "demo_trading": self.demo_confirmed, "trading_enabled": self.trading_enabled,
                "orders_allowed": self.orders_allowed, "executor": self.executor,
                "market_data_source": self.market_data_source,
                "secondary_market_data_source": self.secondary_market_data_source or None,
                "granularity": self.granularity.value,
                "database": f"{db.scheme}://{db.hostname or ''}{db.path}",
                "oanda_token_set": bool(self.oanda_demo_token.get_secret_value()),
                "password_set": bool(self.dashboard_password.get_secret_value()),
                "phone_alerts": bool(self.ntfy_topic.get_secret_value()),
                "llm_key_set": bool(self.anthropic_api_key.get_secret_value()),
                "twelvedata_key_set": bool(self.twelvedata_api_key.get_secret_value()),
                "reference_sources": self.reference_sources or None,
                "alphavantage_key_set": bool(self.alphavantage_api_key.get_secret_value()),
                "sentiment_sources": self.sentiment_sources or None,
                "reddit_app_set": bool(self.reddit_client_id.get_secret_value())}


def validate_startup(s: Settings) -> Settings:
    """Raises if the configuration is unsafe. Every entry point calls this before doing anything else."""
    mode = s.mode
    if mode is TradingMode.LIVE:
        raise LiveTradingDisabledError()
    host = urlparse(s.oanda_practice_api_url).hostname
    if host != OANDA_PRACTICE_HOST:
        raise SafetyError(f"OANDA_PRACTICE_API_URL must point at {OANDA_PRACTICE_HOST} (the demo server), "
                          f"not {host!r}. Version 1 never talks to a live server.")
    if mode is TradingMode.PAPER:
        if not s.demo_confirmed:
            raise SafetyError('TRADING_MODE=paper needs DEMO_TRADING=true (exactly "true"). Refusing to start.')
        if s.executor == "oanda_practice" and not (s.oanda_demo_token.get_secret_value() and s.oanda_demo_account_id):
            raise ConfigurationError("EXECUTOR=oanda_practice needs OANDA_DEMO_TOKEN and OANDA_DEMO_ACCOUNT_ID")
    if s.market_data_source == "csv" and not s.market_data_csv:
        raise ConfigurationError("MARKET_DATA_SOURCE=csv needs MARKET_DATA_CSV")
    if s.secondary_market_data_source == "csv" and not s.secondary_market_data_csv:
        raise ConfigurationError("SECONDARY_MARKET_DATA_SOURCE=csv needs SECONDARY_MARKET_DATA_CSV")
    if s.market_data_source == "twelvedata" and not s.twelvedata_api_key.get_secret_value():
        raise ConfigurationError("MARKET_DATA_SOURCE=twelvedata needs TWELVEDATA_API_KEY")
    if s.secondary_market_data_source == "twelvedata" and not s.twelvedata_api_key.get_secret_value():
        raise ConfigurationError("SECONDARY_MARKET_DATA_SOURCE=twelvedata needs TWELVEDATA_API_KEY")
    return s


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return validate_startup(Settings())
