"""Fetches closed candles from the provider, checks them and keeps them in the database.

Every fetch (success or error) is recorded per source for the data-quality service. A second source, when one is
configured, is fetched only to cross-check the first; its candles are never stored or traded on.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from sqlalchemy.orm import Session, sessionmaker

from app.domain.enums import Granularity
from app.logging_config import get_logger
from app.market_data import quality_service
from app.market_data.base import MarketDataProvider
from app.market_data.data_quality import QualityReport, check
from app.storage.database import session_scope
from app.storage.repositories import CandleRepository

log = get_logger("candles")


class CandleService:
    def __init__(self, provider: MarketDataProvider, sessions: sessionmaker[Session],
                 secondary: MarketDataProvider | None = None) -> None:
        self.provider, self.sessions, self.secondary = provider, sessions, secondary

    def refresh(self, granularity: Granularity, count: int = 500, now: datetime | None = None) -> int:
        """Downloads the newest closed candles and stores them. Returns how many were stored. A failure is recorded
        (so the data-quality service can see it) and raised again."""
        try:
            df = self.provider.candles(granularity, count)
        except Exception as exc:
            quality_service.record_fetch(self.sessions, self.provider.name, "primary", granularity, None,
                                         f"{type(exc).__name__}: {exc}", self.provider.has_bid_ask, now)
            raise
        quality_service.record_fetch(self.sessions, self.provider.name, "primary", granularity, df,
                                     has_bid_ask=self.provider.has_bid_ask, now=now)
        df = df[~pd.DatetimeIndex(df.index).duplicated(keep="last")]
        with session_scope(self.sessions) as s:
            n = CandleRepository(s).upsert(granularity, df, self.provider.name)
        log.info("candles_refreshed", granularity=granularity.value, stored=n, source=self.provider.name)
        return n

    def refresh_secondary(self, granularity: Granularity, count: int = 10, now: datetime | None = None) -> int:
        """Fetches the second source's newest candles for the cross-check. Never raises; returns rows fetched."""
        if self.secondary is None:
            return 0
        try:
            df = self.secondary.candles(granularity, count)
        except Exception as exc:  # recorded: the quality service then runs on one source and disables demo orders
            quality_service.record_fetch(self.sessions, self.secondary.name, "secondary", granularity, None,
                                         f"{type(exc).__name__}: {exc}", self.secondary.has_bid_ask, now)
            log.warning("secondary_refresh_failed", granularity=granularity.value, error=type(exc).__name__)
            return 0
        quality_service.record_fetch(self.sessions, self.secondary.name, "secondary", granularity, df,
                                     has_bid_ask=self.secondary.has_bid_ask, now=now)
        return len(df)

    def load(self, granularity: Granularity, limit: int = 600) -> pd.DataFrame:
        with session_scope(self.sessions) as s:
            return CandleRepository(s).load(granularity, limit=limit)

    def load_checked(self, granularity: Granularity, limit: int = 600,
                     max_age_bars: float | None = None) -> tuple[pd.DataFrame, QualityReport]:
        df = self.load(granularity, limit)
        return df, check(df, granularity, max_age_bars=max_age_bars)
