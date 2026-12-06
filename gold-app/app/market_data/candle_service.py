"""Fetches closed candles from the provider, checks them and keeps them in the database."""

from __future__ import annotations

import pandas as pd
from sqlalchemy.orm import Session, sessionmaker

from app.domain.enums import Granularity
from app.logging_config import get_logger
from app.market_data.base import MarketDataProvider
from app.market_data.data_quality import QualityReport, check
from app.storage.database import session_scope
from app.storage.repositories import CandleRepository

log = get_logger("candles")


class CandleService:
    def __init__(self, provider: MarketDataProvider, sessions: sessionmaker[Session]) -> None:
        self.provider, self.sessions = provider, sessions

    def refresh(self, granularity: Granularity, count: int = 500) -> int:
        """Downloads the newest closed candles and stores them. Returns how many were stored."""
        df = self.provider.candles(granularity, count)
        with session_scope(self.sessions) as s:
            n = CandleRepository(s).upsert(granularity, df, self.provider.name)
        log.info("candles_refreshed", granularity=granularity.value, stored=n, source=self.provider.name)
        return n

    def load(self, granularity: Granularity, limit: int = 600) -> pd.DataFrame:
        with session_scope(self.sessions) as s:
            return CandleRepository(s).load(granularity, limit=limit)

    def load_checked(self, granularity: Granularity, limit: int = 600,
                     max_age_bars: float | None = None) -> tuple[pd.DataFrame, QualityReport]:
        df = self.load(granularity, limit)
        return df, check(df, granularity, max_age_bars=max_age_bars)
