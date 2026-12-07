"""measurement and reliability tables: decision states, data sources, worker state and jobs, LLM calls

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-07
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "decision_states",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("checked_at", TS, nullable=False), sa.Column("granularity", sa.String(8), nullable=False),
        sa.Column("state", sa.String(24), nullable=False), sa.Column("proposal_id", sa.String(64), nullable=True),
        sa.Column("candle_time", TS, nullable=True), sa.Column("data_status", sa.String(16), nullable=False),
        sa.Column("reasons", sa.JSON(), nullable=False), sa.Column("detail", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("id"))
    op.create_index("ix_decision_states_checked", "decision_states", ["checked_at"])
    op.create_table(
        "data_sources",
        sa.Column("key", sa.String(48), nullable=False), sa.Column("source", sa.String(24), nullable=False),
        sa.Column("role", sa.String(12), nullable=False), sa.Column("granularity", sa.String(8), nullable=False),
        sa.Column("last_success_at", TS, nullable=True), sa.Column("last_attempt_at", TS, nullable=True),
        sa.Column("last_error", sa.Text(), nullable=False), sa.Column("error_count", sa.Integer(), nullable=False),
        sa.Column("consecutive_errors", sa.Integer(), nullable=False),
        sa.Column("last_rows", sa.Integer(), nullable=False), sa.Column("last_duplicates", sa.Integer(), nullable=False),
        sa.Column("has_bid_ask", sa.Boolean(), nullable=False), sa.Column("last_candle_time", TS, nullable=True),
        sa.Column("last_close", sa.Float(), nullable=True), sa.Column("updated_at", TS, nullable=False),
        sa.PrimaryKeyConstraint("key"))
    op.create_table(
        "worker_state",
        sa.Column("name", sa.String(32), nullable=False), sa.Column("status", sa.String(24), nullable=False),
        sa.Column("started_at", TS, nullable=True), sa.Column("last_pass_at", TS, nullable=True),
        sa.Column("last_processed_candle", TS, nullable=True), sa.Column("last_error", sa.Text(), nullable=False),
        sa.Column("consecutive_failures", sa.Integer(), nullable=False), sa.Column("detail", sa.JSON(), nullable=False),
        sa.Column("updated_at", TS, nullable=False), sa.PrimaryKeyConstraint("name"))
    op.create_table(
        "worker_jobs",
        sa.Column("job_id", sa.String(128), nullable=False), sa.Column("kind", sa.String(24), nullable=False),
        sa.Column("status", sa.String(12), nullable=False), sa.Column("created_at", TS, nullable=False),
        sa.Column("finished_at", TS, nullable=True), sa.Column("result", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("job_id"))
    op.create_table(
        "llm_calls",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("purpose", sa.String(32), nullable=False), sa.Column("subject", sa.String(128), nullable=False),
        sa.Column("model", sa.String(48), nullable=False), sa.Column("prompt_version", sa.String(32), nullable=False),
        sa.Column("requested_at", TS, nullable=False), sa.Column("responded_at", TS, nullable=True),
        sa.Column("ok", sa.Boolean(), nullable=False), sa.Column("validation", sa.String(64), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False), sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("cost_usd", sa.Float(), nullable=False), sa.Column("error", sa.Text(), nullable=False),
        sa.Column("response", sa.Text(), nullable=False), sa.PrimaryKeyConstraint("id"))


def downgrade() -> None:
    for t in ("llm_calls", "worker_jobs", "worker_state", "data_sources"):
        op.drop_table(t)
    op.drop_index("ix_decision_states_checked", table_name="decision_states")
    op.drop_table("decision_states")
