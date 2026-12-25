"""Columns for company reports of the SEC (spec 04, section 1).

Rows that are already there keep their values. The demo gets the new ones with its next build.
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

CHANGE = """
ALTER TABLE fundamentals
  ADD COLUMN class_shares double precision,
  ADD COLUMN common_equity double precision,
  ADD COLUMN common_income_ttm double precision,
  ADD COLUMN accession text,
  ADD COLUMN filed_at date,
  ADD COLUMN shares_as_of date,
  ADD COLUMN notes jsonb NOT NULL DEFAULT '{}';
ALTER TABLE valuations_latest
  ADD COLUMN class_market_cap double precision,
  ADD COLUMN notes jsonb NOT NULL DEFAULT '{}';
"""


def upgrade() -> None:
    op.get_bind().exec_driver_sql(CHANGE, execution_options={"no_parameters": True})


def downgrade() -> None:
    raise NotImplementedError("there is no downgrade: it would delete values of the reports")
