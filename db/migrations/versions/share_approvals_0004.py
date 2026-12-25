"""Decisions about share counts, and days without a price (spec 04, section 1).

`share_approvals` is append-only like `trials`: to take an approval back is another row.
`data_gaps` also has the days without a price, with how often the source was asked again.
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

CHANGE = """
CREATE TABLE share_approvals (
  id            bigserial PRIMARY KEY,
  instrument_id integer NOT NULL REFERENCES instruments(id),
  decision      text NOT NULL CHECK (decision IN ('approved','revoked')),
  decided_by    text NOT NULL CHECK (decided_by IN ('owner','system')),
  decided_at    timestamptz NOT NULL DEFAULT now(),
  accession     text NOT NULL,
  cover_shares  double precision NOT NULL,
  cover_as_of   date NOT NULL,
  use_shares    double precision NOT NULL CHECK (use_shares > 0),
  ratios        text NOT NULL DEFAULT 'ok' CHECK (ratios IN ('ok','after_merger')),
  unvested_shares double precision,
  other_day     date,
  method        text NOT NULL,
  url           text NOT NULL,
  CHECK (use_shares <= cover_shares),
  CHECK (decision = 'approved' OR decided_by = 'owner')
);
CREATE INDEX ON share_approvals (instrument_id);
CREATE TRIGGER share_approvals_append_only BEFORE UPDATE OR DELETE ON share_approvals
  FOR EACH ROW EXECUTE FUNCTION reject_change();
CREATE TRIGGER share_approvals_no_truncate BEFORE TRUNCATE ON share_approvals
  FOR EACH STATEMENT EXECUTE FUNCTION reject_change();
ALTER TABLE data_gaps
  DROP CONSTRAINT data_gaps_kind_check,
  ADD CONSTRAINT data_gaps_kind_check CHECK (kind IN ('dividend','price')),
  ADD COLUMN attempts smallint NOT NULL DEFAULT 0;
"""


def upgrade() -> None:
    op.get_bind().exec_driver_sql(CHANGE, execution_options={"no_parameters": True})


def downgrade() -> None:
    raise NotImplementedError("there is no downgrade: it would delete decisions of the owner")
