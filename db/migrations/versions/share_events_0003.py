"""Two more types of corporate events (spec 04, section 1).

`amount` of a spin-off is the number of new shares for each old one, and of a stock dividend the
number of shares after it for each share before it.
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

CHANGE = """
ALTER TABLE corporate_events
  DROP CONSTRAINT corporate_events_type_check,
  ADD CONSTRAINT corporate_events_type_check CHECK (type IN
    ('earnings','ex_dividend','dividend_pay','split','spin_off','stock_dividend'));
"""


def upgrade() -> None:
    op.get_bind().exec_driver_sql(CHANGE, execution_options={"no_parameters": True})


def downgrade() -> None:
    raise NotImplementedError("there is no downgrade: it would delete corporate events")
