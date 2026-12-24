"""Every table, constraint, index and trigger of spec 04.

This file is the only definition of the schema in code. A test compares the result with the SQL in
spec 04. Never edit a migration that was released: add a new one.
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

SCHEMA = """
CREATE TABLE instruments (
  id            serial PRIMARY KEY,
  symbol        text NOT NULL,
  provider_ids  jsonb NOT NULL DEFAULT '{}',
  name_en       text NOT NULL,
  name_th       text,
  asset_class   text NOT NULL CHECK (asset_class IN
                ('equity','index','etf','commodity','crypto','fx')),
  market        text NOT NULL,
  currency      char(3) NOT NULL,
  sector        text,
  calendar      text NOT NULL,
  periods_per_year smallint NOT NULL DEFAULT 252,
  lot_size      integer NOT NULL DEFAULT 1,
  is_demo       boolean NOT NULL DEFAULT false,
  is_active     boolean NOT NULL DEFAULT true,
  sources       text[] NOT NULL DEFAULT '{}',
  UNIQUE (market, symbol)
);

CREATE TABLE universes (
  code text PRIMARY KEY,
  name_en text NOT NULL,
  name_th text NOT NULL
);

CREATE TABLE universe_members (
  universe_code text REFERENCES universes(code),
  instrument_id integer REFERENCES instruments(id),
  valid_from date NOT NULL,
  valid_to   date,
  PRIMARY KEY (universe_code, instrument_id, valid_from)
);

CREATE TABLE prices_daily (
  instrument_id integer NOT NULL REFERENCES instruments(id),
  date       date NOT NULL,
  open       double precision NOT NULL CHECK (open > 0),
  high       double precision NOT NULL,
  low        double precision NOT NULL CHECK (low > 0),
  close      double precision NOT NULL CHECK (close > 0),
  adj_close  double precision NOT NULL CHECK (adj_close > 0),
  volume     bigint,
  source     text NOT NULL,
  quality_flag smallint NOT NULL DEFAULT 0,
  PRIMARY KEY (instrument_id, date),
  CHECK (high >= low)
);
CREATE INDEX ON prices_daily (date);

CREATE TABLE rates_daily (
  series     text NOT NULL,
  date       date NOT NULL,
  value      double precision NOT NULL,
  source     text NOT NULL,
  PRIMARY KEY (series, date)
);

CREATE TABLE fx_daily (
  pair       text NOT NULL,
  date       date NOT NULL,
  rate       double precision NOT NULL CHECK (rate > 0),
  source     text NOT NULL,
  PRIMARY KEY (pair, date)
);

CREATE TABLE quotes_latest (
  instrument_id integer PRIMARY KEY REFERENCES instruments(id),
  price double precision NOT NULL,
  open double precision, high double precision, low double precision,
  prev_close double precision,
  volume bigint,
  quoted_at timestamptz NOT NULL,
  fetched_at timestamptz NOT NULL DEFAULT now(),
  freshness text NOT NULL,
  source text NOT NULL
);

CREATE TABLE indicators_latest (
  instrument_id integer PRIMARY KEY REFERENCES instruments(id),
  as_of date NOT NULL,
  ema50 double precision, ema100 double precision, ema200 double precision,
  rsi14 double precision, vol_ratio20 double precision,
  ret_1d double precision, ret_1w double precision,
  ret_1m double precision, ret_ytd double precision,
  sources text[] NOT NULL DEFAULT '{}'
);

CREATE TABLE fundamentals (
  instrument_id integer REFERENCES instruments(id),
  as_of date NOT NULL,
  shares_outstanding double precision, eps_ttm double precision,
  equity double precision, debt double precision,
  roe double precision, debt_to_equity double precision,
  source text NOT NULL,
  PRIMARY KEY (instrument_id, as_of, source)
);

CREATE TABLE valuations_latest (
  instrument_id integer PRIMARY KEY REFERENCES instruments(id),
  as_of date NOT NULL,
  market_cap double precision,
  pe_ttm double precision, pb double precision, beta double precision,
  dividend_yield double precision,
  pays_dividend boolean,
  sources text[] NOT NULL DEFAULT '{}'
);

CREATE TABLE corporate_events (
  id bigserial PRIMARY KEY,
  instrument_id integer NOT NULL REFERENCES instruments(id),
  type text NOT NULL CHECK (type IN ('earnings','ex_dividend','dividend_pay','split')),
  event_date date NOT NULL,
  amount double precision, currency char(3),
  is_estimated boolean NOT NULL DEFAULT false,
  source text NOT NULL,
  UNIQUE (instrument_id, type, event_date)
);

CREATE TABLE data_gaps (
  instrument_id integer NOT NULL REFERENCES instruments(id),
  kind text NOT NULL CHECK (kind IN ('dividend')),
  gap_start date NOT NULL, gap_end date NOT NULL,
  missing_count smallint NOT NULL,
  source text NOT NULL,
  detected_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (instrument_id, kind, gap_start)
);

CREATE TABLE sentiment_daily (
  is_demo boolean NOT NULL DEFAULT false,
  kind text NOT NULL,
  date date NOT NULL,
  score double precision NOT NULL CHECK (score BETWEEN 0 AND 100),
  components jsonb NOT NULL DEFAULT '{}',
  sources text[] NOT NULL DEFAULT '{}',
  PRIMARY KEY (is_demo, kind, date)
);

CREATE TABLE strategy_families (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  name text NOT NULL,
  hypothesis text NOT NULL,
  external_trials integer NOT NULL DEFAULT 0 CHECK (external_trials >= 0),
  is_hidden boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE backtest_runs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  family_id uuid NOT NULL REFERENCES strategy_families(id),
  strategy text NOT NULL,
  instrument_ids integer[] NOT NULL,
  params jsonb NOT NULL,
  config jsonb NOT NULL,
  seed bigint NOT NULL,
  code_version text NOT NULL,
  data_hash text NOT NULL,
  metrics jsonb NOT NULL,
  equity jsonb,
  sources text[] NOT NULL DEFAULT '{}',
  purged_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE trials (
  id bigserial PRIMARY KEY,
  family_id uuid NOT NULL REFERENCES strategy_families(id),
  run_id uuid NOT NULL REFERENCES backtest_runs(id),
  config jsonb NOT NULL,
  config_hash text NOT NULL,
  data_hash text NOT NULL,
  code_version text NOT NULL,
  sharpe_per_period double precision,
  n_obs integer NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (family_id, config_hash, data_hash, code_version)
);

CREATE TABLE audit_reports (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  run_id uuid NOT NULL REFERENCES backtest_runs(id) ON DELETE CASCADE,
  verdict text NOT NULL CHECK (verdict IN
    ('INVALID','INCONCLUSIVE','NO_EVIDENCE','FRAGILE','EVIDENCE_FOUND')),
  gates jsonb NOT NULL,
  warnings jsonb NOT NULL DEFAULT '[]',
  config jsonb NOT NULL,
  n_trials integer NOT NULL,
  seed bigint NOT NULL,
  code_version text NOT NULL,
  data_hash text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE pair_scans (
  id bigserial PRIMARY KEY,
  scan_date date NOT NULL,
  universe_code text NOT NULL REFERENCES universes(code),
  y_id integer NOT NULL REFERENCES instruments(id),
  x_id integer NOT NULL REFERENCES instruments(id),
  corr double precision, coint_p double precision, coint_q double precision,
  hedge_ratio double precision, half_life double precision, z_last double precision,
  oos jsonb,
  sources text[] NOT NULL DEFAULT '{}',
  n_pairs_tested integer NOT NULL,
  code_version text NOT NULL,
  data_hash text NOT NULL,
  UNIQUE (scan_date, universe_code, y_id, x_id)
);

CREATE TABLE jobs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  kind text NOT NULL,
  scope text NOT NULL CHECK (scope IN ('owner','demo')),
  session_id text,
  status text NOT NULL CHECK (status IN
    ('queued','running','succeeded','failed','interrupted','cancelled')),
  progress real NOT NULL DEFAULT 0,
  request jsonb NOT NULL,
  result jsonb,
  sources text[] NOT NULL DEFAULT '{}',
  error_code text,
  created_at timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz,
  expires_at timestamptz
);

CREATE TABLE users (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  github_id bigint NOT NULL UNIQUE,
  role text NOT NULL CHECK (role IN ('owner','member')),
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE watchlists (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES users(id),
  name text NOT NULL
);
CREATE TABLE watchlist_items (
  watchlist_id uuid REFERENCES watchlists(id) ON DELETE CASCADE,
  instrument_id integer REFERENCES instruments(id),
  position smallint NOT NULL DEFAULT 0,
  PRIMARY KEY (watchlist_id, instrument_id)
);

CREATE TABLE portfolios (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES users(id),
  name text NOT NULL,
  base_currency char(3) NOT NULL DEFAULT 'THB'
);
CREATE TABLE holdings (
  portfolio_id uuid REFERENCES portfolios(id) ON DELETE CASCADE,
  instrument_id integer REFERENCES instruments(id),
  quantity numeric(24,8) NOT NULL CHECK (quantity >= 0),
  avg_cost numeric(24,8) NOT NULL CHECK (avg_cost >= 0),
  PRIMARY KEY (portfolio_id, instrument_id)
);

CREATE TABLE alerts (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES users(id),
  instrument_id integer NOT NULL REFERENCES instruments(id),
  type text NOT NULL,
  params jsonb NOT NULL,
  channels text[] NOT NULL DEFAULT '{web}',
  notify_provisional boolean NOT NULL DEFAULT false,
  is_enabled boolean NOT NULL DEFAULT true,
  is_armed boolean NOT NULL DEFAULT true,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE alert_events (
  id bigserial PRIMARY KEY,
  alert_id uuid NOT NULL REFERENCES alerts(id) ON DELETE CASCADE,
  bar_date date NOT NULL,
  is_provisional boolean NOT NULL DEFAULT false,
  snapshot jsonb NOT NULL,
  sources text[] NOT NULL DEFAULT '{}',
  delivery jsonb NOT NULL DEFAULT '{}',
  read_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (alert_id, bar_date, is_provisional)
);

CREATE TABLE news_items (
  id bigserial PRIMARY KEY,
  is_demo boolean NOT NULL DEFAULT false,
  url text NOT NULL UNIQUE,
  title text NOT NULL,
  publisher text NOT NULL,
  published_at timestamptz NOT NULL,
  summary text,
  symbols text[] NOT NULL DEFAULT '{}',
  source text NOT NULL
);
CREATE TABLE news_analyses (
  id bigserial PRIMARY KEY,
  news_id bigint NOT NULL REFERENCES news_items(id) ON DELETE CASCADE,
  model text NOT NULL, prompt_version text NOT NULL, locale char(2) NOT NULL,
  result jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (news_id, model, prompt_version, locale)
);

CREATE TABLE forward_tracks (
  run_id uuid PRIMARY KEY REFERENCES backtest_runs(id),
  started_at timestamptz NOT NULL DEFAULT now(),
  stopped_at timestamptz
);
CREATE TABLE forward_signals (
  id bigserial PRIMARY KEY,
  run_id uuid NOT NULL REFERENCES forward_tracks(run_id),
  signal_date date NOT NULL,
  target_weights jsonb NOT NULL,
  code_version text NOT NULL,
  data_hash text NOT NULL,
  recorded_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (run_id, signal_date)
);

CREATE TABLE ingest_runs (
  id bigserial PRIMARY KEY,
  is_demo boolean NOT NULL DEFAULT false,
  job text NOT NULL, provider text NOT NULL,
  status text NOT NULL CHECK (status IN ('running','succeeded','partial','failed')),
  expected integer, received integer,
  data_through date,
  error text,
  started_at timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz
);

CREATE TABLE llm_usage_daily (
  usage_day date NOT NULL,
  provider text NOT NULL,
  pool text NOT NULL CHECK (pool IN ('visitor','owner')),
  calls integer NOT NULL DEFAULT 0 CHECK (calls >= 0),
  input_tokens bigint NOT NULL DEFAULT 0,
  output_tokens bigint NOT NULL DEFAULT 0,
  PRIMARY KEY (usage_day, provider, pool)
);
CREATE TABLE llm_checks (
  id bigserial PRIMARY KEY,
  provider text NOT NULL, base_url text NOT NULL, model text NOT NULL,
  passed boolean NOT NULL,
  details jsonb NOT NULL DEFAULT '{}',
  checked_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE visitor_daily (
  usage_day date NOT NULL,
  visitor_hash text NOT NULL,
  kind text NOT NULL CHECK (kind IN ('ai','job')),
  used smallint NOT NULL DEFAULT 0 CHECK (used >= 0),
  PRIMARY KEY (usage_day, visitor_hash, kind)
);
CREATE TABLE usage_counters (
  day date NOT NULL,
  kind text NOT NULL CHECK (kind IN ('trade_check')),
  count integer NOT NULL DEFAULT 0 CHECK (count >= 0),
  PRIMARY KEY (day, kind)
);

CREATE FUNCTION reject_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION '% is append-only', TG_TABLE_NAME;
END $$;
CREATE TRIGGER trials_append_only BEFORE UPDATE OR DELETE ON trials
  FOR EACH ROW EXECUTE FUNCTION reject_change();
CREATE TRIGGER trials_no_truncate BEFORE TRUNCATE ON trials
  FOR EACH STATEMENT EXECUTE FUNCTION reject_change();
CREATE TRIGGER forward_append_only BEFORE UPDATE OR DELETE ON forward_signals
  FOR EACH ROW EXECUTE FUNCTION reject_change();
CREATE TRIGGER forward_no_truncate BEFORE TRUNCATE ON forward_signals
  FOR EACH STATEMENT EXECUTE FUNCTION reject_change();
"""


def upgrade() -> None:
    # Without parameters, so that psycopg accepts many statements and leaves % alone.
    op.get_bind().exec_driver_sql(SCHEMA, execution_options={"no_parameters": True})


def downgrade() -> None:
    raise NotImplementedError("there is no downgrade: it would delete the trials")
