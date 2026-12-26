# 04: Database

PostgreSQL 16 ขึ้นไป (Docker ตอนรันบนเครื่อง, Neon เมื่อ deploy) driver psycopg 3 จัดการ schema ด้วย Alembic เท่านั้น เวลาเป็น `timestamptz` (UTC) วันซื้อขายเป็น `date` ตามตลาดท้องถิ่น

## 1. ข้อมูลตลาด

```sql
CREATE TABLE instruments (
  id            serial PRIMARY KEY,
  symbol        text NOT NULL,              -- ใช้ในระบบ เช่น AAPL, BRK.B
  provider_ids  jsonb NOT NULL DEFAULT '{}',-- {"sec_edgar":"0000320193"} (CIK)
  name_en       text NOT NULL,
  name_th       text,
  asset_class   text NOT NULL CHECK (asset_class IN
                ('equity','index','etf','commodity','crypto','fx')),
  market        text NOT NULL,              -- US, TH (พัก), CRYPTO, DEMO
  currency      char(3) NOT NULL,
  sector        text,
  calendar      text NOT NULL,              -- XNYS, XBKK, 24/7, 24/5 (เดโม จันทร์–ศุกร์)
  periods_per_year smallint NOT NULL DEFAULT 252,
  lot_size      integer NOT NULL DEFAULT 1,
  is_demo       boolean NOT NULL DEFAULT false,
  is_active     boolean NOT NULL DEFAULT true,
  sources       text[] NOT NULL DEFAULT '{}', -- ที่มาของชื่อและ sector เช่น {wikipedia}, {manual}
  UNIQUE (market, symbol)
);

CREATE TABLE universes (
  code text PRIMARY KEY,                    -- SP500, SET50 (พัก), DEMO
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
  source     text NOT NULL,                 -- alpaca, synthetic (03 ข้อ 1)
  quality_flag smallint NOT NULL DEFAULT 0, -- 1 = open/close นอกช่วง, 2 = กระโดดเกิน 50%, 3 = ทั้งคู่
  PRIMARY KEY (instrument_id, date),
  CHECK (high >= low)
);
CREATE INDEX ON prices_daily (date);

CREATE TABLE rates_daily (                  -- อัตราดอกเบี้ย เป็น 0 หรือติดลบได้
  series     text NOT NULL,                 -- UST13W
  date       date NOT NULL,
  value      double precision NOT NULL,     -- ต่อปี 0.042 = 4.2%
  source     text NOT NULL,
  PRIMARY KEY (series, date)
);

CREATE TABLE fx_daily (
  pair       text NOT NULL,                 -- USDTHB = บาทต่อ 1 USD
  date       date NOT NULL,
  rate       double precision NOT NULL CHECK (rate > 0),
  source     text NOT NULL,                 -- ecb, fed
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

CREATE TABLE indicators_latest (            -- ตาราง F-02 และ heatmap F-01 นิยามใน 06 ข้อ 2 และ 2.1
  instrument_id integer PRIMARY KEY REFERENCES instruments(id),
  as_of date NOT NULL,
  ema50 double precision, ema100 double precision, ema200 double precision,
  rsi14 double precision, vol_ratio20 double precision,
  ret_1d double precision, ret_1w double precision,
  ret_1m double precision, ret_ytd double precision,
  sources text[] NOT NULL DEFAULT '{}'
);

CREATE TABLE fundamentals (                 -- ค่าจากงบล้วน ห้ามมีค่าที่ใช้ราคา
  instrument_id integer REFERENCES instruments(id),
  as_of date NOT NULL,
  shares_outstanding double precision, eps_ttm double precision,
  equity double precision, debt double precision,
  roe double precision, debt_to_equity double precision,
  source text NOT NULL,                     -- sec_edgar, finnhub, synthetic
  class_shares double precision,            -- หุ้นของคลาสที่ symbol นี้แทน
  common_equity double precision,           -- equity หักหุ้นบุริมสิทธิ์
  common_income_ttm double precision,       -- กำไร 12 เดือนของผู้ถือหุ้นสามัญ
  accession text,                           -- เลขงบที่ใช้ NULL = เดโม หรือยังไม่มีงบ
  filed_at date,                            -- วันที่ยื่นงบ
  shares_as_of date,                        -- วันที่ของจำนวนหุ้นบนหน้าปก
  notes jsonb NOT NULL DEFAULT '{}',        -- เหตุผลที่ว่างและคำเตือนรายค่า
  PRIMARY KEY (instrument_id, as_of, source)
);

CREATE TABLE share_approvals (              -- การอนุมัติจำนวนหุ้น เพิ่มแถวได้อย่างเดียว (03 ข้อ 3.6)
  id            bigserial PRIMARY KEY,
  instrument_id integer NOT NULL REFERENCES instruments(id),
  decision      text NOT NULL CHECK (decision IN ('approved','revoked')),
  decided_by    text NOT NULL CHECK (decided_by IN ('owner','system')),
  decided_at    timestamptz NOT NULL DEFAULT now(),
  accession     text NOT NULL,              -- งบที่ตัดสิน
  cover_shares  double precision NOT NULL,  -- จำนวนบนหน้าปก
  cover_as_of   date NOT NULL,              -- วันที่บนหน้าปก
  use_shares    double precision NOT NULL CHECK (use_shares > 0), -- จำนวนที่ใช้
  ratios        text NOT NULL DEFAULT 'ok' CHECK (ratios IN ('ok','after_merger')),
  unvested_shares double precision,         -- มีค่า = เตือน
  other_day     date,                       -- วันของจำนวนที่หัก ถ้าไม่ใช่วันเดียวกับหน้าปก
  method        text NOT NULL,              -- วิธีคิดหรือเหตุผล
  url           text NOT NULL,              -- ลิงก์งบใน SEC
  CHECK (use_shares <= cover_shares),
  CHECK (decision = 'approved' OR decided_by = 'owner')
);
CREATE INDEX ON share_approvals (instrument_id);

CREATE TABLE valuations_latest (            -- ค่าที่ผสมราคา คำนวณใหม่ได้เสมอ
  instrument_id integer PRIMARY KEY REFERENCES instruments(id),
  as_of date NOT NULL,
  market_cap double precision,
  pe_ttm double precision, pb double precision, beta double precision,
  dividend_yield double precision,          -- 0.035 = 3.5%
  pays_dividend boolean,                    -- NULL = ไม่ทราบ
  sources text[] NOT NULL DEFAULT '{}',     -- เช่น {alpaca,sec_edgar}
  class_market_cap double precision,        -- class_shares × ราคา ใช้กับช่อง heatmap
  notes jsonb NOT NULL DEFAULT '{}'         -- เหตุผลและคำเตือนที่ตามมาจากงบ
);

CREATE TABLE corporate_events (
  id bigserial PRIMARY KEY,
  instrument_id integer NOT NULL REFERENCES instruments(id),
  type text NOT NULL CHECK (type IN
                ('earnings','ex_dividend','dividend_pay','split','spin_off','stock_dividend')),
  event_date date NOT NULL,
  amount double precision, currency char(3),
  is_estimated boolean NOT NULL DEFAULT false,
  source text NOT NULL,
  UNIQUE (instrument_id, type, event_date)
);

CREATE TABLE data_gaps (                    -- งวดปันผลที่อาจขาด และวันที่ไม่มีราคา (03 ข้อ 3.4–3.5)
  instrument_id integer NOT NULL REFERENCES instruments(id),
  kind text NOT NULL CHECK (kind IN ('dividend','price')),
  gap_start date NOT NULL, gap_end date NOT NULL,
  missing_count smallint NOT NULL,
  source text NOT NULL,
  detected_at timestamptz NOT NULL DEFAULT now(),
  attempts smallint NOT NULL DEFAULT 0,     -- ผ่านรอบขอซ้ำมาแล้วกี่รอบ ใช้กับ price
  PRIMARY KEY (instrument_id, kind, gap_start)
);

CREATE TABLE sentiment_daily (
  is_demo boolean NOT NULL DEFAULT false,
  kind text NOT NULL,                       -- crypto_fng, qts_us
  date date NOT NULL,
  score double precision NOT NULL CHECK (score BETWEEN 0 AND 100),
  components jsonb NOT NULL DEFAULT '{}',
  sources text[] NOT NULL DEFAULT '{}',
  PRIMARY KEY (is_demo, kind, date)
);
```

### `amount` ใน `corporate_events`

| `type` | `amount` |
|---|---|
| `ex_dividend`, `dividend_pay` | เงินต่อหุ้นตามที่แหล่งให้ รวมทุกรายการของวันเดียวกัน |
| `split` | หุ้นใหม่ต่อหุ้นเดิม (4:1 = 4, รวมหุ้น 1:10 = 0.1) หลายรายการในวันเดียวคูณกัน `currency` ว่าง |
| `spin_off` | หุ้นของบริษัทใหม่ต่อหุ้นเดิม `currency` ว่าง |
| `stock_dividend` | หุ้นหลังจ่ายต่อหุ้นก่อนจ่าย (จ่าย 5% = 1.05) `currency` ว่าง |

### คอลัมน์ของงบจาก SEC
หลักฐานของคลาสอยู่ใน `data/reference/` (03 ข้อ 5) ส่วนการอนุมัติอยู่ใน `share_approvals` ซึ่งห้ามแก้หรือลบเหมือน `trials` การยกเลิกคือเพิ่มแถว `revoked`
- `as_of` คือวันสิ้นงวดของงบ, `shares_outstanding` คือหุ้นทั้งบริษัทในหน่วยของคลาสที่ symbol นี้แทน, `class_shares` รวมคลาสที่ไม่ได้ซื้อขายซึ่งนับเข้าตัวนี้, `equity` เป็นของบริษัทแม่และรวมหุ้นบุริมสิทธิ์ และ `market_cap` คือทั้งบริษัท
- **เก็บตามที่งบรายงาน** ไม่ปรับ split ที่เกิดหลังงบ `shares_as_of` กับ `filed_at` ใช้ตัดสินตอนคำนวณอัตราส่วน (06 ข้อ 3)
- บริษัทที่อ่านแล้วแต่ไม่มีค่า มีแถวที่ค่าเป็น `NULL` พร้อมเหตุผล (`accession` และ `filed_at` ว่างเมื่อ CIK ใหม่ยังไม่มีงบ) บริษัทที่อ่านไม่สำเร็จเก็บแถวเดิมไว้
- เดโม: `accession`, `filed_at` และ `shares_as_of` เป็น `NULL` คอลัมน์อื่นคำนวณจากบริษัทที่มีคลาสเดียวและไม่มีหุ้นบุริมสิทธิ์ P/E ที่ว่างเพราะขาดทุนมีเหตุผล `EPS_NOT_POSITIVE`

**รูปแบบ `notes`:** key คือชื่อคอลัมน์ รวม `pe_ttm` และ `pb` ซึ่งงบบอกเงื่อนไขไว้ก่อนมีราคา

```json
{
  "debt": {"empty": "NONCURRENT_ONLY"},
  "debt_to_equity": {"empty": "NONCURRENT_ONLY"},
  "pb": {"warnings": [{"code": "UNVESTED_SHARES", "args": {"shares": 710200000, "share": 0.18}}]}
}
```

- ค่าที่ว่างต้องมี `empty` เสมอ และไม่พบข้อมูลต้องแยกจาก 0 คำเตือนใช้รูปแบบ `code` กับ `args` เดียวกับ 05 ข้อ 6
- **D/E และหนี้ที่มีค่า** ต้องมี `DEBT_MAY_BE_INCOMPLETE` ทุกแถวที่ `source` เป็น `sec_edgar` และ API ใส่ให้ทุกค่าที่แสดงรวมเดโม แม้แถวนั้นไม่ได้เก็บคำเตือนไว้ (05 ข้อ 2)
- `shares_outstanding` ที่รออนุมัติ ทั้งที่ว่าง (`FAR_FROM_AVERAGE`, `APPROVAL_EXPIRED`, `APPROVAL_REVOKED`) และที่ใช้จำนวนเดิม (คำเตือน `SHARES_WAIT_FOR_APPROVAL`) มี `cover`, `cover_as_of`, `average`, `proposed`, `method`, `url` และ `last_approved` ให้เจ้าของตรวจ และมี `cover_to_balance` เมื่อหน้าปกต่างจากงบดุล 2–10%
- `equity` ที่หัก NCI มี `total` และ `left_out` ส่วนที่ขัดกันมี `lines`

## 2. งานวิเคราะห์

```sql
CREATE TABLE strategy_families (            -- ขอบเขตการนับจำนวนครั้งที่ลอง
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  name text NOT NULL,
  hypothesis text NOT NULL,                 -- ต้องกรอกก่อนรัน
  external_trials integer NOT NULL DEFAULT 0 CHECK (external_trials >= 0), -- ลองที่อื่นมาแล้วกี่แบบ
  is_hidden boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE backtest_runs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  family_id uuid NOT NULL REFERENCES strategy_families(id),
  strategy text NOT NULL,
  instrument_ids integer[] NOT NULL,
  params jsonb NOT NULL,
  config jsonb NOT NULL,                    -- start, end, costs, rf ดูข้อ 5
  seed bigint NOT NULL,
  code_version text NOT NULL,               -- hash ของซอร์ส quanttouchstone ดูข้อ 5
  data_hash text NOT NULL,
  metrics jsonb NOT NULL,
  equity jsonb,                             -- ลดเหลือไม่เกิน 600 จุดสำหรับกราฟ
  sources text[] NOT NULL DEFAULT '{}',     -- ทุกแหล่งที่ใช้คำนวณ
  purged_at timestamptz,                    -- ลบส่วนที่มีราคาแล้ว (ข้อ 7)
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE trials (                       -- ลบไม่ได้ ใช้คิด DSR
  id bigserial PRIMARY KEY,
  family_id uuid NOT NULL REFERENCES strategy_families(id),
  run_id uuid NOT NULL REFERENCES backtest_runs(id), -- run ที่ทำให้เกิดแถวนี้
  config jsonb NOT NULL,                    -- รูปแบบมาตรฐาน ดูข้อ 5
  config_hash text NOT NULL,                -- SHA-256 ของ config
  data_hash text NOT NULL,
  code_version text NOT NULL,
  sharpe_per_period double precision,       -- NULL เมื่อคำนวณไม่ได้ แต่ยังนับเป็น 1 ครั้ง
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
  warnings jsonb NOT NULL DEFAULT '[]',     -- [{code, args}] ดู 05 ข้อ 6
  config jsonb NOT NULL,                    -- เกณฑ์ทุกด่าน จำนวนรอบ S ของ PBO และ g2_cuts
  n_trials integer NOT NULL,                -- N ที่ใช้ รวม external_trials
  seed bigint NOT NULL,
  code_version text NOT NULL,
  data_hash text NOT NULL,                  -- ดูข้อ 5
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
  session_id text,                          -- เดโมเท่านั้น NULL = ผลตัวอย่างกลางจาก qts demo build
  status text NOT NULL CHECK (status IN
    ('queued','running','succeeded','failed','interrupted','cancelled')),
  progress real NOT NULL DEFAULT 0,
  request jsonb NOT NULL,
  result jsonb,
  sources text[] NOT NULL DEFAULT '{}',
  error_code text,
  created_at timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz,
  expires_at timestamptz                    -- เดโม 24 ชั่วโมง ผลตัวอย่างกลางเป็น NULL
);
```

## 3. ข้อมูลของ owner

ตอนนี้มีผู้ใช้คนเดียวคือ owner แต่ผูกข้อมูลกับ `users` ตั้งแต่แรก เพื่อไม่ต้องย้ายข้อมูลเมื่อเพิ่มผู้ใช้ในเฟส D

```sql
CREATE TABLE users (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  github_id bigint NOT NULL UNIQUE,         -- v1 มีแถวเดียว ตรงกับ OWNER_GITHUB_ID
  role text NOT NULL CHECK (role IN ('owner','member')), -- member ใช้ในเฟส D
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
  sources text[] NOT NULL DEFAULT '{}',     -- ใช้เลือกว่าส่งรายละเอียดได้ไหม (10 ข้อ 4)
  delivery jsonb NOT NULL DEFAULT '{}',     -- {"email":"sent","discord":"failed"}
  read_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (alert_id, bar_date, is_provisional)
);
```

## 4. ข่าว Forward test และระบบ

```sql
CREATE TABLE news_items (
  id bigserial PRIMARY KEY,
  is_demo boolean NOT NULL DEFAULT false,
  url text NOT NULL UNIQUE,
  title text NOT NULL,
  publisher text NOT NULL,
  published_at timestamptz NOT NULL,
  summary text,                             -- เฉพาะที่ API ให้มา ไม่เกิน 500 ตัวอักษร
  symbols text[] NOT NULL DEFAULT '{}',
  source text NOT NULL                      -- finnhub, synthetic
);
CREATE TABLE news_analyses (                -- เฉพาะข่าวที่ is_demo = true มีแถวตั้งแต่เฟส 4
  id bigserial PRIMARY KEY,
  news_id bigint NOT NULL REFERENCES news_items(id) ON DELETE CASCADE,
  model text NOT NULL, prompt_version text NOT NULL, locale char(2) NOT NULL,
  result jsonb NOT NULL,                    -- รูปแบบใน 08 ข้อ 10 รวม translated_title และ translated_summary (locale en เป็น null)
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (news_id, model, prompt_version, locale)
);

CREATE TABLE forward_tracks (               -- run ที่เลือกติดตามล่วงหน้า (F-23)
  run_id uuid PRIMARY KEY REFERENCES backtest_runs(id),
  started_at timestamptz NOT NULL DEFAULT now(),
  stopped_at timestamptz
);
CREATE TABLE forward_signals (              -- INSERT อย่างเดียว
  id bigserial PRIMARY KEY,
  run_id uuid NOT NULL REFERENCES forward_tracks(run_id),
  signal_date date NOT NULL,
  target_weights jsonb NOT NULL,
  code_version text NOT NULL,
  data_hash text NOT NULL,                  -- ข้อมูลที่ใช้คิดสัญญาณวันนั้น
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

CREATE TABLE llm_usage_daily (              -- โควตารวมของ key เจ้าของ (08 ข้อ 3)
  usage_day date NOT NULL,                  -- วันตามเวลารีเซ็ตของผู้ให้บริการ
  provider text NOT NULL,                   -- gemini, openrouter หรือ host ของ custom
  pool text NOT NULL CHECK (pool IN ('visitor','owner')),
  calls integer NOT NULL DEFAULT 0 CHECK (calls >= 0),
  input_tokens bigint NOT NULL DEFAULT 0,
  output_tokens bigint NOT NULL DEFAULT 0,
  PRIMARY KEY (usage_day, provider, pool)
);
CREATE TABLE llm_checks (                   -- ผลของ qts ai check ไม่มี key
  id bigserial PRIMARY KEY,
  provider text NOT NULL, base_url text NOT NULL, model text NOT NULL,
  passed boolean NOT NULL,
  details jsonb NOT NULL DEFAULT '{}',
  checked_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE visitor_daily (                -- เฟส D ลบเมื่อเก่ากว่า 2 วัน
  usage_day date NOT NULL,                  -- วันเดียวกับ llm_usage_daily
  visitor_hash text NOT NULL,               -- HMAC ของ IP รายวัน ไม่เก็บ IP
  kind text NOT NULL CHECK (kind IN ('ai','job')),
  used smallint NOT NULL DEFAULT 0 CHECK (used >= 0),
  PRIMARY KEY (usage_day, visitor_hash, kind)
);
CREATE TABLE usage_counters (               -- ตัวนับรวม ไม่มีข้อมูลบุคคล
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
CREATE TRIGGER share_approvals_append_only BEFORE UPDATE OR DELETE ON share_approvals
  FOR EACH ROW EXECUTE FUNCTION reject_change();
CREATE TRIGGER share_approvals_no_truncate BEFORE TRUNCATE ON share_approvals
  FOR EACH STATEMENT EXECUTE FUNCTION reject_change();
```

`trials` และ `forward_signals` แก้หรือลบไม่ได้ จึงลบ `strategy_families` หรือ `backtest_runs` ที่มี trials ไม่ได้ ใช้ `is_hidden` แทน

## 5. กฎ
- คำขอที่ไม่ใช่ owner ต้องกรอง `is_demo = true` ที่ชั้น repository จุดเดียว มี test บังคับ ตารางที่ไม่มีคอลัมน์นี้ต้องกรองผ่าน `instruments.is_demo` ส่วน `pair_scans` กรองผ่าน `universe_code = 'DEMO'`
- **จุดเดียวนั้นคือ `Reader` ใน `app/db/read.py`:** วางตารางที่กรองแล้วไว้หน้าทุก query ในชื่อเดิมของตาราง query จึงมองไม่เห็นแถวของอีกฝั่งแม้ลืมกรอง ตารางที่ยังไม่มีตัวกรองอ่านไม่ได้เลย และ query ที่ระบุ schema, มี comment หรือเขียนตารางในรูปแบบที่ตัวตรวจไม่รู้จักถูกปฏิเสธก่อนถึงฐานข้อมูล รวมตัวอักษรที่ไม่ใช่ ASCII นอกข้อความในเครื่องหมายคำพูด และฟังก์ชันที่ไม่อยู่ในรายการที่อนุญาต (`count`, `max`, `min`, `sum`, `upper`) เพราะบางฟังก์ชันอ่านตารางจากข้อความได้ เช่น `query_to_xml` อ่านอย่างเดียว และทุก query ในคำขอเดียวเห็นข้อมูลชุดเดียวกัน
- owner เห็นเฉพาะข้อมูลจริง เปิดโหมดเดโมเองได้โดยหน้าเว็บส่งคำขอแบบเดโม (ไม่แนบ token) ยกเว้น AI ซึ่งใช้ token ของ owner แต่ขอบเขตข้อมูลตาม 08 ข้อ 5
- **เขียนผ่านสองตัวเขียนใน `app/db/jobs.py`:** `DemoWriter` มีเฉพาะคำสั่งที่เขียน `jobs` ของ session ตัวเอง ส่วน `OwnerWriter` เขียน `strategy_families`, `backtest_runs`, `trials`, `audit_reports` และ `jobs` เดโมจึงเขียนตารางของ owner ไม่ได้แม้โค้ดเรียกผิด
- ข้อมูลของ owner ทุก query กรองด้วย `user_id` ยกเว้น `strategy_families`, `backtest_runs`, `trials`, `audit_reports` และ `jobs` ซึ่งไม่มีคอลัมน์นี้: สี่ตารางแรกเป็นของ owner ทั้งหมด ส่วน `jobs` กรองด้วย `scope`
- **งานที่เลย `expires_at`** อ่าน รัน และนับไม่ได้ทันที ไม่ต้องรอ `qts daily` ลบ งานของเดโมใน family หมดอายุพร้อม family ผลตัวอย่างกลาง (`expires_at` เป็น `NULL`) ไม่หมดอายุ
- **`backtest_runs.id` เท่ากับ `jobs.id` ของงานที่สร้าง** ทั้ง owner และเดโม จึงหาผลได้หลังล้าง `jobs.result` `audit_reports.id` ใช้กฎเดียวกัน และแหล่งข้อมูลของรายงานอยู่ใน `jobs.sources` ของงานนั้น
- **`sources`:** ตารางที่คำนวณต่อต้องใส่ทุกแหล่งที่ใช้ รวมแหล่งของข้อมูลต้นทางที่คำนวณมาอีกชั้น ค่าว่างแปลว่าไม่รู้จัก สิทธิ์ใช้แบบที่เข้มที่สุดในรายการ: มี `alpaca`, `finnhub` หรือค่าที่ไม่รู้จักแม้แหล่งเดียว ถือว่าส่งให้ AI และเผยแพร่ไม่ได้
- **ข้อมูลที่ลบไม่ได้ห้ามมีราคา:** `trials` และ `forward_signals` เก็บได้เฉพาะ config, น้ำหนัก, hash และ Sharpe ห้ามเก็บราคา ชุดผลตอบแทน หรือมูลค่า `backtest_runs.metrics` และ `audit_reports.gates` เก็บได้เฉพาะค่าสรุป ไม่เก็บชุดรายวันหรือราคา ชุดรายวันทั้งของกลยุทธ์และ buy & hold อยู่ใน `backtest_runs.equity` เท่านั้น เพราะ `qts purge` ล้างเฉพาะคอลัมน์นั้น
- `trials.config` เป็น JSON เรียง key ไม่มีช่องว่าง ประกอบด้วย `strategy`, `params`, `instrument_ids` (เรียงแล้ว), `start`, `end`, `costs`, `rf` (`{"series":"UST13W"}` หรือ `{"annual":0.02}`) และ `seed` (เฉพาะกลยุทธ์สุ่ม) `config_hash` คือ SHA-256 ของข้อความนี้
- **`backtest_runs.config`** มี `start`, `end`, `costs` และ `rf` รูปแบบเดียวกับ `trials.config` ส่วน `strategy`, `params`, `instrument_ids` และ `seed` อยู่ในคอลัมน์ของตัวเอง รวมกันแล้วต้องได้ config และ `config_hash` เดียวกับ `trials` ของ run นั้น (`seed` นับเฉพาะกลยุทธ์สุ่ม) เพราะการนับเพื่อนบ้านของ sensitivity ต้องสร้าง config ของ run กลับมา
- **แปลงชนิดก่อน hash:** พารามิเตอร์ที่กลยุทธ์ประกาศเป็นจำนวนเต็มเก็บเป็นจำนวนเต็ม ที่เหลือรวม `costs` และ `rf` เก็บเป็นทศนิยม ปัด 10 ตำแหน่ง `k = 2` กับ `k = 2.0` จึงได้ `2.0` และ hash เดียวกัน (ตัวอย่างใน 12 ข้อ 5)
- **`code_version`** = 12 ตัวแรกของ SHA-256 ของไฟล์ `.py` ทุกไฟล์ใน package `quanttouchstone` เรียงตาม path แต่ละไฟล์ใส่ path, ไบต์ `0`, เนื้อหา, ไบต์ `0` โดย path สัมพัทธ์จากโฟลเดอร์ package และใช้ `/` เช่น `audit/gates.py` เนื้อหาแปลง CRLF เป็น LF ก่อน โค้ดชุดเดียวกันจึงได้ค่าเดียวกันทุกเครื่องและใน Docker คิดครั้งเดียวตอนเริ่ม process ไม่ใช้ git SHA เพราะโค้ดที่แก้แต่ยังไม่ commit จะได้ SHA เดิม
- **`N`** = จำนวน `config_hash` ที่ไม่ซ้ำใน family + `external_trials` ไม่ใช่จำนวนแถว
- รันซ้ำที่ config, ข้อมูล และเวอร์ชันโค้ดเหมือนเดิมไม่เพิ่มแถว (`ON CONFLICT DO NOTHING`) ถ้าข้อมูลหรือโค้ดเปลี่ยนให้เพิ่มแถวใหม่ แถวเก่าอยู่เป็นประวัติ และ `N` ไม่เพิ่ม
- **ค่าของแต่ละ config ใช้แถวที่ `data_hash` และ `code_version` ตรงกับปัจจุบัน** ห้ามเลือกด้วย "แถวล่าสุด" เพราะเมื่อข้อมูลหรือโค้ดกลับไปเป็นชุดเดิม (A → B → A) แถวล่าสุดยังเป็นของ B ถ้าไม่มีแถวที่ตรงให้คำนวณใหม่แล้วเพิ่มแถว
- audit สร้างผลตอบแทนของทุก config ใน family ใหม่จาก `config` ด้วยข้อมูลและโค้ดปัจจุบัน เพิ่มแถวให้ config ที่ยังไม่มีแถวตรงกัน (`run_id` คือ run ที่กำลังตรวจ) แล้วใช้ชุดนี้ทั้ง family
- **เปลี่ยนไปใช้ชุดจาก sensitivity (07 ข้อ 5.2):** ตอน `POST /backtests` ให้ดูแต่ละชุดในคำขอ รวมชุดใน `grid` ตามลำดับ
  1. ถ้า `strategy`, `instrument_ids` และ `params` ของชุดนั้น **มีอยู่ใน `trials` ของ family ก่อนคำขอนี้แล้ว** ข้ามกฎนี้ เพราะผู้ใช้ไม่ได้เปลี่ยนไปใช้ชุดใหม่ การรันซ้ำด้วย config เดิมจึงไม่เพิ่ม `N` แม้ข้อมูลหรือโค้ดเปลี่ยน ส่วนการเปลี่ยนช่วงเวลา ต้นทุน หรือ rf ได้ `config_hash` ใหม่ จึงเพิ่ม `N` เฉพาะชุดที่ขอ ไม่รวมเพื่อนบ้าน
  2. ถ้าเป็นชุดใหม่และตรงกับเพื่อนบ้านของ run ใน family ที่เคยรัน sensitivity หรือ audit สำเร็จ ให้เขียนเพื่อนบ้านทั้งหมดของ run นั้นลง `trials` ด้วย โดยใช้ช่วงเวลา ต้นทุน และ rf ของ run นั้น

  **"เคยรันสำเร็จ" ดู ณ ตอนกดรัน** งาน backtest จำ run ที่ทำให้ต้องนับไว้ใน `jobs.request.counted_runs` ผลตรวจที่เสร็จระหว่างรอคิวไม่ถูกนับกับงานนั้น เพราะผู้ใช้ยังไม่เห็นตอนกด จำนวนจึงตรงกับ preview

  รายชื่อเพื่อนบ้านคิดใหม่จากกติกาใน 07 ได้ จึงไม่ต้องเก็บ ส่วนการเคยรันดูจาก `jobs` (`kind = 'sensitivity'` โดย `request` เก็บ `{"run_id": "…"}`) และ `audit_reports.run_id` จึงห้ามลบงาน sensitivity ของ owner
- **`N` ของ audit** คือ `N` ตอนงานเริ่ม รวมงานที่อยู่ก่อนหน้าในคิว ค่าที่ใช้อยู่ใน `audit_reports.n_trials` เปิดรายงานเก่าที่ family มี trial เพิ่มแล้วได้คำเตือน `TRIALS_ADDED_SINCE` และถ้าข้อมูลของ config ชุดเดิมเปลี่ยนได้ `DATA_CHANGED` ห้ามแก้คำตัดสินเดิม
- เตือน `DATA_CHANGED` เมื่อ `backtest_runs.data_hash` ของ run ที่เปิดดูไม่ตรงกับข้อมูลปัจจุบัน กดรันใหม่จะได้ run ใหม่ที่ไม่มีคำเตือน ส่วน run เก่าคงคำเตือนไว้ ถ้าไม่มีราคาหรือ rf ในช่วงของ run ให้เทียบ เตือน `DATA_NOT_COMPARED` แทนและยังเปิดดูได้
- **ผลของ backtest ในเดโม** เก็บใน `jobs.result` เป็น `{"run": {คอลัมน์ของ backtest_runs}, "trials": [{คอลัมน์ของ trials}]}` จึงใช้โค้ดนับ `N` ชุดเดียวกับ owner ส่วนผลของ audit เป็น `{"report": {คอลัมน์ของ audit_reports}, "trials": [...]}` โดย `trials` มีเฉพาะแถวที่ต้องเพิ่มเพราะข้อมูลหรือโค้ดเปลี่ยน
- **walk-forward และ sensitivity ไม่มีตาราง** ผลอยู่ใน `jobs.result` ทั้งเดโมและ owner มีเฉพาะค่าสรุปของแต่ละช่วง ไม่มีชุดรายวัน ของ owner ถูก `qts purge` ล้าง
- **Monte Carlo ทั้ง 5 ชนิดไม่มีตาราง** ใช้กฎเดียวกัน `jobs.kind` คือชื่อชนิด ไม่มีชนิดใดนับเป็น trial งานเดโมที่เกี่ยวกับ run หมดอายุพร้อม family ส่วน `price` ไม่ผูกกับ family จึงหมดอายุ 24 ชั่วโมงหลังกด ผลของ `price` เท่านั้นที่มีราคา
- **`jobs.request`** ไม่ถูก `qts purge` ล้าง จึงห้ามมีราคาหรือวันที่ของช่วงปันผลที่ขาด (`DIVIDEND_GAP`) ข้อยกเว้นเดียวคือ `target_price` ของ `price` ซึ่ง `qts purge` ลบออก และ `with_target` ที่เหลืออยู่บอกว่างานนั้นเคยมีเป้าหมาย `audit_reports.warnings` ใช้กฎเดียวกัน คำเตือนนี้คิดใหม่ทุกครั้งที่เปิด run หรือรายงาน
- `audit_reports.data_hash` คือ SHA-256 ของคู่ `config_hash:data_hash` ทุก config ใน family เรียงตาม `config_hash` คั่นแต่ละคู่ด้วยขึ้นบรรทัดใหม่ (`\n`) ไม่มีตัวปิดท้าย เข้ารหัส UTF-8 ค่าอ้างอิงอยู่ใน 12 ข้อ 5
- **ตัวเลขต้องเป็นค่าจริง:** ทุกการเขียนผ่านชั้นกลางใน `app.db` ซึ่งปฏิเสธ `NaN` และ infinity ในทุกคอลัมน์ตัวเลข รวมตัวเลขใน `jsonb` เพราะ PostgreSQL ยอมรับ `NaN` แม้มี `CHECK (open > 0)` ค่าที่ไม่มีให้เป็น `NULL` ข้อความ error บอกตารางและคอลัมน์ ห้ามมีค่าของข้อมูล
- ห้ามเก็บ: API key ของเจ้าของทุกชนิด, ไฟล์ CSV ของ Trade Check, เนื้อหาแชท, IP ของผู้เยี่ยมชม
- ข้อมูลดิบระหว่างวันไม่เก็บย้อนหลัง
- key ของผู้ใช้แต่ละคนในเฟส D เป็นข้อยกเว้น ต้องเข้ารหัสตาม 08 ข้อ 4 ยังไม่มีตารางใน v1
- ข่าวเก็บ 90 วัน (เริ่มลบในเฟส 4) งานเดโมลบเมื่อเลย `expires_at` ใน `qts daily` (10 ข้อ 5)

## 6. ขนาดโดยประมาณ
S&P 500 ตั้งแต่ 2016 ≈ 1.39 ล้านแถว ประมาณ 180–220 MB รวม index อยู่ในเครื่องเจ้าของเท่านั้น ส่วน Neon (`hosted`) มีข้อมูลจำลองและแหล่งราชการ จึงเล็กกว่า 1 GB มาก หน้า F-19 แสดงขนาดและเตือนเมื่อเกิน 700 MB

## 7. ลบข้อมูลของแหล่งที่เลิกใช้
คำสั่งเดียว รันบนเครื่องเจ้าของ:

```bash
qts purge --source alpaca
```

`--dry-run` แสดงจำนวนแถวและไฟล์โดยไม่ลบ ถ้าไม่ใส่ `--yes` ต้องพิมพ์ชื่อแหล่งเพื่อยืนยัน ใช้กับ `finnhub` ได้ด้วย เพราะต้องลบเมื่อเลิกสมัครเหมือนกัน (0002) ต้องลบ Alpaca ให้เสร็จภายใน 5 วันทำการหลังเลิกใช้ (0004)

แถวของข้อมูลที่คำนวณต่อเข้าข่ายเมื่อ `sources` มีแหล่งนี้ หรือว่างและไม่ใช่เดโม

| ส่วน | ทำอะไร |
|---|---|
| `prices_daily`, `quotes_latest`, `corporate_events`, `data_gaps`, `fundamentals`, `news_items` | ลบแถวที่ `source` ตรง |
| `indicators_latest`, `valuations_latest`, `sentiment_daily`, `pair_scans`, `alert_events` | ลบแถวที่เข้าข่าย |
| `backtest_runs` | `equity` เป็น `NULL` และใส่ `purged_at` แถวยังอยู่เพราะ `trials` อ้างถึง |
| `audit_reports` | คงไว้ มีเฉพาะค่าสรุปตามกฎข้อ 5 |
| `jobs` ของ owner | `result` เป็น `NULL` และเอา `target_price` ออกจาก `request` ทุกสถานะ รวมงานที่ล้มเหลว ถูกยกเลิก ถูกตัด และรอคิว แถวและส่วนที่เหลือของ `request` ยังอยู่ เพราะใช้นับเพื่อนบ้านของ sensitivity |
| `trials`, `forward_signals` | ลบไม่ได้ และไม่มีราคาตามกฎข้อ 5 |
| `ingest_runs`, `share_approvals` และตารางที่เหลือ | คงไว้ รายชื่อพร้อมเหตุผลอยู่ใน `pipelines/jobs/purge.py` |
| ไฟล์ | `data/raw/<แหล่ง>/`, `data/raw/<แหล่ง>_…/` (เช่น `alpaca_spike`) และไฟล์ใน `data/snapshots/` กับ `data/private/` ที่ `manifest.json` ระบุแหล่งนี้ แม้มีแหล่งอื่นด้วย |
| ไฟล์ที่ไม่ระบุแหล่ง | **ไม่ลบ** พิมพ์โฟลเดอร์ จำนวน และวิธีจัดการ แล้วคืน exit code `3` |
| ฐานข้อมูลทดลอง | ลบเมื่อแหล่งคือ `alpaca` และฐานมีเครื่องหมายของ `qts trial` เท่านั้น ถ้าไม่มีเครื่องหมายให้บอกและคืน `3` |
| `backups/` | `qts backup` ไม่มีข้อมูลตลาดอยู่แล้ว (10 ข้อ 8) คำสั่งแจ้งถ้าพบไฟล์อื่นในโฟลเดอร์ ไม่ลบให้เอง |

- **โฟลเดอร์ใน `data/raw/`:** ชื่อบอกแหล่ง คือชื่อแหล่งเองหรือขึ้นต้นด้วย `<แหล่ง>_` โฟลเดอร์ของแหล่งอื่นที่รู้จัก (`KNOWN` ใน `pipelines/jobs/purge.py` เช่น `sec_edgar`, `yfinance_spike`, `gemini_spike`) ไม่ลบและไม่เตือน ชื่ออื่นถือเป็นไฟล์ที่ไม่ระบุแหล่ง เว้นแต่มี `manifest.json` ระบุไว้
- **ระบุแหล่งของไฟล์:** `manifest.json` ในโฟลเดอร์มี `{"sources": ["alpaca", …]}` มีผลกับโฟลเดอร์ย่อยด้วย เว้นแต่โฟลเดอร์ย่อยมีไฟล์ของตัวเอง ถ้าอ่านไม่ได้หรือรายการว่างถือว่าไม่ระบุแหล่ง คำสั่งที่เขียนไฟล์ลง `data/snapshots/` หรือ `data/private/`ต้องเขียน `manifest.json` ก่อนไฟล์อื่น
- **ลบเฉพาะไฟล์ในโฟลเดอร์ข้างบน ห้ามตาม symlink** พบ symlink ให้พิมพ์ที่อยู่ ไม่ลบ และคืน `3`
- แสดงจำนวนแถวและไฟล์ทั้งหมดก่อน แล้วจึงถามให้พิมพ์ชื่อแหล่ง
- **ไม่รันพร้อมงานใน API หรือคำสั่ง `qts` ที่บันทึกผล:** หลังยืนยันแล้วรอ lock ของ worker (02 ข้อ 7) ไม่เกิน 60 วินาที และถือไว้จนนับใหม่เสร็จ ถ้าไม่ได้ lock จะไม่ลบอะไรเลยและบอกให้ยกเลิกงานหรือปิด `make dev` ถ้าไม่ทำแบบนี้ งานที่อ่านราคาไปก่อนจะเขียน `equity` กลับมาหลังลบ คำสั่ง `qts` ที่บันทึกผลถือ lock เดียวกัน งานที่รอคิวทำต่อหลังจากนั้น ถ้าราคาหรือ `target_price` ที่ต้องใช้หายไปจะจบด้วย `INSUFFICIENT_DATA` และไม่เก็บผลหรือ trial
- ฐานข้อมูลลบใน transaction เดียว แล้วจึงลบไฟล์ ฐานข้อมูลทดลอง และรัน `VACUUM FULL` เพราะแถวที่ลบยังอยู่ในดิสก์จนกว่าจะรัน รันซ้ำได้
- ไม่แตะข้อมูลเดโม, watchlist, พอร์ต และการตั้งแจ้งเตือน
- จบแล้วนับใหม่ ถ้ายังเหลือให้ตอบว่าไม่สำเร็จและบอกตาราง
- สิ่งที่คำสั่งลบให้ไม่ได้ ต้องพิมพ์บอกเจ้าของ: key ในเว็บของผู้ให้บริการและใน `.env` (ถ้าไม่เอาออก `qts daily` จะดึงใหม่), สำเนา key ของตัวตั้งเวลา (10 ข้อ 5.1), อีเมลแจ้งเตือนแบบละเอียดที่ส่งไปแล้ว, backup ของเครื่อง และไฟล์ใน worktree อื่นของ repo นี้ (ต้องรันคำสั่งในนั้นด้วย)
- รันเมื่อ `RUN_MODE=hosted` ไม่ได้ เพราะไม่มีข้อมูลเหล่านี้
