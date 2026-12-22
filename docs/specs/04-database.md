# 04: Database

PostgreSQL 16 ขึ้นไป (Docker ตอนรันบนเครื่อง, Neon เมื่อ deploy) driver psycopg 3 จัดการ schema ด้วย Alembic เท่านั้น เวลาเป็น `timestamptz` (UTC) วันซื้อขายเป็น `date` ตามตลาดท้องถิ่น

## 1. ข้อมูลตลาด

```sql
CREATE TABLE instruments (
  id            serial PRIMARY KEY,
  symbol        text NOT NULL,              -- ใช้ในระบบ เช่น PTT, BRK.B
  provider_ids  jsonb NOT NULL DEFAULT '{}',-- {"yfinance":"PTT.BK"}
  name_en       text NOT NULL,
  name_th       text,
  asset_class   text NOT NULL CHECK (asset_class IN
                ('equity','index','etf','commodity','crypto','fx')),
  market        text NOT NULL,              -- US, TH, CRYPTO, COMEX, FX, DEMO
  currency      char(3) NOT NULL,
  sector        text,
  calendar      text NOT NULL,              -- XNYS, XBKK, 24/7
  periods_per_year smallint NOT NULL DEFAULT 252,
  lot_size      integer NOT NULL DEFAULT 1,
  is_demo       boolean NOT NULL DEFAULT false,
  is_active     boolean NOT NULL DEFAULT true,
  UNIQUE (market, symbol)
);

CREATE TABLE universes (
  code text PRIMARY KEY,                    -- SP500, SET50, DEMO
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
  source     text NOT NULL,                 -- yfinance, binance, synthetic
  quality_flag smallint NOT NULL DEFAULT 0,
  PRIMARY KEY (instrument_id, date),
  CHECK (high >= low)
);
CREATE INDEX ON prices_daily (date);

CREATE TABLE rates_daily (                  -- อัตราดอกเบี้ย เป็น 0 หรือติดลบได้
  series     text NOT NULL,                 -- IRX
  date       date NOT NULL,
  value      double precision NOT NULL,     -- ต่อปี 0.042 = 4.2%
  source     text NOT NULL,
  PRIMARY KEY (series, date)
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

CREATE TABLE indicators_latest (            -- สำหรับตาราง F-02
  instrument_id integer PRIMARY KEY REFERENCES instruments(id),
  as_of date NOT NULL,
  ema50 double precision, ema100 double precision, ema200 double precision,
  rsi14 double precision, vol_ratio20 double precision,
  ret_1d double precision, ret_1w double precision,
  ret_1m double precision, ret_ytd double precision
);

CREATE TABLE fundamentals (
  instrument_id integer REFERENCES instruments(id),
  as_of date NOT NULL,
  market_cap double precision, shares_outstanding double precision,
  pe_ttm double precision, pb double precision, eps_ttm double precision,
  roe double precision, debt_to_equity double precision, beta double precision,
  dividend_yield double precision,          -- 0.035 = 3.5%
  pays_dividend boolean,                    -- NULL = ไม่ทราบ
  source text NOT NULL,
  PRIMARY KEY (instrument_id, as_of)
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

CREATE TABLE sentiment_daily (
  is_demo boolean NOT NULL DEFAULT false,
  kind text NOT NULL,                       -- crypto_fng, qp_us
  date date NOT NULL,
  score double precision NOT NULL CHECK (score BETWEEN 0 AND 100),
  components jsonb NOT NULL DEFAULT '{}',
  PRIMARY KEY (is_demo, kind, date)
);
```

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
  config jsonb NOT NULL,                    -- ช่วงเวลา ต้นทุน เงินต้น
  seed bigint NOT NULL,
  code_version text NOT NULL,               -- hash ของซอร์ส quantproof ดูข้อ 5
  data_hash text NOT NULL,
  metrics jsonb NOT NULL,
  equity jsonb,                             -- ลดเหลือไม่เกิน 600 จุดสำหรับกราฟ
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
  config jsonb NOT NULL,                    -- เกณฑ์ทุกด่านและจำนวนรอบ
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
  n_pairs_tested integer NOT NULL,
  code_version text NOT NULL,
  data_hash text NOT NULL,
  UNIQUE (scan_date, universe_code, y_id, x_id)
);

CREATE TABLE jobs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  kind text NOT NULL,
  scope text NOT NULL CHECK (scope IN ('owner','demo')),
  session_id text,                          -- เดโมเท่านั้น NULL = ผลตัวอย่างกลางจาก qp demo build
  status text NOT NULL CHECK (status IN
    ('queued','running','succeeded','failed','interrupted','cancelled')),
  progress real NOT NULL DEFAULT 0,
  request jsonb NOT NULL,
  result jsonb,
  error_code text,
  created_at timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz,
  expires_at timestamptz                    -- เดโม 24 ชั่วโมง ผลตัวอย่างกลางเป็น NULL
);
```

## 3. ข้อมูลของ owner

```sql
CREATE TABLE watchlists (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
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
  symbols text[] NOT NULL DEFAULT '{}'
);
CREATE TABLE news_analyses (
  id bigserial PRIMARY KEY,
  news_id bigint NOT NULL REFERENCES news_items(id) ON DELETE CASCADE,
  model text NOT NULL, prompt_version text NOT NULL, locale char(2) NOT NULL,
  result jsonb NOT NULL,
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

CREATE TABLE llm_usage_daily (              -- โควตารวมของ key ระบบ (08 ข้อ 3)
  usage_day date NOT NULL,                  -- วันตาม America/Los_Angeles
  pool text NOT NULL CHECK (pool IN ('visitor','owner','news')),
  calls integer NOT NULL DEFAULT 0 CHECK (calls >= 0),
  input_tokens bigint NOT NULL DEFAULT 0,
  output_tokens bigint NOT NULL DEFAULT 0,
  PRIMARY KEY (usage_day, pool)
);
CREATE TABLE visitor_daily (                -- เฟส D ลบเมื่อเก่ากว่า 2 วัน
  usage_day date NOT NULL,                  -- วันตาม America/Los_Angeles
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
```

`trials` และ `forward_signals` แก้หรือลบไม่ได้ จึงลบ `strategy_families` หรือ `backtest_runs` ที่มี trials ไม่ได้ ใช้ `is_hidden` แทน

## 5. กฎ
- คำขอที่ไม่ใช่ owner ต้องกรอง `is_demo = true` ที่ชั้น repository จุดเดียว มี test บังคับ ตารางที่ไม่มีคอลัมน์นี้ต้องกรองผ่าน `instruments.is_demo` ส่วน `pair_scans` กรองผ่าน `universe_code = 'DEMO'`
- owner เห็นเฉพาะข้อมูลจริง เปิดโหมดเดโมเองได้โดยหน้าเว็บส่งคำขอแบบเดโม (ไม่แนบ token) ยกเว้น AI ซึ่งใช้ token ของ owner แต่ขอบเขตข้อมูลมาจาก `AI_REAL_DATA_ENABLED` (08 ข้อ 5)
- `trials.config` เป็น JSON เรียง key ไม่มีช่องว่าง ประกอบด้วย `strategy`, `params`, `instrument_ids` (เรียงแล้ว), `start`, `end`, `costs`, `rf` (`{"series":"IRX"}` หรือ `{"annual":0.02}`) และ `seed` (เฉพาะกลยุทธ์สุ่ม) `config_hash` คือ SHA-256 ของข้อความนี้
- **แปลงชนิดก่อน hash:** พารามิเตอร์ที่กลยุทธ์ประกาศเป็นจำนวนเต็มเก็บเป็นจำนวนเต็ม ที่เหลือรวม `costs` และ `rf` เก็บเป็นทศนิยม ปัด 10 ตำแหน่ง `k = 2` กับ `k = 2.0` จึงได้ `2.0` และ hash เดียวกัน (ตัวอย่างใน 12 ข้อ 5)
- **`code_version`** = 12 ตัวแรกของ SHA-256 ของไฟล์ `.py` ทุกไฟล์ใน package `quantproof` เรียงตาม path แต่ละไฟล์ใส่ path, ไบต์ `0`, เนื้อหา, ไบต์ `0` โดย path สัมพัทธ์จากโฟลเดอร์ package และใช้ `/` เช่น `audit/gates.py` เนื้อหาแปลง CRLF เป็น LF ก่อน โค้ดชุดเดียวกันจึงได้ค่าเดียวกันทุกเครื่องและใน Docker คิดครั้งเดียวตอนเริ่ม process ไม่ใช้ git SHA เพราะโค้ดที่แก้แต่ยังไม่ commit จะได้ SHA เดิม
- **`N`** = จำนวน `config_hash` ที่ไม่ซ้ำใน family + `external_trials` ไม่ใช่จำนวนแถว
- รันซ้ำที่ config, ข้อมูล และเวอร์ชันโค้ดเหมือนเดิมไม่เพิ่มแถว (`ON CONFLICT DO NOTHING`) ถ้าข้อมูลหรือโค้ดเปลี่ยนให้เพิ่มแถวใหม่ แถวเก่าอยู่เป็นประวัติ และ `N` ไม่เพิ่ม
- **ค่าของแต่ละ config ใช้แถวที่ `data_hash` และ `code_version` ตรงกับปัจจุบัน** ห้ามเลือกด้วย "แถวล่าสุด" เพราะเมื่อข้อมูลหรือโค้ดกลับไปเป็นชุดเดิม (A → B → A) แถวล่าสุดยังเป็นของ B ถ้าไม่มีแถวที่ตรงให้คำนวณใหม่แล้วเพิ่มแถว
- audit สร้างผลตอบแทนของทุก config ใน family ใหม่จาก `config` ด้วยข้อมูลและโค้ดปัจจุบัน เพิ่มแถวให้ config ที่ยังไม่มีแถวตรงกัน (`run_id` คือ run ที่กำลังตรวจ) แล้วใช้ชุดนี้ทั้ง family
- **เปลี่ยนไปใช้ชุดจาก sensitivity (07 ข้อ 5.2):** ตอน `POST /backtests` ให้ดูแต่ละชุดในคำขอ รวมชุดใน `grid` ตามลำดับ
  1. ถ้า `strategy`, `instrument_ids` และ `params` ของชุดนั้น **มีอยู่ใน `trials` ของ family ก่อนคำขอนี้แล้ว** ข้ามกฎนี้ เพราะผู้ใช้ไม่ได้เปลี่ยนไปใช้ชุดใหม่ การรันซ้ำด้วย config เดิมจึงไม่เพิ่ม `N` แม้ข้อมูลหรือโค้ดเปลี่ยน ส่วนการเปลี่ยนช่วงเวลา ต้นทุน หรือ rf ได้ `config_hash` ใหม่ จึงเพิ่ม `N` เฉพาะชุดที่ขอ ไม่รวมเพื่อนบ้าน
  2. ถ้าเป็นชุดใหม่และตรงกับเพื่อนบ้านของ run ใน family ที่เคยรัน sensitivity หรือ audit สำเร็จ ให้เขียนเพื่อนบ้านทั้งหมดของ run นั้นลง `trials` ด้วย โดยใช้ช่วงเวลา ต้นทุน และ rf ของ run นั้น

  รายชื่อเพื่อนบ้านคิดใหม่จากกติกาใน 07 ได้ จึงไม่ต้องเก็บ ส่วนการเคยรันดูจาก `jobs` (`kind = 'sensitivity'` โดย `request` เก็บ `{"run_id": "…"}`) และ `audit_reports.run_id` จึงห้ามลบงาน sensitivity ของ owner
- เตือน `DATA_CHANGED` เมื่อ `backtest_runs.data_hash` ของ run ที่เปิดดูไม่ตรงกับข้อมูลปัจจุบัน กดรันใหม่จะได้ run ใหม่ที่ไม่มีคำเตือน ส่วน run เก่าคงคำเตือนไว้
- `audit_reports.data_hash` คือ SHA-256 ของคู่ `config_hash:data_hash` ทุก config ที่ใช้ เรียงตาม `config_hash`
- ห้ามเก็บ: API key ของ LLM, ไฟล์ CSV ของ Trade Check, เนื้อหาแชท, IP ของผู้เยี่ยมชม
- ข้อมูลดิบระหว่างวันไม่เก็บย้อนหลัง
- ข่าวเก็บ 90 วัน งานเดโมลบเมื่อหมดอายุ

## 6. ขนาดโดยประมาณ
S&P 500 × 10 ปี ≈ 1.26 ล้านแถว ประมาณ 160–200 MB รวม index และ SET50 ≈ 0.12 ล้านแถว ยังเหลือพื้นที่ใน 1 GB หน้า F-19 แสดงขนาดและเตือนเมื่อเกิน 700 MB
