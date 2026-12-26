# 05: API

Base path `/api/v1` เป็น JSON, FastAPI สร้าง OpenAPI และฝั่งเว็บสร้าง client จากไฟล์นั้นใน CI

## 1. สิทธิ์

| สถานะ | วิธีระบุ | ข้อมูลที่เห็น |
|---|---|---|
| demo | ไม่มี token + header `X-Demo-Session` (UUID จากเบราว์เซอร์) owner ที่เปิดโหมดเดโมใช้แบบนี้ด้วย | จำลองเท่านั้น |
| owner | `Authorization: Bearer <JWT>` | จริงใน `local` ส่วน `hosted` มีเฉพาะจำลองและแหล่งราชการ AI ใช้ขอบเขตตาม 08 ข้อ 5 |

- Next.js route `GET /api/token` ตรวจ session แล้วออก JWT HS256 อายุ 10 นาที claims: `sub` (GitHub ID), `role=owner`, `iss`, `aud`, `exp`
- API ตรวจลายเซ็น, `iss`, `aud`, `exp` แล้วตรวจสิทธิ์ว่า `role=owner` และ `sub == OWNER_GITHUB_ID`
- **ใบผ่านผู้เยี่ยมชม (เฉพาะ `hosted`):** Next.js route `POST /api/visitor-ticket` ออก JWT HS256 อายุ 10 นาที ลงลายเซ็นด้วย `VISITOR_TICKET_SECRET` claims: `aud=visitor`, `vid`, `ai_region_ok`, `iss`, `exp` แล้วเบราว์เซอร์ส่งใน header `X-Visitor-Ticket` วิธีสร้างอยู่ใน 08 ข้อ 4 ใช้กับการสร้างงาน, Trade Check และ AI เท่านั้น ไม่ให้สิทธิ์ owner
- **401 กับ 403:** ไม่มี token หรือ token ใช้ไม่ได้ = `401`, token ถูกต้องแต่ `role` ไม่ใช่ owner หรือ `sub` ไม่ตรง = `403 OWNER_ONLY`
- บทบาท `member` (ผู้ล็อกอินที่ไม่ใช่ owner) เป็นงานเฟส D ใน v1 ทุก token ที่ไม่ใช่ owner ได้ `403`
- token ผิดหรือหมดอายุตอบ `401` **ห้ามลดสิทธิ์เป็นเดโมเงียบๆ**
- **ชั่วคราวจนกว่างาน #25 (ล็อกอิน) เสร็จ:** API ยังตรวจ token ไม่ได้ ทุกคำขอที่มี header `Authorization` จึงได้ `401 UNAUTHENTICATED` แม้ token ถูกต้อง ไม่มีสวิตช์หรือทางลัดให้เห็นข้อมูลจริง งาน #25 ลบข้อนี้และเริ่มใช้กฎ `403 OWNER_ONLY` ข้างบน
- `/healthz` และ `/readyz` ไม่อ่าน token
- endpoint อ่านไม่ส่ง `X-Demo-Session` ก็ได้ แต่นับเพดานรวมกันทุกคนที่ไม่ส่ง ส่งมาแต่ไม่ใช่ UUID ตอบ `400` ส่วนการเขียนทุกอย่างและ `POST /backtests/preview` ต้องส่ง ไม่เช่นนั้นตอบ `400` รายการของเดโมที่ไม่ส่งว่างเปล่า
- **ชั่วคราวจนกว่าใบผ่านผู้เยี่ยมชมเสร็จ (เฟส D):** ใน `hosted` เดโมเขียนไม่ได้ ได้ `401 UNAUTHENTICATED` ทุก endpoint ที่เขียน ส่วน preview ใช้ได้
- ทุก route ต้องระบุเองว่าเปิดให้เดโมหรือเฉพาะ owner มี test ไล่ทุก route และไม่ผ่านถ้า route ใหม่ไม่ระบุ
- เดโมขอ `id` หรือ universe ของข้อมูลจริงได้ `404` เหมือนไม่มีอยู่ และ owner ขอของเดโมก็เช่นกัน

## 2. รูปแบบ

สำเร็จ:
```json
{
  "data": {},
  "meta": {
    "sources": ["alpaca"],
    "as_of": "2026-12-21",
    "freshness": "eod",
    "is_demo": false,
    "warnings": [{"code": "SURVIVORSHIP_BIAS", "args": {}}]
  }
}
```

ผิดพลาด:
```json
{"error": {"code": "LIMIT_EXCEEDED", "message_key": "errors.limit",
           "details": {"max_paths": 2000, "command": "uv run --env-file .env qts mc run …"},
           "request_id": "..."}}
```

- ผลตอบแทน, yield และน้ำหนักเป็นทศนิยม (`0.0125` = 1.25%) หน้าเว็บเป็นคนจัดรูปแบบ
- `as_of` คือวันที่ของข้อมูล ไม่ใช่เวลาที่เรียก และ `freshness` เป็น `stale` เมื่อข้อมูลเก่ากว่าวันล่าสุดที่ควรมี (10 ข้อ 5.1) โดยยังส่งข้อมูลเดิมใน `data` ทุก endpoint ที่ใช้ข้อมูลตลาดต้องมีสองค่านี้
- `meta.as_of` คือวันของราคาล่าสุด วันของงบและอัตราส่วนอยู่ใน `data` ข้างค่านั้น ค้างตัดสินจากวันที่ควรมีเมื่อ 08:11 ครั้งล่าสุดตามเวลาของเครื่อง ด้วยโค้ดชุดเดียวกับตัวตั้งเวลา คำตอบที่ใช้ทั้งราคาและอัตราส่วนเป็น `stale` เมื่ออย่างใดอย่างหนึ่งช้า
- เดโมเป็น `simulated` เสมอ คำตอบที่ไม่มีข้อมูลตลาด (`/strategies`, `/instruments/search`) มี `as_of` และ `freshness` เป็น `null`
- `meta.warnings` เป็นคำเตือนของทั้งคำตอบ รูปแบบ `{code, args}` ส่วนเรื่องของค่าเดียวอยู่ใน `notes` ข้างค่านั้น (รูปแบบใน 04 ข้อ 1) ค่าที่ว่างต้องมีเหตุผลตามตารางข้างล่าง
- `DEBT_MAY_BE_INCOMPLETE` อยู่ที่หนี้และ D/E ทุกค่าที่แสดง รวมเดโม
- `sources` ใช้รหัสใน 03 ข้อ 1 ค่าที่คำนวณจากหลายแหล่งแสดงทุกแหล่ง เช่น P/E เป็น `["alpaca", "sec_edgar"]`
- `DIVIDEND_GAP` คืนเมื่อช่วงที่คำนวณอาจขาดงวดปันผล (03 ข้อ 3.5) พร้อม symbol, ช่วงวันที่ และจำนวนงวด
- `DIVIDEND_MISMATCH` อยู่ที่ `dividend_yield` เมื่อปันผลในรายการไม่ตรงกับที่ราคาบอก (03 ข้อ 3.5) `args` ว่าง ข้อความ: "ราคาบ่งชี้ว่าอาจขาดข้อมูลปันผล yield อาจไม่ตรงกับความจริง"
- ค่าว่างเป็น `null` ห้ามส่ง `NaN` หรือ `Infinity`
- รายการยาวใช้ `limit` (สูงสุด 1000) และ `cursor` ยกเว้น `/instruments/{id}/prices` ซึ่งส่งทั้งช่วงในครั้งเดียว คำตอบยาวบีบอัดด้วย gzip
- พารามิเตอร์ที่ไม่รู้จักตอบ `422` และ `details` ของ `422` บอกชื่อฟิลด์กับชนิดของปัญหา ไม่คืนค่าที่ส่งมา
- `request_id` อยู่ใน header `X-Request-ID` ของทุกคำตอบด้วย

**ค่าไหนที่เป็น `null` แล้วต้องมีเหตุผล**

| ที่ | ต้องมี `notes.<ชื่อ>.empty` | ยกเว้น |
|---|---|---|
| หนึ่งช่องของ heatmap | `price`, `change`, `class_market_cap` | `name_th`, `sector`, `as_of`, `market_cap_as_of` วันที่สองช่องหลังว่างเมื่อไม่มีราคาหรือ market cap จึงดูเหตุผลที่ค่านั้น |
| `/instruments/{id}` | `price`, `fundamentals`, `valuation` และทุกช่องใน `fundamentals` กับ `valuation` | `name_th`, `sector` |
| `/instruments/{id}/prices` | แต่ละชุดใน `indicators` และ `volume` บอกครั้งเดียวต่อชุด พร้อม `days` คือจำนวนวันที่ว่าง | ไม่มี |
| `/instruments/search` | ไม่มี | `name_th`, `sector` |
| `/status/data` | ไม่มี | ทุกช่อง: ว่างแปลว่ายังไม่เคยเกิดขึ้น, ไม่มี error, ใช้กับแหล่งนั้นไม่ได้ หรือไม่แสดงให้เดโม |
| `/families` | ไม่มี | `next_cursor`, `expires_at` |
| `/backtests` | ทุกช่องใน `metrics` | `next_cursor` |
| `/backtests/{id}` | ทุกช่องใน `metrics`, `equity` และ `configs.sharpe` บอกครั้งเดียว พร้อม `configs` คือจำนวนชุดที่ว่าง | `purged_at` |
| `/backtests/{id}/walk-forward`, `/backtests/{id}/sensitivity` | `result`, ค่าสรุปทุกช่อง และคอลัมน์ของรายการข้างใน บอกครั้งเดียวต่อคอลัมน์ พร้อมจำนวนที่ว่าง เช่น `folds.test_sharpe` | ไม่มี |
| `/montecarlo/{id}` | `result` และทุกช่องใน `result` ของสองโมเดลใน `price` ใช้ชื่อเช่น `gbm.touch_probability` | `run_id` ของ `price`, `rf` ของ `price` เมื่อ `mu` ไม่ใช่ `rf` |
| `/tradecheck` | ไม่มี เหตุผลอยู่ใน `reasons` และ `message` (07 ข้อ 10) | ค่าที่ข้อมูลไม่พอ และ `n_trades` กับ `extra_cost_bps` ของแบบมูลค่าพอร์ต |
| `/audits` | ไม่มี | `next_cursor` |
| `/audits/{id}` | ไม่มี เหตุผลอยู่ใน `reason_key` ของด่าน | `value`, `threshold` และค่าใน `reason_args` ของด่าน |
| `/backtests/preview` | ไม่มี เหตุผลอยู่ใน `blocking` | `rf`, `rf_source`, `trials_to_add`, `trials_from_sensitivity` |
| `/jobs/{id}` | ไม่มี | `resource_id`, `error_code`, `finished_at`, `expires_at` |
| `meta` | ไม่มี | `as_of`, `freshness` |

endpoint ใหม่ที่มีตัวเลขของตลาดหรือค่าที่คำนวณต้องใส่เหตุผล ส่วนชื่อ ป้ายกำกับ และวันที่ประกอบค่ายกเว้นได้โดยเพิ่มในตารางนี้

**เหตุผลของค่าว่างที่ API ใส่เอง** (ที่เหลือมาจาก `notes` ในฐานข้อมูล)

| `empty` | ความหมาย |
|---|---|
| `NO_PRICE` | ไม่มีราคาเลย |
| `NO_BASE_PRICE` | ไม่มีราคาของวันฐานตาม 06 ข้อ 2.1 |
| `WARM_UP` | วันแรกๆ ของ indicator ที่ข้อมูลย้อนหลังยังไม่พอ |
| `NO_VOLUME` | ไม่มีปริมาณซื้อขายให้คำนวณ |
| `NO_REPORT` | หุ้นที่ยังไม่ได้อ่านงบ |
| `NOT_APPLICABLE` | สินทรัพย์นี้ไม่มีค่านี้ เช่น งบของกองทุน |
| `SIMULATED` | ช่องที่บริษัทจำลองไม่มี เช่น เลขเอกสารของ SEC |
| `NO_VALUE` | ไม่มีค่า และไม่ได้บันทึกเหตุผลไว้ |
| `TOO_FEW_DAYS` | ผลตอบแทนไม่ถึง 60 วัน (06 ข้อ 3) |
| `NOT_DEFINED` | คำนวณไม่ได้เพราะตัวหารเป็นศูนย์ เช่น Sharpe ของกลยุทธ์ที่ไม่เคยซื้อ |
| `PURGED` | ลบแล้วด้วย `qts purge` (04 ข้อ 7) |
| `NO_FOLDS` | ช่วงสั้นกว่า 630 วัน จึงแบ่ง walk-forward ไม่ได้ |
| `NO_TARGET` | `price` ที่ไม่ได้ส่ง `target_price` |
| `TOO_FEW_SHIFTS` | ช่วงสั้นเกินกว่าจะเลื่อนสัญญาณใน permutation |
| `NO_TRADES`, `LOSS_WITHOUT_COSTS` | ไม่มีจุดคุ้มทุนใน cost stress เพราะไม่มีการซื้อขาย หรือขาดทุนแม้ไม่มีต้นทุน |
| `NO_NEIGHBOURS` | กลยุทธ์ไม่มีพารามิเตอร์ หรือเพื่อนบ้านทุกชุดอยู่นอกขอบเขต |

**คำเตือนของ backtest, walk-forward, sensitivity, audit และ Monte Carlo** (`meta.warnings`)

| `code` | `args` | ความหมาย |
|---|---|---|
| `WINDOW_ADJUSTED` | `asked_start`, `asked_end`, `start`, `end` | ปรับช่วงที่ขอเป็นวันซื้อขายจริง |
| `WINDOW_MISMATCH` | `start`, `end`, `last_start`, `last_end` | ช่วงไม่ตรงกับ run ล่าสุด (ข้อ 4.2) |
| `CONFIGS_DROPPED` | `configs` | จำนวนชุดที่ตัดเพราะผิดเงื่อนไขร่วม |
| `TRIED_IN_OTHER_FAMILY` | `trials`, `families`, `external_trials` | family อื่นเคยลองกลยุทธ์และสินทรัพย์นี้ รวม family ที่ซ่อน ไม่นับชุดที่ family นี้มีอยู่แล้ว `N` ไม่ได้นับส่วนนี้ มีใน preview, ตอนรัน และ audit |
| `JOBS_PENDING` | `jobs` | family มีงานที่ยังไม่เสร็จ backtest และ preview นับ backtest, sensitivity และ audit ส่วน audit, walk-forward, permutation และ synthetic นับเฉพาะ backtest |
| `SENSITIVITY_COUNTED` | `trials` | จำนวนเพื่อนบ้านที่นับเพิ่ม เพราะเห็นผลแล้วจึงเปลี่ยนมาใช้ (04 ข้อ 5) |
| `TRIALS_ADDED_SINCE` | `n_trials`, `n_trials_now` | เปิดรายงาน audit ที่ family มี trial เพิ่มหลังตรวจ คำตัดสินเดิมไม่เปลี่ยน |
| `DATA_CHANGED`, `DATA_NOT_COMPARED` | ว่าง | 04 ข้อ 5 |

`TRIED_IN_OTHER_FAMILY` ชวนให้ผู้ใช้เพิ่ม `external_trials` เอง **ห้ามเสนอยอดรวม** เพราะยอดนี้ลดไม่ได้ และระบบไม่รู้ว่ายอดเดิมรวมชุดเหล่านั้นแล้วหรือยัง ข้อความของคำเตือนนี้และ `TRIALS_ADDED_SINCE` อยู่ที่ `runs.warnings.{code}` ใน `messages/{th,en}.json`

| HTTP | code |
|---|---|
| 400 | `BAD_REQUEST`, `CSV_INVALID` |
| 401 / 403 | `UNAUTHENTICATED` / `OWNER_ONLY`, `AI_REGION_BLOCKED`, `AI_CONSENT_REQUIRED`, `AI_REAL_DATA_OFF`, `AI_SOURCE_BLOCKED` |
| 404 / 405 | `NOT_FOUND` / `METHOD_NOT_ALLOWED` |
| 409 | `CONFLICT` |
| 413 | `FILE_TOO_LARGE` |
| 422 | `VALIDATION`, `RF_REQUIRED`, `LIMIT_EXCEEDED`, `INSUFFICIENT_DATA` |
| 429 | `RATE_LIMITED`, `QUEUE_FULL`, `AI_VISITOR_LIMIT`, `AI_DAILY_QUOTA`, `AI_BUSY` |
| 500 | `INTERNAL` |
| 502 / 503 / 504 | `PROVIDER_ERROR` / `DATABASE_UNAVAILABLE`, `WARMING_UP`, `AI_DISABLED`, `AI_NOT_CHECKED` / `AI_TIMEOUT` |

`DATABASE_UNAVAILABLE` คือต่อฐานข้อมูลไม่ได้ ส่วน `WARMING_UP` คือกำลังเริ่มและรอได้ ทั้ง `500` และ `503` ห้ามมีข้อความของ error, ที่อยู่ หรือรายละเอียดการเชื่อมต่อ ทั้งใน response และ log

## 3. Endpoint

D = เดโมใช้ได้ (ข้อมูลจำลอง), O = owner

endpoint ทยอยเปิดตามเฟส เฟส 1 มีเท่านี้ ที่เหลือทำพร้อมฟีเจอร์ของตัวเอง:

| เฟส | Endpoint |
|---|---|
| 1 | `/markets/heatmap`, `/instruments/search`, `/instruments/{id}`, `/instruments/{id}/prices`, `/strategies`, `/families`, `/backtests`, `/audits`, `/montecarlo`, `/tradecheck`, `/jobs` และหมวดระบบ |
| 2 | `/pairs`, `/portfolio`, `/portfolios`, `/sharpe` |
| 3 | `/markets` ที่เหลือ, `/instruments/{id}/quote`, `/instruments/compare`, `/events`, `/watchlists`, `/alerts`, `/alert-events`, `/demo` |
| 4 | `/ai`, `/news` |
| 5 | `/forward` |
| พัก | `/commodities/thai-gold` ไม่สร้างจนกว่าจะมีแหล่งราคา USD/oz (03 ข้อ 4) |

### ตลาด
| Method | Path | สิทธิ์ | หมายเหตุ |
|---|---|---|---|
| GET | `/markets/heatmap?universe=&period=1d` | D O | F-01 `period`: `1d`, `1w`, `1m`, `ytd` ไม่ส่ง `universe` ได้ `SP500` หรือ `DEMO` ขนาดช่องใช้ `class_market_cap` หุ้นที่ข้อมูลไม่ครบยังอยู่ในรายการ และ `counts` บอกจำนวน |
| GET | `/markets/table?universe=&sort=&order=&filter=` | D O | F-02 |
| POST | `/markets/{universe}/refresh` | O | รีเฟรชถ้าเก่ากว่า 15 นาที |
| GET | `/markets/clock` | D O | F-03 เวลาตลาดเป็นข้อเท็จจริง แสดงจริงได้ทุกคน |
| GET | `/markets/sentiment?kind=&days=` | D O | F-06 |

### สินทรัพย์
| Method | Path | สิทธิ์ | หมายเหตุ |
|---|---|---|---|
| GET | `/instruments/search?q=&limit=` | D O | `q` 1–50 ตัวอักษร ต้นของ symbol หรือส่วนของชื่อ `limit` 1–50 เริ่มต้น 20 |
| GET | `/instruments/{id}` | D O | ข้อมูล, ราคาปิดล่าสุด, fundamentals, อัตราส่วน และช่วงที่อาจขาดปันผล |
| GET | `/instruments/{id}/prices?from=&to=&indicators=ema50,rsi14` | D O | ไม่ส่งวันได้ทั้งหมด `indicators`: `ema50`, `ema100`, `ema200`, `rsi14`, `vol_ratio20` คิดจากประวัติทั้งหมดก่อนตัดช่วง |
| GET | `/instruments/{id}/quote` | O | หุ้นและ ETF สหรัฐ สินทรัพย์อื่นคืนราคาปิดล่าสุดพร้อม `freshness: eod` |
| GET | `/instruments/compare?ids=1,2,3&from=&rf_annual=` | D O | 2–5 ตัว |
| GET | `/events?from=&to=&type=&watchlist=` | D O | F-09 |

### Quant
| Method | Path | สิทธิ์ | ตอบ |
|---|---|---|---|
| GET | `/strategies` | D O | รายชื่อ พารามิเตอร์ และขอบเขต |
| GET | `/families` | D O | รายการพร้อมจำนวน trial ไม่รวมที่ซ่อน |
| POST | `/families` | D O | 201 สร้างสมมติฐาน |
| PUT | `/families/{id}/external-trials` | D O | ตั้งยอดรวมใหม่ เท่าเดิมได้ `200` น้อยกว่าเดิมได้ `422` |
| POST | `/families/{id}/hide` | O | ซ่อนจากรายการ ไม่ลบ trial และยังเปิดด้วย `id` ได้ รันใน family ที่ซ่อนได้ `409` |
| GET | `/backtests?family_id=` | D O | รายการย่อ ใหม่สุดก่อน ไม่ส่ง `equity` |
| POST | `/backtests` | D O | 202 job |
| POST | `/backtests/preview` | D O | ตอบทันที ไม่เขียนข้อมูลและไม่สร้างงาน (ข้อ 5) |
| GET | `/backtests/{id}` | D O | ค่าสรุป, Sharpe ของทุกชุด และ `equity` ของกลยุทธ์กับ buy & hold ไม่เกิน 600 จุด ไม่มีรายการซื้อขายเพราะมีราคา |
| POST | `/backtests/{id}/walk-forward` | D O | 202 job (07 ข้อ 5.1) |
| GET | `/backtests/{id}/walk-forward` | D O | ผลล่าสุดที่สำเร็จของ run นี้: ค่าสรุปและแต่ละช่วง |
| POST | `/backtests/{id}/sensitivity` | D O | 202 job (07 ข้อ 5.2) |
| GET | `/backtests/{id}/sensitivity` | D O | ผลล่าสุดที่สำเร็จของ run นี้: Sharpe ของเพื่อนบ้านทุกชุด |
| POST | `/backtests/{id}/audit` | D O | 202 job |
| GET | `/audits?backtest_id=` | D O | ผลตรวจของ run นั้น ใหม่สุดก่อน |
| GET | `/audits/{id}` | D O | รายงานตามข้อ 6 เหมือนตอนที่ตรวจ สิ่งที่เปลี่ยนหลังจากนั้นอยู่ใน `meta.warnings` |
| POST | `/montecarlo/{kind}` | D O | 202 job `kind`: `bootstrap`, `permutation`, `cost_stress`, `synthetic`, `price` |
| GET | `/montecarlo/{id}` | D O | ผลของงานที่สำเร็จ ทุกชนิด (ข้อ 4.3) |
| POST | `/pairs/analyze` | D O | 202 job |
| GET | `/pairs/scan?universe=` | D O | ผลที่คำนวณไว้ |
| POST | `/portfolio/analyze` | D O | น้ำหนักที่กำหนดเอง |
| POST | `/portfolio/optimize` | D O | 202 job |
| GET | `/sharpe?scope=&window=&rf_annual=` | D O | F-15 |
| POST | `/tradecheck` | D O | multipart ตอบทันที ไม่เก็บอะไร (ข้อ 4.4) |
| GET | `/jobs/{id}` | D O | เห็นเฉพาะงานของตัวเอง |
| DELETE | `/jobs/{id}` | D O | ยกเลิกงานที่รอหรือกำลังทำ ไม่เก็บผลและไม่นับ trial งานที่จบแล้วได้ `409` รวม family ของเดโม |

งานที่สำเร็จคืน `resource_id` ใน `GET /jobs/{id}` ใช้เรียก `/backtests/{id}`, `/audits/{id}` หรือ `/montecarlo/{id}` ต่อ `error_code` ของงานที่ล้มเหลวใช้รหัสในข้อ 2 ส่วน walk-forward และ sensitivity คืน `id` ของ run เพราะอ่านผลจาก `/backtests/{id}/walk-forward` และ `/backtests/{id}/sensitivity`

**ผลของ walk-forward และ sensitivity มี 3 กรณี**

| กรณี | คำตอบ |
|---|---|
| มีผล | `200` และ `result` |
| เคยรันแล้วแต่ถูก `qts purge` ล้าง | `200` โดย `result` เป็น `null` และ `notes.result.empty` เป็น `PURGED` |
| run นี้ไม่เคยรันสำเร็จ | `404 NOT_FOUND` โดย `details` เป็น `{"reason": "never_run"}` ส่วน run ที่ไม่มีหรือเป็นของคนอื่น `details` ว่าง |

`freshness` ของผลที่เก็บไว้ (`/backtests/{id}`) เป็น `eod` หรือ `simulated` เสมอ เพราะเป็นผลของช่วงวันของมันเอง ข้อมูลที่เปลี่ยนไปบอกด้วย `DATA_CHANGED` ส่วน preview และ `POST /backtests` ใช้กฎ `stale` ตามปกติ รายการ `/backtests` มี `as_of` และ `freshness` เป็น `null` เพราะแต่ละ run มี `end` ของตัวเอง buy & hold ที่ใช้เทียบไม่นับเป็น trial

**เดโม:** เก็บทุกอย่างใน `jobs` เท่านั้น ไม่เขียน `backtest_runs`, `trials`, `audit_reports` หรือ `strategy_families`
- `id` ของ family, backtest และ audit คือ `jobs.id` และ `resource_id` เท่ากับ `job_id` ยกเว้น walk-forward และ sensitivity ตามข้างบน
- `POST /families` สร้างแถว `kind = 'family'` ที่ `succeeded` ทันที ไม่เข้าคิวและไม่นับในเพดานงาน
- รายการและจำนวน trial คิดจากงานใน session เดียวกันที่ยังไม่หมดอายุ `id` ของ session อื่นได้ `404`
- ผลตัวอย่างกลาง (`session_id` เป็น `NULL`, 03 ข้อ 10) อ่านด้วย `id` ได้ทุกคน แต่ไม่อยู่ในรายการและไม่นับ trial

### Owner
CRUD: `/watchlists`, `/portfolios`, `/alerts`, forward test: `GET /forward`, `POST /forward` (`run_id` ของหุ้นสหรัฐเท่านั้น สินทรัพย์อื่นตอบ `422`), `POST /forward/{run_id}/stop` และ `GET /alert-events`, `POST /alert-events/{id}/read`, `POST /alerts/{id}/test`, `POST /families/{id}/hide`

เดโมใช้ `GET /demo/alerts` และ `GET /demo/watchlists` ซึ่งคืนตัวอย่างคงที่ ส่วนพอร์ตเดโมส่งน้ำหนักมากับคำขอและไม่บันทึก

### AI
| Method | Path | สิทธิ์ | หมายเหตุ |
|---|---|---|---|
| GET | `/ai/status` | D O | เปิดอยู่ไหมและเหตุผลถ้าปิด, `data_scope` สูงสุดที่ใช้ได้, แหล่งที่อ่านได้, ผู้ให้บริการและชื่อโมเดล, `evaluated`, เวลารีเซ็ต, จำนวนที่เหลือ (ผู้เยี่ยมชมแนบใบผ่านถ้ามี) |
| GET | `/ai/examples` | D O | คำตอบที่บันทึกไว้ ไม่ใช้โควตา |
| POST | `/ai/chat` | D O | SSE เฟส 4 เฉพาะ owner ผู้เยี่ยมชมได้ `AI_DISABLED` จนกว่า `AI_VISITOR_ENABLED=true` แล้วต้องมี `X-Visitor-Ticket` |
| GET | `/news?symbol=&locale=` | D O | เดโมเป็นข่าวสมมติ owner เป็นข่าวจริงจาก Finnhub พร้อม `published_at` และ `analyzable: false` ทุกข่าวมี `translated_title` และ `translated_summary` ซึ่งมาจากบทวิเคราะห์ที่ `/news/{id}/analysis` คืนใน `locale` เดียวกัน ถ้าไม่มีบทวิเคราะห์ หรือเป็นข่าวจริง หรือ `locale=en` เป็น `null` endpoint นี้ไม่เรียก LLM |
| GET | `/news/{id}/analysis?locale=` | D O | เดโมเป็นผลที่บันทึกไว้ ซึ่งโมเดลจริงสร้างในเฟส 4 |
| POST | `/news/{id}/analyze` | O | เฉพาะข่าวจำลอง ถ้ามีผลอยู่แล้วคืนของเดิม ไม่เรียกซ้ำ ข่าวจริงตอบ `403 AI_SOURCE_BLOCKED` เสมอ ไม่ว่าสวิตช์ใดเปิด |

```json
POST /api/v1/ai/chat
{
  "locale": "th",
  "message": "เทียบความเสี่ยงของ DM01 กับ DM02",
  "history": [{"role": "user", "text": "…"}, {"role": "assistant", "text": "…"}],
  "data_scope": "demo",
  "consent_version": "2026-12-22"
}
```
`data_scope` คือขอบเขตที่บทสนทนาเริ่มไว้: `demo` ใช้ได้เสมอ ส่วน `real` ใช้ได้เมื่อครบเงื่อนไขใน 08 ข้อ 5 ไม่เช่นนั้นตอบ `403 AI_REAL_DATA_OFF` โดยไม่เรียก LLM ผู้เรียกจึงขอให้แคบลงได้ แต่ขยายเองไม่ได้

API ไม่รับชื่อโมเดล, key, system prompt หรือค่า temperature จากผู้เรียก ฟิลด์ที่ไม่รู้จักตอบ `422`

### ระบบ
`GET /status/data` (D O), `GET /healthz`, `GET /readyz` สองตัวหลังอยู่นอก `/api/v1`

`/status/data` ของ owner ใช้กฎเดียวกับ `qts status` (10 ข้อ 8) และมีขนาดฐานข้อมูล ส่วนเดโมเห็นเฉพาะรอบสร้างเดโม ไม่เห็นเวลาหรือสถานะของงานจริง

## 4. ฟิลด์ของคำขอ

ใช้กับทุกคำขอ: ฟิลด์ที่ไม่รู้จักตอบ `422 VALIDATION`, `seed` เริ่มต้น 42, `start` กับ `end` ต้องส่งทั้งคู่หรือไม่ส่งเลย ไม่เช่นนั้นตอบ `422 VALIDATION`, ค่าเกินเพดานใน 02 ข้อ 6 ตอบ `422 LIMIT_EXCEEDED` พร้อม `details.command` คำสั่ง CLI ใช้ชื่อฟิลด์และค่าตั้งต้นชุดเดียวกัน

### 4.1 `rf`
`{"series": "UST13W"}` หรือ `{"annual": 0.02}` โดย `annual` อยู่ระหว่าง −0.05 ถึง 0.25

| กรณี | ถ้าไม่ส่ง | ส่ง `series: UST13W` |
|---|---|---|
| สินทรัพย์หรือพอร์ตสกุล USD | ใช้ `UST13W` | ได้ |
| สกุล THB (พอร์ตฐานบาท ส่วนหุ้นไทยพัก) | ใช้ `RF_THB_ANNUAL` ถ้าเจ้าของกรอกไว้ ไม่เช่นนั้น `422 RF_REQUIRED` | `422 VALIDATION` |
| เดโม | ใช้ `{"annual": 0.02}` | `422 VALIDATION` |

- response ต้องบอกค่า `rf` ที่ใช้เสมอ และหน้าเว็บแสดงค่านั้น
- endpoint แบบ GET รับ `rf_annual` แทนค่าของสกุล THB ถ้าไม่มีค่าให้ใช้ Sharpe เป็น `null` พร้อม warning `RF_REQUIRED` ส่วนค่าอื่นแสดงตามปกติ

### 4.2 Backtest และ audit

| Endpoint | ฟิลด์ (**หนา** = บังคับ) |
|---|---|
| `POST /families` | **`name`** 1–100 ตัวอักษร, **`hypothesis`** 1–1,000 ตัวอักษร, `external_trials` จำนวนเต็ม 0–1,000,000 เริ่มต้น 0 |
| `PUT /families/{id}/external-trials` | **`external_trials`** ยอดรวมใหม่ |
| `POST /backtests` | **`family_id`**, **`strategy`**, **`instrument_id`**, **`params`**, `grid` เริ่มต้นไม่มี, `start` และ `end` (ค่าเริ่มต้นอยู่ใต้ตาราง), `costs` เริ่มต้นตามตลาด (07 ข้อ 2) ค่าละ 0–500 bps, `rf`, `seed` |
| `POST /backtests/preview` | เหมือน `POST /backtests` ทุกฟิลด์ |
| `POST /backtests/{id}/walk-forward` | ไม่มี |
| `POST /backtests/{id}/sensitivity` | ไม่มี ระบบเก็บ `{"run_id": "…"}` ใน `jobs.request` (04 ข้อ 5) |
| `POST /backtests/{id}/audit` | `paths` 1,000–10,000 เริ่มต้น 10,000 (`hosted` 2,000), `seed` |

`grid` ต้องใช้ชื่อพารามิเตอร์ของกลยุทธ์นั้น ค่านอกช่วง ผิดชนิด หรือชื่อผิดตอบ `422 VALIDATION` พร้อมบอกจุดที่ผิด พารามิเตอร์ที่ไม่อยู่ใน `grid` ใช้ค่าจาก `params` ตัดเฉพาะชุดที่ผิดเงื่อนไขร่วม เช่น `fast ≥ slow` และแจ้งจำนวนใน `warnings` ชุดที่ซ้ำกันนับครั้งเดียว ถ้าชุดในคำขอมาจาก sensitivity หรือ audit ให้คืน warning `SENSITIVITY_COUNTED` พร้อมจำนวน trial ที่เพิ่ม (04 ข้อ 5) และหน้าเว็บต้องบอกจำนวนนี้ก่อนกดรันด้วย `POST /backtests/preview`

**walk-forward, sensitivity และ audit ของ run ที่มีอยู่**
- family ที่ซ่อนได้ `409` เหมือน backtest และช่วงของ run ที่เกินเพดานใน 02 ข้อ 6 ได้ `422 LIMIT_EXCEEDED` เช่น run ที่ยาวกว่านั้นจาก `qts backtest run` ซึ่งยังเปิดดูด้วย `GET` ได้ คำสั่งที่บอกคือ `qts audit run` ทั้งสามงาน เพราะ audit มี walk-forward (G6) และ sensitivity (G8) อยู่แล้ว
- `paths` เกินเพดานได้ `422 LIMIT_EXCEEDED` พร้อม `max_paths` ส่วนน้อยกว่า 1,000 ได้ `422 VALIDATION`
- ราคาต้องครบทั้งวันแรกและวันสุดท้ายของ config ไม่เช่นนั้นได้ `422 INSUFFICIENT_DATA` พร้อม `symbols` เพราะ config ชื่อเดิมจะกลายเป็นช่วงที่สั้นลงโดยไม่มีใครรู้ audit ตรวจทุกสินทรัพย์ใน family ส่วนอีกสองงานตรวจเฉพาะของ run นั้น ตรวจตอนกดและตรวจซ้ำตอนงานเริ่ม ถ้าหายระหว่างรอ งานจบด้วย `INSUFFICIENT_DATA`

**ปรับช่วงวันก่อนเสมอ:** `start` และ `end` ที่ส่งมาปรับเข้าหาวันที่มีราคาจริงในช่วงนั้น แล้วเตือน `WINDOW_ADJUSTED` พร้อมวันที่ขอและวันที่ใช้ ทำก่อนคิด `config_hash`, เพดานจำนวนวัน และ `WINDOW_MISMATCH` ช่วงที่ให้ราคาชุดเดียวกันจึงเป็น trial เดียวกัน ช่วงที่มีวันซื้อขายไม่ถึง 2 วันตอบ `422 INSUFFICIENT_DATA`

**ช่วงวันเริ่มต้นของ backtest:** ถ้า family มี run ของสินทรัพย์นั้นแล้ว ใช้ `start` และ `end` ของ run ล่าสุดของสินทรัพย์นั้นใน family ไม่เช่นนั้นใช้ 1,260 วันล่าสุด เพราะ permutation, PBO และ walk-forward เทียบเฉพาะ config ที่ช่วงวันตรงกัน (07 ข้อ 4) ถ้าช่วงเลื่อนไปทุกวัน กลุ่มจะแตกและ G5 จะผ่านง่ายเกินจริง
- ส่งช่วงที่ไม่ตรงกับ run ล่าสุดนั้นได้ แต่ได้ warning `WINDOW_MISMATCH`
- audit ที่ family มี trial ของสินทรัพย์เดียวกันในช่วงวันอื่น ได้ warning `TRIALS_OUTSIDE_WINDOW` พร้อมจำนวน เพราะ G5 ไม่ได้ปรับผลของ trial เหล่านั้น แต่ `N` ของ DSR ยังนับรวม
- CLI ใช้กฎเดียวกันเมื่อระบุ `family_id` ที่มีอยู่ ถ้าไม่ระบุใช้ 1,260 วันล่าสุดและนับ trial ในหน่วยความจำ พิมพ์ว่าไม่ได้นับ trial ไม่คืน `run_id` และใช้ผลกับ `qts audit` ไม่ได้

### 4.3 `POST /montecarlo/{kind}`

| kind | ฟิลด์ |
|---|---|
| `bootstrap` | **`run_id`**, `paths`, `seed`, `drawdown_level` −0.95 ถึง −0.01 เริ่มต้น −0.20 |
| `permutation` | **`run_id`**, `paths`, `seed` |
| `cost_stress` | **`run_id`**, `paths`, `seed` |
| `synthetic` | **`run_id`** (ใช้กลุ่มเปรียบเทียบ จำนวนวัน และความผันผวนของ run นั้น), `model`: `gbm` หรือ `regime` เริ่มต้น `regime`, `markets` 10–200 เริ่มต้น 50 (`hosted` ไม่เกินและเริ่มต้น 20), `paths` เริ่มต้น 1,000, `seed` |
| `price` | **`instrument_id`**, `horizon_days` 5–252 เริ่มต้น 63, `target_price` > 0 ไม่ส่งก็ได้, `lookback_days` 252–2,520 เริ่มต้น 756, `mu`: `{"mode": "rf"}` (เริ่มต้น), `{"mode": "historical"}` หรือ `{"mode": "custom", "annual": 0.05}` ช่วง −1 ถึง 1, `rf` ใช้เฉพาะ `mode: rf`, `paths`, `seed` |

`paths` ที่ไม่ระบุไว้: 100–10,000 เริ่มต้น 10,000 (`hosted` ไม่เกินและเริ่มต้น 2,000)

- `run_id` ใช้กฎเดียวกับ audit: family ที่ซ่อนได้ `409`, ช่วงเกินเพดานได้ `LIMIT_EXCEEDED` และราคาต้องครบทั้งวันแรกและวันสุดท้าย
- ค่าที่เกินเพดานได้ `max_paths`, `max_days` หรือ `max_markets` พร้อม `command` ส่วน `synthetic` ที่ใช้เวลานานเกินดู 02 ข้อ 6
- `permutation` และ `synthetic` เลือกจากหลาย config จึงคืน `configs` คือจำนวน config ในกลุ่มเปรียบเทียบที่ใช้
- `price` ต้องมีผลตอบแทนอย่างน้อย 252 วัน ไม่เช่นนั้นได้ `INSUFFICIENT_DATA` พร้อม `days` และ `days_required` ส่วน `target_price` ที่เท่ากับราคาปิดล่าสุดได้ `422 VALIDATION` (`same_as_the_price_now`) เพราะถึงเป้าแล้ว ถ้าราคามาเท่ากันระหว่างรอคิว งานจบด้วย `VALIDATION`
- **อ่านผล** ด้วย `GET /montecarlo/{id}` โดย `id` คือ `job_id` ยังไม่เสร็จ ไม่มี หรือเป็นของคนอื่นได้ `404` ผลที่ `qts purge` ล้างแล้วได้ `200` โดย `result` เป็น `null` และ `notes.result.empty` เป็น `PURGED`

### 4.4 `POST /tradecheck` (multipart)

| ฟิลด์ | ค่า |
|---|---|
| **`file`** | CSV ตาม 07 ข้อ 10.1 |
| **`format`** | `trades` หรือ `equity` |
| `columns` | JSON จับคู่ชื่อมาตรฐานกับชื่อในไฟล์ ไม่ส่งแปลว่าชื่อตรงแล้ว |
| `initial_capital` | > 0 บังคับเมื่อ `format = trades` และส่งกับ `equity` ไม่ได้ |
| **`n_tried`** | จำนวนกลยุทธ์หรือบัญชีที่ลองรวมอันนี้ จำนวนเต็ม ≥ 1 ไม่เกิน 2^53 − 1 |
| `extra_cost_bps` | ค่าธรรมเนียมที่ยังไม่รวม ต่อขา 0–500 เริ่มต้น 0 ใช้กับ `trades` เท่านั้น หักจากทุกไม้ก่อนตอบทุกคำถาม (07 ข้อ 10.2) |
| `drawdown_level`, `seed` | เหมือน `bootstrap` |

จำนวนรอบ bootstrap คงที่ 2,000 เพราะต้องตอบทันที ไม่มีฟิลด์ `rf` หรือสกุลเงิน เพราะใช้ผลตอบแทนดิบ (06 ข้อ 3)

- **ไม่เก็บอะไร:** ไฟล์อยู่ในหน่วยความจำเท่านั้น ไม่เขียนลงดิสก์แม้ชั่วคราว ไม่ใช้ฐานข้อมูล และค่าในไฟล์ ชื่อไฟล์ และชื่อคอลัมน์ในไฟล์ไม่อยู่ใน error หรือ log
- **ขนาด:** ไฟล์เกิน 2,000,000 ไบต์ได้ `413 FILE_TOO_LARGE` พร้อม `max_bytes` หยุดรับทันทีที่คำขอทั้งก้อนเกิน 2,000,000 + 65,536 ไบต์ แม้ไม่มี `Content-Length` หรือค่านั้นไม่จริง ส่งได้ 1 ไฟล์และแต่ละฟิลด์ครั้งเดียว ฟิลด์อื่นค่าละไม่เกิน 4,096 ไบต์
- **ไฟล์ผิด:** `400 CSV_INVALID` โดย `details` มี `problems` ไม่เกิน 100 รายการ แต่ละรายการมี `code`, `row` และ `column` (ชื่อมาตรฐาน) และ `count` คือจำนวนทั้งหมด
- **สิทธิ์:** เดโมต้องมี `X-Demo-Session` และ `hosted` ปิดด้วย `401` จนกว่ามีใบผ่านผู้เยี่ยมชม เหมือน POST อื่น (ข้อ 1)

### 4.5 เฟส 2

| Endpoint | ฟิลด์ |
|---|---|
| `POST /pairs/analyze` | **`y_id`**, **`x_id`** (คนละตัว สกุลเงินเดียวกัน), `start` และ `end` เริ่มต้น 1,512 วันล่าสุด, `costs` เริ่มต้นตามตลาด, `borrow_annual` 0–1 เริ่มต้น 0.03, `rf`, `paths`, `seed` |
| `POST /portfolio/analyze` | **`weights`** `[{"instrument_id": 1, "weight": 0.5}]` รวมได้ 1 (±1e-6), `base_currency` เริ่มต้น `THB` เดโม `USD`, `start` และ `end` เริ่มต้น 756 วันล่าสุด, `shrink` 0–1 เริ่มต้น 0.5, `rf` |
| `POST /portfolio/optimize` | **`instrument_ids`** ≥ 2 ตัว, `method`: `min_variance`, `max_sharpe`, `risk_parity`, `equal_weight` เริ่มต้น `min_variance`, `cap` เริ่มต้น 0.40, `expected_returns` กรอกเองได้, และ `base_currency`, `start`, `end`, `shrink`, `rf` เหมือนข้างบน |

`x_id` กับ `y_id` เป็นลำดับที่ผู้ใช้เลือก ระบบสลับทิศตาม 06 ข้อ 5.2 และคืนทิศที่ใช้จริง

## 5. ตัวอย่าง: backtest

```json
POST /api/v1/backtests
{
  "family_id": "…",
  "strategy": "sma_cross",
  "instrument_id": 12,
  "params": {"fast": 20, "slow": 100},
  "grid": {"fast": [10, 20, 30], "slow": [50, 100, 150]},
  "start": "2022-01-03", "end": "2026-12-18",
  "costs": {"commission_bps": 0, "slippage_bps": 5},
  "rf": {"series": "UST13W"},
  "seed": 42
}
```
```json
202 {"data": {"job_id": "…", "status": "queued", "estimated_seconds": 8}}
```
ผลเก็บ metrics ของ `params` และทุกชุดใน `grid` ลง `trials` เสมอ กลยุทธ์สินทรัพย์เดียวเป็น long อย่างเดียว ฟิลด์ที่ไม่รู้จัก เช่น `allow_short` ตอบ `422`

### Preview
`POST /backtests/preview` รับ body เดียวกัน ใช้โค้ดตรวจคำขอและนับ trial ชุดเดียวกับ `POST /backtests` แต่ไม่เขียนข้อมูล นับในเพดานกลุ่มอ่านทั่วไป ตัวอย่างคือ family ที่มี grid 9 ชุดและเคย audit 20/100 แล้วขอรัน 24/120 (12 ข้อ 5)

```json
{"data": {
  "start": "2022-01-03", "end": "2026-12-18",
  "costs": {"commission_bps": 0, "slippage_bps": 5},
  "rf": {"series": "UST13W"}, "rf_source": "series",
  "configs": 1, "configs_dropped": 0,
  "n_trials_now": 9, "trials_to_add": 16, "trials_from_sensitivity": 15,
  "blocking": []
}}
```
- `rf_source`: `request`, `env` (`RF_THB_ANNUAL`), `series` หรือ `demo`
- ไม่มี rf ของ THB: ตอบ `200` โดย `rf` และ `rf_source` เป็น `null` และ `blocking` เป็น `["RF_REQUIRED"]` หน้าเว็บจึงปิดปุ่มรันได้ ความผิดพลาดอื่นตอบเหมือน `POST /backtests`
- `configs` คือจำนวนชุดที่ไม่ซ้ำหลังตัดชุดผิดเงื่อนไข, `trials_to_add` นับเฉพาะ `config_hash` ที่ยังไม่อยู่ใน family และรวม `trials_from_sensitivity` (เพื่อนบ้าน ไม่รวมชุดที่ขอเอง) แล้ว
- ไม่มี rf: `trials_to_add` และ `trials_from_sensitivity` เป็น `null` ด้วย เพราะไม่มี `config_hash` ให้นับ
- `n_trials_now` นับเฉพาะงานที่เสร็จแล้ว ถ้ามีงานค้างเตือน `JOBS_PENDING`
- `trials_from_sensitivity` นับเพื่อนบ้านของ run ที่ sensitivity หรือ audit เสร็จก่อนคำขอนี้ และงานที่กดรันใช้รายการเดียวกันแม้มีผลตรวจเสร็จระหว่างรอคิว (04 ข้อ 5)
- warning ใน `meta.warnings` เหมือนตอนรันจริง

## 6. ตัวอย่าง: audit

```json
{
  "verdict": "NO_EVIDENCE",
  "n_trials": 1000,
  "gates": [
    {"id": "G1_DATA", "status": "pass", "affects_verdict": true,
     "value": {"days": 1259, "entries": 14, "held_share": 0.58},
     "threshold": {"days": 750, "entries": 3, "held_min": 0.1, "held_max": 0.9},
     "reason_key": null, "reason_args": {}},
    {"id": "G3_DSR", "status": "fail", "affects_verdict": true,
     "value": 0.717, "threshold": 0.95,
     "reason_key": "audit.dsr.fail",
     "reason_args": {"n_trials": 1000, "sharpe": 1.77, "sharpe_required": 2.25}}
  ],
  "warnings": [{"code": "TRIALS_OUTSIDE_WINDOW", "args": {"trials": 12}}],
  "config": {
    "thresholds": {"G1_DATA": {"days": 750, "entries": 3, "held_min": 0.1, "held_max": 0.9}, "G3_DSR": 0.95},
    "rounds": 10000, "permutation_rounds": 1020, "pbo_blocks": 16,
    "g2_cuts": "all", "g2_days_checked": 1259, "g2_days_total": 1259,
    "external_trials": 0
  },
  "seed": 42, "code_version": "…", "data_hash": "…"
}
```
ตัวอย่างย่อเหลือ 2 ด่าน ของจริงมีครบ 8 ด่านทั้งใน `gates` และ `config.thresholds` และมี `id`, `run_id`, `family_id`, `created_at` ด้วย `config.external_trials` คือส่วนของ `n_trials` ที่ผู้ใช้กรอกเอง

- `status`: `pass`, `fail`, `skipped`, `not_applicable`, `info` ทุกด่านที่ไม่ใช่ `pass` ต้องมี `reason_key` และ `reason_args` (07 ข้อ 9.3) ด่านที่ `pass` ทั้งสองเป็น `null` และ `{}`
- `id`: `G1_DATA`, `G2_LOOK_AHEAD`, `G3_DSR`, `G4_PBO`, `G5_PERMUTATION`, `G6_WALK_FORWARD`, `G7_COST_STRESS`, `G8_SENSITIVITY`
- `value` และ `threshold` เป็นค่าเดียว คำนวณไม่ได้เป็น `null` ยกเว้น G1 ซึ่งมี 3 เงื่อนไขจึงเป็น object: `value` = `{"days", "entries", "held_share"}` และ `threshold` = `{"days": 750, "entries": 3, "held_min": 0.1, "held_max": 0.9}`

| ด่าน | `value` | `threshold` |
|---|---|---|
| G2 | จำนวนวันตัดที่สัญญาณเปลี่ยน | 0 |
| G4 | PBO | `null` |
| G5 | p-value | 0.05 |
| G6 | WFE (Sharpe ของ test > 0 เสมอเมื่อ WFE ≥ 0.5 เพราะตัวหารเป็นบวก) | 0.5 |
| G7 | ผลตอบแทนรวมที่ต้นทุน 2 เท่า (ต้องมากกว่า) | 0 |
| G8 | สัดส่วนเพื่อนบ้านที่ Sharpe > 0 | 0.7 |

- ข้อความของ `reason_key` อยู่ใน `messages/{th,en}.json` แต่ละ key มี 3 ส่วน: `what` เกิดอะไร, `meaning` แปลว่าอะไร, `required` ต้องได้เท่าไร
- ข้อความของ G1 บอกผลของทั้ง 3 เงื่อนไข จึงเห็นว่าข้อไหนไม่ผ่าน `reason_args` มีค่า เกณฑ์ และ `days_status`, `entries_status`, `held_status` เป็น `pass` หรือ `fail`
- G6 มี `reason_key` แยกแต่ละกรณี: `audit.walk_forward.fail` (WFE ไม่ถึง), `.no_test_sharpe`, `.train_not_positive`, `.no_folds` และ `.no_choice`
- `permutation_rounds` คือจำนวนรอบที่ใช้จริง ซึ่งน้อยกว่า `rounds` เมื่อมี `k` ให้เลือกน้อยกว่า (07 ข้อ 6.2)

คำเตือนในรายงานเป็น `{code, args}` ไม่เปลี่ยนคำตัดสิน ข้อความอยู่ที่ `audit.warnings.{code}`

| `code` | `args` | เมื่อ |
|---|---|---|
| `DIVIDEND_GAP` | `symbol`, `start`, `end`, `missing` | ช่วงที่อาจขาดงวดปันผลซ้อนกับข้อมูลที่ run ใช้ รวม warm-up หนึ่งรายการต่อช่วง ผู้เรียกส่งรายการช่วงเข้ามา |
| `FEW_ENTRIES` | `entries`, `entries_advised` | เข้าสถานะน้อยกว่า 10 ครั้ง |
| `TRIALS_OUTSIDE_WINDOW` | `trials` | มี trial ของสินทรัพย์เดียวกันในช่วงวันอื่น |
| `EXTERNAL_TRIALS_WITHOUT_SHARPE` | `trials` | มี `external_trials` |

## 7. SSE ของแชท

| event | data |
|---|---|
| `status` | `{"stage":"thinking"}` |
| `tool_start` | `{"id":"T1","name":"get_technicals","args":{…}}` |
| `tool_end` | `{"id":"T1","ok":true,"summary":"…"}` หรือ `{"id":"T1","ok":false,"code":"AI_SOURCE_BLOCKED","sources":["alpaca"]}` |
| `delta` | `{"text":"…"}` |
| `final` | `{"citations":[…],"claims":[…],"number_check":"passed","model":"…","remaining_questions":3}` รูปแบบของ `claims` อยู่ใน 08 ข้อ 9 |
| `error` | `{"code":"AI_DAILY_QUOTA","resets_at":"…"}` |

ตรวจสิทธิ์และโควตาให้เสร็จก่อนเปิด stream จึงตอบเป็น HTTP status ปกติได้ ส่วน event `error` ใช้กับปัญหาที่เกิดกลางทาง ได้แก่ `AI_TIMEOUT`, `AI_CONTEXT_LIMIT` (ข้อมูลเกิน context), `AI_OUTPUT_LIMIT` (คำตอบยาวเกินเพดาน), `AI_DAILY_QUOTA`, `AI_BUSY` และ `PROVIDER_ERROR` (08 ข้อ 6)

## 8. เพดานการเรียก

| เพดาน | `local` | `hosted` |
|---|---|---|
| ต่อนาที | ใช้ | ใช้ |
| โควตา AI รายวันของ `owner` (08 ข้อ 3) | **ใช้** เพราะเป็นโควตาของ key | ใช้ |
| รายวันต่อผู้เยี่ยมชม (`vid`) | ไม่ใช้ | ใช้ |

ใน `local` ไม่มี `vid` ให้นับเพดานต่อนาทีของเดโมด้วย `X-Demo-Session`

| กลุ่ม | demo | owner |
|---|---|---|
| อ่านทั่วไป | 60/นาทีต่อ `X-Demo-Session` และรวมทุกคน 300/นาที | 300/นาที |
| สร้างงาน | 5/นาที, 30/วันต่อ `vid` | 30/นาที |
| Trade Check | 5/นาทีต่อ `vid` (`local` ต่อ `X-Demo-Session`) | 30/นาที |
| AI | 2 คำถาม/นาที และโควตารายวันตาม 08 ข้อ 3 | 5 คำถาม/นาที และโควตารายวัน |

ตัวนับต่อนาทีอยู่ในหน่วยความจำ รีเซ็ตเมื่อ server เริ่มใหม่ ยอมรับได้เพราะมี instance เดียว ไม่ใช้ IP ที่ API เห็น เพราะปลอมได้ (08 ข้อ 4) **ตัวนับรายวันของงานและ AI ต้องอยู่ในฐานข้อมูล** เพราะ Render หลับแล้วตัวนับในหน่วยความจำจะหาย
