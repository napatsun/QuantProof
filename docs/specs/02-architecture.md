# 02: Architecture

## 1. ภาพรวม

### โหมดรัน

| | `local` (ค่าเริ่มต้น ใช้ในเฟส 0–5) | `hosted` (เฟส D เมื่อพร้อมเปิดจริง) |
|---|---|---|
| Web, API | `make dev` ผูกกับ `127.0.0.1` เท่านั้น | Vercel, Render |
| ฐานข้อมูล | Postgres ใน Docker ผูก port แบบ `127.0.0.1:5432:5432` | Neon |
| งานตามเวลา | `qts daily` สั่งเองหรือตั้งเวลาในเครื่อง | GitHub Actions เฉพาะแหล่งราชการ |
| ข้อมูลตลาดจริง (Alpaca, Finnhub) | มี เฉพาะ owner | **ไม่มี** ใช้ข้อมูลจำลองและแหล่งราชการ (SEC EDGAR, กระทรวงการคลังสหรัฐ, ECB, Fed) |
| เพดานคำนวณ | คอลัมน์ขวาของข้อ 6 | คอลัมน์ซ้ายของข้อ 6 |
| ผู้เยี่ยมชม | ใครก็ได้ที่โคลน repo แล้วเปิดเดโม | ทุกคน |

ตั้งด้วย `RUN_MODE` โค้ดชุดเดียวกันทั้งสองโหมด ห้ามมีทางลัดข้ามการล็อกอินใน `local` เดโมต้องเปิดได้โดยไม่มี key หรือบัญชีใดเลย แผนภาพข้างล่างเป็นโหมด `hosted`

```
                 ┌──────────────────────────────┐
  ผู้ใช้ ───────▶│ Next.js (Vercel Hobby)        │
    │            │ UI, ล็อกอิน GitHub, ออก JWT   │
    │            │ และใบผ่านของผู้เยี่ยมชม      │
    │            └──────────────────────────────┘
    │  Bearer JWT (owner) หรือไม่มี token (demo)
    ▼
  ┌──────────────────────────────┐      ┌─────────────────┐
  │ FastAPI (Render Free)         │─────▶│ Postgres (Neon) │
  │ API, งานคำนวณสั้น, AI loop    │      └────────▲────────┘
  └──────┬───────────────────────┘               │
         │ ผู้ให้บริการ AI                       │
                                                 │
  ┌──────────────────────────────┐               │
  │ GitHub Actions (ตามเวลา)      │───────────────┘
  │ แหล่งราชการ, calibration      │
  └──────────────────────────────┘

  แยกต่างหาก: เครื่องเจ้าของ (local) มี Postgres ของตัวเอง
  เก็บข้อมูล Alpaca และ Finnhub และส่งแจ้งเตือนหุ้นจริง ไม่เชื่อมกับ Neon
```

เบราว์เซอร์เรียก FastAPI โดยตรง ไม่ผ่าน Next.js เพื่อไม่ให้งานยาวหรือ streaming ชนเวลาจำกัดของ function

## 2. หลักการ
1. **`quanttouchstone` เป็น Python package ที่ไม่รู้จักเว็บหรือฐานข้อมูล** รับ DataFrame คืนผลลัพธ์ API, Actions, CLI และ test ใช้โค้ดชุดเดียวกัน
2. **Adapter ทุกแหล่งข้อมูล** เปลี่ยน Alpaca เป็นแหล่งอื่น หรือเพิ่ม SETSMART ได้โดยไม่แตะ core
3. **คำนวณล่วงหน้าให้มากที่สุด** API อ่านผลจากฐานข้อมูล
4. **ทำซ้ำได้** ทุกผลเก็บ config, seed, เวอร์ชันโค้ด และ hash ของข้อมูล

## 3. เทคโนโลยี

| ส่วน | เลือก | หมายเหตุ |
|---|---|---|
| Web | Next.js (App Router), TypeScript strict | |
| UI | Tailwind CSS, shadcn/ui | token สีใน 09 |
| กราฟราคา | TradingView Lightweight Charts | ต้องแสดงเครดิตตาม license |
| กราฟอื่น | Apache ECharts | treemap, heatmap, fan, frontier |
| ตาราง | TanStack Table + Virtual | |
| ดึงข้อมูล | TanStack Query | |
| ภาษา/ธีม | next-intl, next-themes | |
| ล็อกอิน | Auth.js + GitHub | จำกัดด้วย GitHub user ID |
| API | FastAPI, Pydantic, SQLAlchemy, Alembic | driver ฐานข้อมูลคือ psycopg 3 |
| คำนวณ | NumPy, pandas, SciPy, statsmodels, arch, scikit-learn | โหลดเฉพาะเมื่อใช้ |
| ปฏิทินตลาด | exchange_calendars + override เอง | |
| ทดสอบ | pytest, Hypothesis, Vitest, Playwright | |
| จัดการแพ็กเกจ | uv (Python), pnpm (Node) | commit lockfile |

ใช้เวอร์ชันเสถียรล่าสุด ณ วันเริ่มเฟส 0 แล้วล็อกใน lockfile ไม่อัปเกรดกลางเฟส

## 4. โครง repo

```
quanttouchstone/
├── apps/
│   ├── web/                 # Next.js
│   │   ├── app/[locale]/
│   │   ├── components/
│   │   ├── lib/api/         # client สร้างจาก OpenAPI
│   │   └── messages/{th,en}.json
│   └── api/                 # FastAPI
│       └── app/{routers,services,auth,llm,db}/   # สูตรของ indicators_latest และกฎวันล่าสุดที่ควรมีอยู่ใน db
├── packages/
│   └── quanttouchstone/src/quanttouchstone/
│       ├── indicators/  metrics/  pairs/  portfolio/
│       ├── backtest/    audit/    montecarlo/
│       └── synthetic/   sentiment/  tradecheck/
├── pipelines/
│   ├── providers/           # adapter แหล่งข้อมูล
│   ├── jobs/                # ingest, alerts, pair scan, purge
│   ├── schedule/            # ตัวตั้งเวลาบน Mac และ qts status
│   ├── research.py          # qts backtest, audit และ mc
│   └── cli.py
├── config/llm.yaml          # ค่าสำเร็จรูปของผู้ให้บริการ AI และโควตา (ไม่มี key)
├── data/
│   ├── reference/           # รายชื่อดัชนี, override วันหยุด
│   ├── snapshots/           # ผลของ qts snapshot ห้าม commit
│   └── private/             # รายงาน F-22 แบบหุ้นจริง ห้าม commit
├── backups/                 # ผลของ qts backup ห้าม commit
├── db/migrations/           # Alembic ที่เดียวที่นิยาม schema ไม่มี SQLAlchemy model
├── docs/
│   ├── specs/               # เอกสารชุดนี้
│   ├── calibration.md       # ผล calibration ฉบับสรุป (12 ข้อ 4)
│   ├── decisions/           # ผลเฟส 0 และการตัดสินใจ
│   └── runbooks/            # วิธีตั้งเวลา, กู้ข้อมูล, key หลุด
├── scripts/                 # สร้าง .env ครั้งแรก
└── .github/workflows/
```

- fixture ของ test อยู่ใน `tests/fixtures/` ของแต่ละแพ็กเกจ ใช้ได้เฉพาะข้อมูลที่แต่งขึ้น ห้ามใส่ราคาจริง
- CSV ตัวอย่างของ Trade Check อยู่ใน `apps/web/public/samples/`

ทิศทางการพึ่งพา: `apps/api` และ `pipelines` เรียก `quanttouchstone` ได้ แต่ `quanttouchstone` ห้าม import สองตัวนั้น ตรวจด้วย import-linter ใน CI

โค้ดฐานข้อมูลอยู่ที่เดียวคือ `app.db` ใน `apps/api` และ `pipelines` ใช้ร่วมด้วย รวมกฎวันล่าสุดที่ควรมี (10 ข้อ 5.1) และสูตรของ `indicators_latest` (06 ข้อ 2.1) ซึ่งงานตามเวลา เดโม และ API ต้องใช้ชุดเดียวกัน ตรวจอีก 3 ข้อ
- `pipelines` import จาก `apps/api` ได้เฉพาะ `app.db` ยกเว้น `pipelines/research.py` ไฟล์เดียว ซึ่งเป็นคำสั่ง `qts backtest`, `qts audit` และ `qts mc` และใช้ `app.services`, `app.worker`, `app.errors` กับ `app.schemas` ได้ เพื่อให้ตรวจคำขอ คำนวณ และแสดงผลด้วยโค้ดชุดเดียวกับ API
- `app.db` ห้าม import ส่วนอื่นของ `app` โมดูลใหม่ใน `app` ต้องเพิ่มในกฎนี้ ไม่เช่นนั้น import-linter ไม่ผ่าน
- `app.routers` และ `app.services` ห้าม import `app.db.engine` ต้องอ่านผ่าน `Reader` และเขียนผ่านตัวเขียนของตัวเอง (04 ข้อ 5) ยกเว้น `/readyz`

ใน `quanttouchstone` ตรวจอีก 2 ข้อด้วยวิธีเดียวกัน
- ตัวสุ่มของ `montecarlo` (`__init__`, `_bootstrap`, `_random`) ห้าม import `metrics` หรือ `backtest` ทั้งทางตรงและทางอ้อม เพราะ `metrics` เรียกใช้ตัวสุ่มนี้ วิธีที่ต้องใช้สองตัวนั้นอยู่ในโมดูลย่อยที่ผู้เรียก import ตรง
- ทั้ง `montecarlo` ห้าม import `audit`

## 5. ข้อจำกัดของบริการฟรีและทางรับมือ
ตัวเลขตรวจเมื่อ 22 ธ.ค. 2026 จากหน้าเว็บของผู้ให้บริการหรือบทความเปรียบเทียบ **ต้องยืนยันซ้ำในเฟส 0**

| บริการ | ข้อจำกัด | ผลต่อการออกแบบ |
|---|---|---|
| Render Free | 512 MB, 0.1 CPU, หลับหลังไม่มีการใช้ 15 นาที ตื่นราว 1 นาที, bandwidth 5 GB/เดือน เกินแล้วคิดเงินถ้าผูกบัตร หรือหยุดบริการถ้าไม่ผูก | จำกัดขนาดงาน, หน้า "กำลังปลุกเซิร์ฟเวอร์", บีบอัด response, **ห้ามผูกบัตร** |
| Neon Free | 1 GB ต่อโปรเจ็คต์, 100 CU-hours/เดือน, ข้อมูลขาออก 5 GB/เดือน, หลับหลัง 5 นาทีแล้วตื่นเอง | เก็บเฉพาะรายวัน, ห้าม poll ฐานข้อมูลตลอดเวลา |
| Vercel Hobby | ใช้ส่วนตัวไม่ใช่เชิงพาณิชย์ | ห้ามโฆษณาหรือเก็บเงิน |
| GitHub Actions | repo สาธารณะฟรี, schedule อาจช้าหลายชั่วโมง, หยุดเองหลัง repo ไม่มีความเคลื่อนไหว 60 วัน | งานต้องรันซ้ำและไล่เก็บย้อนหลังได้ |
| Gemini Free | 15 ครั้ง/นาที, 250K token ขาเข้า/นาที, 500 ครั้ง/วัน ต่อ project (0003), ข้อมูลอาจถูกใช้พัฒนาโมเดล | โควตารวมรายวันในฐานข้อมูล (08 ข้อ 3), ส่งเฉพาะข้อมูลจำลอง |
| OpenRouter Free | 20 ครั้ง/นาที, 50 ครั้ง/วัน | โควตาตั้งแยกตามผู้ให้บริการ, แชทสาธารณะเปิดไม่ได้ที่โควตานี้ |
| Alpaca Free | SIP ที่เก่ากว่า 15 นาที, หุ้นเริ่ม 2016, BTC เริ่ม 2021 | ใช้เฉพาะ `local` (0004) |
| Resend Free | 100 ฉบับ/วัน, ไม่มีโดเมนส่งได้เฉพาะอีเมลเจ้าของบัญชี | แจ้งเตือนเฉพาะ owner |

ไม่เลือก Supabase เพราะแบบฟรีหยุดโปรเจ็คต์หลังไม่ใช้ 1 สัปดาห์และต้องเปิดเอง ไม่เลือก Hugging Face Spaces เพราะ Docker Space ต้องใช้แผนเสียเงินแล้ว

## 6. งบการคำนวณ

| งาน | `hosted` บน Render | `local` / GitHub Actions |
|---|---|---|
| Bootstrap / permutation | 2,000 รอบ × ไม่เกิน 1,260 วัน | 10,000 รอบ × 2,520 วัน |
| CSCV (PBO) | 10 ช่วง (252 แบบ) | 16 ช่วง (12,870 แบบ) |
| Parameter grid | 100 ชุด | 2,000 ชุด |
| Portfolio | 20 สินทรัพย์ | 100 สินทรัพย์ |
| Synthetic market (รัน audit ซ้ำทั้งชุด ใช้ `g2_cuts = sample` ใน `hosted`) | 20 ตลาด | 200 ตลาด |
| สแกนคู่หุ้น | ไม่อนุญาต อ่านผลที่คำนวณไว้ | ทั้ง sector |

- คำขอเกินเพดานได้ `422 LIMIT_EXCEEDED` พร้อมคำสั่ง CLI ที่รันเองได้ ห้ามตัดช่วงเวลาให้เองเงียบๆ
- backtest ใช้เพดานจำนวนวันเดียวกับแถวแรก คือ 1,260 วันใน `hosted` และ 2,520 วันใน `local` นับหลังปรับช่วงเป็นวันซื้อขายจริง (05 ข้อ 4.2)
- คำสั่งอยู่ใน `details.command` เป็นข้อความเดียวที่วางใน shell ได้ ทุกคำผ่าน `shlex.quote` และของเดโมมี `--demo` เดโมใช้ชื่อ symbol แทน `instrument_id` เพราะ `id` ของแต่ละเครื่องไม่เหมือนกัน
- คำสั่ง CLI ไม่มีเพดานในตารางนี้ แต่บอกเวลาโดยประมาณก่อนเริ่ม ถ้าเกิน 10 นาทีถามยืนยัน (10 ข้อ 6)
- **synthetic ใน API ต้องประเมินแล้วไม่เกิน 10 นาทีด้วย** เพราะมี worker ตัวเดียว เกินแล้ว `details` บอก `max_markets` ของ run นั้น ถ้าแม้ 10 ตลาดก็เกิน จะบอก `reason: only_in_cli` แทน เวลาต่อตลาดประเมินจากจำนวน config ในกลุ่มเปรียบเทียบและจำนวนวัน ไม่ลดจำนวนตลาดให้เอง
- จำนวนวันนับเฉพาะช่วงที่วัดผล ไม่รวม warm-up
- ใน `hosted` RAM ของ API ต้องไม่เกิน 400 MB งาน Monte Carlo ทำเป็นก้อนละไม่เกิน 500 เส้นทาง

## 7. งานเบื้องหลังใน API
- endpoint ที่เขียนว่า "202 job" ใน 05 ข้อ 3 สร้างแถวใน `jobs` แล้วตอบ `202` พร้อม `job_id` เสมอ แม้งานสั้น
- worker 1 ตัวเป็น thread ใน process ของ API ทำทีละงานจากเก่าไปใหม่ คิวเดียวใช้ร่วมกันทุกคน รอได้ 5 งานไม่รวมงานที่กำลังทำ เกินแล้วตอบ `429 QUEUE_FULL`
- worker ถือ advisory lock ของฐานข้อมูลระหว่างทำแต่ละงานและคืนเมื่อจบงานนั้น เปิด API สองตัวจึงไม่แย่งงานกัน ส่วน `qts purge` ใช้ lock เดียวกันและแทรกได้ระหว่างสองงาน (04 ข้อ 7) worker ไม่ถามฐานข้อมูลซ้ำๆ ตอนว่าง ตื่นเมื่อมีงานใหม่เท่านั้น
- ระหว่างแต่ละชุดใน grid ตรวจว่ามีการยกเลิกหรือกำลังปิด API หรือไม่ Ctrl+C จึงไม่ต้องรอจน grid จบ
- audit, walk-forward, sensitivity และ Monte Carlo ที่เกี่ยวกับ run ตรวจแบบเดียวกันทุกครั้งที่ `quanttouchstone` อ่านราคาจาก `Market` ซึ่งเกิดในทุกด่าน ยกเว้น G2 และรอบสุ่มของ G5 ที่ใช้ 1–3 วินาที มี test ที่ต้องไม่ผ่านถ้าด่านใดเลิกอ่าน
- `progress` ของงานเหล่านี้คือเวลาที่ใช้เทียบกับเวลาที่ประเมิน ไม่เกิน 0.95 จนกว่าจะเสร็จ ส่วน `synthetic` คือสัดส่วนของตลาดที่เสร็จ และหยุดกลางตลาดได้
- `qts backtest run` ที่มี `family_id` และ `qts audit run` ของข้อมูลจริงถือ lock ของ worker เองตั้งแต่ก่อนอ่านราคาจนบันทึกเสร็จ งานใน API และ `qts purge` จึงรอ รอ lock ไม่เกิน 60 วินาที ไม่ได้แล้วบอกว่างานไหนถืออยู่ ไม่แย่ง
- **ก่อนเปิด `hosted` ต้องวัดเวลาของ audit และความหน่วงของ API บน Render จริง** ที่วัดแล้วคือเครื่องของเจ้าของเท่านั้น
- ผลของงาน, `trials` และสถานะ `succeeded` บันทึกใน transaction เดียว งานที่ถูกยกเลิก ถูกตัด หรือล้มเหลวไม่ทิ้งอะไรไว้ และ `N` ไม่เปลี่ยน
- หน้าเว็บถามสถานะทุก 2 วินาที หลัง 30 วินาทีเปลี่ยนเป็นทุก 5 วินาที
- เมื่อปิด API งานที่กำลังทำเป็น `interrupted` ถ้าเครื่องดับก่อนจะเปลี่ยนตอน API เริ่มใหม่ ให้กดรันใหม่ได้ ส่วนงานที่รออยู่ (`queued`) ทำต่อเอง

## 8. สภาพแวดล้อม

| | ฐานข้อมูล | ข้อมูล |
|---|---|---|
| Local | Postgres ผ่าน Docker Compose | จำลอง (demo) และจริงเมื่อ owner ล็อกอินและรัน ingest |
| CI | Postgres service container | fixture เท่านั้น ไม่เรียก API ภายนอก |
| Hosted (เฟส D) | Neon | จำลองและแหล่งราชการเท่านั้น ทุกบทบาทรวม owner |

คำสั่งเดียวเริ่มระบบ local: `make dev` ทำตามลำดับ
1. สร้าง `.env` ถ้ายังไม่มี (ข้อ 9) และหยุดถ้า `DATABASE_URL` ไม่ได้ชี้มาที่เครื่องนี้ (`127.0.0.1`, `localhost` หรือ `::1`) เพราะขั้น 3 และ 4 เขียนฐานข้อมูล ข้อความต้องไม่พิมพ์ URL
2. เริ่ม Postgres และรอจนพร้อม
3. รัน migration
4. รัน `qts demo build --seed 42 --if-needed` ข้ามเฉพาะเมื่อเดโมในฐานข้อมูลครบและสร้างด้วยโค้ดกับ seed ชุดปัจจุบัน (03 ข้อ 10)
5. เริ่ม API และ web

ขั้นใดล้มเหลวให้หยุดพร้อมบอกสาเหตุ ห้ามเปิดเว็บที่เดโมว่าง ต้องทำได้โดยไม่มี key และรันซ้ำได้

## 9. ตัวแปรสภาพแวดล้อม

| ชื่อ | ใช้ที่ | ความหมาย |
|---|---|---|
| `RUN_MODE` | web, api | `local` หรือ `hosted` |
| `DATABASE_URL` | api, actions | Postgres ใช้รูปแบบ `postgresql+psycopg://` |
| `API_JWT_SECRET` | web, api | สุ่มอย่างน้อย 32 ไบต์ |
| `AUTH_SECRET`, `AUTH_GITHUB_ID`, `AUTH_GITHUB_SECRET` | web | Auth.js |
| `OWNER_GITHUB_ID` | web, api | เลข ID ไม่ใช่ชื่อผู้ใช้ |
| `WEB_ORIGIN` | api | CORS อนุญาตที่อยู่นี้ที่เดียว (GET, POST, PUT, DELETE) ว่างแล้วไม่อนุญาตใคร มี `*` แล้ว API ไม่เริ่ม |
| `NEXT_PUBLIC_API_URL` | web | ที่อยู่ API |
| `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY` | api, CLI เฉพาะ `local` | ราคาและปันผล ใช้ key ของบัญชี paper อ่านข้อมูลอย่างเดียว |
| `FINNHUB_API_KEY` | api, CLI เฉพาะ `local` | quote, ข่าว และวันประกาศงบของหุ้นสหรัฐ |
| `SEC_CONTACT_EMAIL` | CLI, actions | SEC ขออีเมลติดต่อใน User-Agent ส่งให้ `sec.gov` เท่านั้น ห้ามพิมพ์ใน log ว่างแล้วข้ามการดึงงบ |
| `RESEND_API_KEY`, `ALERT_EMAIL_TO` | api, CLI | อีเมล ผู้รับมีได้ที่อยู่เดียว |
| `ALERT_EMAIL_DETAIL` | api, CLI | `count` (เริ่มต้น) ส่งแค่จำนวน หรือ `full` ส่งรายละเอียดของแจ้งเตือนจาก Alpaca ค่าว่างหรือไม่รู้จักถือเป็น `count` (10 ข้อ 4) |
| `DISCORD_WEBHOOK_URL` | api, CLI, actions | Discord ไม่มีข้อมูลหุ้นจริง |
| `SETSMART_API_KEY` | CLI | พัก ว่างไว้ |
| `RF_THB_ANNUAL` | api, CLI, actions | อัตราปลอดความเสี่ยงของ THB ต่อปีที่เจ้าของกรอกเอง เช่น `0.015` อยู่ระหว่าง −0.05 ถึง 0.25 ไม่เช่นนั้น API ไม่เริ่ม ว่างได้ ไม่มีค่าตั้งต้น (06 ข้อ 3) |
| `LLM_PROVIDER` | api, CLI | `gemini`, `openrouter` หรือ `custom` (08 ข้อ 2) |
| `LLM_BASE_URL`, `LLM_MODEL` | api, CLI | ว่างแล้วใช้ค่าสำเร็จรูปของ `LLM_PROVIDER` ที่อยู่ต้องเป็น `https` |
| `LLM_API_KEY` | api, CLI | key ของเจ้าของ ห้ามขึ้นต้นด้วย `NEXT_PUBLIC_` และห้ามใส่ใน Vercel |
| `AI_ENABLED`, `AI_VISITOR_ENABLED` | api, CLI | สวิตช์ปิด AI ทั้งหมด / เฉพาะผู้เยี่ยมชม ตัวหลังเริ่มต้นเป็น `false` และมีเงื่อนไขก่อนเปิด (08 ข้อ 4) |
| `AI_REAL_DATA_ENABLED` | api, CLI | สวิตช์หลักให้ AI อ่านข้อมูลจริงจากแหล่งใน allowlist เริ่มต้น `false` ค่าว่างหรือค่าที่ไม่รู้จักถือเป็น `false` ไม่ทำให้ส่งข้อมูล Alpaca หรือ Finnhub ได้ (08 ข้อ 5) |
| `VISITOR_TICKET_SECRET` | web, api | ลงลายเซ็นใบผ่านผู้เยี่ยมชม คนละค่ากับ `API_JWT_SECRET` |
| `VISITOR_HASH_SECRET` | web | ใช้แปลง IP เป็นรหัส |
| `BACKUP_PASSPHRASE` | CLI เฉพาะ `local` | เข้ารหัสไฟล์สำรอง |

ตอนรันบนเครื่องเก็บใน `.env` ที่ `.gitignore` กันไว้ และมี `.env.example` ที่ไม่มีค่าจริง

**secret ตอนรันครั้งแรก**
- `make dev` สร้าง `.env` จาก `.env.example` ถ้ายังไม่มี แล้วสุ่มค่าอย่างน้อย 32 ไบต์ใส่ `API_JWT_SECRET` และ `AUTH_SECRET` ที่ว่างอยู่ ห้ามเขียนทับค่าที่มีแล้ว และห้ามพิมพ์ค่าออกจอ
- `.env.example` เว้นช่อง secret ว่าง ห้ามใส่ค่าตั้งต้น เพราะ repo เป็นสาธารณะ ใครรู้ค่าก็ปลอม token ของ owner ได้
- web และ API ไม่ยอมเริ่มถ้า secret ที่ต้องใช้ว่างหรือสั้นกว่า 32 ไบต์ ทั้งสองโหมด ส่วน `VISITOR_TICKET_SECRET` และ `VISITOR_HASH_SECRET` บังคับเฉพาะ `hosted`
- ไม่ตั้ง `OWNER_GITHUB_ID` หรือค่าของ GitHub OAuth ระบบต้องเปิดเดโมได้ แต่ปฏิเสธการล็อกอินทุกคน ห้ามถือว่าค่าว่างตรงกับใคร
- รหัสผ่าน Postgres ใน Docker เป็นค่าสำหรับพัฒนาได้ เพราะ port ผูกกับ `127.0.0.1`

**กันข้อมูลจริงขึ้น `hosted`:** ถ้า `RUN_MODE=hosted` แล้วพบ `ALPACA_*` หรือ `FINNHUB_API_KEY` ให้ API, CLI และงานบน Actions ไม่เริ่ม และห้ามใส่ key ของสองเจ้านี้ใน secret ของ Render, Vercel หรือ Actions

`data/private/` ต้องอยู่ใน `.gitignore` ก่อนเขียนไฟล์แรก และคำสั่งที่เขียนลงโฟลเดอร์นี้ต้องตรวจด้วย `git check-ignore` ถ้าไม่ถูกกันให้หยุด

ถ้า `LLM_API_KEY` ว่าง ระบบส่วนอื่นต้องทำงานได้ปกติ และหน้า AI แสดงตัวอย่างที่บันทึกไว้

## 10. Observability
- log เป็น JSON มี `request_id`, เส้นทาง, เวลา, สถานะ ห้ามมี header, เนื้อหาแชท, เนื้อหาแจ้งเตือน หรือที่อยู่อีเมล
- เส้นทางใน log คือแม่แบบของ route เช่น `/api/v1/instruments/{instrument_id}` ไม่มี query string และปิด access log ของ uvicorn ความผิดพลาดที่ไม่คาดไว้บันทึกแค่ชนิดกับไฟล์และบรรทัด ไม่บันทึกข้อความ เพราะอาจมีค่าของข้อมูลหรือที่อยู่ฐานข้อมูล
- `GET /healthz` ไม่แตะฐานข้อมูล, `GET /readyz` ตรวจฐานข้อมูล
- งานตามเวลาทุกครั้งเขียน `ingest_runs` ล้มเหลวแล้วแจ้งด้วยการแจ้งเตือนของ macOS (10 ข้อ 5.1) และแจ้ง Discord ตั้งแต่เฟส 3
