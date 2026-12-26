# QuantTouchstone
Market analytics and strategy validation. Real edge, or just luck?

สถานะ: กำลังพัฒนา ดู spec ที่ [docs/specs](docs/specs/README.md)

## รันบนเครื่อง

ต้องมี [uv](https://docs.astral.sh/uv/), [Node.js 26](https://nodejs.org/) (เวอร์ชันใน `.node-version`), [pnpm](https://pnpm.io/installation), Docker ที่เปิดอยู่ และ `make` ส่วน Python นั้น uv ติดตั้งให้ ไม่ต้องมี key หรือบัญชีใดเลย

```bash
make dev
```

ครั้งแรกจะติดตั้งแพ็กเกจ สร้าง `.env` และสุ่ม secret สร้างตารางในฐานข้อมูล และโหลดข้อมูลเดโมให้เอง รันซ้ำแล้วไม่เขียนทับค่าเดิม และข้ามการโหลดถ้าเดโมครบแล้ว เมื่อพร้อมแล้วเปิดได้ที่

- เว็บ: http://127.0.0.1:3000
- API: http://127.0.0.1:8000/healthz

ถ้าขั้นใดล้มเหลว `make dev` จะหยุดพร้อมบอกสาเหตุและไม่เปิดเว็บ คำสั่งนี้เขียนเฉพาะฐานข้อมูลบนเครื่องนี้

สร้างข้อมูลเดโมใหม่เอง (ข้อมูลที่ไม่ใช่เดโมไม่เปลี่ยน):

```bash
uv run --env-file .env qts demo build --seed 42
```

ดึงข้อมูลจริงที่ไม่ต้องใช้ key (งบจาก SEC ต้องตั้ง `SEC_CONTACT_EMAIL` ใน `.env` อีเมลส่งไปที่ `sec.gov` เท่านั้น) รันซ้ำได้:

```bash
uv run --env-file .env qts ingest reference   # รายชื่อ S&P 500
uv run --env-file .env qts ingest sec         # งบ ครั้งแรกใช้เวลาหลายนาที
uv run --env-file .env qts ingest rates       # ดอกเบี้ย UST13W
uv run --env-file .env qts ingest fx          # USD/THB
```

ราคาจริงจาก Alpaca ใช้ได้เฉพาะบนเครื่องของเจ้าของ key (`RUN_MODE=local`) ตั้ง `ALPACA_API_KEY_ID` และ `ALPACA_API_SECRET_KEY` ใน `.env` แล้วรันตามลำดับนี้ รอบแรกดึงตั้งแต่ปี 2016 ใช้ที่ราว 200 MB:

```bash
uv run --env-file .env qts trial run          # ลองกับหุ้น 5 ตัวในฐานข้อมูลแยกก่อน
uv run --env-file .env qts trial drop         # ลบฐานข้อมูลทดลอง
uv run --env-file .env qts ingest prices      # หุ้น, ETF, ปันผล และ split
uv run --env-file .env qts ingest btc         # BTC/USD
uv run --env-file .env qts valuations         # market cap, P/E, P/B, beta และ yield
```

เลิกใช้ Alpaca แล้วต้องลบข้อมูลทั้งหมด **ลบแล้วกู้คืนไม่ได้** ดูก่อนว่าจะลบอะไรบ้างด้วย `--dry-run`:

```bash
uv run --env-file .env qts purge --source alpaca --dry-run
```

ผลที่พิมพ์มีแค่จำนวน ถ้าใส่ `--details` จะมี symbol และวันที่ **ห้ามส่งผลแบบนี้ให้ AI หรือเผยแพร่**

หลังรอบแรก ใช้คำสั่งเดียวอัปเดตทุกแหล่ง และดูว่าข้อมูลถึงวันไหน:

```bash
uv run --env-file .env qts daily
uv run --env-file .env qts status
```

ให้ Mac รันเองทุกวันโดยไม่ต้องเปิด Terminal: [docs/runbooks/schedule.md](docs/runbooks/schedule.md)

`qts weekly` รวมสองคำสั่งแรก ถ้ามีจำนวนหุ้นที่รออนุมัติ ดูวิธีใน [data/reference](data/reference/README.md)

**วิธีหยุด:** กด `Ctrl+C` เพื่อหยุดเว็บและ API ส่วน Postgres ยังทำงานต่อ หยุดด้วย `docker compose stop` (ข้อมูลยังอยู่)

รัน backtest, audit และ Monte Carlo นอกเพดานของ API ได้จาก CLI (ดูตารางใน [spec 10 ข้อ 6](docs/specs/10-alerts-jobs.md)) ใส่ `--demo` แล้วใช้ข้อมูลจำลองและไม่บันทึกอะไร:

```bash
uv run --env-file .env qts backtest run --demo --json '{"symbol": "DM01", "strategy": "sma_cross", "params": {"fast": 20, "slow": 100}}'
```

คำสั่งอื่น: `make test`, `make lint` และ `make help`

`make test` ต้องเปิด Docker ไว้ เพราะจะเปิด Postgres ชั่วคราวแยกจากฐานข้อมูลที่ใช้พัฒนา แล้วลบเมื่อจบ ถ้ามี Postgres สำหรับทดสอบอยู่แล้วให้ตั้ง `TEST_DATABASE_URL` เทสต์จะสร้างและลบเฉพาะฐานข้อมูลชื่อ `qts_test_…` ของตัวเอง

**Audit เชื่อได้แค่ไหน:** ผลทดสอบบนตลาดจำลองอยู่ที่ [docs/calibration.md](docs/calibration.md) รันซ้ำด้วย `uv run qts calibration run` ใช้เวลาหลายสิบนาที

CI ตรวจทุก PR ที่เข้า `main` และ `sprint*-staging` ด้วย `make lint`, `make test` (รวมทดสอบกับ Postgres จริง) และ build เว็บ
