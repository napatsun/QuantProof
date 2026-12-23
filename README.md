# QuantTouchstone
Market analytics and strategy validation. Real edge, or just luck?

สถานะ: กำลังพัฒนา ดู spec ที่ [docs/specs](docs/specs/README.md)

## รันบนเครื่อง

ต้องมี [uv](https://docs.astral.sh/uv/), [Node.js 26](https://nodejs.org/) (เวอร์ชันใน `.node-version`), [pnpm](https://pnpm.io/installation), Docker ที่เปิดอยู่ และ `make` ส่วน Python นั้น uv ติดตั้งให้ ไม่ต้องมี key หรือบัญชีใดเลย

```bash
make dev
```

ครั้งแรกจะติดตั้งแพ็กเกจ สร้าง `.env` และสุ่ม secret ให้เอง รันซ้ำแล้วไม่เขียนทับค่าเดิม เมื่อพร้อมแล้วเปิดได้ที่

- เว็บ: http://127.0.0.1:3000
- API: http://127.0.0.1:8000/healthz

ขั้น migration และข้อมูลเดโมยังไม่มี `make dev` จะแจ้งว่าข้ามไปก่อน

**วิธีหยุด:** กด `Ctrl+C` เพื่อหยุดเว็บและ API ส่วน Postgres ยังทำงานต่อ หยุดด้วย `docker compose stop` (ข้อมูลยังอยู่)

คำสั่งอื่น: `make test`, `make lint` และ `make help`

**Audit เชื่อได้แค่ไหน:** ผลทดสอบบนตลาดจำลองอยู่ที่ [docs/calibration.md](docs/calibration.md) รันซ้ำด้วย `uv run qts calibration run` ใช้เวลาหลายสิบนาที

CI ตรวจทุก PR ที่เข้า `main` และ `sprint*-staging` ด้วย `make lint`, `make test` (รวมทดสอบกับ Postgres จริง) และ build เว็บ
