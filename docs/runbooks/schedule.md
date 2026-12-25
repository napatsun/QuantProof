# ตั้งเวลาให้อัปเดตข้อมูลเอง

กติกาอยู่ใน [spec 10 ข้อ 5.1](../specs/10-alerts-jobs.md) ไฟล์นี้บอกวิธีใช้

## Mac (launchd)

### สิ่งที่ต้องรู้ก่อน
- ตัวตั้งเวลาไม่เปิด Docker ให้ ต้องเปิดเอง เปิดแล้วจะดึงข้อมูลให้ภายใน 30 นาที
- ทำงานเฉพาะตอนล็อกอินอยู่ เครื่องหลับจะทำเมื่อตื่น
- รันโค้ดจาก `~/.local/share/quanttouchstone/app` ไม่ใช่จาก checkout ที่ใช้พัฒนา สลับ branch ได้ตามปกติ
- ไม่ต้องให้สิทธิ์ Full Disk Access หรือสิทธิ์อ่าน Documents กับโปรแกรมใด

> **`make dev` ยังแก้ฐานหลักได้** ถ้ารันใน checkout หลักบน branch ที่ยังไม่ merge และ branch นั้นมี migration ใหม่ ฐานหลักจะถูก migrate ไปด้วย ตัวตั้งเวลาจะหยุดและแจ้งว่ารุ่นของตารางไม่ตรงกับโค้ด แต่ไม่ได้ย้อน migration ให้ ก่อนรัน `make dev` บน branch แบบนั้น ให้ดูว่ามีไฟล์ใหม่ใน `db/migrations/versions/` หรือไม่

### ติดตั้ง
รันใน checkout หลัก เปิด Docker และฐานหลักไว้ก่อน

1. เตรียมโค้ดของตัวตั้งเวลา คำสั่งแสดง commit ที่จะใช้แล้วถามก่อน

   ```bash
   uv run qts schedule update --branch sprint4-staging
   ```

2. คัดลอก key ที่จำเป็นจาก `.env` คำสั่งพิมพ์แค่ชื่อ ไม่พิมพ์ค่า

   ```bash
   uv run --env-file .env qts schedule copy-env
   ```

3. ยืนยันฐานหลัก ตรวจชื่อ container, volume และโฟลเดอร์ แล้วพิมพ์ชื่อ container

   ```bash
   uv run qts schedule database
   ```

4. เริ่มใช้งาน

   ```bash
   uv run qts schedule install
   ```

5. สั่งให้รันทันทีหนึ่งรอบ แทนการรอ

   ```bash
   launchctl kickstart gui/$(id -u)/local.quanttouchstone.schedule
   ```

ลองว่าการแจ้งเตือนขึ้นไหม ถ้าไม่ขึ้นให้เปิดใน System Settings > Notifications (มักอยู่ในชื่อ Script Editor):

```bash
osascript -e 'display notification "ทดสอบ" with title "QuantTouchstone"'
```

### ดูสถานะ

```bash
uv run --env-file .env qts status
```

บอกว่าแต่ละแหล่งสำเร็จล่าสุดเมื่อไร ข้อมูลถึงวันไหน วันที่ตรวจรายชื่อ S&P 500 และจำนวนหุ้นที่รออนุมัติ เตือนเมื่อขาดเกิน 3 วันปฏิทินโดยไม่นับวันหยุดของแหล่ง

log วันละไฟล์อยู่ที่ `~/Library/Logs/quanttouchstone/` เก็บ 30 วัน ส่วน `launchd.log` มีเฉพาะปัญหาก่อนโปรแกรมเริ่ม

### อัปเดตโค้ดหลัง merge

```bash
uv run qts schedule update
```

- เปลี่ยน branch ด้วย `--branch main` หรือ `--branch sprint5-staging` ระบบจำไว้ให้
- ถ้าเตือนว่ามี migration ใหม่ ตัวตั้งเวลาจะหยุดจนกว่าจะรันคำสั่งที่พิมพ์ให้ใน checkout ที่อยู่บน branch เดียวกัน

### เมื่อได้รับแจ้งเตือน

| ข้อความ | ทำอะไร |
|---|---|
| ยังไม่ได้เปิด Docker ข้อมูลยังไม่อัปเดต | เปิด Docker และฐานหลัก (`make dev` หรือ `docker compose up -d postgres` ใน checkout หลัก) |
| `<งาน> (<แหล่ง>)`: ล้มเหลว หรือได้บางส่วน | ดู log ของวันนั้น ระบบลองใหม่เอง |
| `prices (alpaca)`: ล้มเหลว และ log บอก `timeout` | รัน `uv run --env-file .env qts ingest prices` เอง คำสั่งนี้ไม่จำกัดเวลา |
| ข้อมูลล่าช้าเกิน 3 วัน | แหล่งยังไม่ประกาศข้อมูลใหม่ ดูเว็บของแหล่งนั้น |
| รออนุมัติจำนวนหุ้น | `uv run --env-file .env qts shares list` |
| พอร์ต 5432 ไม่ใช่ฐานหลักที่ยืนยันไว้ | มี container ของ worktree อื่นใช้พอร์ตอยู่ หรือฐานถูกสร้างใหม่ ตรวจก่อน ถ้าตั้งใจเปลี่ยนฐานให้รัน `qts schedule database` ใหม่ |
| รุ่นของตารางไม่ตรงกับโค้ด | รัน `qts schedule update` ถ้าฐานใหม่กว่า หรือรัน migration ถ้าโค้ดใหม่กว่า |

เปลี่ยน key ใน `.env` แล้วต้องรัน `copy-env` ใหม่

### ถอน

```bash
uv run qts schedule uninstall
```

ลบงานใน launchd, ไฟล์ของงาน และสำเนา key ใส่ `--all` เพื่อลบโค้ด การตั้งค่า และ log ด้วย ทั้งสองแบบไม่แตะฐานข้อมูล container หรือ volume ตรวจว่าหมดแล้วด้วยคำสั่งนี้ ซึ่งต้องตอบว่าไม่พบงาน:

```bash
launchctl print gui/$(id -u)/local.quanttouchstone.schedule
```

## Linux (cron)
ยังไม่ได้ทดสอบบนเครื่องจริง เปลี่ยน `/path/to` เป็นที่อยู่จริง และใช้ checkout ที่แยกจากที่ใช้พัฒนา

```cron
11 8 * * *  cd /path/to/QuantTouchstone && /path/to/uv run --no-sync --env-file .env qts daily --scheduled >> /path/to/qts.log 2>&1
11 10 * * 0 cd /path/to/QuantTouchstone && /path/to/uv run --no-sync --env-file .env qts weekly --scheduled >> /path/to/qts.log 2>&1
```

- cron ใช้เวลาของเครื่อง 08:11 คือเวลาไทย
- เครื่องที่หลับหรือปิดจะข้ามรอบนั้น รอบถัดไปเก็บย้อนหลังให้
- ไม่มีการตรวจ container หรือรุ่นของตาราง และไม่มีการแจ้งเตือน ดูผลด้วย `qts status`

## Windows (Task Scheduler)
ยังไม่ได้ทดสอบบนเครื่องจริง รันใน PowerShell `StartWhenAvailable` ทำให้รันเมื่อเปิดเครื่องหลังเลยเวลา ส่วน `ExecutionTimeLimit` จำเป็น เพราะบน Windows ไม่มีเวลาจำกัดต่อขั้น

```powershell
$folder = "C:\path\to\QuantTouchstone"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
$action = New-ScheduledTaskAction -Execute "uv" -Argument "run --no-sync --env-file .env qts daily --scheduled" -WorkingDirectory $folder
Register-ScheduledTask -TaskName "QuantTouchstone daily" -Action $action -Settings $settings -Trigger (New-ScheduledTaskTrigger -Daily -At 08:11)

$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 90)
$action = New-ScheduledTaskAction -Execute "uv" -Argument "run --no-sync --env-file .env qts weekly --scheduled" -WorkingDirectory $folder
Register-ScheduledTask -TaskName "QuantTouchstone weekly" -Action $action -Settings $settings -Trigger (New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday -At 10:11)
```

ถอนด้วย `Unregister-ScheduledTask -TaskName "QuantTouchstone daily"` และ `"QuantTouchstone weekly"`
