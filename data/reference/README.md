# รายชื่ออ้างอิง

รูปแบบตาม [spec 03 ข้อ 5](../../docs/specs/03-data-sources.md) `valid_from` และ `valid_to` นับรวมวันนั้นด้วย ค่าว่างใน `valid_to` แปลว่ายังอยู่ในดัชนี `symbol` เป็นชื่อตามดัชนี (`BRK.B`, `PTT`) ไม่ใช่ชื่อของ Yahoo

## sp500.csv

- ที่มา: บทความ [List of S&P 500 companies](https://en.wikipedia.org/w/index.php?oldid=1392475295) โดยผู้เขียน Wikipedia ใช้ภายใต้ [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) ไฟล์นี้จึงใช้ license เดียวกัน
- สิ่งที่แก้: เลือกเฉพาะบางคอลัมน์ แปลงเป็น CSV และปรับตาม[ประกาศของ S&P วันที่ 4 ธันวาคม 2026](https://press.spglobal.com/2026-12-04-Cheniere-Energy-and-Roivant-Sciences-Set-to-Join-S-P-500-Others-to-Join-S-P-MidCap-400-and-S-P-SmallCap-600) ที่มีผล 21 ธันวาคม เพราะตารางใน Wikipedia ฉบับนั้นยังไม่ได้แก้: `LNG` กับ `ROIV` เข้า `ARE` กับ `MOS` ออก
- มีเฉพาะสมาชิกปัจจุบันและสองตัวที่เพิ่งออก ไม่ใช่ประวัติสมาชิก จึงมี survivorship bias

## set50.csv

- ที่มา: รายชื่อบน[หน้า SET50 ของ SET](https://www.set.or.th/en/market/index/set50/overview) วันที่ 22 ธันวาคม 2026
- `valid_from` เป็น 2026-08-03 ซึ่งเป็นวันที่ของรายชื่อฉบับแก้ไขล่าสุดของรอบนี้ (วันที่นี้มาจากผู้ที่คัดลอกไฟล์ของ SET) หุ้นส่วนใหญ่เข้าดัชนีก่อนหน้านั้น ห้ามใช้เป็นวันที่เข้าดัชนี
- `valid_to` เป็นวันสุดท้ายของรอบ รายชื่อรอบ 1 มกราคม ถึง 30 มิถุนายน 2027 ประกาศแล้วและยังไม่ได้อยู่ในไฟล์นี้
- `sector` เป็นตัวย่อของ SET
