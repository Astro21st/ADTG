import os
import requests
import zipfile
from io import BytesIO

def download_slms(extract_dir="./slms_dataset"):
    # URL สำหรับดาวน์โหลดไฟล์ ZIP ของ Repository SLMS จาก GitHub
    url = "https://github.com/m-malandro/SLMS/archive/refs/heads/main.zip"

    # สร้างโฟลเดอร์เป้าหมายหากยังไม่มี
    if not os.path.exists(extract_dir):
        os.makedirs(extract_dir)

    print("กำลังดาวน์โหลด The Segmented Lakh MIDI Subset (SLMS) จาก GitHub...")

    try:
        # ดาวน์โหลดไฟล์แบบ Stream เพื่อเก็บเข้า Memory
        response = requests.get(url, stream=True)
        response.raise_for_status() # ตรวจสอบการเชื่อมต่อ

        print("ดาวน์โหลดสำเร็จ! กำลังแตกไฟล์...")

        # อ่านไฟล์ ZIP จาก Memory (BytesIO) และแตกไฟล์ลงในโฟลเดอร์ที่กำหนด
        with zipfile.ZipFile(BytesIO(response.content)) as zip_ref:
            zip_ref.extractall(extract_dir)

        print(f"กระบวนการเสร็จสมบูรณ์! ข้อมูลของคุณถูกเก็บไว้ที่โฟลเดอร์: {extract_dir}")

    except requests.exceptions.RequestException as e:
        print(f"เกิดข้อผิดพลาดในการดาวน์โหลด: {e}")
    except zipfile.BadZipFile:
        print("เกิดข้อผิดพลาด: ไฟล์ที่ดาวน์โหลดมาไม่ใช่ไฟล์ ZIP ที่สมบูรณ์")

if __name__ == "__main__":
    # ระบุชื่อโฟลเดอร์ที่คุณต้องการเก็บไฟล์
    download_directory = "./slms_dataset"

    # เริ่มกระบวนการดาวน์โหลด
    download_slms(download_directory)