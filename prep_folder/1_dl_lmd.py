import os
import requests
import tarfile
from tqdm import tqdm

def download_lmd_full(download_dir="./lmd_dataset"):
    # URL ต้นทางของ LMD-full จากเว็บไซต์ของ Colin Raffel
    url = "http://hog.ee.columbia.edu/craffel/lmd/lmd_full.tar.gz"

    # สร้างโฟลเดอร์สำหรับเก็บไฟล์หากยังไม่มี
    if not os.path.exists(download_dir):
        os.makedirs(download_dir)

    file_path = os.path.join(download_dir, "lmd_full.tar.gz")

    print(f"กำลังดาวน์โหลด Lakh MIDI Dataset (LMD-full) ไปที่ {file_path} ...")

    # ร้องขอข้อมูลแบบ Stream เพื่อป้องกันการใช้ RAM มากเกินไป
    response = requests.get(url, stream=True)
    response.raise_for_status() # ตรวจสอบว่า URL ใช้งานได้ปกติหรือไม่

    # ดึงขนาดไฟล์รวม (Total file size)
    total_size = int(response.headers.get('content-length', 0))

    # เขียนไฟล์พร้อมแสดง Progress bar ด้วย tqdm
    with open(file_path, "wb") as file, tqdm(
        desc="Downloading",
        total=total_size,
        unit="iB",
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for data in response.iter_content(chunk_size=8192):
            size = file.write(data)
            progress_bar.update(size)

    print("\nดาวน์โหลดเสร็จสมบูรณ์!")
    return file_path

def extract_tar_gz(file_path, extract_path):
    print(f"กำลังแตกไฟล์ {file_path} ... (อาจใช้เวลาสักครู่)")
    with tarfile.open(file_path, "r:gz") as tar:
        tar.extractall(path=extract_path)
    print("แตกไฟล์เสร็จสมบูรณ์!")

if __name__ == "__main__":
    # กำหนดโฟลเดอร์ปลายทาง
    download_directory = "./lmd_dataset"

    # 1. เริ่มกระบวนการดาวน์โหลด
    downloaded_file = download_lmd_full(download_directory)

    # 2. เริ่มกระบวนการแตกไฟล์ (ลบเครื่องหมาย # ด้านล่างออกหากต้องการให้แตกไฟล์อัตโนมัติ)
    extract_tar_gz(downloaded_file, download_directory)