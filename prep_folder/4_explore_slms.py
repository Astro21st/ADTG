import os
import glob
import json
import pandas as pd

def explore_slms_dataset(base_dir="./slms_dataset"):
    # 1. จัดการเรื่อง Path (GitHub มักจะสร้างโฟลเดอร์ชื่อ SLMS-main ซ้อนข้างในอีกชั้น)
    work_dir = base_dir
    if os.path.exists(os.path.join(base_dir, "SLMS-main")):
        work_dir = os.path.join(base_dir, "SLMS-main")

    print(f"==========================================================")
    print(f" 📂 กำลังสแกนชุดข้อมูลที่: {os.path.abspath(work_dir)}")
    print(f"==========================================================\n")

    all_files = []
    ext_counter = {}

    # เดินสำรวจทุกโฟลเดอร์ย่อย
    for root, _, files in os.walk(work_dir):
        for file in files:
            full_path = os.path.join(root, file)
            all_files.append(full_path)
            ext = os.path.splitext(file)[1].lower() or "[ไม่มีนามสกุล]"
            ext_counter[ext] = ext_counter.get(ext, 0) + 1

    if not all_files:
        print("❌ ไม่พบไฟล์ใดๆ ในโฟลเดอร์นี้ ลองตรวจสอบ Path อีกครั้งครับ")
        return

    # --- ส่วนที่ 1: สรุปประเภทไฟล์ ---
    print("[1] สรุปภาพรวมไฟล์ที่พบ:")
    print(f"    จำนวนไฟล์รวมทั้งหมด : {len(all_files):,} ไฟล์")
    for ext, count in sorted(ext_counter.items(), key=lambda x: x[1], reverse=True):
        print(f"    - นามสกุล {ext:<12} : {count:,} ไฟล์")
    print()

    # --- ส่วนที่ 2: มองหาไฟล์ตารางสารบัญ (Metadata / Train-Test Split) ---
    print("[2] ค้นหาไฟล์กลางที่สำคัญ (เช่น metadata, split, index):")
    meta_keywords = ['meta', 'index', 'summary', 'train', 'test', 'split', 'info']
    found_meta = [f for f in all_files if any(k in os.path.basename(f).lower() for k in meta_keywords)]
    
    if found_meta:
        for mf in found_meta[:5]:  # แสดงสูงสุด 5 ไฟล์แรก
            print(f"    👉 พบ: {os.path.relpath(mf, work_dir)}")
    else:
        print("    (ไม่พบไฟล์ชื่อกลางที่เข้าข่าย Metadata)")
    print()

    # --- ส่วนที่ 3: แอบดูหน้าตาข้อมูลจริง (Sample Peek) ---
    print("[3] ทดลองเปิดดูโครงสร้างไฟล์ข้อมูลตัวอย่าง 1 ไฟล์:")
    
    # กรองเอาเฉพาะไฟล์ที่น่าจะเป็นตัวเก็บ Annotation
    target_extensions = ('.csv', '.tsv', '.txt', '.json', '.lab')
    data_files = [f for f in all_files if f.endswith(target_extensions) and f not in found_meta]

    if not data_files:
        print("    ❌ ไม่พบไฟล์ตารางหรือข้อความที่สามารถแอบดูได้")
        return

    sample_file = data_files[0]
    sample_ext = os.path.splitext(sample_file)[1].lower()
    
    print(f"    สุ่มได้ไฟล์: {os.path.relpath(sample_file, work_dir)}")
    print("    " + "-"*50)

    try:
        if sample_ext == '.json':
            with open(sample_file, 'r', encoding='utf-8') as f:
                content = json.load(f)
            # ปริ้นคีย์หลักๆ ออกมาดู
            print(json.dumps(content, indent=2, ensure_ascii=False)[:700] + "\n    ... (ตัดทอนมาเฉพาะส่วนแรก)")

        elif sample_ext in ['.csv', '.tsv']:
            sep = '\t' if sample_ext == '.tsv' else ','
            df = pd.read_csv(sample_file, sep=sep, nrows=8)
            print(df.to_string(index=False))

        else: # กลุ่ม .txt หรือ .lab
            with open(sample_file, 'r', encoding='utf-8', errors='ignore') as f:
                lines = [f.readline().strip() for _ in range(10)]
            for line in lines:
                if line: print(f"    {line}")

    except Exception as e:
        print(f"    ❌ เกิดข้อผิดพลาดในการลองอ่านไฟล์: {e}")

    print("\n==========================================================")
    print("💡 คำแนะนำขั้นตอนถัดไป:")
    print(" 1. ดูผลลัพธ์ในข้อ [3] ว่ามันเก็บคอลัมน์อะไรบ้าง (เช่น 'start', 'end', 'label')")
    print(" 2. เอาหน้าตาไฟล์ที่เห็นนี้ มาสั่งให้ผมเขียนโค้ด 'ดึงสถิติเชิงลึก' ต่อได้เลยครับ!")

if __name__ == "__main__":
    # ระบุโฟลเดอร์ที่คุณแตกไฟล์ SLMS ไว้
    explore_slms_dataset("./slms_dataset")