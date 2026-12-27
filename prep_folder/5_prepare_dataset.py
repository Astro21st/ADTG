import os
import json
import shutil
from tqdm import tqdm

def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def prepare_drum_dataset(slms_dir, lmd_dir, output_dir):
    print(f"--- กำลังเตรียม Dataset สำหรับ AI Drum Track ---")
    
    # สร้างโฟลเดอร์ปลายทางหากยังไม่มี
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"📂 สร้างโฟลเดอร์ปลายทาง: {output_dir}")

    strict_split_file = os.path.join(slms_dir, "SLMS strict (train val test split) - 6048 files.json")
    markers_file = os.path.join(slms_dir, "markers_qn - 7802 files.json")
    
    try:
        splits = load_json(strict_split_file)
        markers = load_json(markers_file)
    except FileNotFoundError as e:
        print(f"❌ หาไฟล์ไม่พบ: {e}")
        return

    # จัดเตรียมรายชื่อไฟล์ที่ต้องการดึง
    items_to_process = []
    if isinstance(splits, dict):
        for key, value in splits.items():
            if isinstance(value, list):
                for file_id in value:
                    items_to_process.append((file_id, key))
            else:
                items_to_process.append((key, value))

    success_count = 0
    missing_files = []
    final_metadata = []

    print("\nกำลังคัดลอกไฟล์ MIDI ไปยังโฟลเดอร์ใหม่...")
    
    # ใช้ tqdm เพื่อแสดงแถบความคืบหน้า
    for file_id, split_type in tqdm(items_to_process, desc="Copying MIDI files"):
        # 1. หา Path ต้นทาง
        first_char = file_id[0] 
        source_midi = os.path.join(lmd_dir, first_char, f"{file_id}.mid")
        
        # 2. กำหนด Path ปลายทาง (เอาไปกองรวมกันในโฟลเดอร์เดียว)
        target_midi = os.path.join(output_dir, f"{file_id}.mid")
        
        if os.path.exists(source_midi):
            # --- หากต้องการ ย้าย (Move) แทน คัดลอก (Copy) ให้เปลี่ยนบรรทัดล่างนี้เป็น ---
            # shutil.move(source_midi, target_midi)
            shutil.copy2(source_midi, target_midi)
            
            # เก็บข้อมูล Metadata ไว้ใช้ตอนเทรน
            song_markers = markers.get(file_id, [])
            final_metadata.append({
                "file_id": file_id,
                "split": split_type,
                "markers": song_markers
            })
            success_count += 1
        else:
            missing_files.append(file_id)

    # บันทึก Metadata เป็นไฟล์ JSON ไว้ในโฟลเดอร์ใหม่ เพื่อความสะดวกในการใช้งาน
    metadata_path = os.path.join(output_dir, "drum_dataset_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(final_metadata, f, indent=4)

    print("\n--- สรุปผลการดำเนินการ ---")
    print(f"✅ คัดลอกไฟล์สำเร็จ: {success_count:,} เพลง")
    print(f"📄 สร้างไฟล์ Metadata สำหรับนำไปเทรนไว้ที่: {metadata_path}")
    
    if missing_files:
        print(f"❌ หาไฟล์ต้นฉบับไม่พบ: {len(missing_files):,} เพลง")

if __name__ == "__main__":
    # --- กำหนด Path ให้ตรงกับเครื่องของคุณ ---
    # โฟลเดอร์ที่เก็บข้อมูล SLMS
    SLMS_DIRECTORY = "./slms_dataset/SLMS-main/v1.0.0"
    
    # โฟลเดอร์ต้นฉบับของ LMD-full
    LMD_DIRECTORY = "./lmd_dataset/lmd_full"
    
    # โฟลเดอร์ใหม่ที่คุณต้องการนำข้อมูลมาจัดเตรียมไว้ (สามารถเปลี่ยนชื่อได้ตามต้องการ)
    OUTPUT_DIRECTORY = "./AI_Drum_Dataset"
    
    prepare_drum_dataset(SLMS_DIRECTORY, LMD_DIRECTORY, OUTPUT_DIRECTORY)