import os
import json
import shutil

# 1. กำหนด Path ของโฟลเดอร์ต่างๆ (สามารถปรับแก้ได้ถ้า Path เปลี่ยน)
base_path = "/Users/pythcmk/Documents/Claude/Projects/AI Drum Track Generator"
midi_dir = os.path.join(base_path, "Drum_Dataset")
metadata_dir = os.path.join(base_path, "metadata")
output_dir = os.path.join(base_path, "Drum_Dataset_With_Genre")

cls_file = os.path.join(metadata_dir, "msd_tagtraum_cd2c.cls")
match_file = os.path.join(metadata_dir, "match_scores.json")

def main():
    print("กำลังโหลดข้อมูล Genre จาก Tagtraum...")
    track_to_genre = {}
    
    # อ่านไฟล์ .cls (ข้ามบรรทัดที่ขึ้นต้นด้วย # ซึ่งเป็น Comment)
    with open(cls_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('#'): continue
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                track_id = parts[0]
                genre = parts[1] # ดึง Genre หลักมาใช้
                track_to_genre[track_id] = genre

    print("กำลังโหลดข้อมูล Match Scores...")
    midi_to_track = {}
    
    # อ่านไฟล์ match_scores.json
    # หมายเหตุ: โครงสร้าง JSON ของ LMD อาจแตกต่างกัน โค้ดนี้รองรับรูปแบบหลักๆ
    with open(match_file, 'r', encoding='utf-8') as f:
        match_data = json.load(f)
        for key, value in match_data.items():
            # กรณี key เป็น MSD Track ID และ value เป็น Dict ของ MIDI IDs
            if isinstance(value, dict):
                for midi_id in value.keys():
                    midi_to_track[midi_id] = key
            # กรณี key เป็น MIDI ID และ value เป็น MSD Track ID ตรงๆ
            elif isinstance(value, str):
                midi_to_track[key] = value

    print("กำลังประมวลผลไฟล์ MIDI และจัดหมวดหมู่...")
    os.makedirs(output_dir, exist_ok=True)
    success_count = 0
    fail_count = 0

    # วนลูปไฟล์ทั้งหมดในโฟลเดอร์ Drum_Dataset
    for filename in os.listdir(midi_dir):
        if not (filename.endswith('.mid') or filename.endswith('.midi')):
            continue

        # สมมติว่าชื่อไฟล์คือ MIDI ID (ไม่รวมนามสกุล .mid)
        midi_id = os.path.splitext(filename)[0]
        
        # 1. หา MSD Track ID
        msd_id = midi_to_track.get(midi_id)
        
        # 2. หา Genre
        genre = track_to_genre.get(msd_id) if msd_id else None

        if genre:
            # ทำความสะอาดชื่อ Genre ไม่ให้มีอักขระพิเศษที่ห้ามใช้ตั้งชื่อโฟลเดอร์
            safe_genre_name = "".join([c for c in genre if c.isalnum() or c in [' ', '-']]).strip()
            target_dir = os.path.join(output_dir, safe_genre_name)
            success_count += 1
        else:
            # ถ้าไม่เจอ Genre ให้เอาไปไว้ที่โฟลเดอร์ Unknown
            target_dir = os.path.join(output_dir, "Unknown_Genre")
            fail_count += 1

        # สร้างโฟลเดอร์แนวเพลง (ถ้ายังไม่มี) และ Copy ไฟล์
        os.makedirs(target_dir, exist_ok=True)
        shutil.copy2(os.path.join(midi_dir, filename), os.path.join(target_dir, filename))

    print("-" * 30)
    print("✅ ทำงานเสร็จสิ้น!")
    print(f"🎵 จับคู่และคัดลอกสำเร็จ: {success_count} ไฟล์")
    print(f"❓ ไม่พบแนวเพลง (อยู่ใน Unknown_Genre): {fail_count} ไฟล์")

if __name__ == "__main__":
    main()