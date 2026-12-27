import os
import glob
import random
try:
    import mido
except ImportError:
    print("❌ ไม่พบไลบรารี mido กรุณารันคำสั่ง: pip install mido")
    exit()

def explore_lmd(dataset_path="./lmd_dataset"):
    print(f"--- เริ่มต้นการสำรวจโฟลเดอร์ LMD-full: {dataset_path} ---")
    
    if not os.path.exists(dataset_path):
        print(f"❌ ไม่พบโฟลเดอร์ '{dataset_path}' กรุณาตรวจสอบ Path")
        return

    print("กำลังสแกนหาไฟล์ .mid ทั้งหมด... (อาจใช้เวลาสักครู่เนื่องจากมีไฟล์กว่าแสนไฟล์)")
    
    # ค้นหาไฟล์ .mid ทั้งหมดในโฟลเดอร์และซับโฟลเดอร์
    search_pattern = os.path.join(dataset_path, "**", "*.mid")
    midi_files = glob.glob(search_pattern, recursive=True)
    
    print(f"\n✅ พบไฟล์ MIDI ทั้งหมด: {len(midi_files):,} ไฟล์")

    if not midi_files:
        print("❌ ไม่พบไฟล์ MIDI ในโฟลเดอร์นี้")
        return

    # สุ่มเลือกไฟล์มา 1 ไฟล์เพื่อดูโครงสร้างภายใน
    sample_file = random.choice(midi_files)
    print(f"\n🎵 สุ่มเปิดไฟล์ตัวอย่าง: {os.path.basename(sample_file)}")
    print(f"📍 ที่อยู่ไฟล์: {sample_file}")
    print("-" * 50)

    try:
        # เปิดไฟล์ MIDI ด้วย mido
        mid = mido.MidiFile(sample_file)
        
        print(f"⏱️ ความยาวเพลง (โดยประมาณ): {mid.length:.2f} วินาที")
        print(f"🎛️ จำนวน Track ทั้งหมด: {len(mid.tracks)} Track")
        
        print("\nรายละเอียดของแต่ละ Track (แสดงสูงสุด 5 Track แรก):")
        for i, track in enumerate(mid.tracks[:5]):
            # แสดงชื่อ Track (ถ้ามี) และจำนวน Message (เช่น การกดโน้ต, ปล่อยโน้ต, เปลี่ยนจังหวะ)
            track_name = track.name if track.name else "ไม่มีชื่อ"
            print(f"  Track {i}: {track_name} (มี {len(track)} เหตุการณ์)")
            
        print("\nตัวอย่างข้อมูลภายใน Track 0 (5 เหตุการณ์แรก):")
        # Track 0 มักจะเก็บข้อมูล Metadata เช่น Tempo, Time Signature, ชื่อเพลง
        for msg in mid.tracks[0][:5]:
            print(f"  - {msg}")
            
    except Exception as e:
        print(f"❌ ไม่สามารถอ่านไฟล์ MIDI นี้ได้: {e}")
        print("(หมายเหตุ: ไฟล์ MIDI บางไฟล์ใน Dataset อาจชำรุดหรือมี Format ที่ไม่อัปเดต)")
    print("-" * 50)

if __name__ == "__main__":
    # ระบุโฟลเดอร์ที่คุณแตกไฟล์ lmd_full เอาไว้
    # ตัวอย่างเช่น หากแตกไฟล์แล้วได้โฟลเดอร์ชื่อ lmd_full ให้แก้เป็น "./lmd_dataset/lmd_full"
    TARGET_PATH = "./lmd_dataset" 
    
    explore_lmd(TARGET_PATH)