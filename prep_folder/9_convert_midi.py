import os
import glob
import subprocess

# --- ตั้งค่าระบบ ---
SOUNDFONT_PATH = "./FluidR3_GM.sf2"
MIDI_FOLDER = "./Drum_Dataset_With_Genre/Unknown_Genre/"
WAV_OUTPUT_FOLDER = "./my_wav_files/"
TRACKING_FILE = "./convertmidi2wavfile_01.txt" # ไฟล์เก็บประวัติ
MAX_LIMIT = 250 # จำกัดจำนวนต่อการรัน 1 ครั้ง

# ตรวจสอบว่ามีไฟล์ SoundFont อยู่จริงหรือไม่
if not os.path.exists(SOUNDFONT_PATH):
    print(f"❌ ไม่พบ SoundFont ที่: {SOUNDFONT_PATH}")
    exit(1)

def convert_midi_to_wav(midi_path, output_dir):
    """ฟังก์ชันแปลงไฟล์ MIDI เป็น WAV ด้วย subprocess"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    filename = os.path.basename(midi_path)
    base_name = os.path.splitext(filename)[0]
    wav_path = os.path.join(output_dir, f"{base_name}.wav")

    print(f"{filename}")

    command = [
        "fluidsynth", 
        "-ni",                      
        "-F", wav_path,             
        "-r", "44100",              
        SOUNDFONT_PATH,             
        midi_path                   
    ]

    try:
        # สั่งรันคำสั่งเบื้องหลัง
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return True # คืนค่า True ถ้าสำเร็จ
    except subprocess.CalledProcessError as e:
        print(f"❌ เกิดข้อผิดพลาดกับไฟล์ {filename}:")
        print(e.stderr.decode('utf-8', errors='ignore'))
        return False # คืนค่า False ถ้าล้มเหลว

# --- การทำงานหลัก ---

# 1. โหลดรายชื่อไฟล์ที่เคยแปลงแล้วจาก Text file
converted_files = set()
if os.path.exists(TRACKING_FILE):
    with open(TRACKING_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            clean_name = line.strip()
            if clean_name:
                converted_files.add(clean_name)
    print(f"📂 พบประวัติการแปลงแล้วจำนวน {len(converted_files)} ไฟล์")
else:
    print("📂 ยังไม่มีประวัติการแปลง (สร้างไฟล์ประวัติใหม่)")

# 2. ดึงรายชื่อไฟล์ MIDI ทั้งหมด
all_midi_files = glob.glob(os.path.join(MIDI_FOLDER, "*.mid")) + glob.glob(os.path.join(MIDI_FOLDER, "*.midi"))

if len(all_midi_files) == 0:
    print(f"⚠️ ไม่พบไฟล์ MIDI ในโฟลเดอร์ {MIDI_FOLDER}")
    exit()

# 3. คัดกรองเฉพาะไฟล์ที่ "ยังไม่เคยแปลง"
pending_files = []
for midi_path in all_midi_files:
    filename = os.path.basename(midi_path)
    if filename not in converted_files:
        pending_files.append(midi_path)

print(f"📊 ไฟล์ทั้งหมด: {len(all_midi_files)} | รอแปลง: {len(pending_files)}")

# 4. จำกัดจำนวนการทำงาน
files_to_process = pending_files[:MAX_LIMIT]

if len(files_to_process) == 0:
    print("✅ ไม่มีไฟล์ใหม่ที่ต้องแปลงแล้ว ทุกอย่างครบถ้วน!")
else:
    print(f"⏳ เริ่มการแปลงจำนวน {len(files_to_process)} ไฟล์ในรอบนี้...")
    
    # เปิดไฟล์ประวัติแบบ 'a' (Append) เพื่อเขียนต่อท้ายทีละบรรทัด
    # ใช้ f.flush() เพื่อบังคับให้บันทึกลงดิสก์ทันที ป้องกันข้อมูลหายถ้าโปรแกรมดับ
    with open(TRACKING_FILE, 'a', encoding='utf-8') as f:
        success_count = 0
        
        for midi_path in files_to_process:
            filename = os.path.basename(midi_path)
            
            # ทำการแปลง
            is_success = convert_midi_to_wav(midi_path, WAV_OUTPUT_FOLDER)
            
            if is_success:
                # ถ้าสำเร็จ ให้บันทึกชื่อลง Text file
                f.write(filename + '\n')
                f.flush() 
                success_count += 1
                
    print(f"\n🎉 จบรอบการทำงาน! แปลงสำเร็จ {success_count}/{len(files_to_process)} ไฟล์")
    if len(pending_files) > MAX_LIMIT:
        print(f"👉 สั่งรันโปรแกรมใหม่อีกครั้งเพื่อแปลง {len(pending_files) - MAX_LIMIT} ไฟล์ที่เหลือครับ")