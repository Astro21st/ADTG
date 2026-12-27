import os
import shutil
import mido

source_folder = '/Users/pythcmk/Documents/Claude/Projects/AI Drum Track Generator/AI_Drum_Dataset'
destination_folder = '/Users/pythcmk/Documents/Claude/Projects/AI Drum Track Generator/Drum_Dataset'

if not os.path.exists(destination_folder):
    os.makedirs(destination_folder)
    print(f"สร้างโฟลเดอร์ปลายทาง: {destination_folder}")

def has_drum_track(midi_path):
    """ฟังก์ชันตรวจสอบว่าไฟล์ MIDI มีคำว่า 'drums' ซ่อนอยู่ในชื่อแทร็กหรือข้อความใดๆ หรือไม่"""
    try:
        mid = mido.MidiFile(midi_path)
        for track in mid.tracks:
            for msg in track:
                # ตรวจสอบเฉพาะ meta message ที่มีข้อมูลประเภท Text หรือ Name
                if msg.is_meta:
                    text_to_check = ""
                    
                    # เช็คว่า message นั้นมี attribute 'name' (เช่น track_name, instrument_name) หรือไม่
                    if hasattr(msg, 'name'):
                        text_to_check = msg.name
                    # เช็คว่า message นั้นมี attribute 'text' (เช่น text, marker) หรือไม่
                    elif hasattr(msg, 'text'):
                        text_to_check = msg.text
                    
                    # แปลงเป็นตัวพิมพ์เล็กทั้งหมด แล้วดูว่ามีคำว่า 'drums' อยู่ในนั้นหรือไม่
                    if text_to_check and 'drums' in text_to_check.lower():
                        return True
                        
    except Exception as e:
        # ปิดการแสดงผล Error รายไฟล์ชั่วคราว เพื่อไม่ให้หน้าจอรกรุงรัง (สามารถเปิดคอมเมนต์ได้ถ้าต้องการดู)
        # print(f"[-] ข้ามไฟล์ที่อ่านไม่ได้ {os.path.basename(midi_path)}: {e}")
        pass
        
    return False

def main():
    copied_count = 0
    total_files = 0
    
    print("กำลังเริ่มค้นหาไฟล์...")
    
    for root, dirs, files in os.walk(source_folder):
        for file in files:
            if file.lower().endswith(('.mid', '.midi')):
                total_files += 1
                file_path = os.path.join(root, file)
                
                if has_drum_track(file_path):
                    dest_path = os.path.join(destination_folder, file)
                    shutil.copy2(file_path, dest_path)
                    print(f"[+] คัดลอกแล้ว: {file}")
                    copied_count += 1
                    
    print("-" * 30)
    print(f"ค้นพบไฟล์ MIDI ทั้งหมด: {total_files} ไฟล์")
    print(f"คัดลอกไฟล์ที่มีแทร็ก 'drums' สำเร็จ: {copied_count} ไฟล์")

if __name__ == "__main__":
    main()