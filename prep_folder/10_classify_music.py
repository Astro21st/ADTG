import os
import glob
import csv  # นำเข้าไลบรารีสำหรับจัดการไฟล์ CSV
from transformers import pipeline

# 1. ตั้งค่าตำแหน่งโฟลเดอร์และไฟล์
LOCAL_MODEL_PATH = "./my_local_model"
WAV_FOLDER = "./my_wav_files/" 
CSV_OUTPUT_FILE = "./music_genres_result.csv"  # ตั้งชื่อไฟล์ CSV ที่ต้องการบันทึก

# 2. ตรวจสอบและดาวน์โหลดโมเดล
if not os.path.exists(LOCAL_MODEL_PATH):
    print("📥 ยังไม่มีโมเดลในเครื่อง กำลังดาวน์โหลดจาก HuggingFace...")
    model_name = "dima806/music_genres_classification"
    classifier = pipeline(task="audio-classification", model=model_name)
    classifier.save_pretrained(LOCAL_MODEL_PATH)
    print("✅ ดาวน์โหลดและบันทึกโมเดลเรียบร้อย!\n")
else:
    print("✅ พบโมเดลในเครื่องแล้ว ข้ามขั้นตอนการดาวน์โหลด\n")

# 3. โหลดโมเดลจาก Local
print("⚙️ กำลังโหลดโมเดลจากโฟลเดอร์ Local...")
try:
    genre_classifier = pipeline(task="audio-classification", model=LOCAL_MODEL_PATH)
    print("✅ โหลดโมเดลสำเร็จและพร้อมใช้งาน!\n")
except Exception as e:
    print(f"❌ เกิดข้อผิดพลาดในการโหลดโมเดล: {e}")
    exit()

# 4. ฟังก์ชันทำนายผล (ปรับให้คืนค่าแยกกันเพื่อให้ลงตาราง CSV ง่ายขึ้น)
def classify_genre_ready(wav_path):
    """ฟังก์ชันทำนายแนวเพลงจากไฟล์ WAV"""
    try:
        predictions = genre_classifier(wav_path)
        best_match = predictions[0]
        genre = best_match['label']
        confidence = best_match['score'] * 100
        
        # ส่งค่ากลับ 2 ตัว คือ ชื่อแนวเพลง และ ตัวเลขเปอร์เซ็นต์
        return genre, confidence
    except Exception as e:
        print(f"❌ เกิดข้อผิดพลาดกับไฟล์ {os.path.basename(wav_path)}: {e}")
        return "Unknown", 0.0

# 5. เริ่มรันเพื่อทำนายไฟล์ WAV และบันทึกลง CSV
print("🔎 เริ่มค้นหาไฟล์เสียง...")
wav_files = glob.glob(os.path.join(WAV_FOLDER, "*.wav"))

if len(wav_files) == 0:
    print(f"⚠️ ไม่พบไฟล์ .wav ในโฟลเดอร์: {WAV_FOLDER}")
else:
    print(f"พบไฟล์เสียงทั้งหมด {len(wav_files)} ไฟล์\n")
    
    # เปิดไฟล์ CSV เพื่อเตรียมเขียนข้อมูล (ใช้ encoding='utf-8' เพื่อรองรับภาษาต่างๆ)
    with open(CSV_OUTPUT_FILE, mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        
        # เขียนหัวตาราง (Header)
        writer.writerow(['File Name', 'Genre', 'Confidence (%)'])
        
        for wav in wav_files: 
            filename = os.path.basename(wav)
            
            # เรียกฟังก์ชันทำนายผล
            genre, confidence = classify_genre_ready(wav)
            
            # แสดงผลทางหน้าจอ
            print(f"🎵 ไฟล์: {filename}")
            print(f"   -> แนวเพลง: {genre} (ความมั่นใจ: {confidence:.2f}%)\n")
            
            # บันทึกข้อมูล 1 แถวลงใน CSV
            writer.writerow([filename, genre, f"{confidence:.2f}"])
            
    print(f"💾 บันทึกผลลัพธ์ทั้งหมดลงไฟล์ '{CSV_OUTPUT_FILE}' เรียบร้อยแล้ว!")