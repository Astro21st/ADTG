from transformers import pipeline

# ระบุชื่อโมเดลที่ต้องการโหลด
model_name = "dima806/music_genres_classification"
# ระบุโฟลเดอร์ที่จะเก็บโมเดล
save_directory = "./my_local_model" 

print("กำลังดาวน์โหลดโมเดลมาเก็บที่เครื่อง...")
# เรียก pipeline ขึ้นมา (มันจะโหลดโมเดลจากเน็ต)
classifier = pipeline(task="audio-classification", model=model_name)

# สั่งให้เซฟโมเดลที่โหลดมา ลงในโฟลเดอร์ที่กำหนด
classifier.save_pretrained(save_directory)
print("ดาวน์โหลดและบันทึกโมเดลเรียบร้อย!")