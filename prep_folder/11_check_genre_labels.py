# -*- coding: utf-8 -*-
"""
11_check_genre_labels.py — ตรวจความน่าเชื่อถือของป้ายแนวเพลงจาก Wav2Vec2 (หัวข้อ 3.7.3)

แนวคิด: ไฟล์ 195 ไฟล์ที่ได้แนวเพลงจาก Tagtraum (ไม่ได้ผ่าน Wav2Vec2) มี "ป้ายอ้างอิง" อยู่แล้ว
→ ให้ Wav2Vec2 จำแนกไฟล์เหล่านี้ด้วยขั้นตอนเดียวกับสคริปต์ 9 และ 10 แล้วดูว่าตรงกับ Tagtraum กี่เปอร์เซ็นต์

วิธีรัน (ในโฟลเดอร์ prep_folder ด้วย venv312):
    source ../venv312/bin/activate
    python 11_check_genre_labels.py
ทำงานต่อจากจุดเดิมได้ถ้าหยุดกลางทาง (อ่านผลเก่าจาก genre_label_check.csv)
ไฟล์ที่เคยได้ Unknown (เช่น หน่วยความจำไม่พอ) จะถูกลองใหม่อัตโนมัติทุกครั้งที่รัน

v2: บังคับรันบน CPU — บน Mac รุ่นใหม่ pipeline เลือก GPU (MPS) เอง แล้วหน่วยความจำไม่พอกับเพลงยาว
    (ป้อนทั้งเพลงเหมือนตอนติดป้าย 1,850 ไฟล์ด้วยสคริปต์ 10 จึงเทียบกันได้ตรง ๆ)
"""
import os, csv, zipfile, tempfile, subprocess, collections, time
from transformers import pipeline

ZIP_PATH   = "./Drum_Dataset_With_Genre_Section.zip"   # ชุดข้อมูลฉบับสุดท้าย (1,992 + 53 ไฟล์)
W2V_CSV    = "./merged_output.csv"                     # ผล Wav2Vec2 เดิม (1,850 ไฟล์)
SOUNDFONT  = "./FluidR3_GM.sf2"
MODEL_PATH = "./my_local_model"
OUT_CSV    = "./genre_label_check.csv"

GTZAN = {'blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock'}

# ---------------------------------------------------------------- 1) หาไฟล์ที่ได้ป้ายจาก Tagtraum
w2v_ids = set()
with open(W2V_CSV, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        w2v_ids.add(os.path.splitext(r["File Name"])[0])

z = zipfile.ZipFile(ZIP_PATH)
targets = []                                           # (แนวเพลงจาก Tagtraum, ชื่อไฟล์ใน zip)
for n in z.namelist():
    p = n.split("/")
    if "__MACOSX" in n or len(p) != 3 or not n.lower().endswith(".mid") or p[2].startswith("._"):
        continue
    genre, file_id = p[1], os.path.splitext(p[2])[0]
    if genre != "Unknown_Genre" and file_id not in w2v_ids:
        targets.append((genre, n))
print(f"ไฟล์ที่ได้แนวเพลงจาก Tagtraum: {len(targets)} ไฟล์ {dict(collections.Counter(g for g, _ in targets))}")

# ---------------------------------------------------------------- 2) จำแนกด้วย Wav2Vec2 (ทำต่อจากผลเดิมได้)
done = {}
if os.path.exists(OUT_CSV):
    with open(OUT_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            done[r["file"]] = r                        # ถ้าไฟล์เดียวกันมีหลายแถว ใช้แถวล่าสุด
retry = sum(r["wav2vec2"] == "Unknown" for r in done.values())
print(f"มีผลเดิมแล้ว {len(done) - retry} ไฟล์ · ไฟล์ที่เคยได้ Unknown จะลองใหม่ {retry} ไฟล์")

clf = pipeline(task="audio-classification", model=MODEL_PATH, device="cpu")   # ไม่ใช้ GPU (MPS)
print(f"อุปกรณ์ที่ใช้: {clf.device}")
new_file = not os.path.exists(OUT_CSV)
with open(OUT_CSV, "a", newline="", encoding="utf-8") as fout, tempfile.TemporaryDirectory() as tmp:
    w = csv.writer(fout)
    if new_file:
        w.writerow(["file", "tagtraum", "wav2vec2", "confidence"])
    for i, (genre, name) in enumerate(targets, 1):
        fid = os.path.splitext(os.path.basename(name))[0]
        if fid in done and done[fid]["wav2vec2"] != "Unknown":
            continue
        t0 = time.time()
        mid = os.path.join(tmp, fid + ".mid")
        wav = os.path.join(tmp, fid + ".wav")
        with open(mid, "wb") as f:
            f.write(z.read(name))
        try:
            subprocess.run(["fluidsynth", "-ni", "-F", wav, "-r", "44100", SOUNDFONT, mid],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            pred = clf(wav)[0]
            label, conf = pred["label"], round(pred["score"] * 100, 2)
        except Exception as e:
            print(f"❌ {fid}: {e}")
            label, conf = "Unknown", 0.0
        w.writerow([fid, genre, label, conf]); fout.flush()
        done[fid] = {"file": fid, "tagtraum": genre, "wav2vec2": label, "confidence": conf}
        for pth in (mid, wav):
            if os.path.exists(pth):
                os.remove(pth)
        print(f"[{i}/{len(targets)}] {fid}  Tagtraum={genre}  Wav2Vec2={label} ({conf}%)  · {time.time() - t0:.0f} วินาที")

# เขียน CSV ใหม่ให้เหลือไฟล์ละ 1 แถว (ตัดแถว Unknown เก่าที่ลองใหม่แล้วออก)
tmp_csv = OUT_CSV + ".tmp"
with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["file", "tagtraum", "wav2vec2", "confidence"])
    for r in done.values():
        w.writerow([r["file"], r["tagtraum"], r["wav2vec2"], r["confidence"]])
os.replace(tmp_csv, OUT_CSV)

# ---------------------------------------------------------------- 3) สรุปผล
rows = list(done.values())
ok_rows = [r for r in rows if r["wav2vec2"] != "Unknown"]
comparable = [r for r in ok_rows if r["tagtraum"].lower() in GTZAN]
correct = [r for r in comparable if r["wav2vec2"].lower() == r["tagtraum"].lower()]
print("\n================ สรุป (คัดลอกส่วนนี้ไปให้ Claude) ================")
print(f"จำแนกสำเร็จ {len(ok_rows)}/{len(rows)} ไฟล์")
if comparable:
    print(f"แนวเพลงที่เทียบได้ (มีทั้งใน Tagtraum และ GTZAN): {len(comparable)} ไฟล์ · "
          f"ตรงกัน {len(correct)} ไฟล์ = {100 * len(correct) / len(comparable):.1f}%")
print("แยกตามแนวเพลงของ Tagtraum → ผลจาก Wav2Vec2:")
by = collections.defaultdict(collections.Counter)
for r in ok_rows:
    by[r["tagtraum"]][r["wav2vec2"].lower()] += 1
for g, c in sorted(by.items(), key=lambda x: -sum(x[1].values())):
    n = sum(c.values()); hit = c.get(g.lower(), 0)
    tag = f"ตรง {hit}/{n} ({100 * hit / n:.0f}%)" if g.lower() in GTZAN else "ไม่มีใน GTZAN"
    print(f"  {g:<11} n={n:<4} {tag:<20} ทำนายเป็น: {dict(c.most_common())}")
print(f"สัดส่วนที่ถูกทำนายเป็น classical: {100 * sum(r['wav2vec2'].lower() == 'classical' for r in ok_rows) / max(1, len(ok_rows)):.1f}%")
