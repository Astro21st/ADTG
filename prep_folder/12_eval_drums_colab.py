#@title ประเมินผลเชิงปริมาณ (หัวข้อ 3.7.2): กลองที่ AI สร้าง เทียบกับกลองต้นฉบับในชุดตรวจสอบ
# วางเซลล์นี้ใน Colab แล้วรันหลังเซลล์ "โหลดโมเดลที่เทรนแล้ว" (ต้องมี model, midi_tokenizer, special_tokens_map)
# ทำงานต่อจากจุดเดิมได้ถ้า Colab หลุด (ผลบันทึกทีละช่วงลง Google Drive)
import os, json, math, random, time, collections
import torch
from tqdm.auto import tqdm

DATA_DIR = '/content/drive/MyDrive/ADTG/processed_dataset'
OUT_DIR  = '/content/drive/MyDrive/ADTG/eval'
N_WIN          = 200                        # จำนวนช่วงที่สุ่มจากชุดตรวจสอบ (seed 42) — ตรงกับในเล่ม
GENRE_TEST_WIN = 30                         # จำนวนช่วงที่ใช้ทดสอบการควบคุมด้วยแนวเพลง
GENRE_TEST     = ['Metal', 'Rock', 'Jazz']  # แนวเพลงที่ลักษณะกลองในข้อมูลฝึกต่างกันชัด (ตารางที่ 4.1)
TEMPERATURE, TOP_P, SEED, MAX_LENGTH = 0.9, 0.95, 42, 2048

assert 'model' in globals() and 'midi_tokenizer' in globals(), "รันเซลล์โหลดโมเดลก่อน"
os.makedirs(OUT_DIR, exist_ok=True)
PAD, BOS, EOS, SEP = (special_tokens_map[k] for k in ("PAD", "BOS", "EOS", "SEP"))

# ---------------------------------------------------------------- ตัวชี้วัด (เหมือนที่ใช้คำนวณในเล่ม)
DRUM_GROUP = {35: 'K', 36: 'K', 37: 'S', 38: 'S', 39: 'S', 40: 'S', 42: 'H', 44: 'H', 46: 'H',
              41: 'T', 43: 'T', 45: 'T', 47: 'T', 48: 'T', 50: 'T',
              49: 'C', 52: 'C', 55: 'C', 57: 'C', 51: 'R', 53: 'R', 59: 'R'}
GROUPS, Q = ['K', 'S', 'H', 'T', 'C', 'R', 'P'], 16

def drum_notes_from_tokens(ids):
    if not ids:
        return [], None
    s = midi_tokenizer.decode(ids)
    num, den = 4, 4
    if len(s.time_signatures):
        num, den = s.time_signatures[0].numerator, s.time_signatures[0].denominator
    bar = max(1, int(s.ticks_per_quarter * 4 * num / den))
    return [(n.time, n.pitch) for tr in s.tracks for n in tr.notes], bar

def window_metrics(notes, bar, n_bars):
    m = {'n_notes': len(notes), 'density': len(notes) / max(n_bars, 1e-9),
         'groups': dict(collections.Counter(DRUM_GROUP.get(p, 'P') for _, p in notes)), 'gs': None}
    full = int(math.floor(n_bars + 1e-6))
    if bar and full >= 2:
        grids = [[0] * Q for _ in range(full)]
        for t, _ in notes:
            b = t // bar
            if 0 <= b < full:
                grids[b][min(Q - 1, (t - b * bar) * Q // bar)] = 1
        sims = [1 - sum(x != y for x, y in zip(grids[i], grids[i + 1])) / Q for i in range(full - 1)]
        m['gs'] = sum(sims) / len(sims)
    return m

def summarize(rows):
    def ms(xs):
        xs = [x for x in xs if x is not None]
        if not xs: return (float('nan'), float('nan'), 0)
        mu = sum(xs) / len(xs)
        sd = (sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
        return (mu, sd, len(xs))
    tot = collections.Counter()
    for r in rows: tot.update(r['groups'])
    n = sum(tot.values()) or 1
    return {'density': ms([r['density'] for r in rows]), 'gs': ms([r['gs'] for r in rows]),
            'groups_pct': {g: 100 * tot[g] / n for g in GROUPS}, 'windows': len(rows),
            'empty_pct': 100 * sum(r['n_notes'] == 0 for r in rows) / max(1, len(rows))}

# ---------------------------------------------------------------- การสร้างกลอง (ค่าตั้งเดียวกับเซลล์สร้างกลอง)
SUPPRESS = [i for tok, i in midi_tokenizer.vocab.items()
            if tok.startswith('Chord_') or (tok.startswith('Program_') and tok != 'Program_-1')]
SUPPRESS += [v for k, v in special_tokens_map.items() if k != 'EOS']

@torch.no_grad()
def generate(prompt, seed):
    torch.manual_seed(seed)
    x = torch.tensor([prompt], dtype=torch.long, device=model.device)
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True,
                         temperature=TEMPERATURE, top_p=TOP_P, max_new_tokens=MAX_LENGTH - len(prompt),
                         suppress_tokens=SUPPRESS, eos_token_id=EOS, pad_token_id=PAD)
    gen = out[0, len(prompt):].tolist()
    return (gen[:gen.index(EOS)], True) if EOS in gen else (gen, False)

def run(rec, genre, seed):
    prompt = [BOS, special_tokens_map[genre], special_tokens_map[rec['section']]] + rec['input_tokens'] + [SEP]
    t0 = time.time()
    ids, ended = generate(prompt, seed)
    try:
        notes, bar = drum_notes_from_tokens(ids)
    except Exception:
        notes, bar = [], None
    m = window_metrics(notes, bar, rec['n_bars'])
    m.update({'eos': ended, 'n_tokens': len(ids), 'sec': round(time.time() - t0, 1)})
    return m

def load_done(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line); done[(r['idx'], r.get('genre'))] = r
    return done

with open(os.path.join(DATA_DIR, 'drum_llama_v4_val.json')) as f:
    val = json.load(f)
idx = sorted(random.Random(42).sample(range(len(val)), N_WIN))

# ---------------------------------------------------------------- ส่วนที่ 1: AI vs กลองต้นฉบับ
path1 = os.path.join(OUT_DIR, 'eval_free.jsonl')
done1 = load_done(path1)
model.eval()
with open(path1, 'a') as fout:
    for i in tqdm([i for i in idx if (i, None) not in done1], desc='AI vs ต้นฉบับ'):
        rec = val[i]
        notes, bar = drum_notes_from_tokens(rec['target_tokens'])
        r = {'idx': i, 'genre': None, 'song': rec['song'], 'true_genre': rec['genre'], 'section': rec['section'],
             'orig': window_metrics(notes, bar, rec['n_bars']), 'ai': run(rec, rec['genre'], SEED + i)}
        fout.write(json.dumps(r) + '\n'); fout.flush(); done1[(i, None)] = r

rows = [done1[(i, None)] for i in idx]
so, sa = summarize([r['orig'] for r in rows]), summarize([r['ai'] for r in rows])
d_o = [r['orig']['density'] for r in rows]; d_a = [r['ai']['density'] for r in rows]
mo, ma = sum(d_o) / len(d_o), sum(d_a) / len(d_a)
cov = sum((x - mo) * (y - ma) for x, y in zip(d_o, d_a))
corr = cov / math.sqrt(sum((x - mo) ** 2 for x in d_o) * sum((y - ma) ** 2 for y in d_a) or 1)
eos = 100 * sum(r['ai']['eos'] for r in rows) / len(rows)
sec = sum(r['ai']['sec'] for r in rows) / len(rows)

# ---------------------------------------------------------------- ส่วนที่ 2: การควบคุมด้วยแนวเพลง
path2 = os.path.join(OUT_DIR, 'eval_genre.jsonl')
done2 = load_done(path2)
sub = idx[:GENRE_TEST_WIN]
with open(path2, 'a') as fout:
    jobs = [(i, g) for i in sub for g in GENRE_TEST if (i, g) not in done2]
    for i, g in tqdm(jobs, desc='ทดสอบแนวเพลง'):
        r = {'idx': i, 'genre': g, 'ai': run(val[i], g, SEED + i)}
        fout.write(json.dumps(r) + '\n'); fout.flush(); done2[(i, g)] = r

# ---------------------------------------------------------------- สรุป
def fmt(s):
    return (f"density {s['density'][0]:.2f} ± {s['density'][1]:.2f} | GS {s['gs'][0]:.3f} ± {s['gs'][1]:.3f} | "
            f"ว่าง {s['empty_pct']:.1f}% | กลุ่ม% " + ' '.join(f"{g}={s['groups_pct'][g]:.1f}" for g in GROUPS))
summary = {'N_WIN': len(rows), 'orig': so, 'ai': sa, 'density_corr': corr, 'eos_pct': eos, 'sec_per_window': sec,
           'genre_test': {g: summarize([done2[(i, g)]['ai'] for i in sub]) for g in GENRE_TEST}}
json.dump(summary, open(os.path.join(OUT_DIR, 'eval_summary.json'), 'w'), ensure_ascii=False, indent=1)

print("\n================ สรุป (คัดลอกส่วนนี้ไปให้ Claude) ================")
print(f"ช่วงที่ประเมิน {len(rows)} ช่วง จาก {len({r['song'] for r in rows})} เพลง")
print("กลองต้นฉบับ :", fmt(so))
print("กลอง AI     :", fmt(sa))
print(f"จบด้วย EOS {eos:.1f}% · สหสัมพันธ์ของ density (ต้นฉบับ vs AI) r = {corr:.3f} · เวลาเฉลี่ย {sec:.1f} วินาที/ช่วง")
print(f"ทดสอบแนวเพลง ({len(sub)} ช่วง × {len(GENRE_TEST)} แนว):")
for g in GENRE_TEST:
    print(f"  {g:<7}:", fmt(summary['genre_test'][g]))
