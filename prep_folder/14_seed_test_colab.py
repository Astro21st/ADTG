#@title 14) ทดสอบโทเคนแนวเพลงและท่อนเพลงหลาย seed (แบบย่อ) — ตอบข้อเสนอแนะตารางที่ 4.6
# วิธีใช้ใน Colab:
#   1) รันเซลล์ "โหลดโมเดลที่เทรนแล้ว" ก่อน (ต้องมี model, midi_tokenizer, special_tokens_map)
#   2) รันเซลล์นี้ ผลบันทึกทีละรายการลง Google Drive จึงรันต่อจากจุดเดิมได้ถ้า Colab หลุด (รันเซลล์ซ้ำได้เลย)
#   3) คัดลอกข้อความในกรอบ "สรุป" ตอนท้ายส่งกลับมาให้ Claude
# ขนาดแบบย่อ:
#   แนวเพลง : 30 ช่วงเดิมของตารางที่ 4.6 × 3 แนว (Metal, Rock, Jazz) × 3 seed
#             seed แรกใช้ผลเดิมจาก eval_genre(_v2).jsonl ถ้ามี → สร้างใหม่ 180 ครั้ง ≈ 1.5 ชม. บน A100
#   ท่อนเพลง: 15 ช่วงแรกของ 30 ช่วงเดียวกัน × 3 ท่อน (VERSE, CHORUS, SOLO) × 3 seed → 135 ครั้ง ≈ 1.1 ชม.
import os, json, math, random, time, collections
import numpy as np
import torch
from scipy import stats
from tqdm.auto import tqdm

RUN_GENRE, RUN_SECTION = True, True
DATA_DIR = '/content/drive/MyDrive/ADTG/processed_dataset'
EVAL_DIR = '/content/drive/MyDrive/ADTG/eval'                 # ที่เก็บผลของ 12_eval_drums_colab.py
OUT_DIR  = '/content/drive/MyDrive/ADTG/eval_seed'
TEMPERATURE, TOP_P, SEED, MAX_LENGTH = 0.9, 0.95, 42, 2048
SEEDS = [0, 1000, 2000]                                        # seed ที่ใช้จริง = 42 + idx + ค่านี้ (ค่า 0 = seed เดิมในเล่ม)
GENRES, N_GENRE_WIN = ['Metal', 'Rock', 'Jazz'], 30
SECTIONS, N_SECTION_WIN = ['VERSE', 'CHORUS', 'SOLO'], 15
# ค่าอ้างอิงจากชุดฝึก: แนวเพลงจากตารางที่ 4.1 · ท่อนเพลงคำนวณจาก 43,651 ช่วงของชุดฝึก
REF = {'genre':   {'Metal': {'density': 15.5, 'kick': 31.9, 'hihat': 26.4, 'ride': 8.0},
                   'Rock':  {'density': 13.3, 'kick': 21.5, 'hihat': 32.5, 'ride': 9.7},
                   'Jazz':  {'density': 10.4, 'kick': 17.8, 'hihat': 37.8, 'ride': 14.7}},
       'section': {'VERSE':  {'density': 11.37, 'kick': 18.4, 'hihat': 47.6, 'ride': 4.3},
                   'CHORUS': {'density': 11.94, 'kick': 21.4, 'hihat': 16.3, 'ride': 27.6},
                   'SOLO':   {'density': 16.17, 'kick': 21.5, 'hihat': 26.9, 'ride': 12.3}}}
os.makedirs(OUT_DIR, exist_ok=True)
assert 'model' in globals() and 'midi_tokenizer' in globals(), 'รันเซลล์โหลดโมเดลก่อน'

PAD, BOS, EOS, SEP = (special_tokens_map[k] for k in ('PAD', 'BOS', 'EOS', 'SEP'))
DRUM_GROUP = {35: 'K', 36: 'K', 37: 'S', 38: 'S', 39: 'S', 40: 'S', 42: 'H', 44: 'H', 46: 'H',
              41: 'T', 43: 'T', 45: 'T', 47: 'T', 48: 'T', 50: 'T',
              49: 'C', 52: 'C', 55: 'C', 57: 'C', 51: 'R', 53: 'R', 59: 'R'}
Q = 16
SUPPRESS = [i for tok, i in midi_tokenizer.vocab.items()
            if tok.startswith('Chord_') or (tok.startswith('Program_') and tok != 'Program_-1')]
SUPPRESS += [v for k, v in special_tokens_map.items() if k != 'EOS']


def decode(ids):
    if not ids:
        return [], None
    s = midi_tokenizer.decode(ids)
    num, den = 4, 4
    if len(s.time_signatures):
        num, den = s.time_signatures[0].numerator, s.time_signatures[0].denominator
    return [(n.time, n.pitch) for tr in s.tracks for n in tr.notes], max(1, int(s.ticks_per_quarter * 4 * num / den))


def metrics(notes, bar, n_bars):
    c = collections.Counter(DRUM_GROUP.get(p, 'P') for _, p in notes); n = max(1, len(notes))
    m = {'density': len(notes) / max(n_bars, 1e-9), 'kick': 100 * c['K'] / n, 'hihat': 100 * c['H'] / n,
         'ride': 100 * c['R'] / n, 'tom': 100 * c['T'] / n, 'gs': None}
    full = int(math.floor(n_bars + 1e-6))
    if bar and full >= 2:
        g = [[0] * Q for _ in range(full)]
        for t, _ in notes:
            b = t // bar
            if 0 <= b < full:
                g[b][min(Q - 1, (t - b * bar) * Q // bar)] = 1
        m['gs'] = float(np.mean([1 - sum(x != y for x, y in zip(g[i], g[i + 1])) / Q for i in range(full - 1)]))
    return m


def from_old(ai):   # แปลงผลเดิมของ 12_eval (มี groups) เป็นตัวชี้วัดชุดเดียวกัน
    g = ai['groups']; n = max(1, sum(g.values()))
    return {'density': ai['density'], 'kick': 100 * g.get('K', 0) / n, 'hihat': 100 * g.get('H', 0) / n,
            'ride': 100 * g.get('R', 0) / n, 'tom': 100 * g.get('T', 0) / n, 'gs': ai['gs']}


@torch.no_grad()
def generate(prompt, seed):
    torch.manual_seed(seed)
    x = torch.tensor([prompt], dtype=torch.long, device=model.device)
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True,
                         temperature=TEMPERATURE, top_p=TOP_P, max_new_tokens=MAX_LENGTH - len(prompt),
                         suppress_tokens=SUPPRESS, eos_token_id=EOS, pad_token_id=PAD)
    gen = out[0, len(prompt):].tolist()
    return (gen[:gen.index(EOS)], True) if EOS in gen else (gen, False)


with open(os.path.join(DATA_DIR, 'drum_llama_v4_val.json')) as f:
    val = json.load(f)
# ชุดช่วงเดียวกับการประเมินในเล่ม (12_eval_drums_colab.py v2): อ่านจาก eval_sample_v2.json ถ้ามี ไม่งั้นใช้รายการที่ฝังไว้
_EVAL_IDX = [0, 10, 27, 28, 70, 90, 101, 154, 182, 185, 198, 231, 253, 274, 278, 348, 364, 403, 463, 464, 492, 508, 528, 574, 577, 588, 597, 651, 685, 686, 724, 745, 773, 776, 797, 801, 847, 914, 927, 946, 954, 976, 1004, 1011, 1043, 1049, 1057, 1084, 1090, 1093, 1106, 1155, 1182, 1190, 1202, 1219, 1226, 1313, 1316, 1343, 1365, 1417, 1426, 1441, 1444, 1472, 1485, 1491, 1496, 1530, 1538, 1563, 1599, 1600, 1611, 1635, 1650, 1659, 1748, 1756, 1776, 1795, 1802, 1838, 1845, 1881, 1898, 1919, 1940, 1965, 1985, 1994, 2009, 2010, 2054, 2062, 2085, 2092, 2096, 2118, 2186, 2222, 2238, 2244, 2273, 2287, 2297, 2303, 2335, 2341, 2349, 2377, 2381, 2419, 2461, 2483, 2486, 2524, 2538, 2572, 2578, 2609, 2614, 2661, 2674, 2678, 2714, 2726, 2740, 2742, 2743, 2750, 2783, 2824, 2843, 2870, 2943, 2966, 2991, 3012, 3017, 3020, 3029, 3106, 3132, 3159, 3161, 3216, 3236, 3252, 3295, 3314, 3316, 3359, 3360, 3384, 3393, 3411, 3421, 3449, 3496, 3541, 3564, 3620, 3638, 3687, 3695, 3710, 3713, 3787, 3790, 3807, 3821, 3860, 3887, 3896, 3956, 3957, 3968, 3971, 4004, 4007, 4024, 4029, 4046, 4062, 4072, 4075, 4143, 4153, 4157, 4179, 4240, 4264, 4272, 4275, 4307, 4317, 4369, 4370]
_GENRE_IDX = [403, 508, 724, 801, 954, 1343, 1599, 1748, 1838, 1919, 1965, 2341, 2461, 2572, 2661, 2674, 2783, 2943, 2966, 3012, 3496, 3564, 3620, 3860, 3887, 3957, 4007, 4153, 4272, 4307]
_sp = os.path.join('/content/drive/MyDrive/ADTG/eval', 'eval_sample_v2.json')
if os.path.exists(_sp):
    _s = json.load(open(_sp)); _EVAL_IDX, _GENRE_IDX = _s['idx'], _s['genre_test_idx']
idx = list(_GENRE_IDX)                                          # 30 ช่วง (1 ช่วงต่อเพลง) ของตารางที่ 4.6
model.eval()
path = os.path.join(OUT_DIR, 'seed_test.jsonl')
done = {}
if os.path.exists(path):
    for line in open(path):
        r = json.loads(line); done[(r['kind'], r['idx'], r['value'], r['seed'])] = r
# ใช้ผลเดิมของตารางที่ 4.6 เป็น seed แรก (ถ้ามีไฟล์)
old = next((os.path.join(EVAL_DIR, n) for n in ('eval_genre_v2.jsonl', 'eval_genre.jsonl') if os.path.exists(os.path.join(EVAL_DIR, n))), None)
if old:
    for line in open(old):
        r = json.loads(line)
        if r.get('genre') in GENRES:
            done.setdefault(('genre', r['idx'], r['genre'], 0), {'kind': 'genre', 'idx': r['idx'], 'value': r['genre'], 'seed': 0,
                                                                  'm': from_old(r['ai']), 'eos': r['ai'].get('eos'), 'reused': True})
print('ผลเดิมของตารางที่ 4.6:', old or 'ไม่พบ (จะสร้างใหม่)')

jobs = []
if RUN_GENRE:
    jobs += [('genre', i, v, s) for i in idx[:N_GENRE_WIN] for v in GENRES for s in SEEDS]
if RUN_SECTION:
    jobs += [('section', i, v, s) for i in idx[:N_SECTION_WIN] for v in SECTIONS for s in SEEDS]
todo = [j for j in jobs if j not in done]
print(f'ต้องสร้างใหม่ {len(todo)} ครั้ง (≈ {len(todo) * 29.3 / 3600:.1f} ชม. บน A100)')
with open(path, 'a') as fo:
    for kind, i, v, s in tqdm(todo):
        rec = val[i]
        g, sec = (v, rec['section']) if kind == 'genre' else (rec['genre'], v)
        prompt = [BOS, special_tokens_map[g], special_tokens_map[sec]] + rec['input_tokens'] + [SEP]
        ids, ended = generate(prompt, SEED + i + s)
        notes, bar = decode(ids)
        r = {'kind': kind, 'idx': i, 'value': v, 'seed': s, 'm': metrics(notes, bar, rec['n_bars']), 'eos': ended, 'n_tokens': len(ids)}
        fo.write(json.dumps(r) + '\n'); fo.flush(); done[(kind, i, v, s)] = r

# ------------------------------------------------------------------ สรุป
SUMMARY = collections.OrderedDict()
for kind, values, n_win in (('genre', GENRES, N_GENRE_WIN), ('section', SECTIONS, N_SECTION_WIN)):
    if not (RUN_GENRE if kind == 'genre' else RUN_SECTION):
        continue
    sub = idx[:n_win]; res = collections.OrderedDict()
    for m in ('density', 'kick', 'hihat', 'ride', 'tom', 'gs'):
        per_win = np.array([[np.nanmean([done[(kind, i, v, s)]['m'][m] if done[(kind, i, v, s)]['m'][m] is not None else np.nan
                                          for s in SEEDS]) for v in values] for i in sub])
        ok = ~np.isnan(per_win).any(1)
        row = {}
        for k, v in enumerate(values):
            x = per_win[ok, k]; se = x.std(ddof=1) / math.sqrt(len(x)); tcrit = stats.t.ppf(0.975, len(x) - 1)
            row[v] = f'{x.mean():.2f} ± {x.std(ddof=1):.2f} (95% CI {x.mean() - tcrit * se:.2f}–{x.mean() + tcrit * se:.2f})'
        row['Friedman p'] = round(float(stats.friedmanchisquare(*[per_win[ok, k] for k in range(len(values))]).pvalue), 4)
        seed_sd = [np.std(vals) if vals else np.nan for vals in
                   ([done[(kind, i, v, s)]['m'][m] for s in SEEDS if done[(kind, i, v, s)]['m'][m] is not None] for i in sub for v in values)]
        row['SD ระหว่าง seed (เฉลี่ย)'] = round(float(np.nanmean([x for x in seed_sd if not np.isnan(x)])), 3)
        if m in REF[kind][values[0]]:
            ai_order = [v for _, v in sorted(((per_win[ok, k].mean(), v) for k, v in enumerate(values)), reverse=True)]
            ref_order = [v for _, v in sorted(((REF[kind][v][m], v) for v in values), reverse=True)]
            row['ลำดับ AI / ข้อมูลฝึก'] = f"{' > '.join(ai_order)} / {' > '.join(ref_order)}"
        res[m] = row
    res['จำนวนช่วง'] = int(n_win); res['seed'] = SEEDS
    res['จบด้วย EOS (%)'] = round(100 * np.mean([bool(done[(kind, i, v, s)].get('eos', True)) for i in sub for v in values for s in SEEDS]), 1)
    SUMMARY[kind] = res
print('\n================ สรุป (คัดลอกส่วนนี้ไปให้ Claude) ================')
print(json.dumps(SUMMARY, ensure_ascii=False, indent=1))
json.dump(SUMMARY, open(os.path.join(OUT_DIR, 'summary.json'), 'w'), ensure_ascii=False, indent=1)
