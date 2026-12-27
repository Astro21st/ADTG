#@title 13) งานเพิ่มเติมตามข้อเสนอแนะรอบ 1 (ไม่ต้องฝึกใหม่) — ส่วน A ใช้ CPU, ส่วน B–E ใช้ GPU
# วิธีใช้ใน Colab:
#   1) รันเซลล์ "โหลดโมเดลที่เทรนแล้ว" ก่อน (ต้องมี model, midi_tokenizer, special_tokens_map) — ยกเว้นรันเฉพาะส่วน A
#   2) ตั้งค่าส่วนที่ต้องการรันด้านล่าง แล้วรันเซลล์นี้ ผลบันทึกทีละรายการลง Google Drive จึงรันต่อจากจุดเดิมได้ถ้า Colab หลุด
#   3) คัดลอกข้อความในกรอบ "สรุป" ตอนท้ายส่งกลับมาให้ Claude พร้อมไฟล์ใน OUT_DIR
# เวลาโดยประมาณบน A100: B ≈ 1.6 ชม. (200 ช่วง) · C ≈ 1.6 ชม. · D ≈ 4.5 ชม. · E ≈ 3 นาที · A ≈ 10–20 นาที (CPU)
import os, re, json, math, random, time, collections, subprocess
import numpy as np

RUN_A_ISDRUM  = True    # นับไฟล์ SLMS strict 6,048 ไฟล์ใหม่ด้วยเกณฑ์ is_drum + จำนวนโน้ตขั้นต่ำ (ข้อ 3.2.4)
RUN_B_REGEN   = True    # สร้างกลอง 200 ช่วงเดิมซ้ำ (seed เดิม) แล้วเก็บโทเคน → Jaccard แยกชิ้นกลอง + onset กลองเบสกับเบส (ข้อ 2.1.10, 4.1)
RUN_C_SHUFFLE = True    # สลับเครื่องดนตรีข้ามเพลงโดยคงแนว/ท่อน/ความยาว (ข้อ 4.4 r = 0.385)
RUN_D_SEEDS   = False   # ทดสอบโทเคนแนวเพลงและท่อนเพลง 3 seed (ข้อ 4.6) — นานที่สุด
RUN_E_ROCK    = True    # piano roll 8 ห้องเพลงของเพลง Rock ในหัวข้อ 4.3.1 + ไฟล์ MIDI ตัวอย่าง

LMD_DIR  = '/content/lmd_full'                                   # ส่วน A: โฟลเดอร์ LMD-full ที่แตกไฟล์แล้ว
SLMS_JSON = '/content/SLMS/v1.0.0/SLMS strict (train val test split) - 6048 files.json'
DATA_DIR = '/content/drive/MyDrive/ADTG/processed_dataset'
OUT_DIR  = '/content/drive/MyDrive/ADTG/eval_extra'
TEMPERATURE, TOP_P, SEED, MAX_LENGTH, N_WIN = 0.9, 0.95, 42, 2048, 200
ROCK_SONG = 'Rock/71456248440bd35278a8e1d2999475ef'
os.makedirs(OUT_DIR, exist_ok=True)
SUMMARY = collections.OrderedDict()

# ============================================================== ส่วน A: นับไฟล์ด้วย is_drum (CPU)
if RUN_A_ISDRUM:
    import mido, symusic
    from tqdm.auto import tqdm
    if not os.path.exists(SLMS_JSON):
        subprocess.run(['git', 'clone', '-q', 'https://github.com/m-malandro/SLMS.git', '/content/SLMS'], check=True)
    ids = sorted({i for v in json.load(open(SLMS_JSON)).values() for i in v})
    # หาโฟลเดอร์ LMD-full ที่มีไฟล์จริง (รอบก่อนไม่พบไฟล์ จึงอ่านไม่ได้ทั้ง 6,048 ไฟล์)
    bases = [LMD_DIR, os.path.join(LMD_DIR, 'lmd_full'), '/content/drive/MyDrive/ADTG/lmd_full', '/content/drive/MyDrive/lmd_full']
    probe = ids[:50]
    base = next((b for b in bases if sum(os.path.exists(os.path.join(b, i[0], i + '.mid')) for i in probe) >= 45), None)
    pathA = os.path.join(OUT_DIR, 'A_isdrum_slms_strict.csv')
    if base is None:
        print('⚠️ ส่วน A: ไม่พบไฟล์ LMD-full ในโฟลเดอร์', bases, '— ดาวน์โหลดและแตกไฟล์ lmd_full.tar.gz ไว้ที่ /content/lmd_full ก่อน แล้วรันใหม่ (ข้ามส่วน A รอบนี้)')
        RUN_A_ISDRUM = False
if RUN_A_ISDRUM:
    print('ส่วน A: ใช้ไฟล์จาก', base)
    done = {}
    if os.path.exists(pathA):        # เก็บเฉพาะแถวที่อ่านสำเร็จ แถวที่ error (เช่น หาไฟล์ไม่เจอ) จะอ่านใหม่
        for line in open(pathA).read().splitlines()[1:]:
            p = line.split(',')
            if len(p) == 5 and not p[4]:
                done[p[0]] = p
        with open(pathA, 'w') as f:
            f.write('file_id,text_drums,drum_notes,drum_tracks,error\n')
            for p in done.values():
                f.write(','.join(p) + '\n')
    with open(pathA, 'a') as f:
        if os.path.getsize(pathA) == 0:
            f.write('file_id,text_drums,drum_notes,drum_tracks,error\n')
        for fid in tqdm([i for i in ids if i not in done], desc='A: is_drum'):
            path = os.path.join(base, fid[0], fid + '.mid')
            text_drums, n_notes, n_tracks, err = 0, 0, 0, ''
            try:   # เกณฑ์เดิม (สคริปต์ 6_find_drums.py): เหตุการณ์เมตาที่มีชื่อ/ข้อความมีคำว่า drums
                for tr in mido.MidiFile(path).tracks:
                    for msg in tr:
                        if msg.is_meta and any('drums' in str(getattr(msg, a, '')).lower() for a in ('name', 'text')):
                            text_drums = 1; break
                    if text_drums: break
            except Exception as e:
                err = type(e).__name__
            try:   # เกณฑ์ใหม่: แทร็กในช่องสัญญาณกลอง (is_drum) และจำนวนโน้ต
                s = symusic.Score(path)
                dr = [t for t in s.tracks if t.is_drum and len(t.notes) > 0]
                n_tracks, n_notes = len(dr), sum(len(t.notes) for t in dr)
            except Exception as e:
                err = err or type(e).__name__
            f.write(f'{fid},{text_drums},{n_notes},{n_tracks},{err}\n'); f.flush()
    rows = [l.split(',') for l in open(pathA).read().splitlines()[1:]]
    res = {}
    for th in (1, 4, 50, 200):
        c = collections.Counter((int(r[1]), int(r[2]) >= th) for r in rows)
        res[f'drum_notes>={th}'] = {'ทั้งสองเกณฑ์': c[(1, True)], 'เฉพาะคำว่า drums': c[(1, False)],
                                    'เฉพาะ is_drum': c[(0, True)], 'ไม่ผ่านทั้งคู่': c[(0, False)]}
    res['ไฟล์ทั้งหมด'] = len(rows); res['อ่านไม่ได้'] = sum(1 for r in rows if r[4])
    SUMMARY['A_isdrum'] = res

# ============================================================== ส่วนร่วมของ B–E (GPU)
if any([RUN_B_REGEN, RUN_C_SHUFFLE, RUN_D_SEEDS, RUN_E_ROCK]):
    import torch
    from tqdm.auto import tqdm
    from scipy import stats
    assert 'model' in globals() and 'midi_tokenizer' in globals(), 'รันเซลล์โหลดโมเดลก่อน'
    PAD, BOS, EOS, SEP = (special_tokens_map[k] for k in ('PAD', 'BOS', 'EOS', 'SEP'))
    DRUM_GROUP = {35: 'K', 36: 'K', 37: 'S', 38: 'S', 39: 'S', 40: 'S', 42: 'H', 44: 'H', 46: 'H',
                  41: 'T', 43: 'T', 45: 'T', 47: 'T', 48: 'T', 50: 'T',
                  49: 'C', 52: 'C', 55: 'C', 57: 'C', 51: 'R', 53: 'R', 59: 'R'}
    GROUPS, Q = ['K', 'S', 'H', 'T', 'C', 'R', 'P'], 16
    SUPPRESS = [i for tok, i in midi_tokenizer.vocab.items()
                if tok.startswith('Chord_') or (tok.startswith('Program_') and tok != 'Program_-1')]
    SUPPRESS += [v for k, v in special_tokens_map.items() if k != 'EOS']

    def decode(ids):
        """โทเคน → (โน้ต [(time, pitch, program, is_drum)], ความยาวห้องเพลงเป็น tick)"""
        if not ids:
            return [], None
        s = midi_tokenizer.decode(ids)
        num, den = 4, 4
        if len(s.time_signatures):
            num, den = s.time_signatures[0].numerator, s.time_signatures[0].denominator
        bar = max(1, int(s.ticks_per_quarter * 4 * num / den))
        return [(n.time, n.pitch, tr.program, tr.is_drum) for tr in s.tracks for n in tr.notes], bar

    def cells(notes, bar, n_bars, keep=lambda n: True):
        full = max(1, int(math.ceil(n_bars - 1e-6)))
        out = set()
        for n in notes:
            if keep(n):
                b = n[0] // bar
                if 0 <= b < full:
                    out.add((int(b), int(min(Q - 1, (n[0] - b * bar) * Q // bar))))
        return out

    def density(notes, n_bars):
        return len(notes) / max(n_bars, 1e-9)

    def gs(notes, bar, n_bars):
        full = int(math.floor(n_bars + 1e-6))
        if not bar or full < 2:
            return None
        g = [[0] * Q for _ in range(full)]
        for t, *_ in notes:
            b = t // bar
            if 0 <= b < full:
                g[b][min(Q - 1, (t - b * bar) * Q // bar)] = 1
        return float(np.mean([1 - sum(x != y for x, y in zip(g[i], g[i + 1])) / Q for i in range(full - 1)]))

    def jaccard(a, b):
        return None if not (a or b) else len(a & b) / len(a | b)

    def kick_bass(drum_notes, dbar, inp_notes, ibar, n_bars):
        """สัดส่วนของ onset กลองเบสที่ตรงกับ onset ของเบส (program 32–39) ในช่องเดียวกัน (16 ช่องต่อห้อง)"""
        kick = cells(drum_notes, dbar, n_bars, lambda n: DRUM_GROUP.get(n[1]) == 'K')
        bass = cells(inp_notes, ibar, n_bars, lambda n: (not n[3]) and 32 <= n[2] <= 39)
        if not kick or not bass:
            return None, None
        return len(kick & bass) / len(kick), len(kick & bass) / len(bass)

    @torch.no_grad()
    def generate(prompt, seed):
        torch.manual_seed(seed)
        x = torch.tensor([prompt], dtype=torch.long, device=model.device)
        out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True,
                             temperature=TEMPERATURE, top_p=TOP_P, max_new_tokens=MAX_LENGTH - len(prompt),
                             suppress_tokens=SUPPRESS, eos_token_id=EOS, pad_token_id=PAD)
        gen = out[0, len(prompt):].tolist()
        return (gen[:gen.index(EOS)], True) if EOS in gen else (gen, False)

    def prompt_of(genre, section, inp):
        return [BOS, special_tokens_map[genre], special_tokens_map[section]] + inp + [SEP]

    def load_done(path, key):
        d = {}
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line); d[key(r)] = r
        return d

    def boot_ci(fn, groups, B=5000, seed=7):
        rng = np.random.default_rng(seed); keys = list(groups); vals = []
        for _ in range(B):
            ks = [k for s in rng.choice(len(keys), len(keys)) for k in groups[keys[s]]]
            vals.append(fn(ks))
        return [round(float(v), 3) for v in np.percentile(vals, [2.5, 97.5])]

    with open(os.path.join(DATA_DIR, 'drum_llama_v4_val.json')) as f:
        val = json.load(f)
    # ชุดช่วงเดียวกับการประเมินในเล่ม (12_eval_drums_colab.py v2): อ่านจาก eval_sample_v2.json ถ้ามี ไม่งั้นใช้รายการที่ฝังไว้
    _EVAL_IDX = [0, 10, 27, 28, 70, 90, 101, 154, 182, 185, 198, 231, 253, 274, 278, 348, 364, 403, 463, 464, 492, 508, 528, 574, 577, 588, 597, 651, 685, 686, 724, 745, 773, 776, 797, 801, 847, 914, 927, 946, 954, 976, 1004, 1011, 1043, 1049, 1057, 1084, 1090, 1093, 1106, 1155, 1182, 1190, 1202, 1219, 1226, 1313, 1316, 1343, 1365, 1417, 1426, 1441, 1444, 1472, 1485, 1491, 1496, 1530, 1538, 1563, 1599, 1600, 1611, 1635, 1650, 1659, 1748, 1756, 1776, 1795, 1802, 1838, 1845, 1881, 1898, 1919, 1940, 1965, 1985, 1994, 2009, 2010, 2054, 2062, 2085, 2092, 2096, 2118, 2186, 2222, 2238, 2244, 2273, 2287, 2297, 2303, 2335, 2341, 2349, 2377, 2381, 2419, 2461, 2483, 2486, 2524, 2538, 2572, 2578, 2609, 2614, 2661, 2674, 2678, 2714, 2726, 2740, 2742, 2743, 2750, 2783, 2824, 2843, 2870, 2943, 2966, 2991, 3012, 3017, 3020, 3029, 3106, 3132, 3159, 3161, 3216, 3236, 3252, 3295, 3314, 3316, 3359, 3360, 3384, 3393, 3411, 3421, 3449, 3496, 3541, 3564, 3620, 3638, 3687, 3695, 3710, 3713, 3787, 3790, 3807, 3821, 3860, 3887, 3896, 3956, 3957, 3968, 3971, 4004, 4007, 4024, 4029, 4046, 4062, 4072, 4075, 4143, 4153, 4157, 4179, 4240, 4264, 4272, 4275, 4307, 4317, 4369, 4370]
    _GENRE_IDX = [403, 508, 724, 801, 954, 1343, 1599, 1748, 1838, 1919, 1965, 2341, 2461, 2572, 2661, 2674, 2783, 2943, 2966, 3012, 3496, 3564, 3620, 3860, 3887, 3957, 4007, 4153, 4272, 4307]
    _sp = os.path.join('/content/drive/MyDrive/ADTG/eval', 'eval_sample_v2.json')
    if os.path.exists(_sp):
        _s = json.load(open(_sp)); _EVAL_IDX, _GENRE_IDX = _s['idx'], _s['genre_test_idx']
    idx = list(_EVAL_IDX)[:N_WIN]                                       # 200 ช่วงเดียวกับตารางที่ 4.5
    model.eval()

# ============================================================== ส่วน B: สร้างซ้ำ + Jaccard + kick–bass
if RUN_B_REGEN:
    pathB = os.path.join(OUT_DIR, 'B_regen.jsonl')
    done = load_done(pathB, lambda r: r['idx'])
    with open(pathB, 'a') as fo:
        for i in tqdm([i for i in idx if i not in done], desc='B: สร้างซ้ำ'):
            rec = val[i]; t0 = time.time()
            ids, ended = generate(prompt_of(rec['genre'], rec['section'], rec['input_tokens']), SEED + i)
            r = {'idx': i, 'song': rec['song'], 'ai_ids': ids, 'eos': ended, 'sec': round(time.time() - t0, 1)}
            fo.write(json.dumps(r) + '\n'); fo.flush(); done[i] = r
    # ค่าอ้างอิงจากการค้นคืนช่วงที่เครื่องดนตรีคล้ายที่สุดในชุดฝึก (TF-IDF + cosine, ความยาวเท่ากัน)
    with open(os.path.join(DATA_DIR, 'drum_llama_v4_train.json')) as f:
        train = json.load(f)
    V = midi_tokenizer.vocab_size
    bag = lambda ids: np.bincount(np.asarray(ids, dtype=np.int64), minlength=V).astype(np.float32)
    X = np.stack([bag(t['input_tokens']) for t in train]); idf = np.log((1 + len(X)) / (1 + (X > 0).sum(0))) + 1
    X *= idf; X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    NB = np.array([t['n_bars'] for t in train], dtype=float)
    rows, by_song = [], collections.defaultdict(list)
    for k, i in enumerate(idx):
        rec = val[i]; nb = rec['n_bars']
        o, ob = decode(rec['target_tokens']); a, ab = decode(done[i]['ai_ids'])
        inp, ib = decode(rec['input_tokens'])
        qv = bag(rec['input_tokens']) * idf; qv /= np.linalg.norm(qv) + 1e-9
        sc = X @ qv; sc = np.where(np.isclose(NB, nb), sc, -1.0)
        nn, nnb = decode(train[int(sc.argmax())]['target_tokens'])
        if nnb: nn = [n for n in nn if n[0] < nb * nnb]
        row = {'idx': i, 'density_orig': density(o, nb), 'density_ai': density(a, nb), 'gs_ai': gs(a, ab, nb)}
        for name, notes, b in (('ai', a, ab), ('nn', nn, nnb)):
            row[f'jac_all_{name}'] = jaccard(cells(o, ob, nb), cells(notes, b, nb)) if b and ob else None
            for g in GROUPS:
                row[f'jac_{g}_{name}'] = jaccard(cells(o, ob, nb, lambda n, g=g: DRUM_GROUP.get(n[1], 'P') == g),
                                                 cells(notes, b, nb, lambda n, g=g: DRUM_GROUP.get(n[1], 'P') == g)) if b and ob else None
        for name, notes, b in (('orig', o, ob), ('ai', a, ab), ('nn', nn, nnb)):
            row[f'kb_prec_{name}'], row[f'kb_rec_{name}'] = kick_bass(notes, b, inp, ib, nb) if b and ib else (None, None)
        rows.append(row); by_song[rec['song']].append(k)
    json.dump(rows, open(os.path.join(OUT_DIR, 'B_metrics.json'), 'w'))
    mean = lambda key: round(float(np.mean([r[key] for r in rows if r[key] is not None])), 3)
    cnt = lambda key: sum(r[key] is not None for r in rows)
    old_path = next((p for p in ('/content/drive/MyDrive/ADTG/eval/eval_free_v2.jsonl', '/content/drive/MyDrive/ADTG/eval/eval_free.jsonl')
                     if os.path.exists(p)), None)
    old = {json.loads(l)['idx']: json.loads(l) for l in open(old_path)} if old_path else {}
    same_len = sum(1 for i in idx if i in old and old[i]['ai']['n_tokens'] == len(done[i]['ai_ids']))
    d_o = np.array([r['density_orig'] for r in rows]); d_a = np.array([r['density_ai'] for r in rows])
    SUMMARY['B_regen'] = {
        'ความยาวโทเคนตรงกับผลเดิม (ตรวจการทำซ้ำ)': f'{same_len}/{len(idx)}' if old else 'ไม่พบ eval_free.jsonl เดิม',
        'โน้ต/ห้อง AI (เฉลี่ย)': round(float(d_a.mean()), 2), 'r กับต้นฉบับ': round(float(np.corrcoef(d_o, d_a)[0, 1]), 3),
        'Jaccard ทุกชิ้นกลอง (AI / ค้นคืน)': (mean('jac_all_ai'), mean('jac_all_nn')),
        'Jaccard แยกกลุ่ม AI': {g: (mean(f'jac_{g}_ai'), cnt(f'jac_{g}_ai')) for g in GROUPS},
        'Jaccard แยกกลุ่ม ค้นคืน': {g: (mean(f'jac_{g}_nn'), cnt(f'jac_{g}_nn')) for g in GROUPS},
        'kick ตรงกับเบส (ต้นฉบับ / AI / ค้นคืน)': (mean('kb_prec_orig'), mean('kb_prec_ai'), mean('kb_prec_nn')),
        'เบสมี kick ตรง (ต้นฉบับ / AI / ค้นคืน)': (mean('kb_rec_orig'), mean('kb_rec_ai'), mean('kb_rec_nn')),
        'จำนวนช่วงที่มีทั้ง kick และเบส (ต้นฉบับ / AI / ค้นคืน)': (cnt('kb_prec_orig'), cnt('kb_prec_ai'), cnt('kb_prec_nn')),
        'CI ของผลต่าง Jaccard (AI − ค้นคืน)': boot_ci(lambda ks: np.mean([rows[k]['jac_all_ai'] - rows[k]['jac_all_nn'] for k in ks
                                                                          if rows[k]['jac_all_ai'] is not None and rows[k]['jac_all_nn'] is not None]), by_song),
    }

# ============================================================== ส่วน C: สลับเครื่องดนตรีข้ามเพลง
if RUN_C_SHUFFLE:
    rng = random.Random(SEED)
    pool = collections.defaultdict(list)
    for j, r in enumerate(val):
        pool[(r['genre'], r['section'], r['n_bars'])].append(j)
    pathC = os.path.join(OUT_DIR, 'C_shuffle.jsonl')
    done = load_done(pathC, lambda r: r['idx'])
    with open(pathC, 'a') as fo:
        for i in tqdm([i for i in idx if i not in done], desc='C: สลับเครื่องดนตรี'):
            rec = val[i]
            cand = [j for j in pool[(rec['genre'], rec['section'], rec['n_bars'])] if val[j]['song'] != rec['song']]
            level = 'genre+section+bars'
            if not cand:
                cand = [j for j, r in enumerate(val) if r['n_bars'] == rec['n_bars'] and r['song'] != rec['song']]; level = 'bars'
            if not cand:                 # ความยาวช่วงแปลก ๆ (เช่น 2.75 ห้อง) → ใช้ช่วงที่ความยาวใกล้ที่สุดจากเพลงอื่น
                others = [j for j, r in enumerate(val) if r['song'] != rec['song']]
                best = min(abs(val[j]['n_bars'] - rec['n_bars']) for j in others)
                cand = [j for j in others if abs(val[j]['n_bars'] - rec['n_bars']) == best]; level = 'nearest-bars'
            j = rng.choice(cand)
            ids, ended = generate(prompt_of(rec['genre'], rec['section'], val[j]['input_tokens']), SEED + i)
            a, ab = decode(ids)
            r = {'idx': i, 'donor': j, 'level': level, 'n_tokens': len(ids), 'eos': ended,
                 'density_ai': density(a, rec['n_bars'])}
            fo.write(json.dumps(r) + '\n'); fo.flush(); done[i] = r
    dens = lambda j: density(decode(val[j]['target_tokens'])[0], val[j]['n_bars'])
    own = np.array([dens(i) for i in idx]); donor = np.array([dens(done[i]['donor']) for i in idx])
    ai = np.array([done[i]['density_ai'] for i in idx])
    by_song = collections.defaultdict(list)
    for k, i in enumerate(idx): by_song[val[i]['song']].append(k)
    SUMMARY['C_shuffle'] = {
        'r(กลองต้นฉบับของช่วงเป้าหมาย, AI ที่ใช้เครื่องดนตรีของเพลงอื่น)': round(float(np.corrcoef(own, ai)[0, 1]), 3),
        'CI': boot_ci(lambda ks: np.corrcoef(own[ks], ai[ks])[0, 1], by_song),
        'r(กลองต้นฉบับของเพลงที่ให้เครื่องดนตรี, AI)': round(float(np.corrcoef(donor, ai)[0, 1]), 3),
        'CI ': boot_ci(lambda ks: np.corrcoef(donor[ks], ai[ks])[0, 1], by_song),
        'ระดับการจับคู่': dict(collections.Counter(done[i]['level'] for i in idx)),
    }

# ============================================================== ส่วน D: โทเคนแนวเพลง/ท่อนเพลง หลาย seed
if RUN_D_SEEDS:
    sub = list(_GENRE_IDX)
    tests = {'genre': ['Metal', 'Rock', 'Jazz'], 'section': ['VERSE', 'CHORUS', 'INTRO']}
    SEEDS = [0, 1000, 2000]
    pathD = os.path.join(OUT_DIR, 'D_seeds.jsonl')
    done = load_done(pathD, lambda r: (r['idx'], r['kind'], r['value'], r['seed']))
    jobs = [(i, kind, v, s) for kind, vs in tests.items() for i in sub for v in vs for s in SEEDS
            if (i, kind, v, s) not in done]
    with open(pathD, 'a') as fo:
        for i, kind, v, s in tqdm(jobs, desc='D: หลาย seed'):
            rec = val[i]
            g, sec = (v, rec['section']) if kind == 'genre' else (rec['genre'], v)
            ids, ended = generate(prompt_of(g, sec, rec['input_tokens']), SEED + i + s)
            a, ab = decode(ids)
            c = collections.Counter(DRUM_GROUP.get(p, 'P') for _, p, *_ in a); n = max(1, len(a))
            r = {'idx': i, 'kind': kind, 'value': v, 'seed': s, 'density': density(a, rec['n_bars']),
                 'gs': gs(a, ab, rec['n_bars']), 'kick_pct': 100 * c['K'] / n, 'ride_pct': 100 * c['R'] / n, 'tom_pct': 100 * c['T'] / n}
            fo.write(json.dumps(r) + '\n'); fo.flush(); done[(i, kind, v, s)] = r
    res = {}
    for kind, vs in tests.items():
        per = {}
        for m in ('density', 'kick_pct', 'ride_pct', 'tom_pct', 'gs'):
            mat = np.array([[np.mean([done[(i, kind, v, s)][m] for s in SEEDS if done[(i, kind, v, s)][m] is not None] or [np.nan])
                             for v in vs] for i in sub])
            ok = ~np.isnan(mat).any(1)
            fr = stats.friedmanchisquare(*[mat[ok, k] for k in range(len(vs))])
            seed_sd = np.nanmean([np.std([done[(i, kind, v, s)][m] for s in SEEDS if done[(i, kind, v, s)][m] is not None])
                                  for i in sub for v in vs])
            per[m] = {v: f'{np.nanmean(mat[:, k]):.2f} ± {np.nanstd(mat[:, k], ddof=1):.2f}' for k, v in enumerate(vs)}
            per[m]['Friedman p'] = round(float(fr.pvalue), 4); per[m]['SD ระหว่าง seed (เฉลี่ย)'] = round(float(seed_sd), 3)
        res[kind] = per
    SUMMARY['D_seeds'] = res

# ============================================================== ส่วน E: piano roll เพลง Rock (8 ห้องเพลง)
if RUN_E_ROCK:
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import symusic
    recs = sorted([(j, r) for j, r in enumerate(val) if r['song'] == ROCK_SONG],
                  key=lambda x: [int(v) for v in re.findall(r'_s(\d+)_b(\d+)$', x[1]['id'])[0]])
    pair = None
    for (j1, r1), (j2, r2) in zip(recs, recs[1:]):
        s1, b1 = re.findall(r'_s(\d+)_b(\d+)$', r1['id'])[0]; s2, b2 = re.findall(r'_s(\d+)_b(\d+)$', r2['id'])[0]
        if s1 == s2 and int(b2) == int(b1) + 1 and r1['n_bars'] == 4 and r2['n_bars'] == 4 and r1['section'] == 'VERSE':
            pair = [(j1, r1), (j2, r2)]; break
    assert pair, 'ไม่พบ 2 ช่วงติดกันของเพลงนี้ในชุดตรวจสอบ'
    ORDER = [('K', 'Kick'), ('S', 'Snare'), ('H', 'Hi-hat'), ('T', 'Tom'), ('C', 'Crash'), ('R', 'Ride'), ('P', 'Other')]
    grids = {'orig': np.zeros((7, 8 * Q)), 'ai': np.zeros((7, 8 * Q))}
    midis = {'orig': [], 'ai': [], 'inst': []}
    for w, (j, rec) in enumerate(pair):
        ids, _ = generate(prompt_of(rec['genre'], rec['section'], rec['input_tokens']), SEED + j)
        for name, toks in (('orig', rec['target_tokens']), ('ai', ids)):
            notes, bar = decode(toks)
            for t, p, *_ in notes:
                b = t // bar
                if 0 <= b < 4:
                    row = [g for g, _ in ORDER].index(DRUM_GROUP.get(p, 'P'))
                    grids[name][row, w * 4 * Q + b * Q + min(Q - 1, (t - b * bar) * Q // bar)] = 1
            midis[name].append((toks, w))
        midis['inst'].append((rec['input_tokens'], w))
    fig, axes = plt.subplots(2, 1, figsize=(12, 4.6), sharex=True)
    for ax, (name, title) in zip(axes, (('orig', 'Original drums'), ('ai', 'AI drums'))):
        ax.imshow(grids[name], aspect='auto', cmap='Greys', interpolation='nearest', vmin=0, vmax=1.3)
        ax.set_yticks(range(7)); ax.set_yticklabels([l for _, l in ORDER]); ax.set_title(title, loc='left')
        for x in range(0, 8 * Q + 1, Q): ax.axvline(x - 0.5, color='#999', lw=0.6)
    axes[1].set_xticks([k * Q for k in range(8)]); axes[1].set_xticklabels([f'bar {k + 1}' for k in range(8)])
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, 'E_rock_pianoroll.png'), dpi=200)
    # ไฟล์ MIDI สำหรับฟัง: เครื่องดนตรี + กลองต้นฉบับ และ เครื่องดนตรี + กลอง AI (8 ห้องเพลง)
    def join(parts):
        out = None
        for toks, w in parts:
            s = midi_tokenizer.decode(toks)
            if out is None:
                out = s; tpb = s.ticks_per_quarter * 16; continue
            for tr in s.tracks:
                out.tracks.append(tr.shift_time(w * tpb))
        return out
    inst = join(midis['inst'])
    for name in ('orig', 'ai'):
        d = join(midis[name]); m = inst.copy()
        for tr in d.tracks: m.tracks.append(tr)
        m.dump_midi(os.path.join(OUT_DIR, f'E_rock_8bars_{name}.mid'))
    SUMMARY['E_rock'] = {'ช่วงที่ใช้': [r['id'] for _, r in pair], 'ไฟล์': ['E_rock_pianoroll.png', 'E_rock_8bars_orig.mid', 'E_rock_8bars_ai.mid']}

print('\n================ สรุป (คัดลอกส่วนนี้ไปให้ Claude) ================')
print(json.dumps(SUMMARY, ensure_ascii=False, indent=1, default=str))
json.dump(SUMMARY, open(os.path.join(OUT_DIR, 'summary.json'), 'w'), ensure_ascii=False, indent=1, default=str)
