#@title 15) ชุดทดสอบอิสระระดับเพลง จากไฟล์ที่เกณฑ์ข้อความ drums ตกหล่น (ไม่ต้องฝึกใหม่)
# จุดประสงค์: ประเมินแบบจำลองกับเพลงที่ไม่เคยใช้ทั้งตอนฝึกและตอนเลือก checkpoint (ข้อเสนอแนะข้อ 3.6.2 / 3.2.4)
# วิธีใช้ใน Colab (GPU A100):
#   1) รันเซลล์ติดตั้งไลบรารีและเซลล์ "โหลดโมเดลที่เทรนแล้ว" ก่อน (ต้องมี model, midi_tokenizer, special_tokens_map)
#   2) แตกไฟล์ LMD-full ไว้ที่ /content/lmd_full (เหมือนตอนรันสคริปต์ 13 ส่วน A)
#   3) อัปโหลด match_scores.json และ msd_tagtraum_cd2c.cls (อยู่ใน prep_folder/metadata) ไว้ที่ META_DIR บน Drive
#      ถ้าไม่ได้อัปโหลด สคริปต์จะลองดาวน์โหลดเอง
#   4) รันเซลล์นี้ ผลบันทึกทีละรายการลง Drive จึงรันต่อจากจุดเดิมได้ถ้า Colab หลุด
#   5) คัดลอกข้อความในกรอบ "สรุป" ตอนท้ายส่งกลับมาให้ Claude
# เวลาโดยประมาณบน A100: เลือกเพลงและระบุแนวเพลง ≈ 20–40 นาที · สร้างกลอง 200 ช่วง ≈ 1.6 ชม. · คำนวณผล ≈ 2 นาที
import os, re, json, math, random, time, collections, subprocess, shutil, zipfile, urllib.request
import numpy as np

E = os.environ.get
LMD_DIR   = E('ADTG_LMD_DIR', '/content/lmd_full')
PARTA_CSV = E('ADTG_PARTA_CSV', '/content/drive/MyDrive/ADTG/eval_extra/A_isdrum_slms_strict.csv')   # ผลสคริปต์ 13 ส่วน A
DATA_DIR  = E('ADTG_SAVE_PATH', '/content/drive/MyDrive/ADTG/processed_dataset')
META_DIR  = E('ADTG_META_DIR', '/content/drive/MyDrive/ADTG/metadata')
OUT_DIR   = E('ADTG_INDEP_OUT', '/content/drive/MyDrive/ADTG/eval_indep')
SOUNDFONT = E('ADTG_SOUNDFONT', '/content/drive/MyDrive/ADTG/FluidR3_GM.sf2')    # ถ้าไม่มี จะติดตั้ง FluidR3_GM จาก apt แทน
W2V_LOCAL = E('ADTG_W2V_LOCAL', '/content/drive/MyDrive/ADTG/my_local_model')   # ถ้าไม่มี จะโหลดจาก Hugging Face
W2V_HUB   = 'dima806/music_genres_classification'                               # แบบจำลองเดียวกับ 8_dl_model.py
N_WINDOWS     = int(E('ADTG_N_WINDOWS', 200))   # จำนวนช่วงทดสอบ (เท่ากับชุดตรวจสอบในเล่ม)
MAX_PER_SONG  = 2                               # สุ่มไม่เกิน 2 ช่วงต่อเพลง เพื่อให้ได้หลายเพลง
MIN_FILE_DRUM_NOTES = 4                         # เกณฑ์ไฟล์: โน้ตในช่องสัญญาณกลอง ≥ 4 (ตรงกับ 3.2.4 ในเล่ม)
TEMPERATURE, TOP_P, SEED, MAX_LENGTH = 0.9, 0.95, 42, 2048
BARS_PER_CHUNK, MIN_DRUM_NOTES = 4, 4           # เหมือนตอนแปลงข้อมูลฝึก (เซลล์ v4)
TOKEN_BUDGET = MAX_LENGTH - 5
GENRES = {'Blues', 'Country', 'Electronic', 'Jazz', 'Pop', 'RnB', 'Classical',
          'Disco', 'Hiphop', 'Metal', 'Reggae', 'Rock'}
W2V_MAP = {'blues': 'Blues', 'classical': 'Classical', 'country': 'Country', 'disco': 'Disco', 'hiphop': 'Hiphop',
           'jazz': 'Jazz', 'metal': 'Metal', 'pop': 'Pop', 'reggae': 'Reggae', 'rock': 'Rock'}

import torch, symusic
from scipy import stats
from tqdm.auto import tqdm
assert 'model' in globals() and 'midi_tokenizer' in globals() and 'special_tokens_map' in globals(), \
    'รันเซลล์ "โหลดโมเดลที่เทรนแล้ว" ก่อน'
os.makedirs(OUT_DIR, exist_ok=True)
SUMMARY = collections.OrderedDict()
META = json.load(open(os.path.join(OUT_DIR, 'meta.json'))) if os.path.exists(os.path.join(OUT_DIR, 'meta.json')) else {}
def save_meta():
    json.dump(META, open(os.path.join(OUT_DIR, 'meta.json'), 'w'), ensure_ascii=False, indent=1)

# ============================================================== 1) ไฟล์ผู้สมัคร: ไม่มีคำว่า drums แต่มีโน้ตกลอง
rowsA = [l.split(',') for l in open(PARTA_CSV).read().splitlines()[1:]]
rowsA = [r for r in rowsA if len(r) >= 5]
cands = sorted(r[0] for r in rowsA if not r[4] and r[1] == '0' and int(r[2]) >= MIN_FILE_DRUM_NOTES)
text_files = sorted(r[0] for r in rowsA if r[1] == '1')          # ไฟล์ที่ผ่านเกณฑ์เดิม (ชุดที่ใช้ฝึก/ตรวจสอบมาจากกลุ่มนี้)
print(f'ไฟล์ผู้สมัคร {len(cands)} ไฟล์ (ควรได้ 1,197) · ไฟล์ที่ผ่านเกณฑ์เดิม {len(text_files)} ไฟล์ (ควรได้ 2,045)')

# ============================================================== 2) metadata: MSD ของแต่ละไฟล์ + แนวเพลง Tagtraum
def ensure_meta(name, urls):
    p = os.path.join(META_DIR, name)
    if os.path.exists(p):
        return p
    os.makedirs(META_DIR, exist_ok=True)
    for url in urls:
        try:
            tmp = os.path.join(META_DIR, os.path.basename(url) + '.part')
            urllib.request.urlretrieve(url, tmp)
            if url.endswith('.zip'):
                with zipfile.ZipFile(tmp) as z:
                    member = next(m for m in z.namelist() if m.endswith(name))
                    with open(p, 'wb') as f:
                        f.write(z.read(member))
                os.remove(tmp)
            else:
                os.rename(tmp, p)
            return p
        except Exception as e:
            print(f'ดาวน์โหลด {url} ไม่ได้: {type(e).__name__}')
    raise SystemExit(f'❌ ไม่พบ {name} — อัปโหลดไฟล์จาก prep_folder/metadata ไปไว้ที่ {META_DIR} แล้วรันใหม่')

match_path = ensure_meta('match_scores.json', ['http://hog.ee.columbia.edu/craffel/lmd/match_scores.json'])
cls_path = ensure_meta('msd_tagtraum_cd2c.cls', ['https://www.tagtraum.com/genres/msd_tagtraum_cd2c.cls.zip',
                                                 'http://www.tagtraum.com/genres/msd_tagtraum_cd2c.cls.zip'])
midi_msds, midi_last = collections.defaultdict(set), {}
for msd, d in json.load(open(match_path)).items():
    if isinstance(d, dict):
        for mid in d:
            midi_msds[mid].add(msd)
            midi_last[mid] = msd        # กติกาเดียวกับ 7_match_genres.py (ใช้คู่ที่อ่านได้ลำดับสุดท้าย)
track_genre = {}
for line in open(cls_path, encoding='utf-8'):
    if not line.startswith('#'):
        p = line.strip().split('\t')
        if len(p) >= 2:
            track_genre[p[0]] = p[1]

# ไม่ใช้ไฟล์ที่จับคู่กับเพลง MSD เดียวกับไฟล์ใด ๆ ในกลุ่มเกณฑ์เดิม (อาจเป็นเพลงเดียวกันคนละเวอร์ชัน)
train_msd = set().union(*[midi_msds.get(f, set()) for f in text_files]) if text_files else set()
excluded = [c for c in cands if midi_msds.get(c, set()) & train_msd]
remaining = [c for c in cands if c not in set(excluded)]
# ไฟล์ที่จับคู่ MSD เดียวกันถือเป็นเพลงเดียวกัน → ใช้ไม่เกิน 1 ไฟล์ต่อเพลง
parent = {c: c for c in remaining}
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
by_msd = collections.defaultdict(list)
for c in remaining:
    for m in midi_msds.get(c, ()):
        by_msd[m].append(c)
for fs in by_msd.values():
    for f in fs[1:]:
        a, b = find(fs[0]), find(f)
        if a != b:
            parent[max(a, b)] = min(a, b)
groups = collections.defaultdict(list)
for c in remaining:
    groups[find(c)].append(c)
order = sorted(groups)
random.Random(SEED).shuffle(order)
print(f'ตัดออก (MSD ซ้ำกับชุดเดิม) {len(excluded)} · เหลือ {len(remaining)} ไฟล์ ใน {len(groups)} เพลง')

# ============================================================== 3) ตัดช่วงแบบเดียวกับตอนแปลงข้อมูลฝึก (เซลล์ v4)
section_priority = [
    ('prechorus', 'PRECHORUS'), ('chorus', 'CHORUS'), ('refrain', 'CHORUS'), ('verse', 'VERSE'),
    ('setup', 'INTRO'), ('intro', 'INTRO'), ('prelude', 'INTRO'),
    ('ending', 'OUTRO'), ('outro', 'OUTRO'), ('postlude', 'OUTRO'), ('coda', 'OUTRO'), ('fine', 'OUTRO'),
    ('interlude', 'BRIDGE'), ('bridge', 'BRIDGE'), ('solo', 'SOLO'), ('instrumental', 'INST'), ('inst', 'INST'),
]
def normalize_section_name(text):
    squashed = re.sub(r'[^a-z]', '', text.lower())
    for key, val in section_priority:
        if key in squashed:
            return val
    return 'OTHER'

def get_boundaries(score):
    by_time = {}
    for m in score.markers:
        label = normalize_section_name(m.text)
        if m.time not in by_time or (by_time[m.time] == 'OTHER' and label != 'OTHER'):
            by_time[m.time] = label
    times = sorted(by_time); song_end = score.end(); out = []
    for i, t in enumerate(times):
        out.append((t, times[i + 1] if i + 1 < len(times) else song_end, by_time[t]))
    return out

def ticks_per_bar(score, t):
    num, den = 4, 4
    for ts in score.time_signatures:
        if ts.time <= t:
            num, den = ts.numerator, ts.denominator
        else:
            break
    return max(1, int(score.ticks_per_quarter * 4 * num / den))

def to_ids(tok_seq):
    if hasattr(tok_seq, 'ids'):
        return tok_seq.ids
    if isinstance(tok_seq, list):
        return [i for s in tok_seq for i in (s.ids if hasattr(s, 'ids') else s)]
    return list(tok_seq)

def encode_window(score, w_start, w_end):
    sub = score.clip(w_start, w_end).shift_time(-w_start)
    drums = [t for t in sub.tracks if t.is_drum and len(t.notes) > 0]
    insts = [t for t in sub.tracks if not t.is_drum and len(t.notes) > 0]
    if not insts or sum(len(t.notes) for t in drums) < MIN_DRUM_NOTES:
        return None
    inp, tgt = sub.copy(), sub.copy()
    inp.tracks, tgt.tracks = insts, drums
    return to_ids(midi_tokenizer(inp)), to_ids(midi_tokenizer(tgt))

def windows_of(score, fid):
    out = []
    for s_idx, (start, end, label) in enumerate(get_boundaries(score)):
        if label == 'OTHER' or end - start < ticks_per_bar(score, start):
            continue
        w_start, b_idx = start, 0
        while w_start < end:
            bar = ticks_per_bar(score, w_start)
            n_bars = BARS_PER_CHUNK
            w_end = min(w_start + n_bars * bar, end)
            if w_end - w_start < bar // 2:
                break
            while True:
                try:
                    res = encode_window(score, w_start, w_end)
                except Exception:
                    res = None
                if res is None:
                    break
                inp_ids, tgt_ids = res
                if len(inp_ids) + len(tgt_ids) <= TOKEN_BUDGET:
                    out.append({'id': f'{fid}_s{s_idx}_b{b_idx}', 'section': label,
                                'n_bars': n_bars if w_end - w_start >= n_bars * bar else round((w_end - w_start) / bar, 2),
                                'input_tokens': inp_ids, 'target_tokens': tgt_ids})
                    break
                if n_bars == 1:
                    break
                n_bars //= 2
                w_end = min(w_start + n_bars * bar, end)
            w_start = w_end if res is not None else min(w_start + n_bars * bar, end)
            b_idx += 1
    return out

# ============================================================== 4) ระบุแนวเพลง: Tagtraum ก่อน ไม่พบจึงใช้ Wav2Vec2 (เหมือนหัวข้อ 3.2.5–3.2.6)
_w2v = {}
def w2v_real(midi_path):
    from transformers import pipeline
    if 'sf2' not in _w2v:
        if shutil.which('fluidsynth') is None:
            subprocess.run('apt-get -qq update && apt-get -qq install -y fluidsynth', shell=True, check=True)
        sf2 = SOUNDFONT
        if not os.path.exists(sf2):
            subprocess.run('apt-get -qq install -y fluid-soundfont-gm', shell=True, check=True)
            sf2 = '/usr/share/sounds/sf2/FluidR3_GM.sf2'
        _w2v['sf2'] = sf2; META['soundfont'] = sf2
    if 'pipe' not in _w2v:
        src = W2V_LOCAL if os.path.exists(os.path.join(W2V_LOCAL, 'config.json')) else W2V_HUB
        _w2v['pipe'] = pipeline('audio-classification', model=src, device=0 if torch.cuda.is_available() else -1)
        _w2v['src'] = src; META['w2v_model'] = src; save_meta()
    wav = os.path.join('/content/_indep_wav' if os.path.isdir('/content') else '/tmp/_indep_wav',
                       os.path.splitext(os.path.basename(midi_path))[0] + '.wav')
    os.makedirs(os.path.dirname(wav), exist_ok=True)
    try:
        subprocess.run(['fluidsynth', '-ni', '-F', wav, '-r', '44100', _w2v['sf2'], midi_path],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=900)
        try:
            pred = _w2v['pipe'](wav)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if 'cpu' not in _w2v:
                _w2v['cpu'] = pipeline('audio-classification', model=_w2v['src'], device=-1)
            pred = _w2v['cpu'](wav)
        return W2V_MAP.get(pred[0]['label'].lower(), 'Unknown')
    except Exception as e:
        print(f'  Wav2Vec2 ใช้ไม่ได้กับ {os.path.basename(midi_path)}: {type(e).__name__}')
        return 'Unknown'
    finally:
        if os.path.exists(wav):
            os.remove(wav)
w2v = globals().get('W2V_OVERRIDE', w2v_real)

def genre_of(fid, path):
    msd = midi_last.get(fid)
    g = track_genre.get(msd) if msd else None
    if g:
        g = ''.join(c for c in g if c.isalnum() or c in (' ', '-')).strip()
        return g, ('tagtraum' if g in GENRES else 'tagtraum_not_in_model')
    g = w2v(path)
    return g, ('w2v' if g in GENRES else 'w2v_failed')

# ============================================================== 5) เลือกเพลงและช่วง (บันทึกทีละเพลง)
bases = [LMD_DIR, os.path.join(LMD_DIR, 'lmd_full'), '/content/drive/MyDrive/ADTG/lmd_full', '/content/drive/MyDrive/lmd_full']
probe = cands[:50]
base = next((b for b in bases if sum(os.path.exists(os.path.join(b, i[0], i + '.mid')) for i in probe) >= 0.9 * len(probe)), None)
path_songs = os.path.join(OUT_DIR, 'songs.jsonl')
songs = {}
if os.path.exists(path_songs):
    for line in open(path_songs):
        r = json.loads(line); songs[r['group']] = r
n_win = lambda: sum(len(r['windows']) for r in songs.values() if r['status'] == 'ok')
if n_win() < N_WINDOWS:
    assert base, f'ไม่พบไฟล์ LMD-full ใน {bases} — แตกไฟล์ lmd_full.tar.gz ไว้ที่ /content/lmd_full ก่อน'
    print('ใช้ไฟล์ LMD-full จาก', base)
    bar = tqdm(total=N_WINDOWS, initial=min(n_win(), N_WINDOWS), desc='เลือกช่วงทดสอบ')
    with open(path_songs, 'a') as fo:
        for gid in order:
            if n_win() >= N_WINDOWS:
                break
            if gid in songs:
                continue
            files = sorted(groups[gid])
            fid = random.Random(f'{SEED}-{gid}').choice(files)
            path = os.path.join(base, fid[0], fid + '.mid')
            rec = {'group': gid, 'file': fid, 'n_files_in_group': len(files), 'has_msd': bool(midi_msds.get(fid)),
                   'status': 'ok', 'genre': None, 'genre_src': None, 'n_windows_song': 0, 'windows': []}
            try:
                score = symusic.Score(path)
                wins = windows_of(score, fid)
            except Exception as e:
                rec['status'] = 'read_error'; wins = []
            rec['n_windows_song'] = len(wins)
            if rec['status'] == 'ok' and not wins:
                rec['status'] = 'no_windows'
            if rec['status'] == 'ok':
                g, src = genre_of(fid, path)
                rec['genre'], rec['genre_src'] = g, src
                if g not in GENRES:
                    rec['status'] = src
            if rec['status'] == 'ok':
                pick = random.Random(f'{SEED}-{fid}').sample(range(len(wins)), min(MAX_PER_SONG, len(wins)))
                need = N_WINDOWS - n_win()
                rec['windows'] = [wins[k] for k in sorted(pick)][:need]
            fo.write(json.dumps(rec) + '\n'); fo.flush(); songs[gid] = rec
            bar.update(len(rec['windows']))
    bar.close()
save_meta()
tested = [r for r in songs.values() if r['status'] == 'ok']
W = [dict(w, song=r['file'], genre=r['genre']) for r in tested for w in r['windows']]
print(f'ช่วงทดสอบ {len(W)} ช่วง จาก {len(tested)} เพลง (ตรวจไป {len(songs)} เพลง)')
json.dump(W, open(os.path.join(OUT_DIR, 'test_windows.json'), 'w'))

# ============================================================== 6) สร้างกลอง (ค่าตั้งเดียวกับการประเมินในเล่ม)
PAD, BOS, EOS, SEP = (special_tokens_map[k] for k in ('PAD', 'BOS', 'EOS', 'SEP'))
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

path_gen = os.path.join(OUT_DIR, 'gen.jsonl')
gen = {}
if os.path.exists(path_gen):
    for line in open(path_gen):
        r = json.loads(line); gen[r['id']] = r
model.eval()
with open(path_gen, 'a') as fo:
    for k, w in enumerate(tqdm(W, desc='สร้างกลอง')):
        if w['id'] in gen:
            continue
        t0 = time.time()
        prompt = [BOS, special_tokens_map[w['genre']], special_tokens_map[w['section']]] + w['input_tokens'] + [SEP]
        ids, ended = generate(prompt, SEED + k)
        r = {'id': w['id'], 'ai_ids': ids, 'eos': ended, 'sec': round(time.time() - t0, 1)}
        fo.write(json.dumps(r) + '\n'); fo.flush(); gen[w['id']] = r

# ============================================================== 7) ตัวชี้วัด (เหมือนตารางที่ 4.5 และ 4.7) + ค่าอ้างอิงจากการค้นคืน
DRUM_GROUP = {35: 'K', 36: 'K', 37: 'S', 38: 'S', 39: 'S', 40: 'S', 42: 'H', 44: 'H', 46: 'H',
              41: 'T', 43: 'T', 45: 'T', 47: 'T', 48: 'T', 50: 'T',
              49: 'C', 52: 'C', 55: 'C', 57: 'C', 51: 'R', 53: 'R', 59: 'R'}
GROUPS, Q = ['K', 'S', 'H', 'T', 'C', 'R', 'P'], 16

def decode(ids):
    if not ids:
        return [], None
    try:
        s = midi_tokenizer.decode(ids)
    except Exception:
        return [], None
    num, den = 4, 4
    if len(s.time_signatures):
        num, den = s.time_signatures[0].numerator, s.time_signatures[0].denominator
    bar = max(1, int(s.ticks_per_quarter * 4 * num / den))
    return [(n.time, n.pitch, tr.program, tr.is_drum) for tr in s.tracks for n in tr.notes], bar

def cells(notes, bar, n_bars, keep=lambda n: True):
    full = max(1, int(math.ceil(n_bars - 1e-6))); out = set()
    for n in notes:
        if keep(n):
            b = n[0] // bar
            if 0 <= b < full:
                out.add((int(b), int(min(Q - 1, (n[0] - b * bar) * Q // bar))))
    return out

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
    kick = cells(drum_notes, dbar, n_bars, lambda n: DRUM_GROUP.get(n[1]) == 'K')
    bass = cells(inp_notes, ibar, n_bars, lambda n: (not n[3]) and 32 <= n[2] <= 39)
    if not kick or not bass:
        return None, None
    return len(kick & bass) / len(kick), len(kick & bass) / len(bass)

def boot_ci(fn, by_song, B=5000, seed=7):
    rng = np.random.default_rng(seed); keys = list(by_song); vals = []
    for _ in range(B):
        ks = [k for s in rng.choice(len(keys), len(keys)) for k in by_song[keys[s]]]
        v = fn(ks)
        if v is not None and not np.isnan(v):
            vals.append(v)
    return [round(float(v), 3) for v in np.percentile(vals, [2.5, 97.5])] if vals else None

def wilcoxon_p(x, y):
    try:
        return float(f'{stats.wilcoxon(x, y).pvalue:.3g}')
    except Exception:
        return None

with open(os.path.join(DATA_DIR, 'drum_llama_v4_train.json')) as f:
    train = json.load(f)
V = midi_tokenizer.vocab_size
bag = lambda ids: np.bincount(np.asarray(ids, dtype=np.int64), minlength=V)[:V].astype(np.float32)
X = np.stack([bag(t['input_tokens']) for t in train]); idf = np.log((1 + len(X)) / (1 + (X > 0).sum(0))) + 1
X *= idf; X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
NB = np.array([t['n_bars'] for t in train], dtype=float)
CONST_DENSITY = 11.46                                   # ค่าคงที่เดียวกับหัวข้อ 4.4 (โน้ตต่อห้องเฉลี่ยของชุดฝึก)
G_TR = np.array([t['genre'] for t in train]); S_TR = np.array([t['section'] for t in train])

rows, by_song = [], collections.defaultdict(list)
for k, w in enumerate(W):
    nb = w['n_bars']
    o, ob = decode(w['target_tokens']); a, ab = decode(gen[w['id']]['ai_ids']); inp, ib = decode(w['input_tokens'])
    qv = bag(w['input_tokens']) * idf; qv /= np.linalg.norm(qv) + 1e-9
    sc = X @ qv
    same = np.isclose(NB, nb)
    if not same.any():                                  # ความยาวแปลก → ใช้ช่วงที่ความยาวใกล้ที่สุด
        same = np.isclose(NB, NB[np.argmin(np.abs(NB - nb))])
    j = int(np.where(same, sc, -np.inf).argmax())
    nn, nnb = decode(train[j]['target_tokens'])
    if nnb:
        nn = [n for n in nn if n[0] < nb * nnb]
    mask = (G_TR == w['genre']) & (S_TR == w['section']) & np.isclose(NB, nb)
    if not mask.any():
        mask = (G_TR == w['genre']) & (S_TR == w['section'])
    pool = list(np.where(mask)[0]) if mask.any() else list(range(len(train)))
    rnd = []
    for sd in range(5):                                 # สุ่มช่วงที่แนว/ท่อน/ความยาวเดียวกัน 5 รอบ (เหมือนตารางที่ 4.5)
        rn, rb = decode(train[int(random.Random(1000 * sd + k).choice(pool))]['target_tokens'])
        if rb:
            rn = [n for n in rn if n[0] < nb * rb]
        rnd.append({'dens': len(rn) / max(nb, 1e-9), 'gs': gs(rn, rb, nb),
                    'grp': dict(collections.Counter(DRUM_GROUP.get(n[1], 'P') for n in rn))})
    row = {'id': w['id'], 'song': w['song'], 'genre': w['genre'], 'section': w['section'], 'n_bars': nb, 'rand': rnd,
           'eos': gen[w['id']]['eos'], 'sec': gen[w['id']]['sec'], 'nn_sim': round(float(sc[j]), 3)}
    for name, notes, b in (('orig', o, ob), ('ai', a, ab), ('nn', nn, nnb)):
        row[f'dens_{name}'] = len(notes) / max(nb, 1e-9)
        row[f'gs_{name}'] = gs(notes, b, nb)
        row[f'grp_{name}'] = dict(collections.Counter(DRUM_GROUP.get(n[1], 'P') for n in notes))
        row[f'kbp_{name}'], row[f'kbr_{name}'] = kick_bass(notes, b, inp, ib, nb) if b and ib else (None, None)
    for name, notes, b in (('ai', a, ab), ('nn', nn, nnb)):
        row[f'jac_all_{name}'] = jaccard(cells(o, ob, nb), cells(notes, b, nb)) if b and ob else None
        for g in GROUPS:
            keep = lambda n, g=g: DRUM_GROUP.get(n[1], 'P') == g
            row[f'jac_{g}_{name}'] = jaccard(cells(o, ob, nb, keep), cells(notes, b, nb, keep)) if b and ob else None
    rows.append(row); by_song[w['song']].append(k)

vals = lambda key: [r[key] for r in rows if r[key] is not None]
mean = lambda key: round(float(np.mean(vals(key))), 3) if vals(key) else None
cnt = lambda key: len(vals(key))
d = {n: np.array([r[f'dens_{n}'] for r in rows]) for n in ('orig', 'ai', 'nn')}
def grp_pct(name):
    tot = collections.Counter()
    for r in rows:
        tot.update(r[f'grp_{name}'])
    n = sum(tot.values()) or 1
    return {g: round(100 * tot[g] / n, 1) for g in GROUPS}
gp = {n: grp_pct(n) for n in ('orig', 'ai', 'nn')}
def table45(name):
    r_, p_ = stats.pearsonr(d['orig'], d[name]) if name != 'orig' else (1.0, 0.0)
    g_ = vals(f'gs_{name}')
    return {'โน้ต/ห้อง': f"{d[name].mean():.2f} ± {d[name].std(ddof=1):.2f}",
            'r กับต้นฉบับ': round(float(r_), 3), 'p': float(f'{p_:.3g}'),
            'MAE': round(float(np.abs(d[name] - d['orig']).mean()), 2),
            'GS': f"{np.mean(g_):.3f} ± {np.std(g_, ddof=1):.3f} (n={len(g_)})",
            'สัดส่วนกลุ่ม % (K,S,H,T,C,R,P)': [gp[name][g] for g in GROUPS],
            'TV กับต้นฉบับ': round(0.5 * sum(abs(gp[name][g] - gp['orig'][g]) for g in GROUPS), 1),
            'ช่วงที่ไม่มีโน้ต %': round(100 * float(np.mean(d[name] == 0)), 1)}

def table45_rand():
    rs, maes, gss, tvs, dens = [], [], [], [], []
    for sd in range(5):
        dr = np.array([r['rand'][sd]['dens'] for r in rows])
        rs.append(float(np.corrcoef(d['orig'], dr)[0, 1])); maes.append(float(np.abs(dr - d['orig']).mean())); dens.append(float(dr.mean()))
        gss += [r['rand'][sd]['gs'] for r in rows if r['rand'][sd]['gs'] is not None]
        tot = collections.Counter()
        for r in rows:
            tot.update(r['rand'][sd]['grp'])
        n = sum(tot.values()) or 1
        tvs.append(0.5 * sum(abs(100 * tot[g] / n - gp['orig'][g]) for g in GROUPS))
    return {'โน้ต/ห้อง (เฉลี่ย 5 รอบ)': round(float(np.mean(dens)), 2), 'r เฉลี่ย (ต่ำสุด–สูงสุด)': [round(float(np.mean(rs)), 3), round(min(rs), 3), round(max(rs), 3)],
            'MAE เฉลี่ย': round(float(np.mean(maes)), 2), 'GS': round(float(np.mean(gss)), 3), 'TV เฉลี่ย': round(float(np.mean(tvs)), 1)}

status = collections.Counter(r['status'] for r in songs.values())
SUMMARY['ข้อมูล'] = {
    'ไฟล์ผู้สมัคร (ไม่มีคำว่า drums, โน้ตกลอง ≥4)': len(cands),
    'ตัดออก: MSD เดียวกับไฟล์ในกลุ่มเกณฑ์เดิม': len(excluded),
    'เหลือ (ไฟล์ / เพลง)': [len(remaining), len(groups)],
    'ไฟล์ที่ไม่มีข้อมูล MSD': sum(1 for c in remaining if not midi_msds.get(c)),
    'เพลงที่ตรวจ': len(songs), 'ผลการตรวจรายเพลง': dict(status),
    'เพลงที่ใช้ / ช่วงที่ใช้': [len(tested), len(W)],
    'ที่มาของแนวเพลง (เพลง)': dict(collections.Counter(r['genre_src'] for r in tested)),
    'แนวเพลง (ช่วง)': dict(collections.Counter(w['genre'] for w in W).most_common()),
    'ท่อน (ช่วง)': dict(collections.Counter(w['section'] for w in W).most_common()),
    'ความยาวช่วง 4 ห้อง (ช่วง)': sum(1 for w in W if w['n_bars'] == 4),
    'แบบจำลองจำแนกแนวเพลง / soundfont': [META.get('w2v_model'), META.get('soundfont')],
}
SUMMARY['การสร้าง'] = {'จบด้วย EOS %': round(100 * float(np.mean([r['eos'] for r in rows])), 1),
                     'เวลาเฉลี่ย วินาที/ช่วง': round(float(np.mean([r['sec'] for r in rows])), 1),
                     'ความคล้ายเฉลี่ยของช่วงที่ค้นคืน (cosine)': round(float(np.mean([r['nn_sim'] for r in rows])), 3)}
SUMMARY['แบบตารางที่ 4.5'] = {'ต้นฉบับ': table45('orig'), 'AI': table45('ai'), 'ค้นคืน': table45('nn'), 'สุ่มจากชุดฝึก': table45_rand(),
                             f'MAE ค่าคงที่ {CONST_DENSITY}': round(float(np.abs(CONST_DENSITY - d['orig']).mean()), 2),
                             'CI ของผลต่าง MAE (AI − ค่าคงที่)': boot_ci(lambda ks: np.mean(np.abs(d['ai'][ks] - d['orig'][ks]) - np.abs(CONST_DENSITY - d['orig'][ks])), by_song),
                             'Wilcoxon p ของความคลาดเคลื่อน (AI กับค้นคืน / AI กับค่าคงที่)': [
                                 wilcoxon_p(np.abs(d['ai'] - d['orig']), np.abs(d['nn'] - d['orig'])),
                                 wilcoxon_p(np.abs(d['ai'] - d['orig']), np.abs(CONST_DENSITY - d['orig']))],
                             'CI ของผลต่าง r (AI − ค้นคืน)': boot_ci(lambda ks: np.corrcoef(d['orig'][ks], d['ai'][ks])[0, 1] - np.corrcoef(d['orig'][ks], d['nn'][ks])[0, 1], by_song),
                             'CI ของ r (AI)': boot_ci(lambda ks: np.corrcoef(d['orig'][ks], d['ai'][ks])[0, 1], by_song),
                             'CI ของ r (ค้นคืน)': boot_ci(lambda ks: np.corrcoef(d['orig'][ks], d['nn'][ks])[0, 1], by_song),
                             'CI ของผลต่าง MAE (AI − ค้นคืน)': boot_ci(lambda ks: np.mean(np.abs(d['ai'][ks] - d['orig'][ks]) - np.abs(d['nn'][ks] - d['orig'][ks])), by_song)}
# ตรวจซ้ำในระดับเนื้อหา (ไฟล์ที่ไม่มี MSD ตรวจด้วยวิธีข้อ 2 ไม่ได้): เครื่องดนตรีเหมือนช่วงในชุดฝึก/ตรวจสอบทุกโทเคน หรือ cosine ≥ 0.99
with open(os.path.join(DATA_DIR, 'drum_llama_v4_val.json')) as f:
    val_in = [v['input_tokens'] for v in json.load(f)]
train_hash = {hash(tuple(t['input_tokens'])) for t in train} | {hash(tuple(v)) for v in val_in}
Xv = np.stack([bag(v) for v in val_in]) * idf; Xv /= np.linalg.norm(Xv, axis=1, keepdims=True) + 1e-9
for k, w in enumerate(W):
    qv = bag(w['input_tokens']) * idf; qv /= np.linalg.norm(qv) + 1e-9
    rows[k]['max_sim'] = round(max(rows[k]['nn_sim'], float((X @ qv).max()), float((Xv @ qv).max())), 3)
del Xv, val_in
dup = [k for k, w in enumerate(W) if hash(tuple(w['input_tokens'])) in train_hash or rows[k]['max_sim'] >= 0.99]
keep_k = [k for k in range(len(rows)) if k not in set(dup)]
sub_mean = lambda key: round(float(np.mean([rows[k][key] for k in keep_k if rows[k][key] is not None])), 3) if keep_k else None
SUMMARY['ตรวจซ้ำกับชุดฝึก'] = {
    'ช่วงที่เครื่องดนตรีเหมือนชุดฝึก/ตรวจสอบทุกโทเคน': sum(1 for w in W if hash(tuple(w['input_tokens'])) in train_hash),
    'ช่วงที่ cosine กับชุดฝึก/ตรวจสอบ ≥ 0.99': sum(1 for r in rows if r['max_sim'] >= 0.99),
    'เพลงที่มีช่วงซ้ำ': len({rows[k]['song'] for k in dup}),
    'ผลเมื่อตัดช่วงซ้ำออก': {'จำนวนช่วง': len(keep_k),
                           'r AI': round(float(np.corrcoef(d['orig'][keep_k], d['ai'][keep_k])[0, 1]), 3) if len(keep_k) > 2 else None,
                           'MAE AI / ค้นคืน': [round(float(np.abs(d['ai'][keep_k] - d['orig'][keep_k]).mean()), 2),
                                              round(float(np.abs(d['nn'][keep_k] - d['orig'][keep_k]).mean()), 2)] if keep_k else None,
                           'Jaccard AI / ค้นคืน': [sub_mean('jac_all_ai'), sub_mean('jac_all_nn')]},
}
json.dump(rows, open(os.path.join(OUT_DIR, 'metrics.json'), 'w'))
SUMMARY['แบบตารางที่ 4.7'] = {
    'Jaccard ทุกชิ้นกลอง (AI / ค้นคืน)': [mean('jac_all_ai'), mean('jac_all_nn')],
    'Jaccard แยกกลุ่ม AI (ค่าเฉลี่ย, จำนวนช่วง)': {g: [mean(f'jac_{g}_ai'), cnt(f'jac_{g}_ai')] for g in GROUPS},
    'Jaccard แยกกลุ่ม ค้นคืน (ค่าเฉลี่ย, จำนวนช่วง)': {g: [mean(f'jac_{g}_nn'), cnt(f'jac_{g}_nn')] for g in GROUPS},
    'kick ตรงกับเบส (ต้นฉบับ / AI / ค้นคืน)': [mean('kbp_orig'), mean('kbp_ai'), mean('kbp_nn')],
    'เบสมี kick ตรง (ต้นฉบับ / AI / ค้นคืน)': [mean('kbr_orig'), mean('kbr_ai'), mean('kbr_nn')],
    'จำนวนช่วงที่มีทั้ง kick และเบส (ต้นฉบับ / AI / ค้นคืน)': [cnt('kbp_orig'), cnt('kbp_ai'), cnt('kbp_nn')],
    'CI ของผลต่าง Jaccard (AI − ค้นคืน)': boot_ci(lambda ks: np.mean([rows[k]['jac_all_ai'] - rows[k]['jac_all_nn'] for k in ks
                                                                      if rows[k]['jac_all_ai'] is not None and rows[k]['jac_all_nn'] is not None]), by_song),
}

print('\n================ สรุป (คัดลอกส่วนนี้ไปให้ Claude) ================')
print(json.dumps(SUMMARY, ensure_ascii=False, indent=1, default=str))
json.dump(SUMMARY, open(os.path.join(OUT_DIR, 'summary.json'), 'w'), ensure_ascii=False, indent=1, default=str)
