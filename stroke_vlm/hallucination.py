"""Metrik halusinasi (gate G7): berapa klaim ringkasan yang tidak ada di temuan/mask.

Jenis error yang dilaporkan (kind, detail):
- klaim_tak_didukung : klaim terstruktur tidak cocok dengan lesi mana pun (kelas, sisi, volume)
- angka_tak_didukung : angka ber-satuan volume (ml/mL/cc) di narasi tidak ada di temuan
- kelas_tak_terdeteksi: narasi menyebut kelas (positif, tidak dinegasikan) yang tidak terdeteksi
- omission           : kelas yang terdeteksi tidak disebut (atau hanya disebut dalam bentuk negasi)
- side_contradiction : sisi (kiri/kanan/bilateral) di narasi bertentangan dengan sisi lesi di temuan
- peringatan_hilang  : tanpa lesi tetapi kalimat peringatan wajib tidak ada
- kata_terlarang     : diagnosis/terapi/penyebab yang tidak boleh ditulis
- parse_error        : keluaran VLM tidak bisa diurai menjadi ringkasan yang valid (dihitung gagal)
"""
import re

FORBIDDEN = ['diagnosis pasti', 'disarankan', 'trombolisis', 'operasi', 'tpa', 'penyebab', 'hipertensi', 'aneurisma']
TOL_ML = 0.1

# Sinonim per kelas. Kunci = nama kelas di findings.CLASSES.
CLASS_TERMS = {
    'iskemik': ['iskemik', 'iskemia', 'infark'],
    'hemoragik': ['hemoragik', 'hemoragi', 'perdarahan', 'pendarahan', 'hematoma'],
}
SIDE_TERMS = {'kiri': 'kiri', 'kanan': 'kanan', 'sinistra': 'kiri', 'dekstra': 'kanan', 'dextra': 'kanan', 'bilateral': 'bilateral'}
NEGATION = re.compile(r'\b(tidak|tanpa|bukan|negatif)\b', re.IGNORECASE)
VOLUME_NUMBER = re.compile(r'(\d+(?:[.,]\d+)?)\s*(?:ml|cc|mililiter)\b', re.IGNORECASE)
# Batas klausa: titik/titik koma/koma bukan pemisah desimal, kata sambung, atau baris baru.
CLAUSE_SPLIT = re.compile(r'(?<!\d)[.;,](?!\d)|\n|\b(?:dan|serta)\b', re.IGNORECASE)


def _term_pattern(terms):
    return re.compile(r'\b(' + '|'.join(map(re.escape, terms)) + r')\b', re.IGNORECASE)


CLASS_PATTERNS = {cls: _term_pattern(terms) for cls, terms in CLASS_TERMS.items()}
SIDE_PATTERN = _term_pattern(SIDE_TERMS)


def _class_mentions(clause):
    """[(posisi, kelas, dinegasikan)] untuk satu klausa. Negasi = kata negasi sebelum istilah di klausa yang sama."""
    out = []
    for cls, pat in CLASS_PATTERNS.items():
        for m in pat.finditer(clause):
            out.append((m.start(), cls, bool(NEGATION.search(clause[:m.start()]))))
    return out


def _is_float(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def check(summary, findings):
    ls = findings['lesions']
    errors = []

    # 0) keluaran harus berupa ringkasan yang bisa diurai; parse error = gagal, bukan dilewati
    if not isinstance(summary, dict) or not isinstance(summary.get('narrative'), str) \
            or not isinstance(summary.get('claims', []), list) or summary.get('parse_error'):
        errors.append(('parse_error', None))
        if not isinstance(summary, dict):
            return {'errors': errors, 'hallucinated': True, 'n_claims': 0}
    text = summary.get('narrative') if isinstance(summary.get('narrative'), str) else ''
    claims = summary.get('claims') if isinstance(summary.get('claims'), list) else []

    allowed_nums = set()
    for l in ls:
        allowed_nums.update([l['volume_ml'], l['abc2_ml']])
    allowed_nums.update(findings['total_volume_ml'].values())

    # 1) klaim terstruktur harus cocok dengan satu lesi (klaim rusak = tidak didukung)
    for c in claims:
        vol = c.get('volume_ml') if isinstance(c, dict) else None
        ok = _is_float(vol) and any(c.get('class') == l['class'] and c.get('side') == l['side']
                                    and abs(vol - l['volume_ml']) <= TOL_ML for l in ls)
        if not ok:
            errors.append(('klaim_tak_didukung', c))

    # 2) angka ber-satuan volume di narasi harus ada di data (ml, mL, ML, cc; tak peka huruf besar)
    numbers = [float(m.group(1).replace(',', '.')) for m in VOLUME_NUMBER.finditer(text)]
    for v in numbers:
        if not any(x is not None and abs(v - x) <= TOL_ML for x in allowed_nums):
            errors.append(('angka_tak_didukung', v))

    # Kalimat peringatan ("... tidak dapat disingkirkan ...") tidak dihitung sebagai penyebutan kelas.
    clauses = [c for c in CLAUSE_SPLIT.split(text)
               if c and c.strip() and 'tidak dapat disingkirkan' not in c.lower()]
    mentions = [(clause, m) for clause in clauses for m in _class_mentions(clause)]
    positive = {cls for _, (_, cls, neg) in mentions if not neg}
    detected = set(findings['detected_classes'])

    # 3) presisi kelas: kelas yang disebut positif harus terdeteksi
    for cls in sorted(positive - detected):
        errors.append(('kelas_tak_terdeteksi', cls))

    # 4) recall kelas: setiap kelas terdeteksi wajib disebut positif di narasi
    for cls in sorted(detected - positive):
        errors.append(('omission', cls))

    # 5) sisi di narasi: setiap kata sisi dipasangkan ke penyebutan kelas terdekat di klausa yang sama;
    #    tanpa kelas di klausa itu, sisi harus dimiliki setidaknya satu lesi.
    lesion_sides = {(l['class'], l['side']) for l in ls}
    any_sides = {l['side'] for l in ls}
    for clause in clauses:
        cls_here = [(pos, cls) for pos, cls, neg in _class_mentions(clause) if not neg]
        for m in SIDE_PATTERN.finditer(clause):
            side = SIDE_TERMS[m.group(1).lower()]
            if NEGATION.search(clause[:m.start()]) and not cls_here:
                continue
            cls = min(cls_here, key=lambda pc: abs(pc[0] - m.start()))[1] if cls_here else None
            sides_of_cls = {sd for c, sd in lesion_sides if c == cls} if cls else any_sides
            supported = {'kiri', 'kanan'} <= sides_of_cls if side == 'bilateral' else side in sides_of_cls
            if not supported:
                errors.append(('side_contradiction', (cls, side)))

    # 6) tanpa lesi wajib ada peringatan; kata terlarang
    if not ls and 'tidak dapat disingkirkan' not in text.lower():
        errors.append(('peringatan_hilang', None))
    for w in FORBIDDEN:
        if re.search(r'\b' + re.escape(w) + r'\b', text, re.IGNORECASE):
            errors.append(('kata_terlarang', w))

    n_claims = len(claims) + len(numbers)
    return {'errors': errors, 'hallucinated': bool(errors), 'n_claims': n_claims}


def rate(pairs):
    """pairs: [(summary, findings)] -> proporsi ringkasan yang mengandung >=1 halusinasi."""
    res = [check(s, f) for s, f in pairs]
    return sum(r['hallucinated'] for r in res) / max(1, len(res)), res
