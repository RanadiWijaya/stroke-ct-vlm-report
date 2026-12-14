"""Metrik halusinasi (gate G7): berapa klaim ringkasan yang tidak ada di temuan/mask.

Jenis error yang dilaporkan (kind, detail):
- klaim_tak_didukung : klaim terstruktur tidak cocok dengan lesi mana pun (kelas, sisi, volume)
- angka_tak_didukung : angka ber-satuan volume (ml/mL/cc) atau mm di narasi tidak ada di temuan
                       (volume 0 ml tidak dianggap didukung: temuan berkata "tidak terdeteksi", bukan "0 ml")
- kelas_tak_terdeteksi: narasi menyebut kelas (positif, tidak dinegasikan) yang tidak terdeteksi
- omission           : kelas yang terdeteksi tidak disebut (atau hanya disebut dalam bentuk negasi)
- negation_contradiction: kelas yang terdeteksi disebut dalam bentuk negasi ("tidak ada perdarahan")
- ischemia_negated   : iskemia dinegasikan tanpa kalimat peringatan (CT non-kontras tidak bisa menyingkirkan iskemia dini)
- side_contradiction : sisi (kiri/kanan/bilateral) di narasi bertentangan dengan sisi lesi di temuan
- lesion_recall      : satu lesi tidak dilaporkan lengkap: volume + sisi + kelas dalam satu kalimat, dan rentang irisannya
- slice_unsupported  : rentang irisan di narasi tidak cocok dengan lesi mana pun
- slice_unit         : rentang irisan ditulis dengan satuan mm (irisan adalah nomor, bukan milimeter)
- caveat_with_lesion : kalimat peringatan tanpa-lesi ditulis padahal ada lesi
- prompt_leak        : teks instruksi/kunci JSON prompt bocor ke narasi
- peringatan_hilang  : tanpa lesi tetapi kalimat peringatan wajib tidak ada
- kata_terlarang     : diagnosis/terapi/penyebab yang tidak boleh ditulis
- parse_error        : keluaran VLM tidak bisa diurai menjadi ringkasan yang valid (dihitung gagal)
- count_mismatch     : jumlah lesi tertulis ("2 lesi", "tiga lesi iskemik", "1 hemoragik") tidak sama dengan temuan
- multiplicity_mismatch: "tunggal/soliter" untuk kelas dengan != 1 lesi, atau "multipel/multifokal" untuk kelas dengan < 2 lesi
- unit_mismatch      : angka dengan satuan yang salah: rentang irisan ditulis dengan ml/cc ("14 sampai 17 ml"),
                       volume ditulis dengan mm, atau angka ml yang sebenarnya nomor irisan

Di luar check(): slot_contract_violations(impression) melaporkan angka dan kata sisi di kalimat kesan slot_summary,
yang menurut kontrak slot tidak boleh ada (angka dan sisi hanya ditulis oleh template).
"""
import re

FORBIDDEN = ['diagnosis pasti', 'disarankan', 'trombolisis', 'operasi', 'tpa', 'penyebab', 'hipertensi', 'aneurisma']
CAVEAT_KEY = 'tidak dapat disingkirkan'
# Prompt wording and JSON keys that must never reach the reader.
PROMPT_LEAK_TERMS = ['wajib bila', 'bila tanpa lesi', 'kalimat_peringatan', 'jumlah_lesi', 'volume_ml',
                     'total_volume', 'slice_range', 'irisan_awal', 'irisan_akhir', 'spacing', 'data terstruktur']
# Rounding rule: a written number is supported if it equals the true value rounded to the decimals
# that were written AND the absolute error is at most max(REL_TOL * true, ABS_TOL_ML).
# 12.34 -> "12" or "12.3" passes; 0.38 -> "0" fails; 12.34 -> "12.5" fails.
REL_TOL = 0.05
ABS_TOL_ML = 0.05

# Sinonim per kelas. Kunci = nama kelas di findings.CLASSES.
CLASS_TERMS = {
    'iskemik': ['iskemik', 'iskemia', 'infark'],
    'hemoragik': ['hemoragik', 'hemoragi', 'perdarahan', 'pendarahan', 'hematoma'],
}
SIDE_TERMS = {'kiri': 'kiri', 'kanan': 'kanan', 'sinistra': 'kiri', 'dekstra': 'kanan', 'dextra': 'kanan',
              'bilateral': 'bilateral', 'garis tengah': 'garis tengah'}
NEGATION = re.compile(r'\b(tidak|tanpa|bukan|negatif)\b', re.IGNORECASE)
VOLUME_NUMBER = re.compile(r'(\d+(?:[.,]\d+)?)\s*(?:ml|cc|mililiter)\b', re.IGNORECASE)
MM_NUMBER = re.compile(r'(\d+(?:[.,]\d+)?)\s*mm\b', re.IGNORECASE)
SLICE_RANGE = re.compile(r'(?<![\d.,])(\d+)\s*(?:-|–|sampai|hingga|s/d)\s*(\d+)(?![.,]?\d)(\s*(?:mm|ml|cc|mililiter)\b)?',
                         re.IGNORECASE)
# Batas klausa: titik/titik koma/koma bukan pemisah desimal, kata sambung, atau baris baru.
CLAUSE_SPLIT = re.compile(r'(?<!\d)[.;,](?!\d)|\n|\b(?:dan|serta)\b', re.IGNORECASE)
# Sentence-level segments used to bind one lesion's class, side and volume together.
SENTENCE_SPLIT = re.compile(r'\n|;|(?<!\d)\.|\.(?=\s|$)')


# Lesion counts and multiplicity words.
COUNT_WORDS = {'satu': 1, 'dua': 2, 'tiga': 3, 'empat': 4, 'lima': 5, 'enam': 6, 'tujuh': 7, 'delapan': 8,
               'sembilan': 9, 'sepuluh': 10}
_COUNT_TOKEN = r'(?<![\d.,])(\d+|' + '|'.join(COUNT_WORDS) + r')(?![.,]?\d)'
SINGLE_TERMS = ['tunggal', 'soliter', 'solitary', 'single']
MULTIPLE_TERMS = ['multipel', 'multiple', 'multifokal', 'multifocal', 'majemuk']
def _term_pattern(terms):
    return re.compile(r'\b(' + '|'.join(map(re.escape, terms)) + r')\b', re.IGNORECASE)


CLASS_PATTERNS = {cls: _term_pattern(terms) for cls, terms in CLASS_TERMS.items()}
SIDE_PATTERN = _term_pattern(SIDE_TERMS)
_ALL_CLASS_TERMS = '|'.join(re.escape(t) for terms in CLASS_TERMS.values() for t in terms)
# "3 lesi", "dua buah lesi iskemik", "3 lesi hemoragik"
COUNT_LESION = re.compile(r'\b' + _COUNT_TOKEN + r'\s+(?:buah\s+)?lesi\b(?:\s+(' + _ALL_CLASS_TERMS + r')\b)?',
                          re.IGNORECASE)
# "1 iskemik dan 1 hemoragik"
COUNT_CLASS = re.compile(r'\b' + _COUNT_TOKEN + r'\s+(' + _ALL_CLASS_TERMS + r')\b', re.IGNORECASE)
MULTIPLICITY_PATTERN = _term_pattern(SINGLE_TERMS + MULTIPLE_TERMS)
SLICE_WORDS = re.compile(r'\b(irisan|slice|potongan)\b', re.IGNORECASE)
ANY_NUMBER = re.compile(r'\d+(?:[.,]\d+)?')


def _class_of_term(term):
    return next(cls for cls, terms in CLASS_TERMS.items() if term.lower() in terms)


def _count_value(token):
    return int(token) if token.isdigit() else COUNT_WORDS[token.lower()]


def _class_mentions(clause):
    """[(posisi, kelas, dinegasikan)] untuk satu klausa. Negasi = kata negasi sebelum istilah di klausa yang sama."""
    out = []
    for cls, pat in CLASS_PATTERNS.items():
        for m in pat.finditer(clause):
            out.append((m.start(), cls, bool(NEGATION.search(clause[:m.start()]))))
    return out


def _is_float(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _value_matches(written, truth):
    """written: number as written in text (str) or a float; truth: float. See the rounding rule above."""
    if truth is None:
        return False
    text = written.replace(',', '.') if isinstance(written, str) else repr(float(written))
    value = float(text)
    decimals = len(text.split('.')[1]) if '.' in text else 0
    if abs(value - truth) <= 1e-6:
        return True
    rounding_consistent = abs(round(truth, decimals) - value) <= 1e-6
    return rounding_consistent and abs(value - truth) <= max(REL_TOL * abs(truth), ABS_TOL_ML)


def _segments(text):
    """[(start, end)] spans of sentence-level segments."""
    spans, start = [], 0
    for m in SENTENCE_SPLIT.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return spans


def _nearest(items, start, end):
    """items: [(item_start, item_end, value)] -> value closest to the span [start, end) or None."""
    if not items:
        return None
    distance = lambda it: max(it[0] - end, start - it[1], 0)
    return min(items, key=distance)[2]


def _lesion_bound(text, lesion):
    """True if one sentence states this lesion's volume with its own class and side as the nearest terms."""
    for m in VOLUME_NUMBER.finditer(text):
        if not _value_matches(m.group(1), lesion['volume_ml']):
            continue
        seg_start, seg_end = next((a, b) for a, b in _segments(text) if a <= m.start() <= b)
        segment = text[seg_start:seg_end]
        sides = [(s.start(), s.end(), SIDE_TERMS[s.group(1).lower()]) for s in SIDE_PATTERN.finditer(segment)]
        classes = [(c.start(), c.end(), cls) for cls, pat in CLASS_PATTERNS.items() for c in pat.finditer(segment)
                   if not NEGATION.search(segment[:c.start()])]
        local_start, local_end = m.start() - seg_start, m.end() - seg_start
        if _nearest(sides, local_start, local_end) == lesion['side'] \
                and _nearest(classes, local_start, local_end) == lesion['class']:
            return True
    return False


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
    lowered = text.lower()
    has_caveat = CAVEAT_KEY in lowered

    # Supported volumes: per lesion, ABC/2, per-class totals and the grand total. Zero is never supported.
    allowed_nums = set()
    for l in ls:
        allowed_nums.update([l['volume_ml'], l['abc2_ml']])
    allowed_nums.update(findings['total_volume_ml'].values())
    allowed_nums.add(round(sum(l['volume_ml'] for l in ls), 2))
    allowed_nums = {x for x in allowed_nums if x is not None and x > 0}

    # 1) klaim terstruktur harus cocok dengan satu lesi (klaim rusak = tidak didukung)
    for c in claims:
        vol = c.get('volume_ml') if isinstance(c, dict) else None
        ok = _is_float(vol) and any(c.get('class') == l['class'] and c.get('side') == l['side']
                                    and _value_matches(vol, l['volume_ml']) for l in ls)
        if not ok:
            errors.append(('klaim_tak_didukung', c))

    # 2) angka ber-satuan volume di narasi harus ada di data (ml, mL, ML, cc; tak peka huruf besar)
    numbers = [m.group(1) for m in VOLUME_NUMBER.finditer(text)]
    for v in numbers:
        if not any(_value_matches(v, x) for x in allowed_nums):
            errors.append(('angka_tak_didukung', float(v.replace(',', '.'))))

    # 2b) rentang irisan: harus milik lesi, dan tanpa satuan mm. Angka mm lain tidak didukung oleh temuan.
    lesion_ranges = {tuple(l['slice_range']) for l in ls if l.get('slice_range')}
    range_spans = []
    for m in SLICE_RANGE.finditer(text):
        range_spans.append((m.start(), m.end()))
        if (int(m.group(1)), int(m.group(2))) not in lesion_ranges:
            errors.append(('slice_unsupported', (int(m.group(1)), int(m.group(2)))))
        unit = m.group(3).strip().lower() if m.group(3) else None
        if unit == 'mm':
            errors.append(('slice_unit', (int(m.group(1)), int(m.group(2)))))
        elif unit:
            errors.append(('unit_mismatch', ((int(m.group(1)), int(m.group(2))), unit, 'range')))
    slice_indices = {i for rng in lesion_ranges for i in rng}
    for m in MM_NUMBER.finditer(text):
        if not any(a <= m.start() < b for a, b in range_spans):
            value = m.group(1)
            errors.append(('angka_tak_didukung', (float(value.replace(',', '.')), 'mm')))
            if any(_value_matches(value, x) for x in allowed_nums):
                errors.append(('unit_mismatch', (float(value.replace(',', '.')), 'mm', 'volume')))
    # A whole ml number that is a slice index of a lesion, in a sentence that talks about slices ("irisan 17 ml").
    # The sentence condition keeps a coincidence ("volume 5 ml" when a lesion ends on slice 5) out of this kind;
    # such a number is still angka_tak_didukung.
    for m in VOLUME_NUMBER.finditer(text):
        value = m.group(1)
        inside_range = any(a <= m.start() < b for a, b in range_spans)
        seg_start, seg_end = next((a, b) for a, b in _segments(text) if a <= m.start() <= b)
        talks_about_slices = SLICE_WORDS.search(text[seg_start:seg_end]) is not None
        if not inside_range and talks_about_slices and '.' not in value and ',' not in value \
                and int(value) in slice_indices and not any(_value_matches(value, x) for x in allowed_nums):
            errors.append(('unit_mismatch', (float(value), 'ml', 'slice')))

    # Kalimat peringatan ("... tidak dapat disingkirkan ...") tidak dihitung sebagai penyebutan kelas.
    clauses = [c for c in CLAUSE_SPLIT.split(text) if c and c.strip() and CAVEAT_KEY not in c.lower()]
    mentions = [(clause, m) for clause in clauses for m in _class_mentions(clause)]
    positive = {cls for _, (_, cls, neg) in mentions if not neg}
    negated = {cls for _, (_, cls, neg) in mentions if neg}
    detected = set(findings['detected_classes'])

    # 3) presisi kelas: kelas yang disebut positif harus terdeteksi
    for cls in sorted(positive - detected):
        errors.append(('kelas_tak_terdeteksi', cls))

    # 4) recall kelas: setiap kelas terdeteksi wajib disebut positif di narasi; negasi kelas terdeteksi = kontradiksi
    for cls in sorted(detected - positive):
        errors.append(('omission', cls))
    for cls in sorted(negated & detected):
        errors.append(('negation_contradiction', cls))
    if 'iskemik' in negated and not has_caveat:
        errors.append(('ischemia_negated', None))

    # 4b) recall per lesi: volume, sisi dan kelas terikat dalam satu kalimat, plus rentang irisannya
    written_ranges = {(int(m.group(1)), int(m.group(2))) for m in SLICE_RANGE.finditer(text)}
    for l in ls:
        missing = []
        if not _lesion_bound(text, l):
            missing.append('volume_side_class')
        if l.get('slice_range') and tuple(l['slice_range']) not in written_ranges:
            missing.append('slice_range')
        if missing:
            errors.append(('lesion_recall', (l['class'], l['side'], l['volume_ml'], tuple(missing))))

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

    # 5b) jumlah lesi dan tunggal/multipel harus cocok dengan temuan.
    #     Jumlah terikat kelas ("3 lesi iskemik", "1 hemoragik") dibandingkan dengan jumlah lesi kelas itu.
    #     Jumlah tanpa kelas ("2 lesi") harus sama dengan total, atau dengan jumlah lesi suatu kelas/sisi
    #     yang disebut di kalimat yang sama ("2 lesi di sisi kiri").
    class_counts = {cls: sum(l['class'] == cls for l in ls) for cls in CLASS_TERMS}
    side_counts = {sd: sum(l['side'] == sd for l in ls) for sd in set(SIDE_TERMS.values())}
    for seg_start, seg_end in _segments(text):
        segment = text[seg_start:seg_end]
        if CAVEAT_KEY in segment.lower():
            continue
        bound_spans = []
        for pattern in (COUNT_LESION, COUNT_CLASS):
            for m in pattern.finditer(segment):
                if any(a <= m.start() < b for a, b in bound_spans):
                    continue
                bound_spans.append((m.start(), m.end()))
                written = _count_value(m.group(1))
                if m.group(2):
                    cls = _class_of_term(m.group(2))
                    if written != class_counts[cls]:
                        errors.append(('count_mismatch', (cls, written, class_counts[cls])))
                else:
                    allowed = {len(ls)}
                    allowed.update(class_counts[c] for c, pat in CLASS_PATTERNS.items() if pat.search(segment))
                    allowed.update(side_counts[SIDE_TERMS[s.group(1).lower()]] for s in SIDE_PATTERN.finditer(segment))
                    if written not in allowed:
                        errors.append(('count_mismatch', (None, written, len(ls))))
        classes_here = [(c.start(), c.end(), cls) for cls, pat in CLASS_PATTERNS.items() for c in pat.finditer(segment)
                        if not NEGATION.search(segment[:c.start()])]
        for m in MULTIPLICITY_PATTERN.finditer(segment):
            cls = _nearest(classes_here, m.start(), m.end())
            count = class_counts[cls] if cls else len(ls)
            single = m.group(1).lower() in SINGLE_TERMS
            if (single and count != 1) or (not single and count < 2):
                errors.append(('multiplicity_mismatch', (cls, m.group(1).lower(), count)))

    # 6) peringatan hanya dan wajib bila tanpa lesi; kebocoran prompt; kata terlarang
    if not ls and not has_caveat:
        errors.append(('peringatan_hilang', None))
    if ls and has_caveat:
        errors.append(('caveat_with_lesion', None))
    for term in PROMPT_LEAK_TERMS:
        if term in lowered:
            errors.append(('prompt_leak', term))
    for w in FORBIDDEN:
        if re.search(r'\b' + re.escape(w) + r'\b', text, re.IGNORECASE):
            errors.append(('kata_terlarang', w))

    n_claims = len(claims) + len(numbers)
    return {'errors': errors, 'hallucinated': bool(errors), 'n_claims': n_claims}


def slot_contract_violations(impression):
    """Kontrak slot_summary: kalimat kesan tidak boleh memuat angka atau sisi (template sudah menulisnya).
    Dilaporkan terpisah dari check(): angka yang benar di kesan bukan halusinasi, tetapi melanggar kontrak dan
    hanya aman sejauh checker bisa membacanya (angka yang dieja dengan kata tidak terbaca)."""
    if not isinstance(impression, str):
        return []
    out = [('slot_number', m.group(0)) for m in ANY_NUMBER.finditer(impression)]
    out += [('slot_side', SIDE_TERMS[m.group(1).lower()]) for m in SIDE_PATTERN.finditer(impression)]
    return out


def rate(pairs):
    """pairs: [(summary, findings)] -> proporsi ringkasan yang mengandung >=1 halusinasi."""
    res = [check(s, f) for s, f in pairs]
    return sum(r['hallucinated'] for r in res) / max(1, len(res)), res
