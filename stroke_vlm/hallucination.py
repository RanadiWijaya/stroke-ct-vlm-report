"""Metrik halusinasi (gate G7): berapa klaim ringkasan yang tidak ada di temuan/mask."""
import re

FORBIDDEN = ['diagnosis pasti', 'disarankan', 'trombolisis', 'operasi', 'tpa', 'penyebab', 'hipertensi', 'aneurisma']
TOL_ML = 0.1


def check(summary, findings):
    ls = findings['lesions']
    allowed_nums = set()
    for l in ls:
        allowed_nums.update([l['volume_ml'], l['abc2_ml']])
    for v in findings['total_volume_ml'].values():
        allowed_nums.add(v)
    errors = []
    # 1) klaim terstruktur harus cocok dengan satu lesi
    for c in summary.get('claims', []):
        ok = any(c.get('class') == l['class'] and c.get('side') == l['side'] and abs(c.get('volume_ml', -1) - l['volume_ml']) <= TOL_ML for l in ls)
        if not ok:
            errors.append(('klaim_tak_didukung', c))
    # 2) angka ber-satuan ml di narasi harus ada di data
    text = summary.get('narrative', '')
    for m in re.finditer(r'(\d+(?:[.,]\d+)?)\s*ml', text):
        v = float(m.group(1).replace(',', '.'))
        if not any(x is not None and abs(v - x) <= TOL_ML for x in allowed_nums):
            errors.append(('angka_tak_didukung', v))
    # 3) kelas yang disebut di narasi harus terdeteksi
    detected = set(findings['detected_classes'])
    for cls in ('iskemik', 'hemoragik'):
        if cls in text.lower() and cls not in detected and 'tidak ada lesi' not in text.lower():
            errors.append(('kelas_tak_terdeteksi', cls))
    # 4) tanpa lesi wajib ada peringatan; kata terlarang
    if not ls and 'tidak dapat disingkirkan' not in text:
        errors.append(('peringatan_hilang', None))
    for w in FORBIDDEN:
        if w in text.lower():
            errors.append(('kata_terlarang', w))
    n_claims = len(summary.get('claims', [])) + len(re.findall(r'\d+(?:[.,]\d+)?\s*ml', text))
    return {'errors': errors, 'hallucinated': bool(errors), 'n_claims': n_claims}


def rate(pairs):
    """pairs: [(summary, findings)] -> proporsi ringkasan yang mengandung >=1 halusinasi."""
    res = [check(s, f) for s, f in pairs]
    return sum(r['hallucinated'] for r in res) / max(1, len(res)), res
