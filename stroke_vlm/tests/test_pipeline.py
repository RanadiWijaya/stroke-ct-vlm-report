import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from findings import extract_findings
from summarize import template_summary, vlm_summary
from hallucination import check, rate


def make_mask():
    m = np.zeros((64, 64, 20), np.uint8)
    m[40:50, 20:30, 5:9] = 2      # hematoma 10x10x4 voxel
    m[10:30, 30:50, 3:7] = 1      # iskemik
    return m


def test_extract_and_template():
    f = extract_findings(make_mask(), (0.5, 0.5, 5.0))
    assert f['detected_classes'] == ['iskemik', 'hemoragik']
    hem = [l for l in f['lesions'] if l['class'] == 'hemoragik'][0]
    assert abs(hem['volume_ml'] - 10 * 10 * 4 * 0.5 * 0.5 * 5 / 1000) < 0.01   # 0.5 ml
    assert abs(hem['abc2_ml'] - (5 * 5 * 20 / 2 / 1000)) < 0.01                 # 5mm x 5mm x 20mm /2 = 0.25 ml
    assert not check(template_summary(f), f)['hallucinated']


def test_detects_hallucination():
    f = extract_findings(make_mask(), (0.5, 0.5, 5.0))
    bad = lambda s, u: '{"narrative": "Perdarahan hemoragik 35 ml dengan penyebab hipertensi.", "claims": [{"class":"hemoragik","side":"kiri","volume_ml":35.0}]}'
    r = check(vlm_summary(f, bad), f)
    kinds = {e[0] for e in r['errors']}
    assert {'klaim_tak_didukung', 'angka_tak_didukung', 'kata_terlarang'} <= kinds


def test_no_lesion_needs_caveat():
    f = extract_findings(np.zeros((32, 32, 8), np.uint8), (1, 1, 5))
    assert not check(template_summary(f), f)['hallucinated']
    assert check({'narrative': 'Tidak ada stroke.', 'claims': []}, f)['hallucinated']
    assert rate([(template_summary(f), f)])[0] == 0.0


def _kinds(summary, findings):
    return {e[0] for e in check(summary, findings)['errors']}


def test_omitted_hemorrhage_is_flagged():
    f = extract_findings(make_mask(), (0.5, 0.5, 5.0))
    isch = [l for l in f['lesions'] if l['class'] == 'iskemik'][0]
    s = {'narrative': f"Terdeteksi: iskemik sisi kanan, volume {isch['volume_ml']} ml.",
         'claims': [{'class': 'iskemik', 'side': 'kanan', 'volume_ml': isch['volume_ml']}]}
    r = check(s, f)
    assert r['hallucinated'] and ('omission', 'hemoragik') in r['errors']
    # hanya disebut dalam bentuk negasi tetap dihitung terlewat
    s['narrative'] += ' Tidak tampak perdarahan.'
    assert ('omission', 'hemoragik') in check(s, f)['errors']


def test_uppercase_ml_is_checked():
    f = extract_findings(make_mask(), (0.5, 0.5, 5.0))
    s = template_summary(f)
    s['narrative'] = s['narrative'].replace(' ml', ' mL')
    assert not check(s, f)['hallucinated']
    s['narrative'] += ' Volume total 35 mL.'
    assert ('angka_tak_didukung', 35.0) in check(s, f)['errors']


def test_wrong_side_only_in_narrative():
    f = extract_findings(make_mask(), (0.5, 0.5, 5.0))
    s = template_summary(f)                      # klaim terstruktur tetap benar
    assert 'hemoragik sisi kiri' in s['narrative']
    s['narrative'] = s['narrative'].replace('hemoragik sisi kiri', 'hemoragik sisi kanan')
    r = check(s, f)
    assert ('side_contradiction', ('hemoragik', 'kanan')) in r['errors']
    assert not any(k == 'klaim_tak_didukung' for k, _ in r['errors'])


def test_unparseable_summary_is_failure():
    f = extract_findings(make_mask(), (0.5, 0.5, 5.0))
    s = vlm_summary(f, lambda sys_prompt, user: 'maaf, saya tidak bisa membuat JSON')
    assert s.get('parse_error') and 'parse_error' in _kinds(s, f)
    assert rate([(s, f)])[0] == 1.0
    assert 'parse_error' in _kinds(['bukan', 'dict'], f)
    assert 'parse_error' in _kinds({'claims': []}, f)


if __name__ == '__main__':
    for n, fn in list(globals().items()):
        if n.startswith('test_'):
            fn(); print('OK', n)
