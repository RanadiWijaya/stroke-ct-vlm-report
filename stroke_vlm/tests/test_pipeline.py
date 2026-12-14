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


if __name__ == '__main__':
    for n, fn in list(globals().items()):
        if n.startswith('test_'):
            fn(); print('OK', n)
