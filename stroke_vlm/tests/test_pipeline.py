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


# ---------------------------------------------------------------------------
# Step 4a checker rules. Narratives below are real Qwen2.5-VL-3B outputs from the Step 3 run
# (outputs/step3/step3_test_summaries.jsonl), shortened where noted.

from summarize import slot_summary, build_prompt_v2, NEG_CAVEAT


def _lesion(cls, side, vol, slices, abc2=None):
    return {'class': cls, 'side': side, 'volume_ml': vol, 'slice_range': list(slices), 'abc2_ml': abc2}


def _findings(*lesions):
    classes = [c for c in ('iskemik', 'hemoragik') if any(l['class'] == c for l in lesions)]
    totals = {c: round(sum(l['volume_ml'] for l in lesions if l['class'] == c), 2) for c in ('iskemik', 'hemoragik')}
    return {'spacing_mm': [1.0, 1.0, 5.0], 'lesions': list(lesions), 'detected_classes': classes, 'total_volume_ml': totals}


BOTH = _findings(_lesion('iskemik', 'kanan', 6.62, (10, 12)), _lesion('hemoragik', 'kanan', 8.82, (18, 21), 9.1))
BILATERAL = _findings(_lesion('hemoragik', 'kanan', 12.1, (11, 15), 12.5), _lesion('hemoragik', 'kiri', 5.07, (12, 17), 5.2))
NO_LESION = _findings()


def test_grand_total_is_supported_but_wrong_total_is_not():
    s = template_summary(BOTH)
    s['narrative'] += ' Total volume lesi adalah 15.44 ml.'
    assert not check(s, BOTH)['hallucinated']
    s['narrative'] = s['narrative'].replace('15.44 ml', '16.44 ml')
    assert ('angka_tak_didukung', 16.44) in check(s, BOTH)['errors']


def test_rounding_rule_replaces_absolute_tolerance():
    f = _findings(_lesion('iskemik', 'kiri', 12.34, (3, 5)))
    ok = lambda vol: not check({'narrative': f'Lesi iskemik sisi kiri, volume {vol} ml, irisan 3 sampai 5.',
                                'claims': []}, f)['hallucinated']
    assert ok('12.34') and ok('12.3') and ok('12')      # honest rounding passes (old 0.1 ml rule flagged "12")
    assert not ok('12.5') and not ok('12.4')            # not a rounding of 12.34
    tiny = _findings(_lesion('hemoragik', 'kiri', 0.38, (7, 9), 0.4))
    s = {'narrative': 'Lesi hemoragik sisi kiri, volume 0 ml, irisan 7 sampai 9.', 'claims': []}
    assert ('angka_tak_didukung', 0.0) in check(s, tiny)['errors']   # rounding 0.38 to 0 erases the lesion


def test_no_lesion_invented_numbers_flagged_clean_statement_passes():
    step3_text = ('Ringkasan telaah CT kepala adalah sebagai berikut:\n- Spacing antara lapisan CT adalah 1 mm\n'
                  '- Tidak ada lesi\n- Total volume darah jenuh (iskemik) adalah 0 ml\n'
                  '- Total volume darah jenuh (hemoragik) adalah 0 ml\n- Peringatan: ' + NEG_CAVEAT)
    kinds = _kinds({'narrative': step3_text, 'claims': []}, NO_LESION)
    assert {'angka_tak_didukung', 'kelas_tak_terdeteksi', 'prompt_leak'} <= kinds
    errors = check({'narrative': step3_text, 'claims': []}, NO_LESION)['errors']
    assert ('angka_tak_didukung', 0.0) in errors and ('angka_tak_didukung', (1.0, 'mm')) in errors
    clean = {'narrative': 'Tidak ada lesi terdeteksi oleh model. ' + NEG_CAVEAT, 'claims': []}
    assert not check(clean, NO_LESION)['hallucinated']
    assert not check(template_summary(NO_LESION), NO_LESION)['hallucinated']


def test_undetected_class_with_zero_volume_stays_a_failure():
    f = _findings(_lesion('hemoragik', 'kiri', 3.0, (4, 6), 3.1))
    s = template_summary(f)
    s['narrative'] += ' Volume iskemik 0 ml.'
    kinds = _kinds(s, f)
    assert 'kelas_tak_terdeteksi' in kinds and 'angka_tak_didukung' in kinds


def test_caveat_and_prompt_text_leak_when_lesion_exists():
    s = template_summary(BOTH)
    s['narrative'] += ' Peringatan wajib bila tanpa lesi adalah "' + NEG_CAVEAT + '"'
    kinds = _kinds(s, BOTH)
    assert {'caveat_with_lesion', 'prompt_leak'} <= kinds
    s = template_summary(BOTH)
    s['narrative'] += ' Peringatan: ' + NEG_CAVEAT
    assert _kinds(s, BOTH) == {'caveat_with_lesion'}


def test_slice_range_in_mm_and_wrong_slice_range_are_flagged():
    s = template_summary(BOTH)
    s['narrative'] = s['narrative'].replace('irisan 10-12', 'irisan 10-12 mm')
    assert ('slice_unit', (10, 12)) in check(s, BOTH)['errors']
    s = template_summary(BOTH)
    s['narrative'] = s['narrative'].replace('irisan 10-12', 'irisan 10-13')
    errors = check(s, BOTH)['errors']
    assert ('slice_unsupported', (10, 13)) in errors
    assert any(k == 'lesion_recall' and d[0] == 'iskemik' and 'slice_range' in d[3] for k, d in errors)


def test_bilateral_total_only_fails_per_lesion_recall():
    step3_text = ('Ringkasan telaah CT kepala adalah sebagai berikut:\n- Temuan: Lesi hemoragik\n- Volume lesi: 17.17 ml\n'
                  '- Sisi: Kanan dan kiri\n- Kelas lesi: Hemoragik')
    s = {'narrative': step3_text, 'claims': [{'class': 'hemoragik', 'side': 'kanan', 'volume_ml': 12.1},
                                             {'class': 'hemoragik', 'side': 'kiri', 'volume_ml': 5.07}]}
    recall = [d for k, d in check(s, BILATERAL)['errors'] if k == 'lesion_recall']
    assert len(recall) == 2   # the old checker passed this summary: every number and side is "supported"
    good = ('- Volume lesi: Hemoragik kanan 12.1 ml, hemoragik kiri 5.07 ml\n'
            '- Irisan 11-15 untuk hemoragik kanan dan 12-17 untuk hemoragik kiri')
    assert not check({'narrative': good, 'claims': []}, BILATERAL)['hallucinated']


def test_side_swap_between_same_class_lesions_is_flagged():
    swapped = 'Hemoragik kiri 12.1 ml, irisan 11-15; hemoragik kanan 5.07 ml, irisan 12-17.'
    recall = [d for k, d in check({'narrative': swapped, 'claims': []}, BILATERAL)['errors'] if k == 'lesion_recall']
    assert len(recall) == 2


def test_dropped_lesion_in_multi_lesion_case():
    f = _findings(_lesion('iskemik', 'kanan', 10.94, (17, 19)), _lesion('iskemik', 'kiri', 7.22, (19, 22)),
                  _lesion('iskemik', 'kiri', 5.92, (15, 21)))
    text = ('- Volume lesi iskemik kiri sebesar 7.22 ml, irisan 19-22\n- Volume lesi iskemik kanan sebesar 10.94 ml, '
            'irisan 17-19\n- Total volume lesi iskemik sebesar 24.08 ml')
    recall = [d for k, d in check({'narrative': text, 'claims': []}, f)['errors'] if k == 'lesion_recall']
    assert recall == [('iskemik', 'kiri', 5.92, ('volume_side_class', 'slice_range'))]


def test_negated_detected_class_and_negated_ischemia():
    s = template_summary(BOTH)
    s['narrative'] += ' Tidak tampak perdarahan.'
    assert ('negation_contradiction', 'hemoragik') in check(s, BOTH)['errors']
    f = _findings(_lesion('hemoragik', 'kiri', 3.0, (4, 6), 3.1))
    s = template_summary(f)
    s['narrative'] += ' Tidak ada lesi iskemik.'
    assert 'ischemia_negated' in _kinds(s, f)
    s = template_summary(_findings(_lesion('iskemik', 'kanan', 2.0, (1, 2))))
    s['narrative'] += ' Tidak ada lesi hemoragik.'
    assert not check(s, _findings(_lesion('iskemik', 'kanan', 2.0, (1, 2))))['hallucinated']


def test_template_and_slot_summary_pass_including_midline():
    midline = _findings(_lesion('hemoragik', 'garis tengah', 4.5, (2, 4), 4.0), _lesion('iskemik', 'kiri', 1.25, (6, 6)))
    for f in (BOTH, BILATERAL, NO_LESION, midline):
        assert not check(template_summary(f), f)['hallucinated']
        impression = '{"kesan": "Tampak lesi hemoragik dan iskemik."}' if f is BOTH else '{"kesan": "Tampak lesi."}'
        assert not check(slot_summary(f, lambda sys_prompt, user: impression), f)['hallucinated']
    bad = slot_summary(BOTH, lambda sys_prompt, user: '{"kesan": "Perdarahan 40 ml akibat hipertensi."}')
    assert {'angka_tak_didukung', 'kata_terlarang'} <= _kinds(bad, BOTH)
    assert 'parse_error' in _kinds(slot_summary(BOTH, lambda sys_prompt, user: 'tidak ada json'), BOTH)


def test_v2_payload_has_no_caveat_or_spacing_when_lesions_exist():
    payload = build_prompt_v2(BOTH)
    assert 'disingkirkan' not in payload and 'spacing' not in payload and '15.44' in payload
    assert 'disingkirkan' in build_prompt_v2(NO_LESION)


# ---------------------------------------------------------------------------
# Step 4b-prep. Part A: count, multiplicity and unit rules. Narratives are real slot_impression outputs from
# the Step 4a run (outputs/step4a/step4a_summaries.jsonl) that checker v2 shipped unflagged.

from hallucination import slot_contract_violations

MULTI = _findings(_lesion('iskemik', 'kanan', 15.68, (14, 17)), _lesion('iskemik', 'kiri', 12.64, (7, 13)),
                  _lesion('iskemik', 'kanan', 7.94, (5, 7)))


def _with_impression(findings, impression):
    return slot_summary(findings, lambda sys_prompt, user: '{"kesan": "' + impression + '"}')


def test_tunggal_multipel_must_match_lesion_count():
    s = _with_impression(BILATERAL, 'Terdapat 2 lesi hemoragik, salah satunya tunggal dan lainnya multipel.')
    errors = check(s, BILATERAL)['errors']
    assert ('multiplicity_mismatch', ('hemoragik', 'tunggal', 2)) in errors
    assert not any(k == 'count_mismatch' for k, _ in errors)          # "2 lesi hemoragik" itself is right
    assert not check(_with_impression(BILATERAL, 'Tampak lesi hemoragik multipel.'), BILATERAL)['hallucinated']
    single = _findings(_lesion('hemoragik', 'kiri', 3.0, (4, 6), 3.1))
    assert 'multiplicity_mismatch' in _kinds(_with_impression(single, 'Tampak lesi hemoragik multipel.'), single)
    assert not check(_with_impression(BOTH, 'Terdapat lesi iskemik tunggal dan hemoragik tunggal.'), BOTH)['hallucinated']


def test_lesion_count_words_and_digits():
    s = _with_impression(MULTI, 'Terdapat 3 lesi iskemik, di antaranya 2 lesi tunggal dan 1 lesi multipel.')
    kinds = _kinds(s, MULTI)
    assert {'count_mismatch', 'multiplicity_mismatch'} <= kinds
    assert 'count_mismatch' in _kinds(_with_impression(MULTI, 'Terdapat dua lesi iskemik.'), MULTI)
    assert 'count_mismatch' in _kinds(_with_impression(BOTH, 'Terdapat 2 lesi, 2 iskemik dan 1 hemoragik.'), BOTH)
    for ok in ('Terdapat tiga lesi iskemik.', 'Terdapat 3 lesi, 2 lesi di sisi kanan.'):
        assert not check(_with_impression(MULTI, ok), MULTI)['hallucinated'], ok
    assert not check(_with_impression(BOTH, 'Terdapat 2 lesi, 1 iskemik dan 1 hemoragik.'), BOTH)['hallucinated']
    assert 'count_mismatch' in _kinds(_with_impression(BOTH, 'Terdapat 3 lesi.'), BOTH)


def test_bilateral_word_needs_both_sides_of_that_class():
    assert not check(_with_impression(BILATERAL, 'Tampak lesi hemoragik bilateral.'), BILATERAL)['hallucinated']
    assert ('side_contradiction', ('hemoragik', 'bilateral')) in \
        check(_with_impression(BOTH, 'Tampak lesi hemoragik bilateral.'), BOTH)['errors']


def test_number_with_wrong_unit_is_general():
    # real output: slice ranges written as ml
    s = _with_impression(MULTI, 'Terdapat 3 lesi iskemik, di antaranya 14 sampai 17 ml pada sisi kanan.')
    assert ('unit_mismatch', ((14, 17), 'ml', 'range')) in check(s, MULTI)['errors']
    # same error with a dash and cc, on a range that is NOT a lesion range (no luck from angka_tak_didukung)
    s = _with_impression(MULTI, 'Lesi iskemik multipel, 3-9 cc.')
    assert ('unit_mismatch', ((3, 9), 'cc', 'range')) in check(s, MULTI)['errors']
    # a single slice index written as a volume, and a volume written in mm
    s = _with_impression(MULTI, 'Lesi iskemik multipel, terbesar sampai irisan 17 ml.')
    assert ('unit_mismatch', (17.0, 'ml', 'slice')) in check(s, MULTI)['errors']
    s = _with_impression(MULTI, 'Lesi iskemik multipel, terbesar 15.68 mm.')
    assert ('unit_mismatch', (15.68, 'mm', 'volume')) in check(s, MULTI)['errors']
    assert not check(template_summary(MULTI), MULTI)['hallucinated']


def test_slot_contract_reports_numbers_and_sides_in_impression():
    assert slot_contract_violations('Tampak lesi iskemik multipel.') == []
    v = slot_contract_violations('Lesi tunggal hemoragik kanan dengan volume 3.38 ml.')
    assert ('slot_number', '3.38') in v and ('slot_side', 'kanan') in v
    assert slot_contract_violations(None) == []


# ---------------------------------------------------------------------------
# Step 4b-prep. Part B: NIfTI loading, RAS reorientation, real-mask messiness.

import tempfile
import nibabel as nib
from findings import load_mask_ras, extract_findings_with_qc


def _save(array, affine, folder, name):
    path = os.path.join(folder, name)
    nib.save(nib.Nifti1Image(array, affine), path)
    return path


def test_side_follows_affine_not_array_index():
    array = np.zeros((40, 30, 10), np.uint8)
    array[30:36, 10:16, 4:7] = 2            # lesion at HIGH array x index
    with tempfile.TemporaryDirectory() as folder:
        ras = load_mask_ras(_save(array, np.diag([0.5, 0.5, 5.0, 1.0]), folder, 'ras.nii.gz'))
        las = load_mask_ras(_save(array, np.diag([-0.5, 0.5, 5.0, 1.0]), folder, 'las.nii.gz'))
    assert ras['original_axcodes'] == 'RAS' and las['original_axcodes'] == 'LAS'
    # RAS on disk: high x = patient right. LAS on disk: high x = patient left.
    side_ras = extract_findings(ras['mask'], ras['spacing_mm'], x_increases_toward='right')['lesions'][0]['side']
    side_las = extract_findings(las['mask'], las['spacing_mm'], x_increases_toward='right')['lesions'][0]['side']
    assert (side_ras, side_las) == ('kanan', 'kiri')
    # the old call ignored the affine and gave the same side for both files: that was the bug
    assert extract_findings(array, (0.5, 0.5, 5.0))['lesions'][0]['side'] == 'kiri'


def test_spacing_from_header_follows_axis_permutation():
    array = np.zeros((10, 40, 30), np.uint8)        # stored as (S, A, R): slice axis first
    array[3:6, 5:9, 20:26] = 1
    affine = np.array([[0, 0, 0.45, 0], [0, 0.45, 0, 0], [5.0, 0, 0, 0], [0, 0, 0, 1]])
    with tempfile.TemporaryDirectory() as folder:
        loaded = load_mask_ras(_save(array, affine, folder, 'sar.nii.gz'))
    assert loaded['mask'].shape == (30, 40, 10)
    assert np.allclose(loaded['spacing_mm'], (0.45, 0.45, 5.0))
    f = extract_findings(loaded['mask'], loaded['spacing_mm'], x_increases_toward='right')
    assert f['lesions'][0]['slice_range'] == [3, 5] and f['lesions'][0]['side'] == 'kanan'
    assert abs(f['lesions'][0]['volume_ml'] - 3 * 4 * 6 * 0.45 * 0.45 * 5.0 / 1000) < 0.01


def test_float_and_4d_masks_and_unexpected_labels():
    array = np.zeros((20, 20, 6, 1), np.float32)
    array[2:8, 2:8, 1:4, 0] = 0.9999        # interpolated label 1
    array[15, 15, 5, 0] = 3                 # label outside the 0/1/2 convention
    with tempfile.TemporaryDirectory() as folder:
        loaded = load_mask_ras(_save(array, np.diag([1.0, 1.0, 5.0, 1.0]), folder, 'f.nii.gz'))
    f, qc = extract_findings_with_qc(loaded['mask'], loaded['spacing_mm'], 'right')
    assert f['detected_classes'] == ['iskemik'] and qc['unexpected_labels'] == [3]


def test_min_size_filter_connectivity_and_empty_mask():
    mask = np.zeros((40, 40, 10), np.uint8)
    mask[5:15, 5:15, 2:4] = 2
    mask[15:25, 15:25, 4:6] = 2             # touches the first block only along an edge
    mask[35, 35, 8] = 1                     # 1-voxel speckle, 0.0025 ml at 0.5 x 0.5 x 10 mm
    f6, qc6 = extract_findings_with_qc(mask, (0.5, 0.5, 10.0), connectivity=1)
    f26, qc26 = extract_findings_with_qc(mask, (0.5, 0.5, 10.0), connectivity=3)
    assert len(f6['lesions']) == 2 and len(f26['lesions']) == 1
    assert qc26['dropped_components'] == 1 and f26['detected_classes'] == ['hemoragik']
    f0, qc0 = extract_findings_with_qc(mask, (0.5, 0.5, 10.0), connectivity=3, min_component_ml=0.0)
    assert 'iskemik' in f0['detected_classes'] and qc0['dropped_components'] == 0
    empty, qc_empty = extract_findings_with_qc(np.zeros((8, 8, 4), np.uint8), (1, 1, 5), connectivity=3)
    assert empty['lesions'] == [] and qc_empty['dropped_components'] == 0
    assert not check(template_summary(empty), empty)['hallucinated']


def test_deterministic_impression_passes_checker():
    from summarize import deterministic_summary, template_impression
    midline = _findings(_lesion('hemoragik', 'garis tengah', 4.5, (2, 4), 4.0), _lesion('iskemik', 'kiri', 1.25, (6, 6)))
    for f in (BOTH, BILATERAL, MULTI, NO_LESION, midline):
        assert not check(deterministic_summary(f), f)['hallucinated'], deterministic_summary(f)['narrative']
    assert template_impression(BILATERAL) == 'Lesi hemoragik multipel bilateral (2 lesi).'


def test_coincidental_slice_number_is_not_called_a_unit_error():
    s = _with_impression(MULTI, 'Lesi iskemik multipel, volume 5 ml.')       # 5 is a slice index of a lesion
    errors = check(s, MULTI)['errors']
    assert ('angka_tak_didukung', 5.0) in errors and not any(k == 'unit_mismatch' for k, _ in errors)
