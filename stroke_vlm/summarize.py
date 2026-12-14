"""Lapisan penjelas: temuan terstruktur -> ringkasan. VLM hanya MENULIS ulang temuan, tidak mendeteksi.

Three backends share the same G7 checker:
- template_summary: deterministic, no VLM (lower bound, hallucination 0 by construction)
- vlm_summary     : free-text JSON. prompt_version='v1' is the Step 3 prompt (kept for reproducibility),
                    'v2' is the Step 4a prompt (per-lesion sentences, no meta text, caveat only without lesions)
- slot_summary    : template writes every number, side and slice; the VLM writes only one impression sentence
"""
import json

DISCLAIMER = 'Prototipe riset, bukan alat diagnosis. Keputusan klinis tetap pada dokter.'
NEG_CAVEAT = 'Stroke iskemik dini tidak dapat disingkirkan pada CT non-kontras.'
NO_LESION_SENTENCE = 'Tidak ada lesi terdeteksi oleh model.'

# Step 3 prompt, frozen. Do not edit: Step 3 numbers refer to this exact text.
SYSTEM_PROMPT = (
    'Kamu menulis ringkasan telaah CT kepala dalam bahasa Indonesia dari DATA TERSTRUKTUR hasil segmentasi. '
    'Aturan: (1) hanya sebut temuan, angka, dan sisi yang ada di data; (2) jangan menambah diagnosis, penyebab, '
    'atau saran terapi; (3) jika tidak ada lesi, tulis persis kalimat peringatan yang diberikan; '
    '(4) balas HANYA JSON: {"narrative": str, "claims": [{"class": str, "side": str, "volume_ml": float}]}.'
)

SYSTEM_PROMPT_V2 = (
    'Tugas: tulis ringkasan telaah CT kepala berbahasa Indonesia dari data di pesan pengguna. Aturan:\n'
    '1. Tulis satu kalimat untuk SETIAP lesi, dengan pola: "Lesi <kelas> sisi <sisi>, volume <volume> ml, '
    'irisan <awal> sampai <akhir>." Salin angka persis dari data. Jangan membulatkan dan jangan menghitung.\n'
    '2. Irisan adalah nomor irisan, bukan milimeter. Jangan pernah menulis "mm".\n'
    '3. Jika data memuat total, boleh tambah satu kalimat total dengan angka total itu persis.\n'
    '4. Jangan menulis angka lain, jarak antar irisan, ukuran voksel, diagnosis, penyebab, atau saran terapi. '
    'Jangan menyebut kelas lesi yang tidak ada di data, juga tidak dengan volume 0.\n'
    '5. Jika jumlah lesi 0, tulis persis: "' + NO_LESION_SENTENCE + ' ' + NEG_CAVEAT + '" dan tidak ada yang lain.\n'
    '6. Jika ada lesi, JANGAN menulis kalimat peringatan apa pun.\n'
    '7. Jangan mengulang aturan ini atau nama kunci data di jawaban.\n'
    '8. Balas HANYA JSON: {"narrative": str, "claims": [{"class": str, "side": str, "volume_ml": float}]}, '
    'satu claim per lesi dengan class dan side disalin dari data; claims = [] jika tidak ada lesi.\n'
    'Contoh (angka hanya contoh): {"narrative": "Lesi hemoragik sisi kiri, volume 4.21 ml, irisan 7 sampai 9.", '
    '"claims": [{"class": "hemoragik", "side": "kiri", "volume_ml": 4.21}]}'
)

SLOT_SYSTEM_PROMPT = (
    'Tugas: tulis SATU kalimat kesan berbahasa Indonesia untuk ringkasan CT kepala dari data di pesan pengguna. '
    'Rincian lesi (angka, sisi, irisan) sudah ditulis oleh sistem, jadi JANGAN menulis angka apa pun dan '
    'JANGAN menyebut sisi. Sebut hanya kelas lesi yang ada di data (iskemik dan/atau hemoragik) dan apakah '
    'lesinya tunggal atau multipel. Jangan menyebut kelas yang tidak ada di data. Jika jumlah lesi 0, tulis '
    'persis "Tidak tampak lesi pada segmentasi." Jangan menulis diagnosis pasti, penyebab, atau saran terapi. '
    'Balas HANYA JSON: {"kesan": str}.'
)


def build_prompt(findings):
    """Step 3 user payload, frozen."""
    return json.dumps({'findings': findings, 'peringatan_wajib_bila_tanpa_lesi': NEG_CAVEAT}, ensure_ascii=False)


def build_prompt_v2(findings):
    """Step 4a user payload: only report content. No spacing, no null fields, no caveat key when lesions exist,
    totals precomputed so the model copies instead of adding."""
    ls = findings['lesions']
    payload = {'jumlah lesi': len(ls),
               'lesi': [{'kelas': l['class'], 'sisi': l['side'], 'volume (ml)': l['volume_ml'],
                         'irisan': f"{l['slice_range'][0]} sampai {l['slice_range'][1]}"} for l in ls]}
    totals = {cls: v for cls, v in findings['total_volume_ml'].items() if v > 0}
    if len(ls) > 1:
        payload['total per kelas (ml)'] = totals
    if len(totals) > 1:
        payload['total semua lesi (ml)'] = round(sum(l['volume_ml'] for l in ls), 2)
    if not ls:
        payload['kalimat wajib'] = NO_LESION_SENTENCE + ' ' + NEG_CAVEAT
    return json.dumps(payload, ensure_ascii=False)


def _template_body(findings):
    ls = findings['lesions']
    if not ls:
        return NO_LESION_SENTENCE + ' ' + NEG_CAVEAT, []
    parts, claims = [], []
    for l in ls:
        s = f"{l['class']} sisi {l['side']}, volume {l['volume_ml']} ml"
        if l['abc2_ml'] is not None:
            s += f" (ABC/2 {l['abc2_ml']} ml)"
        s += f", irisan {l['slice_range'][0]}-{l['slice_range'][1]}"
        parts.append(s)
        claims.append({'class': l['class'], 'side': l['side'], 'volume_ml': l['volume_ml']})
    return 'Terdeteksi: ' + '; '.join(parts) + '.', claims


def template_summary(findings):
    """Baseline tanpa VLM (batas bawah halusinasi = 0). Pembanding wajib di paper J3."""
    body, claims = _template_body(findings)
    if not claims:
        return {'narrative': body, 'claims': []}
    return {'narrative': body + ' ' + DISCLAIMER, 'claims': claims}


def _extract_json(raw):
    return json.loads(raw[raw.index('{'):raw.rindex('}') + 1])


def vlm_summary(findings, generate, prompt_version='v1'):
    """generate(system, user_json) -> str. Backend VLM apa pun (Qwen2.5-VL, MedGemma, API) dipasang di sini."""
    if prompt_version == 'v2':
        raw = generate(SYSTEM_PROMPT_V2, build_prompt_v2(findings))
    else:
        raw = generate(SYSTEM_PROMPT, build_prompt(findings))
    try:
        return _extract_json(raw)
    except ValueError:
        return {'narrative': raw, 'claims': [], 'parse_error': True}


def slot_summary(findings, generate):
    """Template body + one VLM impression sentence. Numbers, sides and slices come only from the template."""
    body, claims = _template_body(findings)
    raw = generate(SLOT_SYSTEM_PROMPT, build_prompt_v2(findings))
    try:
        impression = _extract_json(raw)['kesan']
        if not isinstance(impression, str) or not impression.strip():
            raise ValueError('empty impression')
    except (ValueError, KeyError, TypeError):
        return {'narrative': body, 'claims': claims, 'impression': None, 'parse_error': True}
    narrative = body + ' Kesan: ' + impression.strip()
    if claims:
        narrative += ' ' + DISCLAIMER
    return {'narrative': narrative, 'claims': claims, 'impression': impression.strip()}


def template_impression(findings):
    """Deterministic impression with everything the Step 4a VLM impression ever said correctly: class, single vs
    multiple, lesion count and laterality. Used to test whether the VLM sentence adds information."""
    ls = findings['lesions']
    if not ls:
        return 'Tidak tampak lesi pada segmentasi.'
    parts = []
    for cls in ('iskemik', 'hemoragik'):
        own = [l for l in ls if l['class'] == cls]
        if not own:
            continue
        sides = {l['side'] for l in own}
        if {'kiri', 'kanan'} <= sides:
            where = 'bilateral'
        else:
            where = 'sisi ' + ' dan '.join(sorted(sides))
        if len(own) == 1:
            parts.append(f'lesi {cls} tunggal {where}')
        else:
            parts.append(f'lesi {cls} multipel {where} ({len(own)} lesi)')
    return ('; '.join(parts) + '.').capitalize()


def deterministic_summary(findings):
    """Template body + template_impression. No model, same layout as slot_summary."""
    body, claims = _template_body(findings)
    if not claims:
        return {'narrative': body, 'claims': []}
    return {'narrative': body + ' Kesan: ' + template_impression(findings) + ' ' + DISCLAIMER, 'claims': claims,
            'impression': template_impression(findings)}
