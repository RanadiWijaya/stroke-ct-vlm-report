"""Lapisan penjelas: temuan terstruktur -> ringkasan. VLM hanya MENULIS ulang temuan, tidak mendeteksi."""
import json

DISCLAIMER = 'Prototipe riset, bukan alat diagnosis. Keputusan klinis tetap pada dokter.'
NEG_CAVEAT = 'Stroke iskemik dini tidak dapat disingkirkan pada CT non-kontras.'

SYSTEM_PROMPT = (
    'Kamu menulis ringkasan telaah CT kepala dalam bahasa Indonesia dari DATA TERSTRUKTUR hasil segmentasi. '
    'Aturan: (1) hanya sebut temuan, angka, dan sisi yang ada di data; (2) jangan menambah diagnosis, penyebab, '
    'atau saran terapi; (3) jika tidak ada lesi, tulis persis kalimat peringatan yang diberikan; '
    '(4) balas HANYA JSON: {"narrative": str, "claims": [{"class": str, "side": str, "volume_ml": float}]}.'
)


def build_prompt(findings):
    return json.dumps({'findings': findings, 'peringatan_wajib_bila_tanpa_lesi': NEG_CAVEAT}, ensure_ascii=False)


def template_summary(findings):
    """Baseline tanpa VLM (batas bawah halusinasi = 0). Pembanding wajib di paper J3."""
    ls = findings['lesions']
    if not ls:
        return {'narrative': 'Tidak ada lesi terdeteksi oleh model. ' + NEG_CAVEAT, 'claims': []}
    parts, claims = [], []
    for l in ls:
        s = f"{l['class']} sisi {l['side']}, volume {l['volume_ml']} ml"
        if l['abc2_ml'] is not None:
            s += f" (ABC/2 {l['abc2_ml']} ml)"
        parts.append(s)
        claims.append({'class': l['class'], 'side': l['side'], 'volume_ml': l['volume_ml']})
    return {'narrative': 'Terdeteksi: ' + '; '.join(parts) + '. ' + DISCLAIMER, 'claims': claims}


def vlm_summary(findings, generate):
    """generate(system, user_json) -> str. Backend VLM apa pun (Qwen2.5-VL, MedGemma, API) dipasang di sini."""
    raw = generate(SYSTEM_PROMPT, build_prompt(findings))
    try:
        return json.loads(raw[raw.index('{'):raw.rindex('}') + 1])
    except ValueError:
        return {'narrative': raw, 'claims': [], 'parse_error': True}
