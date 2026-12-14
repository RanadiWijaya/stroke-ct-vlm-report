"""Mask (+CT) -> temuan terstruktur. Satu-satunya sumber kebenaran bagi lapisan VLM."""
import numpy as np
from scipy import ndimage

CLASSES = {1: 'iskemik', 2: 'hemoragik'}
MIN_COMPONENT_ML = 0.05  # komponen lebih kecil dibuang sebagai noise


def load_nifti(img_path, mask_path):
    import nibabel as nib  # impor malas: hanya dibutuhkan saat membaca file
    im, lb = nib.load(img_path), nib.load(mask_path)
    return np.asanyarray(im.dataobj), np.asanyarray(lb.dataobj).astype(np.uint8), tuple(float(z) for z in lb.header.get_zooms()[:3])


def _abc2(comp, spacing):
    """ABC/2 (Kothari 1996) dalam ml. A,B diameter terpanjang tegak lurus pada slice terbesar; C = tinggi * tebal slice."""
    z_area = comp.sum((0, 1))
    zi = int(z_area.argmax())
    xs, ys = np.where(comp[:, :, zi])
    a = (xs.max() - xs.min() + 1) * spacing[0]
    b = (ys.max() - ys.min() + 1) * spacing[1]
    c = (np.ptp(np.where(z_area > 0)[0]) + 1) * spacing[2]
    return float(a * b * c / 2 / 1000)  # mm^3 -> ml


def _side(centroid_x, width):
    # Konvensi radiologi pada array NIfTI RAS/LAS tidak seragam; hasil ini WAJIB dicek orientasinya (lihat README).
    mid = (width - 1) / 2
    if abs(centroid_x - mid) < 0.05 * width:
        return 'garis tengah'
    return 'kiri' if centroid_x > mid else 'kanan'


def extract_findings(mask, spacing, flip_x=False):
    vox_ml = float(np.prod(spacing)) / 1000
    out = {'spacing_mm': [round(s, 2) for s in spacing], 'lesions': [], 'detected_classes': []}
    for k, name in CLASSES.items():
        lab, n = ndimage.label(mask == k)
        comps = []
        for i in range(1, n + 1):
            comp = lab == i
            vol = comp.sum() * vox_ml
            if vol < MIN_COMPONENT_ML:
                continue
            cx, cy, cz = [float(v) for v in ndimage.center_of_mass(comp)]
            width = mask.shape[0]
            side = _side(width - 1 - cx if flip_x else cx, width)
            comps.append({'class': name, 'volume_ml': round(vol, 2), 'side': side,
                          'slice_range': [int(np.where(comp.any((0, 1)))[0].min()), int(np.where(comp.any((0, 1)))[0].max())],
                          'abc2_ml': round(_abc2(comp, spacing), 2) if k == 2 else None})
        if comps:
            out['detected_classes'].append(name)
        out['lesions'].extend(sorted(comps, key=lambda c: -c['volume_ml']))
    out['total_volume_ml'] = {n: round(sum(c['volume_ml'] for c in out['lesions'] if c['class'] == n), 2) for n in CLASSES.values()}
    return out
