"""Mask (+CT) -> temuan terstruktur. Satu-satunya sumber kebenaran bagi lapisan VLM."""
import numpy as np
from scipy import ndimage

CLASSES = {1: 'iskemik', 2: 'hemoragik'}
MIN_COMPONENT_ML = 0.05  # komponen lebih kecil dibuang sebagai noise


def load_nifti(img_path, mask_path):
    import nibabel as nib  # impor malas: hanya dibutuhkan saat membaca file
    im, lb = nib.load(img_path), nib.load(mask_path)
    return np.asanyarray(im.dataobj), np.asanyarray(lb.dataobj).astype(np.uint8), tuple(float(z) for z in lb.header.get_zooms()[:3])


def load_mask_ras(mask_path):
    """Load a label mask and reorient it to RAS+ with nibabel.orientations.

    After this, array axis 0 runs from patient left to patient RIGHT, axis 1 posterior to anterior and axis 2
    inferior to superior, whatever the orientation on disk (LPS from ITK/SimpleITK, LAS from FSL, oblique
    acquisitions snapped to the closest axes). Spacing comes from the reoriented affine, so it is in the same
    axis order as the array. Slice numbers in the findings are therefore RAS axis-2 indices counted from the
    most inferior slice, which can differ from the slice numbers a viewer shows for the original file.

    Returns {'mask': int array, 'spacing_mm': (x, y, z), 'original_axcodes': str, 'affine_ras': 4x4}.
    """
    import nibabel as nib
    from nibabel import orientations
    image = nib.load(mask_path)
    if len(image.shape) == 4 and image.shape[3] == 1:   # some exporters write (X, Y, Z, 1)
        image = image.slicer[..., 0]
    if len(image.shape) != 3:
        raise ValueError(f'{mask_path}: expected a 3D label mask, got shape {image.shape}')
    original_ornt = orientations.io_orientation(image.affine)
    to_ras = orientations.ornt_transform(original_ornt, orientations.axcodes2ornt(('R', 'A', 'S')))
    ras_image = image.as_reoriented(to_ras)
    data = np.asanyarray(ras_image.dataobj)
    # nnU-Net writes integer labels; a float mask (resampled with interpolation) is rounded, not truncated
    data = np.rint(data).astype(np.int16) if np.issubdtype(data.dtype, np.floating) else data.astype(np.int16)
    spacing = tuple(float(s) for s in np.sqrt((ras_image.affine[:3, :3] ** 2).sum(axis=0)))
    return {'mask': data, 'spacing_mm': spacing, 'original_axcodes': ''.join(orientations.aff2axcodes(image.affine)),
            'affine_ras': ras_image.affine}


def _abc2(comp, spacing):
    """ABC/2 (Kothari 1996) dalam ml. A,B diameter terpanjang tegak lurus pada slice terbesar; C = tinggi * tebal slice."""
    z_area = comp.sum((0, 1))
    zi = int(z_area.argmax())
    xs, ys = np.where(comp[:, :, zi])
    a = (xs.max() - xs.min() + 1) * spacing[0]
    b = (ys.max() - ys.min() + 1) * spacing[1]
    c = (np.ptp(np.where(z_area > 0)[0]) + 1) * spacing[2]
    return float(a * b * c / 2 / 1000)  # mm^3 -> ml


def _side(centroid_x, width, x_increases_toward='left'):
    """Patient side of a lesion from its centroid along array axis 0.

    x_increases_toward='left' : axis 0 runs toward patient left (L.. arrays such as LPS/LAS). This is the
                                convention of the synthetic Step 3/4a arrays and is kept so their numbers reproduce.
    x_increases_toward='right': axis 0 runs toward patient right (RAS+, what load_mask_ras returns).
    The midline is the array centre: a proxy. It is wrong when the head is not centred in the field of view.
    """
    mid = (width - 1) / 2
    if abs(centroid_x - mid) < 0.05 * width:
        return 'garis tengah'
    toward_high_x = 'kanan' if x_increases_toward == 'right' else 'kiri'
    toward_low_x = 'kiri' if x_increases_toward == 'right' else 'kanan'
    return toward_high_x if centroid_x > mid else toward_low_x


def extract_findings_with_qc(mask, spacing, x_increases_toward='left', min_component_ml=MIN_COMPONENT_ML,
                             connectivity=1, flip_x=False):
    """Mask -> (findings, qc).

    connectivity: 1 = faces only (6-neighbourhood, the Step 3/4a behaviour), 3 = faces, edges and corners
                  (26-neighbourhood). Real masks with thick slices need 3: one lesion drawn with a slight shift
                  between slices touches itself only diagonally and would otherwise be counted as several lesions.
    min_component_ml: components below this volume are dropped as noise and counted in qc.
    flip_x: legacy alias for x_increases_toward='right'.
    qc: number and volume of dropped components and labels other than 0/1/2. It is kept out of the findings
        so the Step 3 v1 prompt payload (which dumps the whole findings dict) stays identical.
    """
    if flip_x:
        x_increases_toward = 'right'
    vox_ml = float(np.prod(spacing)) / 1000
    structure = ndimage.generate_binary_structure(3, connectivity)
    out = {'spacing_mm': [round(s, 2) for s in spacing], 'lesions': [], 'detected_classes': []}
    qc = {'dropped_components': 0, 'dropped_volume_ml': 0.0, 'raw_components': {},
          'unexpected_labels': sorted(int(v) for v in np.unique(mask) if v not in (0, *CLASSES))}
    width = mask.shape[0]
    for k, name in CLASSES.items():
        lab, n = ndimage.label(mask == k, structure=structure)
        qc['raw_components'][name] = int(n)
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        comps = []
        for i in range(1, n + 1):
            vol = sizes[i] * vox_ml
            if vol < min_component_ml:
                qc['dropped_components'] += 1
                qc['dropped_volume_ml'] += vol
                continue
            comp = lab == i
            cx, cy, cz = [float(v) for v in ndimage.center_of_mass(comp)]
            side = _side(cx, width, x_increases_toward)
            slices = np.where(comp.any((0, 1)))[0]
            comps.append({'class': name, 'volume_ml': round(vol, 2), 'side': side,
                          'slice_range': [int(slices.min()), int(slices.max())],
                          'abc2_ml': round(_abc2(comp, spacing), 2) if k == 2 else None})
        if comps:
            out['detected_classes'].append(name)
        out['lesions'].extend(sorted(comps, key=lambda c: -c['volume_ml']))
    out['total_volume_ml'] = {n: round(sum(c['volume_ml'] for c in out['lesions'] if c['class'] == n), 2) for n in CLASSES.values()}
    qc['dropped_volume_ml'] = round(qc['dropped_volume_ml'], 3)
    return out, qc


def extract_findings(mask, spacing, flip_x=False, x_increases_toward='left', min_component_ml=MIN_COMPONENT_ML,
                     connectivity=1):
    """Findings only. Defaults reproduce Step 3/4a exactly. For a mask from load_mask_ras use
    x_increases_toward='right' and connectivity=3."""
    return extract_findings_with_qc(mask, spacing, x_increases_toward, min_component_ml, connectivity, flip_x)[0]
