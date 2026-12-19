"""Logic behind the Step 7 app: input checks, YOLO detection on CT slices, lesion linking, findings, report, G7 check.

Research prototype, not a clinical tool. Every public function raises InputError with a message a user can act on;
the notebook UI shows that message instead of a traceback.

The preprocessing here must stay identical to step7_detector_finetune.ipynb (RAS+ reorientation, display as
slice.T[::-1, ::-1], brain window 0 to 80 HU, channels z-1, z, z+1).
"""
import gzip
import io
import json
import os

import numpy as np
from scipy import ndimage

from hallucination import check
from summarize import deterministic_summary

CLASS_NAMES = ['iskemik', 'hemoragik']        # report language (G7 checker vocabulary)
CLASS_LABELS_EN = ['ischemic', 'hemorrhage']  # UI language
NIFTI_SUFFIXES = ('.nii', '.nii.gz')
IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg')
DISCLAIMER_EN = ('Research prototype for a computer vision course project. Not a medical device and not a clinical tool. '
                 'Boxes, volumes and reports can be wrong; never use them for diagnosis or treatment decisions.')


class InputError(Exception):
    """A problem with the user's input or setup, with a message meant for the user."""


# ------------------------------------------------------------------------------------------------ detector
def load_detector(config_path):
    if not os.path.exists(config_path):
        raise InputError(f'Detector configuration not found: {config_path}. Run step7_detector_finetune.ipynb first '
                         '(it writes the weights and detector_config.json).')
    with open(config_path) as config_file:
        config = json.load(config_file)
    weights_path = config['weights'] if os.path.isabs(config['weights']) else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(config_path))), '..', config['weights'])
    weights_path = os.path.normpath(weights_path)
    if not os.path.exists(weights_path):
        raise InputError(f'Detector weights not found: {weights_path}. Weights are not in the repository (AGPL, patient-derived); '
                         'train them with step7_detector_finetune.ipynb or copy best.pt to that path.')
    from ultralytics import YOLO
    return YOLO(weights_path), config


# ------------------------------------------------------------------------------------------------ input
def _file_name(path):
    return os.path.basename(str(path)).lower()


def load_input(path, pixel_spacing_mm=0.45, slice_thickness_mm=5.0):
    """Return {'kind', 'ct_display' (float HU, or None for 2D), 'windowed' (slices, rows, cols) uint8, 'spacing_mm'}."""
    if path is None or str(path).strip() == '':
        raise InputError('No file uploaded. Upload a NIfTI CT volume (.nii or .nii.gz) or a PNG/JPG brain-window slice.')
    if not os.path.exists(path):
        raise InputError(f'File not found: {path}')
    name = _file_name(path)
    if os.path.getsize(path) == 0:
        raise InputError('The file is empty (0 bytes).')
    if name.endswith(NIFTI_SUFFIXES):
        return _load_nifti(path)
    if name.endswith(IMAGE_SUFFIXES):
        return _load_image(path, pixel_spacing_mm, slice_thickness_mm)
    raise InputError(f'Unsupported file type "{os.path.splitext(name)[1] or name}". Use .nii, .nii.gz, .png, .jpg or .jpeg.')


def _load_nifti(path):
    import nibabel as nib
    from nibabel import orientations
    try:
        if _file_name(path).endswith('.gz'):
            with gzip.open(path, 'rb') as gzip_file:
                gzip_file.read(352)
        image = nib.load(path)
        data = np.asanyarray(image.dataobj, dtype=np.float32)
    except Exception as error:
        raise InputError(f'Could not read the NIfTI file (corrupt or not NIfTI): {type(error).__name__}: {error}')
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise InputError(f'Expected a 3D CT volume, got {data.ndim} dimensions with shape {data.shape}.')
    if min(data.shape[:2]) < 128 or max(data.shape[:2]) > 2048:
        raise InputError(f'In-plane size {data.shape[:2]} is outside 128 to 2048 pixels; this does not look like an axial head CT.')
    if not np.isfinite(data).all():
        raise InputError('The volume contains NaN or infinite values.')
    p01, p99 = np.percentile(data, [1, 99])
    if not (p01 < -500 and p99 > 300):
        raise InputError(f'The volume does not look like a CT in Hounsfield units (1st percentile {p01:.0f}, 99th {p99:.0f}; '
                         'expected air near -1000 and bone above 300). MRI or normalised images are not supported.')
    to_ras = orientations.ornt_transform(orientations.io_orientation(image.affine), orientations.axcodes2ornt(('R', 'A', 'S')))
    ras_image = nib.Nifti1Image(data, image.affine).as_reoriented(to_ras)
    ct_ras = np.asanyarray(ras_image.dataobj, dtype=np.float32)
    ct_display = np.ascontiguousarray(np.transpose(ct_ras, (2, 1, 0))[:, ::-1, ::-1])
    windowed = (np.clip(ct_display / 80.0, 0.0, 1.0) * 255.0).astype(np.uint8)
    spacing = tuple(float(value) for value in ras_image.header.get_zooms()[:3])
    return {'kind': 'nifti', 'ct_display': ct_display, 'windowed': windowed, 'spacing_mm': spacing}


def _load_image(path, pixel_spacing_mm, slice_thickness_mm):
    from PIL import Image, UnidentifiedImageError
    try:
        with open(path, 'rb') as image_file:
            image = Image.open(io.BytesIO(image_file.read()))
            image.load()
    except (UnidentifiedImageError, OSError) as error:
        raise InputError(f'Could not read the image (corrupt or not an image): {error}')
    array = np.asarray(image.convert('RGB'), dtype=np.float32)
    if min(array.shape[:2]) < 64 or max(array.shape[:2]) > 4096:
        raise InputError(f'Image size {array.shape[1]}x{array.shape[0]} is outside 64 to 4096 pixels.')
    if np.abs(array - array.mean(axis=2, keepdims=True)).mean() > 8:
        raise InputError('The image is in colour. Expected a grayscale brain-window CT slice (for example a Step 6 PNG).')
    gray = array.mean(axis=2)
    if gray.std() < 5:
        raise InputError('The image is (almost) uniform; there is nothing to analyse.')
    dark_fraction, bright_fraction = (gray < 10).mean(), (gray > 245).mean()
    if dark_fraction < 0.05:
        raise InputError('The image has almost no black background; it does not look like an axial CT slice in a brain window.')
    if not (pixel_spacing_mm and slice_thickness_mm and 0.05 <= pixel_spacing_mm <= 5 and 0.5 <= slice_thickness_mm <= 20):
        raise InputError('Pixel spacing must be 0.05 to 5 mm and slice thickness 0.5 to 20 mm.')
    windowed = gray.astype(np.uint8)[None]
    return {'kind': 'image', 'ct_display': None, 'windowed': windowed, 'spacing_mm': (pixel_spacing_mm, pixel_spacing_mm, slice_thickness_mm),
            'bright_fraction': float(bright_fraction)}


def three_channel(windowed, slice_index):
    neighbour_indices = np.clip([slice_index - 1, slice_index, slice_index + 1], 0, windowed.shape[0] - 1)
    return np.ascontiguousarray(np.transpose(windowed[neighbour_indices], (1, 2, 0)))


# ------------------------------------------------------------------------------------------------ detection
def detect(detector, config, loaded, slice_indices=None):
    """Detections on the given slices (all by default) after the frozen post-processing of Step 7."""
    windowed = loaded['windowed']
    slice_indices = list(range(windowed.shape[0])) if slice_indices is None else list(slice_indices)
    rows = []
    for start in range(0, len(slice_indices), 32):
        batch = slice_indices[start:start + 32]
        results = detector.predict([three_channel(windowed, index) for index in batch], imgsz=config.get('imgsz', 512),
                                   conf=0.001, iou=0.6, max_det=20, verbose=False)
        for slice_index, result in zip(batch, results):
            for box, score, class_index in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy()):
                rows.append({'slice_index': int(slice_index), 'class_index': int(class_index), 'score': float(score),
                             'x0': float(box[0]), 'y0': float(box[1]), 'x1': float(box[2]), 'y1': float(box[3])})
    return post_process(rows, config)


def post_process(rows, config):
    thresholds = [config['score_thresholds']['ischemic'], config['score_thresholds']['hemorrhage']]
    kept = [row for row in rows if row['score'] >= thresholds[row['class_index']]]
    if not config.get('slice_consistency'):
        return kept
    supported = []
    for row in kept:
        for other in kept:
            if other['class_index'] == row['class_index'] and abs(other['slice_index'] - row['slice_index']) == 1 and box_iou(row, other) >= 0.1:
                supported.append(row)
                break
    return supported


def box_iou(box_a, box_b):
    width = max(0.0, min(box_a['x1'], box_b['x1']) - max(box_a['x0'], box_b['x0']))
    height = max(0.0, min(box_a['y1'], box_b['y1']) - max(box_a['y0'], box_b['y0']))
    intersection = width * height
    union = (box_a['x1'] - box_a['x0']) * (box_a['y1'] - box_a['y0']) + (box_b['x1'] - box_b['x0']) * (box_b['y1'] - box_b['y0']) - intersection
    return intersection / union if union > 0 else 0.0


# ------------------------------------------------------------------------------------------------ findings
def link_lesions(detections):
    # Origin: written for this project (union-find over boxes of one class on consecutive slices).
    """Group boxes of one class on consecutive slices (IoU >= 0.1) into 3D lesions (union-find)."""
    parent = list(range(len(detections)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for first in range(len(detections)):
        for second in range(first + 1, len(detections)):
            a, b = detections[first], detections[second]
            if a['class_index'] == b['class_index'] and abs(a['slice_index'] - b['slice_index']) == 1 and box_iou(a, b) >= 0.1:
                parent[root(first)] = root(second)
    groups = {}
    for index, row in enumerate(detections):
        groups.setdefault(root(index), []).append(row)
    return list(groups.values())


def head_midline_column(windowed_slice):
    head = ndimage.binary_fill_holes(windowed_slice > 0) if windowed_slice.max() > 0 else np.ones_like(windowed_slice, dtype=bool)
    labels, count = ndimage.label(head)
    if count:
        head = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
    columns = np.where(head.any(axis=0))[0]
    return (columns.min() + columns.max() + 1) / 2 if len(columns) else windowed_slice.shape[1] / 2


def build_findings(detections, loaded):
    """Findings in the stroke_vlm format. Volumes are estimates from boxes (ellipse inscribed in each box), not masks."""
    pixel_x_mm, pixel_y_mm, thickness_mm = loaded['spacing_mm'][0], loaded['spacing_mm'][1], loaded['spacing_mm'][2]
    lesions = []
    for group in link_lesions(detections):
        class_index = group[0]['class_index']
        volume_ml = sum(np.pi / 4 * (row['x1'] - row['x0']) * pixel_x_mm * (row['y1'] - row['y0']) * pixel_y_mm for row in group) * thickness_mm / 1000
        if volume_ml < 0.05:
            continue
        centre_column = np.mean([(row['x0'] + row['x1']) / 2 for row in group])
        middle_slice = int(np.median([row['slice_index'] for row in group]))
        # Display convention: patient right is on the image left
        side = 'kanan' if centre_column < head_midline_column(loaded['windowed'][middle_slice]) else 'kiri'
        slices = [row['slice_index'] for row in group]
        abc2_ml = None
        if class_index == 1:
            length_a = max((row['x1'] - row['x0']) * pixel_x_mm for row in group)
            length_b = max((row['y1'] - row['y0']) * pixel_y_mm for row in group)
            length_c = (max(slices) - min(slices) + 1) * thickness_mm
            # Origin: ABC/2 hematoma volume formula, Kothari et al., Stroke 27:1304-1305, 1996 (formula only)
            abc2_ml = round(length_a * length_b * length_c / 2 / 1000, 2)
        lesions.append({'class': CLASS_NAMES[class_index], 'volume_ml': round(float(volume_ml), 2), 'side': side,
                        'slice_range': [int(min(slices)), int(max(slices))], 'abc2_ml': abc2_ml,
                        'max_score': round(max(row['score'] for row in group), 3), 'boxes': len(group)})
    lesions.sort(key=lambda lesion: -lesion['volume_ml'])
    detected = [name for name in CLASS_NAMES if any(lesion['class'] == name for lesion in lesions)]
    return {'spacing_mm': [round(value, 2) for value in loaded['spacing_mm']], 'lesions': lesions, 'detected_classes': detected,
            'total_volume_ml': {name: round(sum(lesion['volume_ml'] for lesion in lesions if lesion['class'] == name), 2) for name in CLASS_NAMES}}


def report_and_verdict(findings):
    report = deterministic_summary(findings)
    verdict = check(report, findings)
    return report, verdict


# ------------------------------------------------------------------------------------------------ drawing
def draw_slice(loaded, detections, slice_index):
    import cv2
    image = cv2.cvtColor(loaded['windowed'][slice_index], cv2.COLOR_GRAY2RGB)
    colours = [(80, 160, 255), (255, 60, 60)]
    for row in detections:
        if row['slice_index'] != slice_index:
            continue
        colour = colours[row['class_index']]
        cv2.rectangle(image, (int(row['x0']), int(row['y0'])), (int(row['x1']), int(row['y1'])), colour, 1)
        cv2.putText(image, f'{CLASS_LABELS_EN[row["class_index"]]} {row["score"]:.2f}', (int(row['x0']), max(10, int(row['y0']) - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)
    return image


def analyse(detector, config, path, pixel_spacing_mm=0.45, slice_thickness_mm=5.0):
    """Full pipeline for one file. Returns a dict the UI renders; raises InputError for user-facing problems."""
    loaded = load_input(path, pixel_spacing_mm, slice_thickness_mm)
    detections = detect(detector, config, loaded)
    findings = build_findings(detections, loaded)
    report, verdict = report_and_verdict(findings)
    slices_with_boxes = sorted({row['slice_index'] for row in detections})
    if slices_with_boxes:
        per_slice = np.bincount([row['slice_index'] for row in detections], minlength=loaded['windowed'].shape[0])
        default_slice = int(per_slice.argmax())
    else:
        default_slice = loaded['windowed'].shape[0] // 2
    message = 'No lesion detected above the validated thresholds.' if not detections else \
        f'{len(detections)} boxes on {len(slices_with_boxes)} slices, {len(findings["lesions"])} lesions after linking.'
    return {'loaded': loaded, 'detections': detections, 'findings': findings, 'report': report, 'verdict': verdict,
            'default_slice': default_slice, 'message': message}
