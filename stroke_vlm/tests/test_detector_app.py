"""Error paths and the findings/report path of detector_app (no GPU, no weights, no patient data needed)."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import detector_app  # noqa: E402
from detector_app import InputError  # noqa: E402

CONFIG = {'score_thresholds': {'ischemic': 0.3, 'hemorrhage': 0.3}, 'slice_consistency': False, 'imgsz': 512}


class _Array:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _Boxes:
    def __init__(self, rows):
        self.xyxy = _Array([row[:4] for row in rows] or np.zeros((0, 4)))
        self.conf = _Array([row[4] for row in rows])
        self.cls = _Array([row[5] for row in rows])


class _Result:
    def __init__(self, rows):
        self.boxes = _Boxes(rows)


class StubDetector:
    """Returns the given boxes (x0, y0, x1, y1, score, class) on every slice."""

    def __init__(self, rows):
        self.rows = rows

    def predict(self, images, **kwargs):
        return [_Result(self.rows) for _ in images]


def _write_ct_nifti(path, values=None, shape=(256, 256, 6)):
    import nibabel as nib
    if values is None:
        values = np.full(shape, -1000.0, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')
        head = ((grid_x - shape[0] / 2) / (shape[0] * 0.4)) ** 2 + ((grid_y - shape[1] / 2) / (shape[1] * 0.45)) ** 2
        values[head <= 1.0] = 1000.0
        values[head <= 0.85] = 32.0
    nib.save(nib.Nifti1Image(values, np.diag([0.5, 0.5, 5.0, 1.0])), str(path))
    return str(path)


def _write_png(path, array):
    from PIL import Image
    Image.fromarray(array.astype(np.uint8)).save(str(path))
    return str(path)


def test_no_file():
    with pytest.raises(InputError, match='No file uploaded'):
        detector_app.load_input(None)


def test_missing_file(tmp_path):
    with pytest.raises(InputError, match='not found'):
        detector_app.load_input(str(tmp_path / 'absent.nii.gz'))


def test_empty_file(tmp_path):
    empty = tmp_path / 'empty.nii.gz'
    empty.write_bytes(b'')
    with pytest.raises(InputError, match='empty'):
        detector_app.load_input(str(empty))


def test_wrong_file_type(tmp_path):
    text_file = tmp_path / 'notes.txt'
    text_file.write_text('hello')
    with pytest.raises(InputError, match='Unsupported file type'):
        detector_app.load_input(str(text_file))


def test_corrupt_nifti(tmp_path):
    corrupt = tmp_path / 'corrupt.nii.gz'
    corrupt.write_bytes(os.urandom(2048))
    with pytest.raises(InputError, match='Could not read the NIfTI'):
        detector_app.load_input(str(corrupt))


def test_wrong_dimensions_nifti(tmp_path):
    path = _write_ct_nifti(tmp_path / 'flat.nii.gz', values=np.zeros((256, 256), dtype=np.float32))
    with pytest.raises(InputError, match='Expected a 3D CT volume'):
        detector_app.load_input(path)


def test_too_small_nifti(tmp_path):
    path = _write_ct_nifti(tmp_path / 'small.nii.gz', shape=(64, 64, 4))
    with pytest.raises(InputError, match='In-plane size'):
        detector_app.load_input(path)


def test_non_ct_nifti(tmp_path):
    path = _write_ct_nifti(tmp_path / 'mri.nii.gz', values=np.random.default_rng(42).random((256, 256, 6)).astype(np.float32))
    with pytest.raises(InputError, match='Hounsfield'):
        detector_app.load_input(path)


def test_corrupt_png(tmp_path):
    corrupt = tmp_path / 'corrupt.png'
    corrupt.write_bytes(b'\x89PNG' + os.urandom(500))
    with pytest.raises(InputError, match='Could not read the image'):
        detector_app.load_input(str(corrupt))


def test_colour_png(tmp_path):
    colour = np.zeros((256, 256, 3))
    colour[..., 0] = 200
    colour[:, :, 2] = np.linspace(0, 255, 256)
    with pytest.raises(InputError, match='colour'):
        detector_app.load_input(_write_png(tmp_path / 'colour.png', colour))


def test_uniform_png(tmp_path):
    with pytest.raises(InputError, match='uniform'):
        detector_app.load_input(_write_png(tmp_path / 'grey.png', np.full((256, 256), 128)))


def test_missing_weights(tmp_path):
    with pytest.raises(InputError, match='Detector configuration not found'):
        detector_app.load_detector(str(tmp_path / 'detector_config.json'))
    config_path = tmp_path / 'outputs' / 'step7' / 'detector_config.json'
    config_path.parent.mkdir(parents=True)
    config_path.write_text(json.dumps({**CONFIG, 'weights': 'outputs/step7/runs/none/weights/best.pt'}))
    with pytest.raises(InputError, match='weights not found'):
        detector_app.load_detector(str(config_path))


def test_no_detection_message(tmp_path):
    result = detector_app.analyse(StubDetector([]), CONFIG, _write_ct_nifti(tmp_path / 'ct.nii.gz'))
    assert result['message'].startswith('No lesion detected')
    assert result['findings']['lesions'] == []
    assert not result['verdict']['hallucinated']  # template says no lesion + the NCCT caveat


def test_detection_findings_report_pass_g7(tmp_path):
    # One hemorrhage box on the image left (patient right), present on all 6 slices, plus a low-score box that is dropped
    detector = StubDetector([(60, 100, 100, 140, 0.9, 1), (150, 100, 170, 120, 0.1, 0)])
    result = detector_app.analyse(detector, CONFIG, _write_ct_nifti(tmp_path / 'ct.nii.gz'))
    lesions = result['findings']['lesions']
    assert len(lesions) == 1 and lesions[0]['class'] == 'hemoragik' and lesions[0]['side'] == 'kanan'
    assert lesions[0]['slice_range'] == [0, 5]
    assert not result['verdict']['hallucinated'], result['verdict']['errors']
    image = detector_app.draw_slice(result['loaded'], result['detections'], result['default_slice'])
    assert image.shape == (256, 256, 3)


def test_png_slice_path(tmp_path):
    slice_array = np.zeros((256, 256))
    slice_array[40:220, 50:210] = 120
    result = detector_app.analyse(StubDetector([(150, 100, 180, 130, 0.8, 0)]), CONFIG, _write_png(tmp_path / 'slice.png', slice_array))
    assert result['loaded']['kind'] == 'image'
    assert result['findings']['lesions'][0]['side'] == 'kiri'
    assert not result['verdict']['hallucinated'], result['verdict']['errors']
