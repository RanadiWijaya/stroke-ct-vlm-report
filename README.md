# stroke-ct-vlm-report

Stroke lesion detection on non-contrast head CT with a verified report. A fine-tuned object detector (Ultralytics YOLO26s) draws boxes with class (ischemic or hemorrhage) and confidence on every axial slice; the boxes become structured findings; a deterministic template turns the findings into a short Indonesian report; and a rule-based checker (G7) verifies that every claim in the report is supported by the findings. A zero-shot vision-language model (Qwen2.5-VL-3B) was evaluated as a grounding baseline and is reported as a negative result.

> **Medical disclaimer.** This is a research prototype for a computer vision course project. It is not a medical device and not a clinical tool. It has been evaluated on 30 retrospective test cases only. Never use its boxes, volumes or reports for diagnosis or treatment decisions.

## Results (held-out test: 30 Step 6 cases, all slices)

Detector: YOLO26s fine-tuned on 7,011 slices of 317 training and validation cases (270 train, 47 validation, split by patient) (best epoch 37 of 52, chosen on validation). 95% CIs by bootstrap over cases (mAP, recall, FP per slice) or Wilson (Acc@k).

| Metric (30 test cases, 2,005 slices, 573 GT boxes) | Pure model (confidence 0.25) | After post-processing (thresholds tuned on validation: ischemic 0.10, hemorrhage 0.40) |
|---|---|---|
| mAP50 (threshold-free) | **0.474** (0.389 to 0.584) | (use the pure value) |
| mAP50-95 | 0.242 (0.195 to 0.297) | |
| AP50 hemorrhage / ischemic | 0.751 / 0.198 | |
| Recall at IoU 0.5 | 0.471 (0.324 to 0.604) | 0.543 (0.412 to 0.658) |
| Precision at IoU 0.5 | 0.419 | 0.305 |
| False positives per slice | 0.187 (0.133 to 0.245) | 0.354 (0.270 to 0.434) |
| Mean IoU of true positives | 0.743 | 0.731 |
| Lesion cases with at least one lesion found | 23/30 | 26/30 |
| Oracle slice Acc@0.5 (top-1 box vs the Step 6 referred box) | **15/30** (0.33 to 0.67), mean IoU 0.445 | 14/30, mean IoU 0.413 |
| Empty probe cases with any box (5 Step 6 absent probes) | 2/5 (0.012 FP per slice) | 1/5 (0.006 FP per slice) |

Against the Step 6 baselines on the same cases: Acc@0.5 15/30 versus 0/30 for Qwen2.5-VL-3B zero-shot and 0/30 for the side prior (exact McNemar p = 0.0001 for both; 15 discordant cases, all in favour of the detector). On the 35 Step 6 oracle slices with hemorrhage boxes only, AP50 0.913 (0.841 to 1.0) versus 0.154 for the hyperdensity threshold detector. Per class, hemorrhage is found well (oracle Acc@0.5 10/13) and ischemia poorly (5/17, AP50 0.20): early ischemic change on non-contrast CT is subtle, and large ischemic regions are often missed or split into several boxes.

The validation-tuned post-processing raised recall but lowered precision on both validation (pooled F1 0.475 to 0.447) and test, so the pure 0.25 operating point is the better-balanced one; the app uses the frozen, recall-oriented configuration (`outputs/step7/detector_config.json`).

Baselines on the same 30 test cases (Step 6 and Step 8): Qwen2.5-VL-3B zero-shot grounding Acc@0.5 0/30 (mean IoU 0.14), MedGemma 1.5 4B zero-shot 2/30 (mean IoU 0.13; box on 5/5 absent-target probes; exact McNemar vs YOLO26s p = 0.0023), side prior 0/30 (mean IoU 0.13), hyperdensity threshold detector AP50 0.154 on the 35 oracle slices (hemorrhage only). Full numbers, CIs and success and failure cases: `step7_detector_finetune_executed.ipynb` and `LOG.md`.

## Repository layout

| Path | What it is |
|---|---|
| `step7_detector_finetune.ipynb` | Detector: data, patient-level split, 2.5D slices, YOLO26s fine-tuning, evaluation, post-processing, test (9 sections) |
| `step8_medgemma_grounding.ipynb` | Second zero-shot grounding baseline (MedGemma 1.5 4B) on the Step 6 queries |
| `step7_app.ipynb` | Interactive app (Gradio inside the notebook): upload NIfTI or PNG/JPG, choose a slice, boxes with class and confidence, findings, report, G7 verdict; tests cell |
| `stroke_vlm/detector_app.py` | App logic: input checks, detection, lesion linking, findings, report, G7 check, drawing |
| `stroke_vlm/findings.py`, `summarize.py`, `hallucination.py` | Findings from masks, template report, G7 checker |
| `stroke_vlm/tests/` | pytest suite (checker and app error paths) |
| `step2` to `step6` notebooks | Earlier steps: G7 checker, VLM report backend, prompt study, real-mask pipeline, labeling sheets, zero-shot grounding baseline |
| `tools/copy_ct_images.py` | Copies and verifies CT volumes from Google Drive |
| `LOG.md` | Every step with configuration and results |
| `docs/DEMO_SCRIPT.md`, `docs/QA.md` | Demo click path and prepared questions with answers |

## Setup

1. Python 3.12, 64-bit. Install PyTorch with CUDA 12.8 or newer first (needed for Blackwell GPUs such as the RTX 50 series):
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   ```
2. Install the rest:
   ```powershell
   pip install -r requirements.txt
   ```
3. Check the tests (no GPU, weights or data needed):
   ```powershell
   python -m pytest -q stroke_vlm/tests
   ```

## Quick start from a clean clone

```powershell
git clone https://github.com/RanadiWijaya/stroke-ct-vlm-report.git
cd stroke-ct-vlm-report
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m pytest -q stroke_vlm/tests
jupyter notebook step7_app.ipynb
```

Run Jupyter from the repository root (the app reads `outputs/step7/detector_config.json` relative to it). Without weights the app still starts and shows "Detector not available" with the reason instead of crashing.

## Getting the detector weights

The fine-tuned weights are **not** in this repository and are not published: they are an AGPL-3.0 derived work of Ultralytics YOLO26s, trained on patient-derived data whose terms do not allow redistribution. Two ways to get them:

1. **Train them** (reproducible): obtain the data (below) and run `step7_detector_finetune.ipynb` (about 1 to 2 hours on an RTX 5060 Ti). It writes `outputs/step7/runs/yolo26s_stroke_ct/weights/best.pt` and `outputs/step7/detector_config.json`.
2. **Copy them** from the team's private storage (course demo only): put `best.pt` at `outputs/step7/runs/yolo26s_stroke_ct/weights/best.pt` and `detector_config.json` at `outputs/step7/detector_config.json`. The weights path inside the config is relative to the repository root, so any clone location works (checked on a fresh clone in another folder, 2026-12-19).

The COCO-pretrained starting weights (`yolo26s.pt`) are downloaded by Ultralytics on first use.

## How to obtain the data

No image, mask or weight file is in this repository. The project uses `Dataset501_StrokeCT`, a merge in nnU-Net raw format of the public datasets listed under Licence and attribution: download CPAISD from Zenodo and request MBH-Seg/BHSD access from its maintainers, then write one label map per case (0 background, 1 ischemic, 2 hemorrhage) as `<case>_0000.nii.gz` (CT) and `<case>.nii.gz` (mask). The team's merged copy is kept on private Google Drive; `tools/copy_ct_images.py` copies and verifies files from it.

## Data layout

Put the data next to the repository folder:

```
C:\Ranadi\
  data\
    case_summary.csv              # 352 cases of Dataset501_StrokeCT (case, source, shape, spacing, volumes)
    images_all\<case>_0000.nii.gz # all 352 CT volumes from Dataset501_StrokeCT/imagesTr
    labels_all\<case>.nii.gz      # all 352 masks from Dataset501_StrokeCT/labelsTr (0 background, 1 ischemic, 2 hemorrhage)
    images\, masks\               # the 50 Step 4b/6 cases (used by Steps 4b to 6)
  stroke-ct-vlm-report\           # this repository
```

Outputs go to `stroke-ct-vlm-report/outputs/` (git-ignored, patient-derived).

## How to reproduce

1. Train and evaluate the detector (about 1 to 2 hours on an RTX 5060 Ti):
   ```powershell
   python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 step7_detector_finetune.ipynb --output step7_detector_finetune_executed.ipynb
   ```
   This writes the YOLO dataset, the run and `best.pt` under `outputs/step7/runs/`, the frozen post-processing in `outputs/step7/detector_config.json`, detection tables, `step7_metrics.json` and overlays. If `best.pt` already exists it is reused; delete `outputs/step7/runs/` to retrain.
2. Open `step7_app.ipynb` in Jupyter and run all cells. The app appears inline; upload a `.nii.gz` CT or a brain-window PNG.

No-leakage rules used throughout: the 30 Step 6 test cases, the 5 absent-target probes and all other scans of the same patients are excluded from training and validation; the split is by patient, never by slice; the best epoch and the post-processing thresholds are chosen on validation cases only; `SEED = 42`.

## Originality statement

Our own work: the problem framing (detection with class and confidence on non-contrast CT, followed by a report that is checked against the detections); the derivation of detection ground-truth boxes from segmentation masks (connected components per slice, 3D boxes, oracle slice and referred box); the evaluation protocol (patient-level split with the Step 6 test cases and their patients held out before training, validation-only model and threshold selection, bootstrap and Wilson CIs, exact McNemar against baselines, absent-target probes); the G7 verified report (findings schema, deterministic template, rule-based claim checker); the zero-shot VLM baseline studies (Qwen2.5-VL, MedGemma); and the interactive app. Not ours: the YOLO26s architecture, training code and COCO weights (Ultralytics), the VLMs, the datasets and their masks, the MedGemma prompt format, and the formulas cited in code comments (COCO AP, ABC/2). Code or text adapted from an external source carries an `# Origin:` comment.

## Known limitations

- Partial labels: CPA masks annotate only ischemia, MBH and MBHV masks only hemorrhage. A hemorrhage box on a CPA case is counted as a false positive although nobody checked that case for blood, and a report saying nothing about blood is not evidence that there is none.
- 30 test cases give wide confidence intervals.
- App volumes are estimated from boxes (an ellipse inscribed in each box, summed over slices), not segmented.
- PNG/JPG input has no Hounsfield units and no neighbouring slices, so it is out of the training distribution.
- The G7 checker verifies the report against the findings. It cannot tell whether the detector is right.
- Class and data source are confounded: every ischemic case comes from CPAISD and every hemorrhage case from MBH-Seg/BHSD, so the detector may partly use scanner or source cues instead of pathology.
- Ischemic detection is weak (test AP50 0.20, oracle Acc@0.5 5/17); in 2 of the 4 saved failure overlays the box is on the opposite hemisphere.
- The 30 test cases were already used, read-only, by the Step 6 zero-shot study. Nothing was tuned on them, but they are not a fresh test set for the project as a whole.
- The Step 5 report labels were drafted with LLM help and are not an independent expert reference.
- Research prototype, not a clinical tool: no external, prospective or reader-study validation.

## Licence and attribution

The code written for this project has no licence file yet; until one is added, all rights are reserved by the author. Because the app imports Ultralytics (AGPL-3.0), any distribution of the app, or offering it as a network service, must comply with AGPL-3.0.

Third-party models:

| Component | Source | Licence |
|---|---|---|
| Ultralytics YOLO26s (code and COCO-pretrained weights), used for the detector | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics), version 8.4.248 | **AGPL-3.0** (an Ultralytics Enterprise licence is needed for closed-source or commercial use). Fine-tuned weights are derived works and are not distributed here |
| Qwen2.5-VL-3B-Instruct, zero-shot baseline in Steps 3 to 6 | [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), Alibaba Cloud | Qwen Research License Agreement (`qwen-research`, non-commercial research use); not redistributed |
| MedGemma 1.5 4B (`google/medgemma-1.5-4b-it`), zero-shot baseline in Step 8 | [Google Health AI Developer Foundations](https://developers.google.com/health-ai-developer-foundations/medgemma); prompt and box format from the [Google-Health/medgemma](https://github.com/Google-Health/medgemma) localization notebook | Weights: Health AI Developer Foundations terms (gated, accepted per account); repository code: Apache-2.0. Not redistributed |
| nnU-Net dataset format | Isensee et al., nnU-Net, *Nature Methods* 18:203-211, 2021 | Apache-2.0 (format only, no nnU-Net code or model is used) |

Datasets (merged by the author into the nnU-Net dataset `Dataset501_StrokeCT`, 352 cases; not redistributed):

| Source | Content | Reference and terms |
|---|---|---|
| CPAISD (case prefix `CPA`) | Non-contrast CT of hyperacute ischemic stroke, core and penumbra masks (used as ischemic, label 1) | Core-Penumbra Acute Ischemic Stroke Dataset, arXiv:2404.02518 (2024), Scientific Data (2025), doi:10.1038/s41597-025-05000-0; data on [Zenodo record 10892316](https://zenodo.org/records/10892316), licence **CC BY 4.0** (checked on the Zenodo record, 2026-12-19); attribution required |
| MBH-Seg / BHSD (case prefixes `MBH`, `MBHV`) | Non-contrast CT with multi-class intracranial hemorrhage masks (merged to hemorrhage, label 2) | Licence: **to verify** (no open licence found; copyright, access on application). Wu et al., BHSD: a 3D multi-class brain hemorrhage segmentation dataset, MLMI 2023, arXiv:2308.11298; [mbhseg/mbhseg24 on Hugging Face](https://huggingface.co/datasets/mbhseg/mbhseg24). The maintainers state the data is protected by copyright and access is by application; follow their terms. `MBHV` is taken to be the validation release of the same challenge (to be confirmed) |

Brain-window display, slice conventions and the G7 rules follow the earlier steps documented in `LOG.md` and `REPORT_DRAFT.md`.
