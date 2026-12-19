# Demo script (2 to 3 minutes)

Research prototype, not a clinical tool. No CT data is in this repository; the sample inputs below are local copies kept outside the repository and must never be uploaded or shared online.

## Before the demo (5 minutes earlier)

1. Prepared sample inputs on the lab PC, outside the repository, in `C:\Ranadi\demo_inputs\`:
   - `1_hemorrhage_MBHV_0a040036.nii.gz`: held-out test case, right-sided hemorrhage (GT 33.0 ml). Expected: 1 hemorrhage lesion, right, box volume about 39 ml, G7 PASS.
   - `2_ischemic_CPA_39068f9b1cae.nii.gz`: held-out test case, large right ischemic lesion (GT about 300 ml). Expected: several ischemic boxes, the largest on the right, box volume overestimated and fragmented (this is the honest failure mode).
   - `3_no_lesion_MBHV_0219ef88.nii.gz`: absent-target probe, a scan with no annotated lesion (held out from training). Expected: "No lesion detected above the validated thresholds", G7 PASS.
   - `4_wrong_type.txt`: for the error handling demo.
2. Weights in place: `outputs/step7/detector_config.json` and `outputs/step7/runs/yolo26s_stroke_ct/weights/best.pt`.
3. From the repository root: `jupyter notebook step7_app.ipynb`, then Kernel, Restart and Run All. Wait for "Detector loaded. Thresholds ..." and the inline app.

## Script

**0:00 to 0:20. Problem.** "Non-contrast head CT is the first scan in suspected stroke. We built a detector that draws boxes with class (ischemic or hemorrhage) and confidence on every slice, turns them into structured findings and a short report, and a rule-based checker (G7) verifies that the report says only what the findings say."

**0:20 to 1:10. Hemorrhage case.**
1. Click the upload box, choose `1_hemorrhage_MBHV_0a040036.nii.gz`.
2. Click **Run detector** (about 1 to 5 seconds on the GPU).
3. Point at the status line ("8 boxes on 8 slices, 1 lesions after linking"), the image (red box with confidence), the detection table and the structured findings (side right, slice range, box-based volume).
4. Drag the **Slice** slider a few slices up and down to show the box following the bleed.
5. Point at the Indonesian report and **G7 verdict: PASS**. Say: "G7 checks the report against the findings, not against the truth."

**1:10 to 1:50. Ischemic case (honest limitation).**
1. Upload `2_ischemic_CPA_39068f9b1cae.nii.gz`, click **Run detector**.
2. Show that the large infarct is found but split into several boxes and the box volume (about 509 ml) overestimates the GT (about 300 ml). Say: "Ischemia is the weak class: test AP50 0.20 versus 0.75 for hemorrhage."

**1:50 to 2:20. No lesion and error handling.**
1. Upload `3_no_lesion_MBHV_0219ef88.nii.gz`, Run: "No lesion detected above the validated thresholds."
2. Upload `4_wrong_type.txt`, Run: "Input error. Unsupported file type".
3. Click **Run detector** with no file: "Input error. No file uploaded."

**2:20 to 2:50. Results and close.** "On 30 held-out test cases: mAP50 0.47, oracle-slice Acc@0.5 15/30, against 0/30 for Qwen2.5-VL zero-shot and 2/30 for MedGemma zero-shot. It is a research prototype, not a medical device."

## If something goes wrong

- "Detector not available": weights or config missing, see README, Getting the detector weights.
- Slow first run: CUDA warm-up; run the hemorrhage case once before the audience arrives.
- No GPU: the detector runs on CPU, more slowly (not timed).
