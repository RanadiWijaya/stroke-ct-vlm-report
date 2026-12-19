# Likely questions and honest answers

All numbers are from `step7_detector_finetune_executed.ipynb`, `step8_medgemma_grounding_executed.ipynb` and `LOG.md`.

**1. Is the detector learning pathology or the dataset?**
We cannot fully separate them. Class and data source are confounded: every ischemic case comes from CPAISD and every hemorrhage case from MBH-Seg/BHSD (different hospitals, scanners, slice thickness: CPA median 1.7 mm, MBH about 5 mm). The detector could partly use source cues. What argues for real localization is the box overlap (mean IoU of true positives 0.74, oracle Acc@0.5 15/30), which a source cue alone cannot give. A clean answer would need a dataset with both classes from the same scanners.

**2. Why is ischemic AP50 so low (0.20) compared with hemorrhage (0.75)?**
Hyperacute ischemia on non-contrast CT is a subtle hypodensity, often barely visible even to radiologists, while blood is bright. Large infarcts are also split into several boxes or missed, and in 2 of the 4 saved failure overlays the box is on the opposite hemisphere. CPAISD masks include penumbra, which is not always visible on non-contrast CT, so the ground truth is partly invisible on the image.

**3. How accurate are the volumes in the app?**
Rough. They are estimated from boxes (an ellipse inscribed in each box, summed over slices), not segmented. Example: hemorrhage case 39.4 ml versus GT 33.0 ml; large ischemic case 509 ml versus GT about 300 ml. They are for orientation only.

**4. Is your test set really unseen?**
The 30 test cases and all other scans of the same patients were removed before training; split by patient, not by slice; best epoch and thresholds chosen on validation only. But the same 30 cases were already used read-only in Step 6 (zero-shot VLM study) and Step 8, so across the whole project they are a reused test set. Nothing was tuned on them; with 30 cases the CIs are wide (Acc@0.5 15/30, Wilson 0.33 to 0.67).

**5. Are the Step 5 hallucination labels independent?**
No. The report labels were drafted with LLM help and are not an independent expert reference, so Step 5 rates are provisional. The detector metrics (Step 7) do not depend on them: they use the dataset masks.

**6. Does the G7 PASS mean the report is correct?**
No. G7 checks that every claim in the report is supported by the findings. The template report is consistent with the findings by construction, so PASS is expected. G7 cannot tell whether the detector itself is right.

**7. Why not use a VLM for grounding?**
We tried. Qwen2.5-VL-3B zero-shot: Acc@0.5 0/30, near whole-brain boxes. MedGemma 1.5 4B zero-shot: 2/30, and a box on 5/5 scans with no lesion. Neither beat a no-vision side prior (exact McNemar p = 0.50 for MedGemma). The fine-tuned detector is clearly better (15/30, McNemar p = 0.0001 vs Qwen, 0.0023 vs MedGemma).

**8. Why did post-processing not help?**
Per-class thresholds tuned on validation raised recall (0.47 to 0.54) but lowered precision (0.42 to 0.31) and pooled F1. We report the pure model as the main result and kept the frozen, recall-oriented config in the app; this is stated in the README.

**9. What about false positives on healthy scans?**
On the 5 absent-target probes, 2/5 had any box with the pure model and 1/5 after post-processing (0.012 and 0.006 FP per slice). Five cases is far too few to claim specificity.

**10. Are hemorrhage boxes on CPA cases really false positives?**
Not necessarily. Labels are partial: CPA masks only annotate ischemia and MBH masks only hemorrhage, so a hemorrhage box on a CPA case counts as FP although nobody checked for blood. Precision may be underestimated.

**11. What is your own contribution versus existing tools?**
Ours: problem framing, GT boxes derived from masks, the leakage-free evaluation protocol, the G7 verified report, the VLM baseline studies and the app. Not ours: YOLO26s and its training code (Ultralytics, AGPL-3.0), the VLMs, the datasets. See the Originality statement in the README.

**12. Can we try it online or get the weights?**
No. The weights are not published (AGPL derived work, trained on data that may not be redistributed) and no CT data goes online. The repository explains how to train them from the public datasets.

**13. Could this be used clinically?**
No. Research prototype, 30 retrospective test cases, no external or prospective validation, not a medical device.
