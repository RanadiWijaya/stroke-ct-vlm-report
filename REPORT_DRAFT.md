# Grounded Report Generation for Stroke CT: A Template-plus-Rule Baseline and a Rule-Based Hallucination Gate for a Local Vision-Language Model

**Technical (Final) Report, draft v0.1 (2026-12-15)**

Author: [[AUTHOR: name, student ID, affiliation]]
Supervisor: [[SUPERVISOR]]
Course / programme: [[COURSE]]
Repository: `RanadiWijaya/stroke-ct-vlm-report` (private), commit [[COMMIT: hash of the final submitted state]]

> Status of this draft: Steps 1 to 4b are complete and their numbers are verified against `LOG.md` and the files in `outputs/`. Step 5 (human labeling) is pending. Every number that depends on Step 5 is a placeholder of the form `[[STEP5: ...]]` and must not be filled with an estimate. Template, page limit and required sections of the submission are not yet known; this draft is written in English Markdown so it can be converted to DOCX or PDF (for example with `pandoc REPORT_DRAFT.md -o report.docx`).

---

## Abstract

Large vision-language models (VLMs) are increasingly proposed for writing radiology-style reports, but on small local models the dominant failure is hallucination: statements that the image or the upstream measurement does not support. We study a narrow, safety-first setting for non-contrast head CT in stroke. A segmentation mask (ischemic lesion = 1, hemorrhage = 2) is converted into structured findings (per-lesion class, volume, side, slice range, ABC/2 for hemorrhage). A local VLM (Qwen2.5-VL-3B-Instruct, 4-bit NF4) is only allowed to rewrite these findings, never to detect, and every output passes a deterministic rule-based checker (G7) that compares the text with the findings; failing outputs fall back to a deterministic template.

On synthetic findings, a free-text JSON prompt was flagged by G7 in 28.6% of test summaries (8/28, Wilson 95% CI 15.3 to 47.1%) at 19 s per case. Restricting the VLM to a single impression sentence inside a template ("slot" prompt) reduced the flagged rate on a fresh synthetic test set to 0/28 (CI 0 to 12.1%) at 4 s per case. On 50 human ground-truth masks from a public-data nnU-Net dataset (25 ischemic, 20 hemorrhage, 5 empty), the slot output was flagged in 16/45 lesion cases (35.6%, CI 23.2 to 50.2%), all of them lesion-multiplicity errors in multi-lesion cases (single-lesion cases 0/26), and the impression broke the "no numbers, no sides" contract in 44/45 cases. As a result the gate routed every case to the template and **no VLM sentence reached a final report (0/50)**. The honest contribution is therefore a deterministic template-plus-rule impression baseline with a rule-based hallucination gate, together with evidence that a text-only 3B VLM adds no shippable information over that baseline. The true hallucination rate and the agreement of G7 with human judgement are [[STEP5: hallucination rate with CI]] and [[STEP5: G7 precision / recall / F1]], pending human labeling. No claim about segmentation quality is made: inputs are ground-truth masks.

**Keywords:** stroke CT, intracerebral hemorrhage, ischemic stroke, radiology report generation, hallucination, vision-language model, rule-based verification.

---

## 1. Introduction and motivation

### 1.1 Problem

Automatic segmentation of stroke lesions on non-contrast CT (NCCT) produces masks and volumes, but clinicians read reports, not masks. Turning a mask into a short radiology-style text is an obvious place to use a language model, and also an obvious place for harm: a model that writes "single lesion" for a patient with five hemorrhages, swaps left and right, or rounds 0.38 ml to "0 ml" produces a fluent, wrong report. In the clinical NLG literature this is called hallucination, meaning content that is not supported by the source ([[CITE: Ji et al. 2023, "Survey of Hallucination in Natural Language Generation", ACM Computing Surveys 55(12), verify]]).

### 1.2 Design principle

The VLM is **not a detector**. It receives structured findings that are computed deterministically from the mask and may only restate them. This turns the evaluation question from "is the diagnosis right?" (which needs clinical ground truth we do not have) into a measurable question: **does the text say anything the findings do not support, or leave out anything they do?** That question can be answered by rules (the G7 checker) and audited by humans (Step 5).

### 1.3 Contributions

1. A findings extractor from NIfTI label masks with orientation handling (reorientation to RAS+ from the affine), per-lesion volume, side, slice range and ABC/2.
2. G7, a rule-based hallucination and omission checker for Indonesian report text, developed in three versions with unit tests (30 tests in the final version).
3. A controlled comparison of three generation strategies (free JSON v1, free JSON v2, slot impression) with a local 4-bit VLM, with Wilson confidence intervals and a strict development / test separation.
4. A run on 50 human ground-truth masks showing that the slot strategy, which looked perfect on synthetic data, fails in a specific and systematic way on real multi-lesion masks, and that the safe system is the deterministic template.
5. A human labeling protocol (per-claim rubric, blinding, second labeler, Cohen's kappa) to measure the true hallucination rate and the precision and recall of G7 [[STEP5: results pending]].

### 1.4 Scope and non-goals

- No segmentation model is trained or evaluated in this report. No Dice, detection or volume-error claim is made.
- No clinical validity claim. The output is a research prototype; every report carries the disclaimer "Prototipe riset, bukan alat diagnosis".
- No patient data was sent to an external API; the VLM runs locally.

---

## 2. Related work

Keep this section short and only cite what you have checked.

- **Segmentation backbone.** nnU-Net is a self-configuring segmentation framework that is a strong default for 3D medical segmentation (Isensee et al., 2021, *Nature Methods* 18:203-211). The dataset used here (Dataset501_StrokeCT) is formatted for nnU-Net, but no trained checkpoint was available (Section 3.4).
- **Hemorrhage volume.** The ABC/2 formula approximates intracerebral hemorrhage volume from three orthogonal diameters (Kothari et al., 1996, *Stroke* 27(8):1304-1305). It is reported next to the voxel-count volume for hemorrhagic lesions.
- **VLM.** Qwen2.5-VL is an open-weight vision-language model family (Qwen Team, "Qwen2.5-VL Technical Report", arXiv:2502.13923, 2025). The 3B instruct variant was used, quantised to 4-bit NormalFloat (NF4) as introduced in QLoRA (Dettmers et al., 2023, NeurIPS; arXiv:2305.14314).
- **Factuality of generated radiology reports.** Clinical-entity and graph based metrics such as CheXbert labels and RadGraph have been used to score factual correctness of chest X-ray reports [[CITE: Smit et al. 2020 CheXbert, EMNLP; Jain et al. 2021 RadGraph, NeurIPS Datasets and Benchmarks; verify]]. These are learned and English-only; our setting (Indonesian, structured source, small number of claim types) allows a rule-based checker whose every decision can be inspected. [[CITE: optional, a stroke-CT or head-CT report generation paper if you find one; leave out if not verified]]
- **Statistics.** Proportions are reported with Wilson score intervals (Wilson, 1927, *JASA* 22:209-212); agreement with Cohen's kappa (Cohen, 1960, *Educational and Psychological Measurement* 20:37-46), read with the Landis and Koch (1977, *Biometrics* 33:159-174) bands; F1 intervals by percentile bootstrap (Efron and Tibshirani, 1993, *An Introduction to the Bootstrap*).

---

## 3. Data

### 3.1 Sources

| Source | Content | Classes annotated | Used for |
|---|---|---|---|
| CPAISD | NCCT, acute ischemic stroke, core / penumbra annotations | ischemic only (label 1) | 25 ischemic cases |
| MBH / MBHV | NCCT, multi-class brain hemorrhage | hemorrhage only (label 2) | 20 hemorrhage cases, 5 empty cases |
| Synthetic | random 3D masks, 128 x 128 x 24 | both | prompt and checker development (Steps 2 to 4a) |

References: CPAISD [[CITE: "CPAISD: Core-penumbra acute ischemic stroke dataset", arXiv:2404.02518, 2024; fill author list]]. MBH [[CITE: source of the MBH / MBHV cases, likely the MBH-Seg challenge data; verify name, year and licence]].

Both public sources were merged into the nnU-Net dataset `Dataset501_StrokeCT` (352 training cases in `labelsTr`; `dataset.json`: 0 background, 1 ischemic, 2 hemorrhage). In `case_summary.csv` no case carries both classes.

### 3.2 Label definitions and the partial-label problem

CPA masks annotate only ischemia and MBH masks annotate only hemorrhage. A `0` in a CPA mask therefore means "not annotated", not "no hemorrhage". The findings, and hence the reports, say nothing about the unannotated class. This is acceptable for the question studied (does the text match the mask?) but means no report sentence can be read as clinical evidence of absence. This is stated as a threat to validity in Section 7.

### 3.3 Selection protocol for the real-mask set (Step 4b-masks)

Notebook `step4b_masks_selection.ipynb`, deterministic with `SEED = 42`, reads only `case_summary.csv` (no model output):

1. One scan per patient (MBH / MBHV ids share a patient key; CPA ids are one per case), so no patient counts twice in a rate.
2. Strata: ischemic, hemorrhage, empty. Volume tertiles computed **within** each lesion stratum, because ischemic volumes are about ten times larger than hemorrhage volumes.
3. Fixed allocation, sampled without replacement:

| Stratum | Small | Medium | Large | Total |
|---|---|---|---|---|
| Ischemic (CPA) | 9 | 8 | 8 | 25 |
| Hemorrhage (MBH/MBHV) | 7 | 7 | 6 | 20 |
| Empty (MBH/MBHV) | | | | 5 |
| **Total** | | | | **50** |

4. Verification of every copied mask: labels in {0, 1, 2}; class consistent with source; shape equal to `case_summary.csv`; recomputed volume within max(2%, 0.02 ml) of the annotated volume. **50/50 passed.**

Descriptive statistics of the selected set (from `outputs/step4b_masks/selected_cases.csv`):

| | Ischemic (n = 25) | Hemorrhage (n = 20) |
|---|---|---|
| Annotated volume, median (IQR) | 67.3 ml (36.5 to 165.6) | 5.6 ml (1.4 to 19.6) |
| Range | 10.4 to 373.0 ml | 0.21 to 124.3 ml |

In-plane spacing is about 0.49 mm for MBH cases; through-plane spacing ranges from 1.25 to 5.45 mm (median 4.6 mm). On-disk orientation: 25 RAS (CPA) and 25 LPS (MBH), which makes affine-aware side assignment necessary (Section 4.2).

After extraction (Section 4.1): 45 masks with at least one lesion, 94 reported lesions (96 raw connected components, 2 dropped below the 0.05 ml noise threshold), at most 10 lesions per mask. Lesion profiles: ischemic_single 21, ischemic_multiple 4, hemorrhagic_single 5, hemorrhagic_multiple 15, no_lesion 5.

### 3.4 Why ground-truth masks

No trained nnU-Net checkpoint or prediction folder was available (only the training notebooks). The report layer was therefore evaluated on human ground-truth masks. This is valid for the question asked, because both G7 and the human labels compare the **text with the mask**; the mask only needs to be a fixed reference. It is **not** valid for any end-to-end claim: real predictions are noisier (speckles, fragmented lesions, false positives), so the difficulty measured here is a lower bound on deployment difficulty. All 352 `labelsTr` cases were nnU-Net training cases; this is irrelevant here (no segmentation model is evaluated and no prompt or rule was tuned on these masks) but rules them out as a future segmentation test set.

### 3.5 Synthetic development data (Steps 3 and 4a)

42 synthetic cases in seven stress scenarios, six cases each: `no_lesion`, `single_ischemic`, `single_hemorrhagic`, `both_classes`, `bilateral_hemorrhagic`, `tiny_hemorrhagic`, `multi_ischemic`. Split by case: 14 development, 28 test. Because Step 3 test outputs were later read to design checker v2, a further 28 fresh synthetic cases (`fresh_test`, different random stream) were generated as the clean Step 4a test set.

---

## 4. Methods

### 4.1 Findings extraction (`stroke_vlm/findings.py`)

For each class k in {1 ischemic, 2 hemorrhage}: connected components with 26-connectivity on real masks (thick slices make one lesion touch itself only diagonally), components below 0.05 ml dropped as noise and counted in a QC record. Per component: volume (voxel count x voxel volume), side, slice range, and ABC/2 for hemorrhage (A and B from the largest slice, C = number of slices x slice thickness; Kothari et al., 1996). Per-class totals are precomputed. The findings dictionary is the single source of truth for every later step.

### 4.2 Orientation fix (`load_mask_ras`)

Masks are reoriented to RAS+ with `nibabel.orientations` before extraction, so array axis 0 always runs from patient left to patient right regardless of on-disk orientation (LPS from ITK, LAS from FSL). Spacing is read from the reoriented affine. Synthetic Step 3/4a arrays keep the legacy convention, verified identical on 300 random masks with both settings so earlier numbers reproduce.

**Known limitation.** Side is decided from the component centroid relative to the **array centre**, with a "midline" band of 5% of the width. The array centre is a proxy for the anatomical midline and is wrong when the head is not centred in the field of view (Section 6.3).

### 4.3 Report generators (`stroke_vlm/summarize.py`)

| Generator | Who writes numbers and sides | VLM role |
|---|---|---|
| `template_summary` | template | none |
| `vlm_summary` v1 (Step 3) | VLM | free narrative + JSON claims, findings dumped as JSON |
| `vlm_summary` v2 (Step 4a) | VLM | one sentence per lesion, copy numbers verbatim, no spacing, caveat only without lesions, totals precomputed |
| `slot_summary` (Step 4a/4b) | template | **one impression sentence**, contract: no numbers, no side words, only class and single/multiple |
| `deterministic_summary` (Step 4b) | template | none; impression from rules (class, single/multiple, count, laterality) |

All reports are in Indonesian. Lesion-free reports must contain the caveat that early ischemia cannot be excluded on NCCT.

### 4.4 VLM backend

Qwen2.5-VL-3B-Instruct, 4-bit NF4 (bitsandbytes), text-only input (the CT image is not shown to the model), greedy decoding (`do_sample=False`; `max_new_tokens` 512 for free JSON, 96 for slot). Hardware for the Step 4b run: lab PC with RTX 5060 Ti, torch 2.12 dev (cu128), transformers 5.17, bitsandbytes 0.49.2; peak VRAM 2.29 GB.

### 4.5 G7 hallucination checker (`stroke_vlm/hallucination.py`)

A summary is **flagged** if any rule fires. Final version (v3) error kinds:

| Group | Kinds |
|---|---|
| Unsupported content | unsupported structured claim; unsupported volume number (rounding rule below); class not detected; forbidden words (diagnosis, therapy, cause); prompt leak |
| Omission | detected class not mentioned or only negated; `lesion_recall` (each lesion's volume, side and class must appear bound in one sentence, plus its slice range) |
| Contradiction | `side_contradiction`; `negation_contradiction`; `ischemia_negated` without caveat |
| Count | `count_mismatch` (digits and number words bound to class or total); `multiplicity_mismatch` ("tunggal/soliter" for a class with a count other than 1, "multipel" for a class with fewer than 2) |
| Units and slices | `unit_mismatch` (slice range written as ml, volume as mm, slice index as ml); `slice_unit`; `slice_unsupported` |
| Caveat | missing caveat without lesions; `caveat_with_lesion` |
| Parsing | `parse_error` (unparseable output counts as a failure) |

**Rounding rule** (replaces the original absolute 0.1 ml tolerance): a written volume is supported if it equals the true value rounded to the written number of decimals **and** the absolute error is at most max(5% of the true value, 0.05 ml). So 12.34 ml written as "12" passes, 0.38 ml written as "0" fails.

**Slot contract** (`slot_contract_violations`): any digit or side word in the impression sentence. Reported separately because a correct number is not a hallucination, but it bypasses the design and is only safe as far as the checker can read it.

Version history: v1 (inherited) missed omissions, lowercase units, narrative sides and parse errors; v2 (Step 4a) added per-lesion binding, totals, rounding rule, slice and caveat rules; v3 (Step 4b-prep) added count, multiplicity and unit rules. Unit tests: 7 (v1 fixes), 19 (v2), 30 (v3), all passing; new tests were written to fail on the previous version.

### 4.6 Gate

Production routing: no lesion goes to the template; for lesion cases the VLM impression ships only if G7 does not flag **and** the slot contract holds; otherwise the deterministic template ships.

### 4.7 Evaluation protocol

- Primary automatic metric: G7 flagged rate (share of summaries with at least one error), Wilson 95% CI.
- Prompt and rule changes were made only after reading development outputs; test sets were run once after freezing. When a test set was read to design a rule (Step 3 test), it was declared contaminated and replaced (`fresh_test`).
- Real-mask set: census of all 45 lesion cases (no sub-sampling), so the unweighted rate is the rate for this set.
- Human evaluation (Step 5, Section 5.5): per-claim labels, labeler 1 on all 45, labeler 2 on 10 (equal allocation over lesion profiles, `SEED = 42`), both blind to G7.

---

## 5. Experiments and results

### 5.1 Step 2: checker fixes (synthetic)

The inherited checker missed four failure types: omissions, case variants of units ("ML", "cc"), narrative side errors, and unparseable outputs (previously not counted). Four new tests target these; all four fail on the old checker and pass on the fixed one (7/7 tests).

### 5.2 Step 3: free-text VLM baseline (synthetic, checker v1/v2)

| Split | Cases | Flagged | Rate (95% CI) | Template flagged | Latency mean / p95 |
|---|---|---|---|---|---|
| Development | 14 | 6 | 0.429 (0.214 to 0.674) | 0 | 18.3 s / 24.4 s |
| Test | 28 | 8 | **0.286 (0.153 to 0.471)** | 0 | 19.1 s / 27.2 s |

Failures concentrated in `both_classes` and `no_lesion` (the model invented spacing values and "0 ml" volumes and leaked prompt text). Re-scored later with checker v2, the same Step 3 test outputs were flagged 27/28 (0.964, CI 0.823 to 0.994), with factual errors in 19/28; 12 of the 20 summaries that checker v1 would have shipped contained a factual error. **Lesson:** a checker rate measures the checker as much as the model.

### 5.3 Step 4a: prompt v2 and slot impression (synthetic, checker v2)

| Condition | Dev (n = 14) | step3_test (n = 28) | fresh_test (n = 28) | Latency (fresh) |
|---|---|---|---|---|
| v1 free JSON | 1.000 | 0.964 | 1.000 (0.879 to 1.000) | 20.2 s |
| v2 free JSON | 0.429 | 0.429 | 0.429 (0.265 to 0.609) | 10.1 s |
| slot impression | 0.071 | 0.000 | **0.000 (0.000 to 0.121)** | 4.2 s |

After the gate on fresh_test, the slot condition would have shipped VLM text in 24/28 cases (the 4 no-lesion cases go to the template).

**Caveat found in Step 4b-prep.** Re-scoring the same slot outputs with checker v3 raised the flagged rate on fresh_test from 0/28 to 7/28 (step3_test 0 to 5/28, dev 1 to 4/14), and the slot contract was broken in 59/60 lesion cases. The impression sentence stated nothing the findings do not determine. These re-scores are descriptive only (the outputs had been read).

### 5.4 Step 4b: real ground-truth masks (checker v3)

50 masks, 45 with lesions, Qwen2.5-VL-3B 4-bit, slot prompt, greedy.

**Table 4. Pure slot output (before the gate).**

| Metric | Value |
|---|---|
| G7 v3 flagged | **16/45 = 0.356 (Wilson 95% CI 0.232 to 0.502)** |
| Error kinds | all 16 `multiplicity_mismatch` (plus 1 `count_mismatch`) |
| Slot contract broken | 44/45 (0.978) |
| Parse errors | 0/45 |
| Deterministic summary flagged by G7 v3 | 0/45 |
| Latency | 4.2 s per lesion case; model load 23 s |

**Table 5. Flagged rate by lesion profile.**

| Profile | n | Flagged |
|---|---|---|
| ischemic_single | 21 | 0 |
| hemorrhagic_single | 5 | 0 |
| ischemic_multiple | 4 | 4 |
| hemorrhagic_multiple | 15 | 12 |
| **Single-lesion total** | 26 | **0** |
| **Multi-lesion total** | 19 | **16** |

**Table 6. Gate routing.**

| Route | Cases |
|---|---|
| Fallback, contract violation | 29 |
| Fallback, G7 flag | 16 |
| Template, no lesion | 5 |
| **VLM text shipped** | **0/50** |

Both masks with more than eight lesions were processed without truncation or parse error.

### 5.5 Step 5: human labeling (PENDING)

Protocol (`step5_labeling_metrics.ipynb`, `STEP5_PANDUAN_LABELING.md`): per-claim Y/N labels (volume, side, class, count, location, other unsupported content, omission, uncertain); primary target for G7 is "any error" (hallucination or omission). G7 decisions are joined to labels only after labeling. No rule is tuned on these labels.

**Table 7. Human evaluation.** Do not fill until Step 5 is run.

| Quantity | Value |
|---|---|
| True hallucination rate, pure slot output (labeler 1, n = 45) | [[STEP5: rate (k/45), Wilson 95% CI]] |
| Any-error rate (hallucination or omission) | [[STEP5: rate, CI]] |
| Rate excluding uncertain rows | [[STEP5: rate, n]] |
| Rate per claim type | [[STEP5: table]] |
| G7 vs human: precision | [[STEP5: precision, CI]] |
| G7 vs human: recall | [[STEP5: recall, CI]] |
| G7 vs human: F1 | [[STEP5: F1, bootstrap CI]] |
| G7 misses (false negatives), by type | [[STEP5: count and types]] |
| Gate recall / escaped errors / shipped-text error rate | [[STEP5: values]] (expected recall 1 and 0 escaped by construction, since the gate fired on every lesion case) |
| Inter-rater agreement, n = 10: percent agreement | [[STEP5: %]] |
| Cohen's kappa (bootstrap CI) | [[STEP5: kappa, CI]] |
| Adjudication outcome | [[STEP5: number of disagreements and how resolved]] |

---

## 6. Error analysis

### 6.1 What the VLM gets wrong on real masks

All automatic flags on real masks are of one kind: the single/multiple word in the impression contradicts the per-class lesion count, and only in masks with two or more lesions of a class. Single-lesion cases were never flagged. On synthetic data the `multi_ischemic` scenario had exactly three lesions and the slot condition looked clean, so the failure was invisible until lesion counts became realistic (up to 10 per mask, 15 of 20 hemorrhage cases multi-lesion). A 3B text-only model does not reliably map a list length to "tunggal" or "multipel" when the list is long. [[STEP5: add the human-labeled distribution of error types here, and any error type G7 missed]]

### 6.2 Contract violations dominate

The impression broke the "no numbers, no sides" instruction in 44/45 cases, more often than it was factually wrong. Correct numbers are not hallucinations, but they defeat the design: the slot exists so that every number is written by deterministic code. The gate correctly treats a violation as a failure.

### 6.3 Upstream validity: the midline rule

27 of 94 reported lesions (29%) were assigned side "garis tengah" (midline). Midline is decided by the centroid lying within 5% of the **array centre**, not the anatomical midline. Large lesions near the centre of the field of view and heads that are not centred both produce this label. These sides are faithfully copied by the template, so G7 and labelers will see them as supported, but they may be anatomically wrong. This is a limitation of the findings, not of the text layer, and must be reported as such.

### 6.4 Does the VLM add information?

The deterministic impression (class, single/multiple, count, laterality from rules) was never flagged by G7 (0/45) and, by construction, carries every fact the VLM impression stated correctly in Step 4a. On this evidence the text-only VLM contributes latency and risk but no information. [[STEP5: confirm with human labels that the deterministic impression is error-free on a sample, or state that it was not human-labeled]]

---

## 7. Limitations and threats to validity

1. **Ground-truth masks, not predictions.** No segmentation claim. Prediction masks will contain speckles and fragmented lesions, which increase lesion counts and therefore the exact error type observed here.
2. **Partial labels.** CPA masks annotate only ischemia and MBH masks only hemorrhage; absence of a class in a report is "not annotated", not clinically excluded. No case contains both classes, so the mixed-class scenario was only tested on synthetic data.
3. **Same author wrote checker, prompts and rubric.** G7 rules were designed after reading development outputs by the same person who will label. Step 5 mitigates this with blind labeling and a second labeler, but labeler 1 is not fully blind: the executed Step 4b notebook printed four flagged examples.
4. **Synthetic development data.** Steps 2 to 4a used random synthetic masks; Step 4b shows the conclusions from synthetic data did not transfer (0/28 vs 16/45).
5. **Checker dependence.** Every automatic rate is relative to a checker version (Step 3 test: 0.286 under v1, 0.964 under v2). Only Step 5 gives a checker-independent number. Spelled-out numbers beyond ten, anatomy terms and paraphrased counts remain partial blind spots of G7.
6. **Small samples.** 45 lesion cases give a CI width of about 27 percentage points at 35%. Kappa from 10 overlapping cases has a wide interval and can be unstable when one category is rare; it supports a sanity check, not a reliability claim.
7. **Midline rule.** Side assignment uses the array centre as a proxy (Section 6.3).
8. **Volume tolerance.** The rounding rule uses max(5%, 0.05 ml). A relative tolerance is better than the original absolute 0.1 ml, but the right tolerance is a clinical decision (for hemorrhage, small absolute differences near treatment-relevant thresholds may matter) and was not validated with clinicians.
9. **Single model, single decoding.** One 3B model, 4-bit, greedy. Larger models or constrained decoding may behave differently.
10. **Language.** Reports and rules are Indonesian only.

---

## 8. Conclusion and future work

A small local VLM that only rewrites deterministic findings still hallucinates on real stroke masks, in a narrow and predictable way (lesion multiplicity in multi-lesion cases), and ignores the slot contract almost always. A rule-based gate catches all of this, but the consequence is that every shipped report is the deterministic template. The defensible deliverable is a **template-plus-rule impression baseline with a rule-based hallucination gate**, plus a measurement protocol that separates checker rates from human-verified rates.

Future work, in order of expected value:

1. **Run Step 5** and report the human-verified rate and G7 precision and recall; any rule change after reading labels needs a fresh labeled set.
2. **Replace the array-centre midline** with an anatomical midline (for example from a brain atlas registration or a mid-sagittal plane estimate) and re-measure the share of "midline" lesions.
3. **Prediction masks.** Train or obtain an nnU-Net checkpoint, run the layer on held-out predictions and report segmentation metrics separately from report metrics.
4. **CT-image VLM condition.** The VLM can only add information if it sees the image (for example mass effect or location). This condition must be judged against image-level references, not the findings, and needs a clinician.
5. **Constrained decoding** (grammar-restricted output for the impression) as an alternative to rejection by the gate.
6. **Tolerance study.** Absolute vs relative volume tolerance agreed with clinicians.

---

## 9. Reproducibility

| Item | Location |
|---|---|
| Code | `stroke_vlm/findings.py`, `summarize.py`, `hallucination.py`, tests in `stroke_vlm/tests/test_pipeline.py` (30 tests) |
| Notebooks | `step2_g7_checker.ipynb`, `step3_vlm_backend.ipynb`, `step4_prompt_checker_v2.ipynb`, `step4b_masks_selection.ipynb`, `step4b_real_pipeline.ipynb`, `step5_labeling_metrics.ipynb` |
| Work log | `LOG.md` (one row per step with result) |
| Outputs | `outputs/` (git-ignored; contains case ids and report text) |
| Seeds | `SEED = 42` in every notebook; greedy decoding |
| Masks | `C:\Ranadi\data\masks` (50 files, git-ignored), list in `outputs/step4b_masks/selected_cases.csv` |
| Environment | see `stroke_vlm/SETUP_PC_LAB_RTX5060.md`; versions in Section 4.4 |

Data privacy: masks and outputs are not committed; no patient data left the lab PC.

---

## References

Only references marked verified were checked during drafting. Check each one against the original before submission and format to the required style [[CITE STYLE]].

1. Bai, S. et al. (Qwen Team). Qwen2.5-VL Technical Report. arXiv:2502.13923, 2025. (arXiv id verified; check author list)
2. CPAISD: Core-penumbra acute ischemic stroke dataset. arXiv:2404.02518, 2024. (arXiv id verified) [[CITE: authors]]
3. [[CITE: MBH / MBHV hemorrhage dataset source]]
4. Cohen, J. A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1):37-46, 1960.
5. Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. QLoRA: Efficient finetuning of quantized LLMs. NeurIPS 2023. arXiv:2305.14314.
6. Efron, B., Tibshirani, R. J. *An Introduction to the Bootstrap*. Chapman and Hall, 1993.
7. Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., Maier-Hein, K. H. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 18:203-211, 2021.
8. Ji, Z. et al. Survey of hallucination in natural language generation. *ACM Computing Surveys*, 55(12), 2023. [[CITE: verify volume and article number]]
9. Kothari, R. U. et al. The ABCs of measuring intracerebral hemorrhage volumes. *Stroke*, 27(8):1304-1305, 1996.
10. Landis, J. R., Koch, G. G. The measurement of observer agreement for categorical data. *Biometrics*, 33(1):159-174, 1977.
11. Wilson, E. B. Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158):209-212, 1927.
12. [[CITE: optional, CheXbert (Smit et al., EMNLP 2020) and RadGraph (Jain et al., NeurIPS Datasets and Benchmarks 2021) if Section 2 keeps the sentence; verify]]

---

## Appendix A. Placeholder checklist (fill before submission)

| # | Placeholder | Where | Source |
|---|---|---|---|
| 1 | `[[AUTHOR]]`, `[[SUPERVISOR]]`, `[[COURSE]]` | title block | you |
| 2 | `[[COMMIT]]` | title block | `git rev-parse --short HEAD` after final push |
| 3 | `[[STEP5: hallucination rate with CI]]` | Abstract, Table 7 | `step5_labeling_metrics_executed.ipynb` Section 6 |
| 4 | `[[STEP5: G7 precision / recall / F1]]` | Abstract, Table 7 | Section 7 of the Step 5 notebook |
| 5 | `[[STEP5: any-error rate, uncertain-excluded rate, per-claim table]]` | Table 7 | Section 6 |
| 6 | `[[STEP5: G7 misses by type]]` | Table 7, Section 6.1 | Section 7 (false negatives) |
| 7 | `[[STEP5: gate recall / escaped errors]]` | Table 7 | Section 9 |
| 8 | `[[STEP5: percent agreement, kappa, adjudication]]` | Table 7 | Section 6 (overlap of 10) |
| 9 | `[[STEP5: results pending]]` | Section 1.3 | after Step 5 |
| 10 | `[[STEP5: deterministic impression human check]]` | Section 6.4 | decide: label a sample or state not labeled |
| 11 | `[[CITE: Ji et al. 2023 details]]` | Section 1.1, ref 8 | verify |
| 12 | `[[CITE: CheXbert, RadGraph]]` and optional head-CT report paper | Section 2, ref 12 | verify or delete the sentence |
| 13 | `[[CITE: CPAISD authors]]` | Section 3.1, ref 2 | arXiv:2404.02518 |
| 14 | `[[CITE: MBH dataset]]` | Section 3.1, ref 3 | dataset page / licence |
| 15 | `[[CITE STYLE]]` | References | submission template |
| 16 | Template, page limit, language, required sections | whole document | waiting for your answer |
