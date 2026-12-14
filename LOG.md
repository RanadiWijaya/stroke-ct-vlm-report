# Work log

| Step | Date | What was done | Result |
|---|---|---|---|
| 1 | 2026-12-14 | Imported `stroke_vlm` code into the repo, added `.gitignore` (no data, weights, NIfTI or patient files) | Pushed to `main` |
| 1b | 2026-12-14 | NumPy 2 fix in `findings._abc2`: `ndarray.ptp()` replaced by `np.ptp(...)` | 3/3 tests pass |
| 2 | 2026-12-14 | G7 checker fix in `hallucination.py`: case-insensitive volume units (ml/mL/cc), recall check (`omission`), left/right/bilateral check in narrative (`side_contradiction`), parse errors and malformed claims counted as failures (`parse_error`), negation-aware class mentions; 4 new tests; demo notebook `step2_g7_checker.ipynb` on synthetic data | 7/7 tests pass; the 4 new tests fail on the old checker |
| 3 | 2026-12-14 | Local VLM backend notebook `step3_vlm_backend.ipynb`: Qwen2.5-VL-3B-Instruct in 4-bit NF4 plugged into `vlm_summary(findings, generate)`, text-only condition, 42 synthetic cases in 7 stress scenarios (14 dev / 28 test), G7 check per summary with Wilson 95% CI, template fallback gate; outputs to git-ignored `outputs/step3/` | Logic verified with a stub model only; real GPU run on lab PC pending |
