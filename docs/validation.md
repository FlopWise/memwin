# Validation

What was checked for this release, where, and what was not.

## Checked

| Check | How | Result |
|---|---|---|
| The results table is what the logged metrics give | `scripts/make_results.py` rebuilds `results/main_table.json` from `results/runs/test`; `tests/test_results.py` compares it with the file on disk | Pass (same build as the file) |
| The 22 comparisons and the claims on the page | `pair_summary` in `results/main_table.json`; `tests/test_results.py::test_pair_claims` | 22 pairs, 21 with MemWin higher, largest gain +0.64 (Point4D, ADT-long-2000), lowest −0.0002 (Point4D, HOT3D-500) |
| HOT3D pairs match the logged runs | Values read from `results/runs/test/R5_od/*`, `R5_p4d/official`, `T32_test_{1,2}/memwin` | Same values as the table |
| Metric code runs on CPU | `scripts/smoke.py` (perfect prediction APD 1.0; noisy prediction APD below 1) and the unit tests in `tests/` | Pass |
| The project page is built from the data and has no hand-typed numbers | `site/build.sh`; `tests/test_site.py` | Pass; links resolve; no APD-like decimal typed in the page |

Environment for the checks above: macOS, Python 3.11 virtual environment with `numpy<2.3`, `torch==2.7.1`, `pytest`,
`scipy`, `pandas`, `pyyaml`, `pillow`, `einops`, `opencv-python-headless` (CPU). 26 tests passed in that environment before the page tests
were added; the full set is 29.

## Not checked

* The Linux CI workflow (`.github/workflows/test.yml`) and the `uv sync --frozen` step on Linux: not run here.
* A fresh clone on a clean Linux machine following `README.md` step by step (the guide's L1 check): not run.
* Predictions of any row: no GPU run was made for this release, so no number was regenerated from predictions.
* The page on a phone-width viewport and with JavaScript off: not checked in a browser.
* The HOT3D-Long build from HOT3D-Clips: the checksums in `hot3d_long/checksums.json` were not compared with a rebuild.
