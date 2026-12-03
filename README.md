# MemWin: online inference for feed-forward 4D models on long videos

Code and logged results for *MemWin: Training-Free Online Inference for Feed-Forward 4D Models on Long Videos, and What
Benchmarks Miss* (manuscript). Project page: <https://flopwise.github.io/memwin/> (after the repository is published).

## At a glance

- **MemWin is training-free.** It plugs into four feed-forward 4D models (UniQuery4R, OpenD4RT, 4RC, Point4D) and needs
  no retraining. Each window keeps the query frame and a memory of keyframes spread over the past, and is registered to
  one scale through the query frame.
- **It beats the official long-video mode on 21 of 22 comparisons.** Two models (OpenD4RT, Point4D) × eleven test sets,
  APD, higher is better. The largest gain is +0.64 APD (Point4D, ADT-long-2000, 2000-frame sequences); the lowest is
  −0.0002 (Point4D, HOT3D-500). Every number is in [`results/main_table.json`](results/main_table.json).
- **The benchmarks have a blind spot.** Offline, a few evenly spread frames with interpolated tracks match dense
  inference up to 1000 frames; the paper builds HOT3D-Long, where short bursts of motion defeat interpolation.

## Quick start

Linux, CPU only. The uv environment is Linux-only (see `pyproject.toml`).

```bash
git clone https://github.com/FlopWise/memwin && cd memwin
uv sync --frozen --extra dev
uv run --frozen python scripts/make_results.py    # rebuild the results table from the logged metrics
uv run --frozen python -m pytest -q              # 29 tests, including table <-> logs and the page
uv run --frozen python scripts/smoke.py          # metric code on synthetic tracks
```

## Reproduce the paper

| Result | What it needs | Status in this repository |
|---|---|---|
| Table and claims from the logged metrics | CPU | `scripts/make_results.py`; checked by `tests/test_results.py` |
| Metric code and statistics | CPU | `ff3d/metrics`, `ff3d/eval/paired_bootstrap.py`; tests in `tests/` |
| Predictions of every row | 1 GPU (48 GB; whole-clip encoding of long clips up to 141 GB), public data, public weights | Entry points and per-row run names in [`docs/reproduction_matrix.md`](docs/reproduction_matrix.md); the logged command lines are not included, so the arguments of T01–T08 rows are not verified |

Setup and data preparation: see the **Data** and **Setup** sections of [`docs/reproduce.md`](docs/reproduce.md).

## Results

The full table (every inference strategy, every test set) is on the project page and in
[`results/main_table.json`](results/main_table.json). Shaded rows are MemWin; bold marks the better of MemWin and the
official mode on each set. Logged metrics for every run are in `results/runs/test/<run>/metrics_<set>.json`.

## Released models

None. Weights of UniQuery4R, OpenD4RT and Point4D come from their original releases through
`scripts/data/download_weights.sh`; 4RC loads from its Hugging Face id.

## Documentation

| File | Contents |
|---|---|
| [`docs/reproduce.md`](docs/reproduce.md) | Setup, data, and what each result needs |
| [`docs/reproduction_matrix.md`](docs/reproduction_matrix.md) | One row per table row: entry point, weights, logged run per set |
| [`docs/validation.md`](docs/validation.md) | What was checked, where, and what was not |
| `ff3d/methods/reanchor.py` | MemWin windows (memory keyframes, scale registration through the query frame) |
| `ff3d/methods/point4d_memwin.py` | MemWin for Point4D |

## Acknowledgements

The four models (UniQuery4R, OpenD4RT, 4RC, Point4D) and the datasets used (PointOdyssey, Dynamic Replica, Aria Digital
Twin, TAPVid-3D's PStudio, HOT3D) are the work of their authors; see their licences. Third-party code is fetched at pinned
commits by `scripts/setup_third_party.sh`, not copied into this repository.

## Citation

```bibtex
@article{Li2026memwin,
  title  = {MemWin: Training-Free Online Inference for Feed-Forward 4D Models on Long Videos, and What Benchmarks Miss},
  author = {Runguo Li and Xuhan Sheng and Ruoyu Wang and Dezhen Lu and Ziyu Liu and Lixu Wang and Hang He},
  year   = {2026},
  note   = {Manuscript}
}
```

The same entry is in [`CITATION.cff`](CITATION.cff).

## License

MIT. See [`LICENSE`](LICENSE). Third-party models and datasets keep their own licences (see Acknowledgements).
