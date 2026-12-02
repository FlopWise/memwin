# Reproducing the paper

Read [`reproduction_matrix.md`](reproduction_matrix.md) first: it says, for every row of the main table, which logged
run the number comes from and which entry point produced it.

## 1. Tables from the logged metrics (CPU)

`results/runs/test/` holds the logged metrics of every run in the paper (per-sequence metrics, no predictions).

    uv sync --frozen --extra dev
    uv run --frozen python scripts/make_results.py                          # results/main_table.json
    uv run --frozen python -m ff3d.eval.paper_tables --root results/runs/test --out tables/   # LaTeX tables

`ff3d/eval/paper_figs.py` draws the figures; the figures with tracks drawn on video frames also need the predictions
and the data.

## 2. Setup for predictions (1 GPU)

Linux, one NVIDIA GPU (48 GB suffice for MemWin and uniform-K; whole-clip encoding of long clips needs up to 141 GB),
Python 3.11, [uv](https://docs.astral.sh/uv/).

    bash scripts/setup_dirs.sh                 # work directory (default ./work; set FF3D_WORK to move it)
    source scripts/server_env.sh && uv sync    # main environment (scoring, statistics, tables)
    bash scripts/setup_third_party.sh uniquery4r opend4rt arc4rc point4d spatracker2   # each model at a pinned commit, own venv
    bash scripts/data/download_weights.sh uniquery4r opend4rt point4d                  # released weights (4RC loads from its hub id)

Each model runs in its own environment and writes predictions to disk; all scoring runs in the main environment.

## 3. Data

Public datasets only, each under its own licence; no data is redistributed here.

* PointOdyssey and Dynamic Replica test splits: `scripts/data/po_prepare.sh`, `make_po_long.py`, `make_dr_long.py`,
  `dr_stream.sh` (PO-500/1000/2000, DR-300, DR-late-600 with queries at frame 300).
* ADT-300 (WorldTrack) and PStudio-150 (TAPVid-3D): `scripts/data/prepare_worldtrack.sh`, `download_eval.sh`.
* ADT-long-1000/2000: 20 Aria Digital Twin sequences selected by the fixed rule in `adt_long_select.py`; tracks built
  with TAPVid-3D's procedure (`make_adt_long.py`, `adt_long_build.sh`). Downloading ADT requires accepting its licence
  and a links file from the dataset provider, which `adt_fetch.py` reads. ADT is licensed for non-commercial research
  and may not be redistributed.
* HOT3D-Long: from HOT3D-Clips (training split, Aria RGB stream; sequence data and object annotations CC BY-SA, hand
  annotations not used). Place the HOT3D-Clips files under `data/raw/hot3d/`, then

      python scripts/data/make_hot3d_long.py runs            # contiguous runs of clips
      python scripts/data/make_hot3d_long.py build --T 500   # data/hot3d/T500  (120 clips)
      python scripts/data/make_hot3d_long.py build --T 1000  # data/hot3d/T1000 (32 clips)

  and compare the arrays with `hot3d_long/checksums.json` (seed 0, up to 1024 tracks per clip). The query pixels and
  instance ids in `hot3d_long/query_indices.json` are derived from HOT3D sequence data (CC BY-SA).

## 4. Running one strategy

`scripts/repro/tracks.sh <method> <set> '<npz glob>' <T> [args]` runs one strategy on one set, then scores it. Call it
through `scripts/launch.sh <run_name> 1 -- ...`, which runs the command in `runs/<run_name>` in the foreground.
Examples on PO-1000:

    G='data/po_long/test_T1000/*.npz'
    # MemWin
    scripts/launch.sh test/uq_memwin   1 -- bash scripts/repro/tracks.sh reanchor        po_test1000 "$G" 1000 --policy fixed --L 32 --mem 8
    scripts/launch.sh test/od_memwin   1 -- bash scripts/repro/tracks.sh memwin_opend4rt po_test1000 "$G" 1000 --L 23 --mem 8
    scripts/launch.sh test/arc_memwin  1 -- bash scripts/repro/tracks.sh memwin_arc4rc   po_test1000 "$G" 1000 --L 16 --mem 8
    scripts/launch.sh test/p4d_memwin  1 -- bash scripts/repro/tracks.sh point4d         po_test1000 "$G" 1000 --memwin 39 8
    # official long-video modes
    scripts/launch.sh test/od_official 1 -- bash scripts/repro/tracks.sh opend4rt32 po_test1000 "$G" 1000
    scripts/launch.sh test/p4d_chunk   1 -- bash scripts/repro/tracks.sh point4d    po_test1000 "$G" 1000
    # whole clip and uniform-K
    scripts/launch.sh test/uq_whole    1 -- bash scripts/repro/tracks.sh uniquery4r po_test1000 "$G" 1000
    scripts/launch.sh test/uq_uniform  1 -- bash scripts/repro/tracks.sh uniquery4r po_test1000 "$G" 1000 --uniform 64
    scripts/launch.sh test/od_uniform  1 -- bash scripts/repro/tracks.sh opend4rt32 po_test1000 "$G" 1000 --uniform 32
    scripts/launch.sh test/arc_uniform 1 -- bash scripts/repro/tracks.sh arc4rc     po_test1000 "$G" 1000 --uniform 128

Each run writes `pred/<set>/<clip>.npz` and `metrics_<set>.json`. MemWin's settings (L, M) and K were chosen on the
validation splits as described in the paper. `scripts/repro/r5_preds.sh` runs the Tab. 1 configurations of one model
on the sets listed in `configs/t26_spec.json`. The component ablation and the Point4D port are in
`scripts/repro/t31_t32.sh`; the other analyses are in `scripts/repro/` and `ff3d/eval/`, named by experiment id.

**Known gap.** The command lines and configurations logged with each run of the T01–T08 runs are not in this
repository, so the examples above are the commands the scripts use, not a verified replay of each logged run. Running
them reproduces the method, not necessarily the exact logged numbers, until the arguments of each row are checked.

Paired comparisons:

    python -m ff3d.eval.paired_bootstrap --a runs/test/uq_uniform --b runs/test/uq_memwin --sets po_test1000 \
        --metrics APD EPE Survival --out paired.json

## 5. Tests

    uv run --frozen python -m pytest -q        # results <-> logs, the page, metric code; CPU only
