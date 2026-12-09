# Wave-2 review: stemulous-genre (lib-small)

Date: 2026-12-09. Reviewer: wave-2 Fable (cloud session). Base: `main` @ 2b7a038.
Wave 1: no `fable/*` branches or `docs/reviews/2026-12-09-*.md` reports existed in this repo at review time.

Fix branches are `fable2/lib-small-<slug>`, one per fix, each ending in a `ready:` commit.

## Findings

| # | Severity | Where | What | Why it matters | Status |
|---|----------|-------|------|----------------|--------|
| G1 | **high** (licence, blocks a genre-v2 release) | `scripts/run_pipeline.py:57-66`, `scripts/build_jamendo_manifest.py:102-124`, `scripts/build_combined_manifest.py:76-107` | The pre-built-manifest path (`--train-csv/--val-csv`, i.e. combined FMA + Jamendo) only checks that `release/NOTICE` and `release/license_manifest.csv` **exist**. Nothing writes Jamendo attribution for the genre model (`build_jamendo_manifest` and `build_combined_manifest` write none; the comment "written by the manifest builders" is wrong), so the files that pass the check are the FMA-only ones from an earlier `build_manifest` run. With `--stratified`, FMA *validation* tracks are also pooled into training while the FMA NOTICE lists the training split only. | A model trained on CC-BY Jamendo tracks would ship with a NOTICE that credits none of them: a CC-BY attribution breach in a released asset. #14 fixed this for the mood model and #16 removed the placeholder NOTICE; the genre Jamendo path is the remaining hole. | **fixed, ready**: `fable2/lib-small-combined-attribution` |
| G2 | medium | `stemulous_genre/eval.py:65-66` (`track_scores`) | All chunks of a track go through the model in one batch. FMA clips are 30 s (8 chunks), but Jamendo tracks are full length: a 10-minute track is 162 chunks ≈ 2.4 GB for the first conv layer's output alone (162×128×128×231 float32), several times that with BN/ReLU copies; a long mix runs out of memory. | Evaluation/threshold calibration (the release verdict) dies or swaps on long validation tracks, on MPS first. Batching the chunks gives identical scores (model is in eval mode). | **fixed, ready**: `fable2/lib-small-eval-chunk-batches` |
| G3 | low | `stemulous_genre/eval.py:71` + `calibrate_thresholds` | If every validation track fails to decode (wrong audio dir), `np.array([])` is 1-D and `y_true[:, c]` raises `IndexError` instead of a clear "0 of N tracks decoded". | Confusing failure at the end of a long training run. | open |
| G4 | low | `stemulous_genre/licenses.py:38-49` (`build_notice`) | A missing artist/title in FMA metadata is NaN, not absent, so `r.get(..., "Unknown artist")` never uses the default and the NOTICE line reads `nan — nan (…)`. | Attribution lines that credit "nan". | **fixed, ready**: `fable2/lib-small-notice-nan` |
| G5 | low | `stemulous_genre/train.py:74-76` (`fit`) | `drop_last=True`: a training manifest with fewer than `batch_size` chunks yields zero batches; every epoch "trains" with loss 0.0 and an untrained checkpoint is written. | Silent garbage model on tiny/mis-built manifests. | **fixed, ready**: `fable2/lib-small-empty-train-loader` |
| G6 | low | `stemulous_genre/dataset.py:30-33` (`_cache_path`) | The decoded-audio cache is keyed on the absolute path only (not size/mtime), so a re-downloaded or replaced file keeps its old decoded audio. | Stale training audio after a re-download into the same path; delete the cache dir to recover. | open |
| G7 | low | `stemulous_genre/energy.py:14-30` | NaN/Inf samples are not rejected: `min(1.0, nan)` is `1.0` in Python, so a waveform with one NaN scores as loud/bright instead of failing or scoring 0. | Wrong energy from a bad decode; the Rust port should not copy this. | open |
| G8 | low | `notebooks/train_genre_colab.ipynb` cell 2 | The GitHub token is put in the clone URL, so it is stored in `stemulous-genre/.git/config` on the Colab VM and can show in errors. | Token exposure on a shared/exported runtime; use a credential helper or `git -c http.extraheader`. | open |
| G9 | info | `scripts/build_manifest.py:33-37` (`_fine_titles`) | `ast.literal_eval` on the `genres` cell only catches `ValueError`/`SyntaxError`; a non-list value (`5`) raises `TypeError`. Input is the SHA-1-verified FMA metadata, so not reachable today. | Robustness only. | open |

## Status (re-run, 2026-12-09)

Fixed and ready: G1 (`combined-attribution`), G2 (`eval-chunk-batches`), G4 (`notice-nan`), G5 (`empty-train-loader`). Each branch: full pytest green (63-67 passed, Linux, CPU torch 2.6.0, Python 3.13), new test fails before / passes after. G1 and G4 touch `stemulous_genre/licenses.py` in different hunks.
Open: G3, G6, G7, G8, G9 (low/info). No flaky tests seen (new eval test 3/3).
