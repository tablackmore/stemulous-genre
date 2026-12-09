# stemulous-genre backlog input (board #2 Inbox+Ready, open, not needs-tom) — exported 2026-12-10

## #21 — Review nits (lib-small), 2026-12-09
status: Inbox · labels: kind:bug, security, fable-review · opened 2026-12-09

Low findings from the wave-2 review that have no fix branch. Fix or close each with a reason.

- [ ] G3 `stemulous_genre/eval.py:71` + `calibrate_thresholds`: if no validation track decodes, `y_true[:, c]` raises `IndexError`. Fail early with "0 of N tracks decoded".
- [ ] G6 `stemulous_genre/dataset.py:30-33` (`_cache_path`): decoded-audio cache keyed on the path only, so a replaced file keeps its old audio. Add size and mtime to the key.
- [ ] G7 `stemulous_genre/energy.py:14-30`: NaN / Inf samples are not rejected (`min(1.0, nan)` is 1.0), so a bad decode scores loud and bright. Reject or score 0; the Rust port should not copy this.
- [ ] G8 (security) `notebooks/train_genre_colab.ipynb` cell 2: the GitHub token goes in the clone URL and is stored in `.git/config` on the Colab VM. Use a credential helper or `git -c http.extraheader`.
- [ ] G9 (info) `scripts/build_manifest.py:33-37` (`_fine_titles`): a non-list `genres` value raises `TypeError` (only `ValueError` / `SyntaxError` are caught). Not reachable with the verified FMA metadata.

Source: fable2/lib-small-report, findings G3, G6, G7, G8, G9
