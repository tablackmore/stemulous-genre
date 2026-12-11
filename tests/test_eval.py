import numpy as np
from stemulous_genre.eval import macro_auc, calibrate_thresholds
from .conftest import sine_manifest

def test_macro_auc_perfect_separation_is_one():
    y_true = np.array([[1,0],[0,1],[1,0],[0,1]])
    y_score = np.array([[0.9,0.1],[0.1,0.9],[0.8,0.2],[0.2,0.8]])
    assert macro_auc(y_true, y_score) == 1.0

def test_calibrate_picks_separating_threshold():
    y_true = np.array([[1],[1],[0],[0]])
    y_score = np.array([[0.8],[0.7],[0.2],[0.1]])
    th = calibrate_thresholds(y_true, y_score, ["x"])
    assert 0.2 < th["x"] <= 0.7

def test_chunk_averaged_metrics_shape(trained):
    from stemulous_genre.eval import chunk_averaged_metrics
    ckpt, man = trained                       # the 40 tracks + the model fit() on them
    m = chunk_averaged_metrics(str(ckpt), str(man), device="cpu")
    assert 0.0 <= m["macro_auc"] <= 1.0
    assert "electronic" in m["per_class"] and "support" in m["per_class"]["electronic"]
    assert m["skipped"] == 0                  # every track decoded


def test_track_scores_reports_skipped_tracks(tmp_path, trained):
    import pandas as pd
    from stemulous_genre.eval import track_scores
    ckpt, _ = trained
    man = sine_manifest(tmp_path, n_tracks=8, secs=4)
    bad = tmp_path / "bad.mp3"; bad.write_bytes(b"not audio")
    df = pd.read_csv(man)
    df.loc[len(df)] = [str(bad), "rock"]
    df.to_csv(man, index=False)
    y, s, roots, skipped = track_scores(str(ckpt), str(man), device="cpu")
    assert skipped == 1                       # corrupt track counted, not silent
    assert y.shape == (8, len(roots)) and s.shape == y.shape


def test_evaluate_calibrates_on_chunk_averaged_scores(tmp_path, trained):
    """Thresholds must be tuned on the same chunk-averaged scores that
    production inference (infer.tag_track) applies them to."""
    import json
    from stemulous_genre.eval import (evaluate, track_scores, calibrate_thresholds,
                                  macro_auc)
    ckpt, _ = trained
    man = sine_manifest(tmp_path, n_tracks=12, secs=8)
    out = tmp_path / "thresholds.json"
    m = evaluate(str(ckpt), str(man), str(out), device="cpu")
    y, s, roots, skipped = track_scores(str(ckpt), str(man), device="cpu")
    assert m["thresholds"] == calibrate_thresholds(y, s, roots)
    assert m["macro_auc"] == macro_auc(y, s)  # headline metric = chunk-averaged
    assert m["skipped"] == skipped == 0
    assert json.loads(out.read_text()) == m["thresholds"]


def test_track_scores_batches_chunks_without_changing_scores(tmp_path, monkeypatch, trained):
    """A long track is scored EVAL_BATCH chunks at a time (bounded memory) and
    gets the same chunk-averaged score as one big batch."""
    import numpy as np
    from stemulous_genre import eval as geval
    from stemulous_genre.model import ShortChunkCNN
    # 5+ scoring chunks per track.
    ckpt, _ = trained
    man = sine_manifest(tmp_path, n_tracks=8, secs=20)
    _, whole, _, _ = geval.track_scores(str(ckpt), str(man), device="cpu")
    seen = []
    forward = ShortChunkCNN.forward
    def spy(self, x):
        seen.append(x.shape[0])
        return forward(self, x)
    monkeypatch.setattr(ShortChunkCNN, "forward", spy)
    monkeypatch.setattr(geval, "EVAL_BATCH", 2)
    _, batched, _, _ = geval.track_scores(str(ckpt), str(man), device="cpu")
    assert max(seen) == 2 and len(seen) > 4
    np.testing.assert_allclose(batched, whole, rtol=0, atol=1e-5)


def test_track_scores_fails_early_when_no_track_decodes(tmp_path, trained):
    """All-undecodable validation set: clear error, not an IndexError later
    in calibrate_thresholds (y_true[:, c] on an empty 1-D array)."""
    import pandas as pd
    import pytest
    from stemulous_genre.eval import evaluate
    ckpt, _ = trained
    bad = []
    for i in range(3):
        p = tmp_path / f"bad{i}.mp3"; p.write_bytes(b"not audio"); bad.append(str(p))
    bad_man = tmp_path / "bad.csv"
    pd.DataFrame({"filepath": bad, "root_labels": ["rock"] * 3}).to_csv(bad_man, index=False)
    out = tmp_path / "thresholds.json"
    with pytest.raises(ValueError, match="0 of 3 tracks decoded"):
        evaluate(str(ckpt), str(bad_man), str(out), device="cpu")
    assert not out.exists()                   # no empty thresholds file written


def test_calibrate_thresholds_rejects_empty_input():
    import pytest
    with pytest.raises(ValueError, match="no tracks"):
        calibrate_thresholds(np.array([]), np.array([]), ["x"])
