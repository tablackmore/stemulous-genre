"""Tests for the FMA+Jamendo combined manifest builder."""
from __future__ import annotations
import pandas as pd
import pytest
from scripts.build_combined_manifest import (build_combined, build_combined_stratified,
                                             split_jamendo, stratified_split)
from scripts.package_release import attribution_gaps
from stemulous_genre.licenses import attribution_path


def _csv(tmp_path, name, n, label, source="fma", credit=True):
    fp = tmp_path / name
    paths = [f"{name}/{i}.mp3" for i in range(n)]
    pd.DataFrame({"filepath": paths, "root_labels": [label] * n}).to_csv(fp, index=False)
    if credit:   # the per-track attribution sidecar the real builders write
        pd.DataFrame({"filepath": paths, "source": source,
                      "artist": [f"{name} artist {i}" for i in range(n)],
                      "title": [f"{name} song {i}" for i in range(n)],
                      "license": "by", "license_url": "https://creativecommons.org/licenses/by/3.0/"}
                     ).to_csv(attribution_path(fp), index=False)
    return fp


def test_split_is_deterministic_and_partitions(tmp_path):
    jam = pd.read_csv(_csv(tmp_path, "jam", 200, "electronic"))
    tr1, va1 = split_jamendo(jam, seed=1337, val_frac=0.2)
    tr2, va2 = split_jamendo(jam, seed=1337, val_frac=0.2)
    assert len(tr1) + len(va1) == 200               # partition, no loss/overlap
    assert set(tr1["filepath"]).isdisjoint(set(va1["filepath"]))
    assert list(va1["filepath"]) == list(va2["filepath"])   # deterministic
    assert 0.1 < len(va1) / 200 < 0.3               # roughly val_frac


def test_build_combined_merges_fma_and_jamendo(tmp_path):
    fma_tr = _csv(tmp_path, "fma_tr", 10, "rock")
    fma_va = _csv(tmp_path, "fma_va", 4, "rock")
    jam = _csv(tmp_path, "jam", 100, "electronic|electronic:techno")
    ntr, nva = build_combined(fma_tr, fma_va, jam,
                              tmp_path / "ctr.csv", tmp_path / "cva.csv",
                              seed=1337, val_frac=0.2)
    assert ntr + nva == 114                          # 10+4 FMA + 100 Jamendo
    ctr = pd.read_csv(tmp_path / "ctr.csv")
    assert (ctr["root_labels"] == "rock").sum() == 10          # all FMA train present
    assert (ctr["root_labels"] == "electronic|electronic:techno").sum() > 0


def test_stratified_split_gives_rare_labels_val_examples():
    import pandas as pd
    # 200 common 'rock' tracks + 20 rare 'rock|rock:garage' tracks.
    rows = [{"filepath": f"c{i}.mp3", "root_labels": "rock"} for i in range(200)]
    rows += [{"filepath": f"g{i}.mp3", "root_labels": "rock|rock:garage"} for i in range(20)]
    df = pd.DataFrame(rows)
    train, val = stratified_split(df, seed=1337, val_frac=0.12, min_val=4)
    assert len(train) + len(val) == 220                        # partition
    val_garage = val["root_labels"].str.contains("rock:garage").sum()
    assert val_garage >= 4                                      # rare label got val examples
    # deterministic
    t2, v2 = stratified_split(df, seed=1337, val_frac=0.12, min_val=4)
    assert list(v2["filepath"]) == list(val["filepath"])


def test_stratified_split_never_strips_a_label_from_train():
    """Every label must keep >=1 training example: a singleton label sent
    entirely to val can never be learned (and its val AUC is undefined)."""
    rows = [{"filepath": f"c{i}.mp3", "root_labels": "rock"} for i in range(200)]
    rows.append({"filepath": "solo.mp3", "root_labels": "jazz"})       # 1 track
    rows += [{"filepath": f"b{i}.mp3", "root_labels": "blues"} for i in range(2)]
    df = pd.DataFrame(rows)
    for seed in (1, 7, 1337):
        train, val = stratified_split(df, seed=seed, val_frac=0.12, min_val=4)
        assert len(train) + len(val) == len(rows)                      # partition
        train_labels = set()
        for labs in train["root_labels"]:
            train_labels.update(str(labs).split("|"))
        assert {"rock", "jazz", "blues"} <= train_labels               # none orphaned


@pytest.mark.parametrize("stratified", [False, True])
def test_combined_attribution_credits_every_training_track(tmp_path, stratified):
    """The genre NOTICE must credit the Jamendo tracks (and, when stratified,
    the FMA validation tracks pooled into training), not just FMA training."""
    fma_tr = _csv(tmp_path, "fma_tr", 10, "rock")
    fma_va = _csv(tmp_path, "fma_va", 6, "rock")
    jam = _csv(tmp_path, "jam", 60, "electronic", source="jamendo")
    rel = tmp_path / "release"
    build = build_combined_stratified if stratified else build_combined
    build(fma_tr, fma_va, jam, tmp_path / "ctr.csv", tmp_path / "cva.csv",
          notice=rel / "NOTICE", license_manifest=rel / "license_manifest.csv")
    train = pd.read_csv(tmp_path / "ctr.csv")
    lic = pd.read_csv(rel / "license_manifest.csv")
    assert set(lic["filepath"]) == set(train["filepath"])
    notice = (rel / "NOTICE").read_text()
    assert "Free Music Archive and MTG-Jamendo" in notice
    for fp in train["filepath"]:
        name, i = fp.removesuffix(".mp3").split("/")
        assert f"{name} artist {i} — {name} song {i}" in notice
    assert attribution_gaps(rel, tmp_path / "ctr.csv") == []
    # sidecars for the combined outputs, so they can be combined again
    assert set(pd.read_csv(attribution_path(tmp_path / "cva.csv"))["filepath"]) == \
        set(pd.read_csv(tmp_path / "cva.csv")["filepath"])


def test_combined_refuses_tracks_without_attribution(tmp_path):
    fma_tr = _csv(tmp_path, "fma_tr", 10, "rock")
    fma_va = _csv(tmp_path, "fma_va", 4, "rock")
    jam = _csv(tmp_path, "jam", 40, "electronic", source="jamendo")
    attribution_path(jam).write_text("filepath,source,artist,title,license,license_url\n")
    rel = tmp_path / "release"
    with pytest.raises(ValueError, match="no attribution"):
        build_combined(fma_tr, fma_va, jam, tmp_path / "ctr.csv", tmp_path / "cva.csv",
                       notice=rel / "NOTICE", license_manifest=rel / "license_manifest.csv")
    assert not (rel / "NOTICE").exists() and not (tmp_path / "ctr.csv").exists()


def test_combined_needs_attribution_sidecars(tmp_path):
    fma_tr = _csv(tmp_path, "fma_tr", 10, "rock")
    fma_va = _csv(tmp_path, "fma_va", 4, "rock")
    jam = _csv(tmp_path, "jam", 40, "electronic", credit=False)
    with pytest.raises(FileNotFoundError, match="jam.attribution.csv"):
        build_combined(fma_tr, fma_va, jam, tmp_path / "ctr.csv", tmp_path / "cva.csv")


def test_stale_fma_only_attribution_does_not_cover_combined_training(tmp_path):
    """The bug: run_pipeline only checked that release/NOTICE existed, so the
    FMA-only files from an earlier build_manifest run passed for a combined run."""
    rel = tmp_path / "release"
    rel.mkdir()
    (rel / "NOTICE").write_text("FMA only\n")
    pd.DataFrame({"filepath": ["fma/0.mp3"]}).to_csv(rel / "license_manifest.csv", index=False)
    train = tmp_path / "ctr.csv"
    pd.DataFrame({"filepath": ["fma/0.mp3", "jam/1.mp3"],
                  "root_labels": ["rock", "electronic"]}).to_csv(train, index=False)
    gaps = attribution_gaps(rel, train)
    assert len(gaps) == 1 and "1 training tracks" in gaps[0] and "jam/1.mp3" in gaps[0]
    # an old license_manifest.csv without filepaths can't prove coverage either
    pd.DataFrame({"track_id": [0]}).to_csv(rel / "license_manifest.csv", index=False)
    assert "no filepath column" in attribution_gaps(rel, train)[0]
