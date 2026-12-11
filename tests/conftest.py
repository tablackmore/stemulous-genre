"""Shared, expensive-to-build test fixtures.

A real 1-epoch fit() on CPU costs ~2.5 s per batch. Two pairs of tests used to
run the same training twice; each pair now shares one fit() per session,
read-only. Rules that keep the coverage the suite had before sharing:

- A test that scores a manifest of decodable tracks scores it with a model fit()
  trained on that same manifest (`trained`, `trained_small`, or its own fit()).
- fit() with its DEFAULT seed still runs end to end: `trained_small` here, and the
  per-test fits in test_eval.py. `trained` is the one explicit-seed (99) run.
"""
import pytest


def sine_manifest(dirpath, n_tracks, secs):
    """Write n_tracks alternating 220/440 Hz sine WAVs (16 kHz mono, `secs` long,
    electronic/rock labels) plus m.csv into dirpath; returns the manifest path."""
    import torch, torchaudio, pandas as pd
    sr = 16000
    rows = []
    for i in range(n_tracks):
        f = 220 if i % 2 == 0 else 440
        wav = (0.2 * torch.sin(2 * torch.pi * f * torch.arange(sr * secs) / sr)).unsqueeze(0)
        fp = dirpath / f"t{i}.wav"; torchaudio.save(str(fp), wav, sr)
        rows.append({"filepath": str(fp), "root_labels": "electronic" if i % 2 == 0 else "rock"})
    man = dirpath / "m.csv"; pd.DataFrame(rows).to_csv(man, index=False)
    return man


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """(ckpt, manifest): one fit() for 1 epoch (5 batches of 32, seed=99) on 40
    four-second sine tracks. Session-scoped and READ-ONLY: a test that needs to
    change the manifest or the checkpoint builds its own copy under tmp_path.
    Used by the test that checks the recorded seed/config and by the test that
    scores these same 40 tracks."""
    from stemulous_genre.train import fit
    d = tmp_path_factory.mktemp("trained")
    man = sine_manifest(d, n_tracks=40, secs=4)
    ckpt = d / "g.pt"
    fit(str(man), epochs=1, out_ckpt=str(ckpt), device="cpu", num_workers=0, seed=99)
    return ckpt, man


@pytest.fixture(scope="session")
def trained_small(tmp_path_factory):
    """(ckpt, manifest): fit() with its DEFAULT seed for 1 epoch on 8 four-second
    sine tracks (8 x 4 training chunks = one full batch, the least fit() accepts).
    Session-scoped and READ-ONLY, like `trained`."""
    from stemulous_genre.train import fit
    d = tmp_path_factory.mktemp("trained_small")
    man = sine_manifest(d, n_tracks=8, secs=4)
    ckpt = d / "g.pt"
    fit(str(man), epochs=1, out_ckpt=str(ckpt), device="cpu", num_workers=0)
    return ckpt, man
