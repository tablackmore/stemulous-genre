import pandas as pd
from stemulous_genre.licenses import is_permissive, filter_permissive, build_notice

def test_permissive_classification():
    assert is_permissive("Attribution 4.0 International (CC BY 4.0)")
    assert is_permissive("Creative Commons Attribution")
    assert is_permissive("CC0 1.0 Universal")
    assert is_permissive("Public Domain Mark 1.0")
    # DISQUALIFYING:
    assert not is_permissive("Attribution-NonCommercial 4.0")
    assert not is_permissive("Attribution-NoDerivatives 4.0")
    assert not is_permissive("Attribution-NonCommercial-ShareAlike 3.0")
    # Real FMA license strings use SPACES — the filter must still reject these:
    assert not is_permissive("Attribution-Share Alike 3.0 United States")
    assert not is_permissive("Attribution-Share Alike 2.0 France")
    assert not is_permissive("Attribution-No Derivative Works 3.0 United States")
    assert not is_permissive("Attribution-No Derivative Works 2.5 Italy")
    # Space/slash-separated short forms:
    assert not is_permissive("CC BY NC 4.0")
    assert not is_permissive("CC BY SA")
    assert not is_permissive("CC BY ND 3.0")
    assert not is_permissive("CC BY-NC")
    assert not is_permissive("cc by/nc/sa 4.0")
    assert not is_permissive("CC_BY_SA_4.0")
    assert not is_permissive("Attribution (CC BY NC)")
    # ...but words merely containing those letters stay permissive:
    assert is_permissive("CC BY 4.0 (Sandbox Records)")
    assert is_permissive("CC BY 3.0 Canada")
    assert not is_permissive("All rights reserved")
    assert not is_permissive("")
    assert not is_permissive("   ")
    assert not is_permissive(None)
    # real FMA rows have missing licenses as NaN (float) — must not crash / leak
    assert not is_permissive(float("nan"))
    assert not is_permissive(3.5)

def test_filter_leaks_zero_nonpermissive():
    df = pd.DataFrame({
        "track_id": [1, 2, 3, 4],
        "license": [
            "Attribution 4.0 International (CC BY 4.0)",
            "Attribution-NonCommercial 4.0",   # must be dropped
            "CC0 1.0 Universal",
            "Attribution-NoDerivatives 4.0",   # must be dropped
        ],
    })
    out = filter_permissive(df, "license")
    assert set(out["track_id"]) == {1, 3}
    assert all(is_permissive(l) for l in out["license"])

def test_notice_credits_ccby_tracks():
    df = pd.DataFrame({
        "track_id": [1],
        "artist_name": ["Some Artist"],
        "track_title": ["A Song"],
        "license": ["Attribution 4.0 International (CC BY 4.0)"],
    })
    notice = build_notice(df)
    assert "Some Artist" in notice and "A Song" in notice and "CC BY" in notice


def test_build_notice_never_credits_nan():
    import numpy as np
    df = pd.DataFrame({"artist_name": [np.nan, "  "], "track_title": [np.nan, "Song"],
                       "license": ["CC BY 4.0", "CC0"]})
    notice = build_notice(df)
    assert "nan" not in notice
    assert "- Unknown artist — Untitled (CC BY 4.0)" in notice
    assert "- Unknown artist — Song (CC0)" in notice
