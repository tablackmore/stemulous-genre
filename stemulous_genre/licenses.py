"""Classify FMA per-track license strings and keep only permissive tracks.

Permissive (commercial-OK): CC-BY (any version), CC0, public domain.
DISQUALIFYING: NonCommercial (NC), NoDerivatives (ND), ShareAlike-only,
all-rights-reserved, unknown/empty.
"""
from __future__ import annotations
import re

import pandas as pd

_DISQUALIFY = ("noncommercial", "non-commercial", "non commercial",
               "noderiv", "no-deriv", "no deriv", "no derivative",
               "sharealike", "share-alike", "share alike",
               "-nc", "-nd", "-sa")
_DISQUALIFY_TOKENS = {"nc", "nd", "sa"}
_PERMIT = ("cc by", "cc-by", "attribution", "cc0", "public domain", "publicdomain")

def is_permissive(license_str) -> bool:
    # Reject anything that isn't a real string: None, NaN floats (real FMA rows
    # have missing licenses as NaN — and `not float('nan')` is False, so a bare
    # falsiness check would let them through to `.strip()`), and blanks.
    if not isinstance(license_str, str) or not license_str.strip():
        return False
    s = license_str.strip().lower()
    if any(bad in s for bad in _DISQUALIFY):
        return False
    # Short forms written with spaces/slashes ("CC BY NC 4.0", "CC BY SA") slip
    # past the "-nc" substrings above: reject any standalone nc/nd/sa token.
    if _DISQUALIFY_TOKENS & set(re.split(r"[-_ /()]+", s)):
        return False
    return any(good in s for good in _PERMIT)

def filter_permissive(df: pd.DataFrame, license_col: str) -> pd.DataFrame:
    mask = df[license_col].apply(is_permissive)
    return df[mask].copy()

def build_notice(df: pd.DataFrame) -> str:
    lines = [
        "Stemulous genre model — training data attribution (CC BY).",
        "Trained on Free Music Archive tracks under CC-BY/CC0/public-domain.",
        "",
    ]
    def text(r, col, default):
        # Missing FMA metadata is NaN, not absent, so .get()'s default never applies.
        v = r.get(col)
        return v.strip() if isinstance(v, str) and v.strip() else default
    for _, r in df.iterrows():
        artist = text(r, "artist_name", "Unknown artist")
        title = text(r, "track_title", "Untitled")
        lic = text(r, "license", "")
        lines.append(f"- {artist} — {title} ({lic})")
    return "\n".join(lines) + "\n"
