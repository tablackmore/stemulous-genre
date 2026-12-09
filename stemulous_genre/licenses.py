"""Classify FMA per-track license strings and keep only permissive tracks.

Permissive (commercial-OK): CC-BY (any version), CC0, public domain.
DISQUALIFYING: NonCommercial (NC), NoDerivatives (ND), ShareAlike-only,
all-rights-reserved, unknown/empty.
"""
from __future__ import annotations
import re
from pathlib import Path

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


# Per-track attribution sidecar written next to every training manifest, so a
# manifest that is combined later (FMA + Jamendo) can still credit each track.
ATTRIBUTION_COLS = ["filepath", "source", "artist", "title", "license", "license_url"]
_SOURCE_NAMES = {"fma": "Free Music Archive", "jamendo": "MTG-Jamendo"}


def attribution_path(manifest) -> Path:
    p = Path(manifest)
    return p.with_name(p.stem + ".attribution.csv")


def write_attribution_sidecar(manifest, attr: pd.DataFrame) -> Path:
    out = attribution_path(manifest)
    attr[ATTRIBUTION_COLS].to_csv(out, index=False)
    return out


def read_attribution_sidecar(manifest) -> pd.DataFrame:
    p = attribution_path(manifest)
    if not p.is_file():
        raise FileNotFoundError(
            f"{p} not found: rebuild {Path(manifest).name} with build_manifest.py / "
            "build_jamendo_manifest.py, which write per-track attribution next to the manifest")
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def write_training_attribution(train: pd.DataFrame, attr: pd.DataFrame,
                               notice, license_manifest) -> None:
    """NOTICE + license_manifest.csv for exactly the tracks in `train`.

    Raises if any training track has no attribution row: a NOTICE that misses
    a CC-BY track is a licence breach, so never write a partial one.
    """
    attr = attr.drop_duplicates("filepath")
    rows = train[["filepath"]].drop_duplicates().merge(attr, on="filepath", how="left")
    missing = rows.loc[rows["source"].isna(), "filepath"].tolist()
    if missing:
        raise ValueError(f"{len(missing)} training tracks have no attribution, "
                         f"e.g. {missing[:3]}")
    rows = rows.sort_values("filepath")
    names = [_SOURCE_NAMES.get(s, s) for s in sorted(rows["source"].unique())]
    lines = ["Stemulous genre model — training data attribution.",
             f"Trained on {' and '.join(names)} tracks under CC-BY/CC0/public-domain licences.",
             ""]
    for r in rows.itertuples():
        lic = r.license_url or r.license
        lines.append(f"- {r.artist or 'Unknown artist'} — {r.title or 'Untitled'} ({lic})")
    Path(notice).parent.mkdir(parents=True, exist_ok=True)
    Path(notice).write_text("\n".join(lines) + "\n")
    Path(license_manifest).parent.mkdir(parents=True, exist_ok=True)
    rows[ATTRIBUTION_COLS].to_csv(license_manifest, index=False)
