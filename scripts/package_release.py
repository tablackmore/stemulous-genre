"""Assemble + verify the genre-v1 release asset directory."""
from __future__ import annotations
from pathlib import Path

REQUIRED = ["genre.onnx", "taxonomy.json", "thresholds.json",
            "mel_recipe.txt", "mel_golden.npz", "NOTICE", "license_manifest.csv",
            "run_manifest.json"]

ATTRIBUTION = ["NOTICE", "license_manifest.csv"]

def missing_attribution(release_dir) -> list[str]:
    """Training-data attribution files absent from release_dir (empty = OK)."""
    d = Path(release_dir)
    return [n for n in ATTRIBUTION if not (d / n).is_file()]

def attribution_gaps(release_dir, train_csv) -> list[str]:
    """Why release_dir's attribution doesn't cover train_csv (empty = OK): the
    files must exist and license_manifest.csv must list every training track."""
    import csv
    d = Path(release_dir)
    missing = missing_attribution(d)
    if missing:
        return [f"missing {n}" for n in missing]
    with open(d / "license_manifest.csv", newline="") as f:
        reader = csv.DictReader(f)
        if "filepath" not in (reader.fieldnames or []):
            return ["license_manifest.csv has no filepath column (rebuild it)"]
        credited = {r["filepath"] for r in reader}
    with open(train_csv, newline="") as f:
        uncredited = [r["filepath"] for r in csv.DictReader(f) if r["filepath"] not in credited]
    if uncredited:
        return [f"{len(uncredited)} training tracks not in license_manifest.csv, "
                f"e.g. {uncredited[:3]}"]
    return []

# The mood model is optional, but if it ships its training-data attribution must too.
MOOD_REQUIRED = ["mood_NOTICE", "mood_license_manifest.csv"]

def verify_release(release_dir) -> tuple[bool, list[str]]:
    d = Path(release_dir)
    required = list(REQUIRED)
    if (d / "mood.onnx").exists():
        required += MOOD_REQUIRED
    missing = [n for n in required if not (d / n).is_file()]
    return (len(missing) == 0, missing)

def write_manifest(release_dir) -> None:
    d = Path(release_dir)
    (d / "MANIFEST.txt").write_text("\n".join(sorted(p.name for p in d.iterdir())) + "\n")

if __name__ == "__main__":
    import sys
    ok, missing = verify_release(sys.argv[1])
    if not ok:
        raise SystemExit(f"release incomplete, missing: {missing}")
    write_manifest(sys.argv[1])
    print("release OK")
