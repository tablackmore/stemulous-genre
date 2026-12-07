"""MTG-Jamendo CC-BY mood tags → train/val manifests for a separate mood model.

Mood labels exist for only ~1,095 of our tracks, so a mood model is trained on
those alone (adding mood to the genre model would treat un-annotated tracks as
mood-negative — the partial-label trap). Same manifest schema as the genre
pipeline, so training reuses run_pipeline / train.fit with --taxonomy mood_taxonomy.json.
"""
from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # allow `scripts` import
from scripts.build_combined_manifest import stratified_split  # noqa: E402
from scripts.build_jamendo_manifest import _PERMISSIVE, parse_attributions  # noqa: E402

MOODS = ["happy", "sad", "dark", "uplifting", "energetic",
         "relaxing", "emotional", "meditative"]


def write_attribution(attrs: dict[str, dict[str, str]], paths, notice, license_manifest) -> None:
    """Write the mood model's NOTICE + license manifest (artist, title, licence URL
    per training track) — the CC-BY attribution obligation, as on the genre path."""
    paths = sorted(paths)
    lines = ["Stemulous mood model — training data attribution.",
             "Trained on MTG-Jamendo tracks under CC-BY/CC0/public-domain licences.", ""]
    for p in paths:
        a = attrs[p]
        lines.append(f"- {a['artist'] or 'Unknown artist'} — {a['title'] or 'Untitled'} "
                     f"({a['license_url']})")
    Path(notice).parent.mkdir(parents=True, exist_ok=True)
    Path(notice).write_text("\n".join(lines) + "\n")
    Path(license_manifest).parent.mkdir(parents=True, exist_ok=True)
    with open(license_manifest, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "artist", "title", "license", "license_url"])
        for p in paths:
            a = attrs[p]
            w.writerow([p, a["artist"], a["title"], a["license"], a["license_url"]])


def build(mtg_meta, audio_base, out_train, out_val, moods=MOODS,
          seed: int = 1337, val_frac: float = 0.15, audio_ext: str = ".low.mp3",
          notice=ROOT / "release" / "mood_NOTICE",
          license_manifest=ROOT / "release" / "mood_license_manifest.csv"):
    mtg_meta, audio_base = Path(mtg_meta), Path(audio_base)
    attrs = parse_attributions(mtg_meta / "audio_licenses.txt")
    ccby = {p for p, a in attrs.items() if a["license"] in _PERMISSIVE}
    keep = set(moods)
    rows = []
    with open(mtg_meta / "data" / "autotagging_moodtheme.tsv") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6 or p[3] not in ccby:
                continue
            tags = [t.split("---")[1] for t in p[5:] if t.startswith("mood/theme---")]
            labels = [m for m in tags if m in keep]
            if not labels:
                continue
            prefix, name = p[3].split("/")
            fp = audio_base / prefix / (name.replace(".mp3", audio_ext))
            if not fp.exists():
                continue
            rows.append({"filepath": str(fp), "root_labels": "|".join(sorted(labels)),
                         "path": p[3]})
    df = pd.DataFrame(rows, columns=["filepath", "root_labels", "path"]).drop_duplicates(
        subset=["filepath"])
    write_attribution(attrs, set(df["path"]), notice, license_manifest)
    df = df.drop(columns=["path"])
    train, val = stratified_split(df, seed, val_frac, min_val=4)
    Path(out_train).parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_train, index=False)
    val.to_csv(out_val, index=False)
    print(f"wrote {out_train} ({len(train)}) + {out_val} ({len(val)}) — {len(df)} mood-tagged tracks"
          f" + {notice} + {license_manifest}")
    return len(train), len(val)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mtg-meta", required=True)
    ap.add_argument("--audio-base", default="data/mtg_jamendo")
    ap.add_argument("--out-train", default="data/mood_train.csv")
    ap.add_argument("--out-val", default="data/mood_val.csv")
    ap.add_argument("--notice", default=str(ROOT / "release" / "mood_NOTICE"))
    ap.add_argument("--license-manifest", default=str(ROOT / "release" / "mood_license_manifest.csv"))
    a = ap.parse_args()
    build(a.mtg_meta, a.audio_base, a.out_train, a.out_val,
          notice=a.notice, license_manifest=a.license_manifest)


if __name__ == "__main__":
    main()
