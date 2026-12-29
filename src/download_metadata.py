"""Download BBBC021 metadata (not images) and build the labelled manifest.

Why this exists
---------------
Only 38 of the 113 compounds have a mechanism-of-action (MoA) label, at
specific concentrations. Downloading plates blindly would pull ~41 GB,
most of it unlabelled. So we first download the two small metadata files,
join them, and write a manifest: the exact fields of view we actually need.

Plate choice
------------
Each labelled compound was imaged on 3 replicate plates in the same week.
Taking one replicate plate per compound group keeps all 38 compounds and
all 12 MoA classes with 17 plates instead of 55. DMSO and taxol 0.3 uM
are plate controls present on every plate, so they are excluded from the
training manifest (taxol at 1 and 3 uM is a labelled treatment and stays).

Run:  python src/download_metadata.py
Out:  data/metadata/BBBC021_v1_image.csv
      data/metadata/BBBC021_v1_moa.csv
      data/manifest.csv   (one row per labelled field of view)
"""
import csv
import urllib.request
from pathlib import Path

BASE = "https://data.broadinstitute.org/bbbc/BBBC021"
FILES = ["BBBC021_v1_image.csv", "BBBC021_v1_moa.csv"]

# One replicate plate per compound group: all 38 labelled compounds,
# all 12 MoA classes, 408 fields of view. See EDA-notes.md.
PLATES = [
    "Week1_22123", "Week1_22361", "Week2_24121", "Week2_24361",
    "Week3_25421", "Week3_25681", "Week4_27481", "Week4_27801",
    "Week5_28901", "Week6_31641", "Week7_34341", "Week7_34661",
    "Week8_38203", "Week8_38341", "Week9_39206", "Week9_39282",
    "Week10_40111",
]


def download(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = dest / name
        if target.exists():
            print(f"already have {target}")
            continue
        print(f"downloading {BASE}/{name}")
        urllib.request.urlretrieve(f"{BASE}/{name}", target)


def build_manifest(meta_dir: Path, out: Path) -> list[dict]:
    with open(meta_dir / "BBBC021_v1_moa.csv", newline="") as f:
        moa = {(r["compound"], float(r["concentration"])): r["moa"]
               for r in csv.DictReader(f)}

    rows = []
    with open(meta_dir / "BBBC021_v1_image.csv", newline="") as f:
        for r in csv.DictReader(f):
            compound = r["Image_Metadata_Compound"]
            conc = float(r["Image_Metadata_Concentration"])
            plate = r["Image_Metadata_Plate_DAPI"]
            label = moa.get((compound, conc))
            if label is None or plate not in PLATES:
                continue
            if compound == "DMSO" or (compound == "taxol" and conc == 0.3):
                continue  # plate controls, not training classes
            rows.append({
                "plate": plate,
                "well": r["Image_Metadata_Well_DAPI"],
                "compound": compound,
                "concentration": conc,
                "moa": label,
                "file_dapi": r["Image_FileName_DAPI"],
                "file_tubulin": r["Image_FileName_Tubulin"],
                "file_actin": r["Image_FileName_Actin"],
            })

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    meta = root / "data" / "metadata"
    download(meta)
    rows = build_manifest(meta, root / "data" / "manifest.csv")
    compounds = {r["compound"] for r in rows}
    classes = {r["moa"] for r in rows}
    print(f"manifest: {len(rows)} fields of view, "
          f"{len(compounds)} compounds, {len(classes)} MoA classes, "
          f"{len(PLATES)} plates")
    assert len(compounds) == 38 and len(classes) == 12, "manifest drifted"
