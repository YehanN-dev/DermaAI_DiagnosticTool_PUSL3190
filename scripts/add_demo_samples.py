"""Copy one test image per class into the public demo.

The choice is fixed: the first image ID of each class in the test split, whether or not the
model gets it right. Do not swap in images because they look better.

    python scripts/add_demo_samples.py path/to/dataset_extracted
"""
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def choose(rows):
    first = {}
    for row in sorted(rows, key=lambda r: r["image_id"]):
        first.setdefault(row["dx"], row["image_id"])
    return dict(sorted(first.items()))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    found = {p.stem: p for p in Path(sys.argv[1]).rglob("ISIC_*.jpg")}
    with (ROOT / "outputs/splits/test_metadata.csv").open(newline="", encoding="utf-8-sig") as f:
        chosen = choose(csv.DictReader(f))
    folder = ROOT / "flask_app/static/samples"
    folder.mkdir(parents=True, exist_ok=True)
    for label, image_id in chosen.items():
        shutil.copy2(found[image_id], folder / f"{image_id}.jpg")
        print(label, image_id)
