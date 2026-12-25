"""Download the seven demo images from the ISIC Archive.

The choice is fixed: the first image ID of each class in the test split, whether or not the
model gets it right. Do not swap in images because they look better.

    python scripts/fetch_demo_samples.py flask_app/static/samples
"""
import csv
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.isic-archive.com/api/v2/images/{}/"
# Written out so that the Docker build does not need the split files. A test checks it against them.
SAMPLES = {
    "akiec": "ISIC_0024372", "bcc": "ISIC_0024332", "bkl": "ISIC_0024338", "df": "ISIC_0025594",
    "mel": "ISIC_0024310", "nv": "ISIC_0024317", "vasc": "ISIC_0024370",
}
ALLOWED_LICENCES = {"CC-0", "CC-BY", "CC-BY-NC"}


def choose(rows):
    first = {}
    for row in sorted(rows, key=lambda r: r["image_id"]):
        first.setdefault(row["dx"], row["image_id"])
    return dict(sorted(first.items()))


def get(url):
    with urllib.request.urlopen(url, timeout=60) as reply:
        return reply.read()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    listing = []
    for label, image_id in sorted(SAMPLES.items(), key=lambda item: item[1]):    # Not grouped by diagnosis
        record = json.loads(get(API.format(image_id)))
        licence = record["copyright_license"]
        if licence not in ALLOWED_LICENCES:
            sys.exit(f"{image_id} has the licence {licence}, so it cannot be used")
        (folder / f"{image_id}.jpg").write_bytes(get(record["files"]["full"]["url"]))
        listing.append({"id": image_id, "recorded": label, "licence": licence, "credit": record["attribution"]})
        print(image_id, label, licence)
    (folder / "samples.json").write_text(json.dumps(listing, indent=2))
