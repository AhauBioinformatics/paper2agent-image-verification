"""Load study inputs and write consistently ordered tables."""

import csv
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
GENERATED = RESULTS / "generated"
SAMPLES = ("histone_reference", "initial_output", "manual_rerun")


def image(name, version="processed"):
    with Image.open(DATA / "images" / version / f"{name}.png") as source:
        return source.convert("RGB")


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
