"""Score fixed-reference and nearest-reference comparisons separately."""

from PIL import Image

from src.perceptual_hash import phash
from src.preprocessing import DATA, image

THRESHOLD = 20


def verdict(distance):
    return "PASS" if distance < THRESHOLD else "FAIL"


def load_references():
    sets = {}
    for name in ("local", "notebook"):
        hashes = {}
        for path in sorted((DATA / "references" / name).glob("cell_*.png")):
            with Image.open(path) as img:
                hashes[path.stem.split("_")[1]] = phash(img.convert("RGB"))
        sets[name] = hashes
    if len(sets["local"]) != 11 or sets["local"].keys() != sets["notebook"].keys():
        raise ValueError("Expected the same 11 cells in each reference set")
    if sets["local"]["55"] != phash(image("histone_reference", "original")):
        raise ValueError("Local cell 55 differs from the original histone reference")
    return sets


def compare(h, target, references):
    distance = int(h - target)
    row = {"target_bits": distance, "target_verdict": verdict(distance)}
    for name, hashes in references.items():
        distances = {cell: int(h - ref) for cell, ref in hashes.items()}
        minimum = min(distances.values())
        row[f"{name}_min_bits"] = minimum
        row[f"{name}_nearest_cells"] = ",".join(
            c for c in distances if distances[c] == minimum
        )
        row[f"{name}_verdict"] = verdict(minimum)
    return row
