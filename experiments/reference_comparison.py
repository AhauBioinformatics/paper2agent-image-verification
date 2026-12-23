"""Compare saved outputs with local and notebook reference sets."""

import csv

import numpy as np

from src.image_similarity import compare
from src.perceptual_hash import phash
from src.preprocessing import DATA, GENERATED, RESULTS, SAMPLES, image, save


def predictions(sample):
    path = DATA / "predictions" / sample
    values = np.load(path / "chip_histone.npy", allow_pickle=False)
    with (path / "chip_histone_metadata.csv").open(encoding="utf-8-sig") as f:
        names = [r["name"] for r in csv.DictReader(f)]
    if values.shape != (8192, len(names)) or len(names) != len(set(names)):
        raise ValueError(f"Unexpected array shape or duplicated tracks for {sample}")
    return dict(zip(names, values.T))


def run(references):
    initial, rerun = map(predictions, SAMPLES[1:])
    if len(initial) != 5 or len(rerun) != 16 or not initial.keys() <= rerun.keys():
        raise ValueError("Expected five shared tracks and sixteen rerun tracks")
    tracks = [
        {
            "track_name": k,
            "values": len(v),
            "max_absolute_difference": float(np.max(abs(v - rerun[k]))),
            "identical": bool(np.array_equal(v, rerun[k])),
        }
        for k, v in initial.items()
    ]
    save(GENERATED / "shared_tracks.csv", tracks)
    rows, details = [], []
    for version in ("original", "processed"):
        target = phash(image(SAMPLES[0], version))
        for name in SAMPLES:
            h = phash(image(name, version))
            scores = compare(h, target, references)
            rows.append(
                dict(
                    version=version,
                    sample=name,
                    phash_hex=str(h),
                    **scores,
                    **{
                        f"{s}_histone_bits": int(h - refs["55"])
                        for s, refs in references.items()
                    },
                )
            )
            for source, refs in references.items():
                for cell, ref in refs.items():
                    details.append(
                        {
                            "version": version,
                            "sample": name,
                            "reference_set": source,
                            "cell": cell,
                            "reference_hash": str(ref),
                            "distance_bits": int(h - ref),
                        }
                    )
    save(RESULTS / "reference_comparison.csv", rows)
    save(GENERATED / "all_distances.csv", details)
    save(
        GENERATED / "reference_pairs.csv",
        [
            {"cell": k, "local_vs_notebook_bits": int(v - references["notebook"][k])}
            for k, v in references["local"].items()
        ],
    )
    return rows, tracks
