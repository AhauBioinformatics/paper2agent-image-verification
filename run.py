"""Reproduce saved-image analyses and verify the calculated measurements."""

import hashlib

from experiments import (
    controlled_image_edits,
    image_variants_and_controls,
    reference_comparison,
)
from src.image_similarity import load_references
from visualization import frequency_analysis

# Study source data fingerprints. Each UTF-8 line is the row or variant ID
# followed by target distance, notebook minimum and cells, local minimum and
# cells. Join fields with | and records with LF, without a trailing newline.
EXPECTED = {
    "row": "269f4372a062925e19eb1ea2d58cdcfad960ebd4dd9075b52c84bda06c87b014",
    "variant": "553167bca68dded86fc53474eaa8a948c9c18c56088c81d40b69b9c2019e1b0c",
}


def verify(rows, key, count):
    keys = [
        key,
        "target_bits",
        "notebook_min_bits",
        "notebook_nearest_cells",
        "local_min_bits",
        "local_nearest_cells",
    ]
    records = ["|".join(str(row[k]) for k in keys) for row in rows]
    digest = hashlib.sha256("\n".join(records).encode()).hexdigest()
    if len(rows) != count or digest != EXPECTED[key]:
        raise SystemExit(f"Source data mismatch in {key} measurements")


def main():
    refs = load_references()
    print("Comparing full-resolution and processed images...")
    metrics, tracks = reference_comparison.run(refs)
    correlations = frequency_analysis.run()
    print("Evaluating controlled edits and observed outputs...")
    edits = controlled_image_edits.run(refs)
    print("Generating track variants and controls...")
    variants = image_variants_and_controls.run(refs)

    scores = [
        (r["local_min_bits"], r["local_verdict"])
        for r in metrics
        if r["version"] == "original" and r["sample"] != "histone_reference"
    ]
    if scores != [(18, "PASS"), (20, "FAIL")] or not all(
        t["identical"] for t in tracks
    ):
        raise SystemExit(
            "Original outputs or shared track values differ from the study"
        )
    if [r["reconstruction_r"] for r in correlations] != [1.0, 0.6467, 0.1583]:
        raise SystemExit("Unexpected low-frequency correlations")
    verify(edits, "row", 13)
    verify(variants, "variant", 1572)
    print(
        "Checks passed for shared tracks, correlations, 13 conditions and 1,572 variants and controls."
    )


if __name__ == "__main__":
    main()
