"""Render the greyscale inputs and DCT reconstructions on a common intensity scale."""

import numpy as np
from PIL import Image

from src.perceptual_hash import decompose
from src.preprocessing import GENERATED, SAMPLES, image, save


def run():
    folder = GENERATED / "frequency"
    folder.mkdir(parents=True, exist_ok=True)
    components = [decompose(image(name)) for name in SAMPLES]
    lo = min(rec.min() for _, _, rec in components)
    hi = max(rec.max() for _, _, rec in components)
    rows, bits = [], []
    for sample, (grey, block, rec) in zip(SAMPLES, components, strict=True):
        grey.save(folder / f"{sample}_grey.png")
        scaled = np.clip(np.round((rec - lo) / (hi - lo) * 255), 0, 255).astype(
            np.uint8
        )
        Image.fromarray(scaled).save(folder / f"{sample}_reconstruction.png")

        def correlation(a, b):
            return round(
                float(np.corrcoef(np.asarray(a).ravel(), np.asarray(b).ravel())[0, 1]),
                4,
            )

        rows.append(
            {
                "sample": sample,
                "grey_r": correlation(components[0][0], grey),
                "reconstruction_r": correlation(components[0][2], rec),
            }
        )
        for index, value in enumerate(block.flat):
            bits.append(
                {
                    "sample": sample,
                    "bit_index": index,
                    "row": index // 8,
                    "column": index % 8,
                    "centered_coefficient": f"{value:.2f}",
                    "bit": int(value > 0),
                    "differs_from_reference": int(
                        (value > 0) != (components[0][1].flat[index] > 0)
                    ),
                }
            )
    save(folder / "correlations.csv", rows)
    save(folder / "hash_bits.csv", bits)
    return rows
