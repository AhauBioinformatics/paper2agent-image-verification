"""Generate tissue variants, scrambled images and independent synthetic controls."""

import itertools

import numpy as np
from PIL import Image

from src.image_similarity import compare
from src.image_transformation import (
    FOOTER_Y,
    HEADER_H,
    make_unrelated_null_image,
    remove_tss_lines,
    track_bounds,
)
from src.perceptual_hash import phash
from src.preprocessing import GENERATED, RESULTS, image, save

T_SETS = {0: [0, 3, 6, 9, 12, 15], 1: [1, 4, 7, 10, 13], 2: [2, 5, 8, 11, 14]}
T_NAMES = {0: "mucosa", 1: "transverse", 2: "sigmoid"}


def run(references):
    images = GENERATED / "variants"
    images.mkdir(parents=True, exist_ok=True)
    img_a = image("histone_reference")
    target = phash(img_a)
    img_a_notss = remove_tss_lines(img_a)

    w_img, h_img = img_a.size
    hdr = {
        1: img_a.crop((0, 0, w_img, HEADER_H)),
        0: img_a_notss.crop((0, 0, w_img, HEADER_H)),
    }
    ftr = {
        1: img_a.crop((0, FOOTER_Y, w_img, h_img)),
        0: img_a_notss.crop((0, FOOTER_Y, w_img, h_img)),
    }
    strips = {
        1: [
            img_a.crop((0, track_bounds(k)[0], w_img, track_bounds(k)[1]))
            for k in range(16)
        ],
        0: [
            img_a_notss.crop((0, track_bounds(k)[0], w_img, track_bounds(k)[1]))
            for k in range(16)
        ],
    }

    def fast_compose(tss_flag: int, order: list[int]) -> Image.Image:
        th = sum(strips[tss_flag][k].size[1] for k in order)
        dst = Image.new(
            "RGB", (w_img, HEADER_H + th + (h_img - FOOTER_Y)), (255, 255, 255)
        )
        dst.paste(hdr[tss_flag], (0, 0))
        cy = HEADER_H
        for k in order:
            st = strips[tss_flag][k]
            dst.paste(st, (0, cy))
            cy += st.size[1]
        dst.paste(ftr[tss_flag], (0, cy))
        return dst

    rows = []

    def record(group, key, img, matched=False):
        img.save(images / f"{len(rows) + 1:04d}.png")
        rows.append(
            dict(
                group=group,
                variant=key,
                matched=matched,
                **compare(phash(img), target, references),
            )
        )

    for size in (1, 2):
        for subset in itertools.combinations(range(3), size):
            order = sorted(k for t in subset for k in T_SETS[t])
            label = "+".join(T_NAMES[t] for t in subset)
            for tss in (1, 0):
                key = f"{label}_{'TSS' if tss else 'noTSS'}"
                record("1–2 tissues omitted", key, fast_compose(tss, order), bool(tss))

    rng = np.random.default_rng(42)
    seen = set()
    for tissues in itertools.permutations(range(3)):
        label = "-".join(T_NAMES[t] for t in tissues)
        order = [k for t in tissues for k in T_SETS[t]]
        for tss in (1, 0):
            seen.add((tss, tuple(order)))
            key = f"{label}_{'TSS' if tss else 'noTSS'}"
            record("All 16 tracks by tissue", key, fast_compose(tss, order), bool(tss))
        added = 0
        while added < 8:
            marks = rng.permutation(6).tolist()
            order = [
                3 * m + t for t in tissues for m in marks if 3 * m + t in T_SETS[t]
            ]
            config = (1, tuple(order))
            if config in seen:
                continue
            seen.add(config)
            added += 1
            record(
                "All 16 tracks by tissue",
                f"{label}_mperm{added}",
                fast_compose(1, order),
            )

    # Use a single stream across the two control groups.
    rng_null = np.random.default_rng(20260401)
    ref_32 = np.array(
        img_a.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.uint8
    )
    for i in range(1, 501):
        mat = ref_32.copy()
        perm = rng_null.permutation(np.arange(2, 30))
        for dst_r, src_r in zip(range(2, 30), perm):
            mat[dst_r, 6:] = np.roll(ref_32[src_r, 6:], int(rng_null.integers(0, 26)))

        record(
            "Scrambled reference images", f"scrambled_32x32_{i}", Image.fromarray(mat)
        )
    for i in range(1, 1001):
        record(
            "Unrelated synthetic images",
            f"synthetic_unrelated_{i}",
            make_unrelated_null_image(rng_null),
        )
    save(RESULTS / "image_variants_and_controls.csv", rows)
    save(GENERATED / "matched_comparison.csv", [r for r in rows if r["matched"]])
    return rows
