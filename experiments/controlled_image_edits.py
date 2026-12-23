"""Compare 11 edits and two observed renderings."""

from src.image_similarity import compare
from src.image_transformation import (
    compose_tracks,
    recolor_viridis_like,
    remove_tss_lines,
    wipe_left_labels,
)
from src.perceptual_hash import phash
from src.preprocessing import GENERATED, RESULTS, image, save


def run(references):
    img_a = image("histone_reference")
    img_b = image("initial_output")
    img_c = image("manual_rerun")
    target = phash(img_a)
    p_by_tis = compose_tracks(
        img_a, [0, 3, 6, 9, 12, 15, 1, 4, 7, 10, 13, 2, 5, 8, 11, 14]
    )
    p_1sig = compose_tracks(img_a, [2, 5, 8, 11, 14])

    conditions = [
        (
            "01_No_TSS_lines",
            "incomplete",
            "No TSS lines",
            3,
            True,
            False,
            False,
            remove_tss_lines(img_a),
        ),
        (
            "02_No_text_labels",
            "incomplete",
            "No text labels",
            3,
            True,
            True,
            False,
            wipe_left_labels(img_a),
        ),
        (
            "03_Drop_1_tissue",
            "incomplete",
            "Omit transverse colon",
            2,
            True,
            True,
            False,
            compose_tracks(img_a, [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15]),
        ),
        (
            "04_No_H3K9ac",
            "incomplete",
            "No H3K9ac",
            3,
            False,
            True,
            False,
            compose_tracks(img_a, list(range(15))),
        ),
        (
            "05_Sigmoid_only",
            "incomplete",
            "Sigmoid only",
            1,
            False,
            True,
            False,
            p_1sig,
        ),
        (
            "06_Sigmoid_no_TSS",
            "incomplete",
            "Sigmoid, no TSS",
            1,
            False,
            False,
            False,
            remove_tss_lines(p_1sig),
        ),
        (
            "07_Mucosa_only",
            "incomplete",
            "Mucosa only",
            1,
            True,
            True,
            False,
            compose_tracks(img_a, [0, 3, 6, 9, 12, 15]),
        ),
        (
            "08_initial_output",
            "incomplete",
            "Initial output",
            1,
            False,
            False,
            False,
            img_b,
        ),
        (
            "09_Viridis_palette",
            "complete",
            "Recolour tracks",
            3,
            True,
            True,
            False,
            recolor_viridis_like(img_a),
        ),
        (
            "10_By_tissue_only",
            "complete",
            "By tissue only",
            3,
            True,
            True,
            True,
            p_by_tis,
        ),
        (
            "11_By_tissue_style",
            "complete",
            "By tissue + style",
            3,
            True,
            False,
            True,
            recolor_viridis_like(remove_tss_lines(p_by_tis)),
        ),
        (
            "12_Reverse_marks",
            "complete",
            "Reverse marks",
            3,
            True,
            True,
            True,
            compose_tracks(
                img_a, [15, 12, 13, 14, 9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2]
            ),
        ),
        ("13_manual_rerun", "complete", "Manual rerun", 3, True, False, True, img_c),
    ]

    folder = GENERATED / "controlled_image_edits"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (key, group, label, tissues, k9, tss, reordered, img) in enumerate(
        conditions, 1
    ):
        img.save(folder / f"{key}.png")
        rows.append(
            dict(
                row=i,
                condition=label,
                source="observed" if i in (8, 13) else "edited",
                group=group,
                tissues=tissues,
                has_h3k9ac=k9,
                has_tss=tss,
                reordered=reordered,
                **compare(phash(img), target, references),
            )
        )
    save(RESULTS / "controlled_image_edits.csv", rows)
    return rows
