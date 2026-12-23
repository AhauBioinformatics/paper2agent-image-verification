# Gaps in automated verification by Paper2Agent

We studied image verification as described in the [Paper2Agent specification](https://github.com/jmiao24/Paper2Agent/blob/37ecd69be6a16e2dfdf7bc7cece39bf28187a364/agents/test-verifier-improver.md#L548-L564). Using the histone modification example from the [AlphaGenome Visualization Modality Tour](https://github.com/google-deepmind/alphagenome/blob/main/colabs/v1/visualization_modality_tour.ipynb), we examined how tissue omission and track rearrangement affect perceptual hash (pHash) distances.

## Repository structure

```text
data/            Reference images, plotting outputs, predictions and metadata
src/             Image processing, perceptual hashing and distance calculations
experiments/     Image verification experiments
visualization/   Low-frequency reconstruction and correlation analysis
results/         Experiment tables and generated files
run.py           Analysis and verification entry point
requirements.txt Python dependencies with pinned versions
```

## Installation

Use Python 3.12. Run both commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Usage

```bash
python run.py
```

The analysis runs offline from saved outputs without a GPU or API key (about 10 seconds on Windows with Python 3.12.16).

## Experiments

| Analysis | Design | Results |
| --- | --- | --- |
| [Reference comparison](experiments/reference_comparison.py) | Compare the initial output and manual rerun with both reference sets | [Reference distances](results/reference_comparison.csv) |
| [Controlled image edits](experiments/controlled_image_edits.py) | Compare 11 edits and two observed outputs | [13 conditions](results/controlled_image_edits.csv) |
| [Image variants and controls](experiments/image_variants_and_controls.py) | Evaluate 72 track variants, 500 scrambled images and 1,000 synthetic controls | [1,572 rows](results/image_variants_and_controls.csv) |

All 1,572 images were generated computationally for this single tutorial example without additional runs of Paper2Agent.

The original verification uses the minimum distance across 11 local reference images. A distance **below 20 bits** passes.

| Full-resolution output | Tracks | Histone reference | Verdict |
| --- | ---: | ---: | --- |
| Initial output | 5 | 18 bits | Pass |
| Manual rerun | 16 | 32 bits | Fail |

## Data availability

The [reference sets](data/references/) contain 11 locally rendered images and 11 images embedded in the notebook. Both outputs include [prediction arrays and track metadata](data/predictions/).

[Original images](data/images/original/) support the initial verification. Controlled comparisons and low-frequency reconstructions use [processed images](data/images/processed/) resized to 1,270 pixels wide. Resizing can change the hash.

## Acknowledgements

The analysis uses [ImageHash](https://github.com/JohannesBuchner/imagehash) and Google DeepMind’s [AlphaGenome tutorial](https://www.alphagenomedocs.com/colabs/v1/visualization_modality_tour.html). AlphaGenome outputs and derivatives are subject to the [AlphaGenome Output Terms of Use](https://deepmind.google.com/science/alphagenome/output-terms) and applicable service terms. See [NOTICE.txt](data/NOTICE.txt) for provenance and modifications.

## Contact

If you have any questions or suggestions regarding this work, please feel free to contact us:

- **Jiajie Lyu**: [jiajielyu@stu.ahau.edu.cn](mailto:jiajielyu@stu.ahau.edu.cn)
- **Zhenyu Yue**: [zhenyuyue@ahau.edu.cn](mailto:zhenyuyue@ahau.edu.cn)
