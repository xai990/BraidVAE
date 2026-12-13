# Container validation

## Current default workflow, 1-SE Ridge

On December 11, 2026 we ran the [default image](README.md) on Linux ARM64
CPU using `python3 run_container.py`. The helper supplied no model arguments,
entry point overrides or external input mounts. The image contained the
repository-root `reproduce.py` and the verified files staged from this checkout.
The container ran with networking disabled and a read-only root filesystem.

The Python environment uses Python 3.10.2, PyTorch 2.10.0+cpu, Captum 0.8.0,
scikit-learn 1.7.2, NumPy 1.26.4, SciPy 1.15.3 and pandas 2.3.3.
The installed [Python packages](validation/python_environment/pip-freeze.txt)
and [system packages](validation/python_environment/system-packages.tsv)
matched the stored manifests. The [run record](validation/ridge_1se.json)
gives the local image ID, dependency and script hashes, selected dimensions
and per-comparison checks.

| Comparison | 1-SE penalty | Validation MSE | Dimensions | Genes | Gene–dimension entries |
|---|---:|---:|---:|---:|---:|
| GTEx normal → TCGA normal | 100 | 0.059080 | 7 | 1,048 | 1,246 |
| GTEx normal → Stage I | 100 | 0.007219 | 7 | 1,028 | 1,253 |
| TCGA normal → Stage I | 74.9894 | 0.090774 | 5 | 754 | 883 |
| Stage I → Stage II | 237.137 | 0.102116 | 3 | 506 | 533 |
| Stage II → Stage III | 23.7137 | 1.025551 | 4 | 641 | 715 |

The five penalties and all 160 dimension scores agreed with the macOS
reference. The five validation MSEs matched the macOS reference to six
decimal places. Table II reports these values to four decimal places. The largest
absolute difference in the mean absolute Integrated Gradients matrix was
2.79 × 10⁻⁸. All 25 Captum spot checks passed. Every candidate set matched
Supplemental Table S1 (Jaccard 1.00 in each comparison), including all 4,630
gene–dimension memberships. The five lists contained 1,509 distinct genes
and shared 92 genes.

We also checked two earlier Linux runs that explicitly selected the Ridge
entry point in the pinned Python environment. One used the repository inputs
and the other used the manuscript Ridge companion package. The new default
image reproduced these six files byte for byte in both comparisons.

- `ridge_fit.json` and `dimension_scores.csv`
- `mean_abs_ig.npy` and `captum_checks.csv`
- `gene_lists.csv` and `gene_dimension_entries.csv`

These checks start from saved VAE representations, decoder weights, rotations
and scalers. They cover Ridge fitting, scoring, attribution and candidate
selection. Raw-expression training, UMAP and DESeq2 lie outside this run.
AMD64 and GPU execution have not been tested here.

## Historical container checks

The remainder of this page records the December 6 analysis. Its archived
inputs, run IDs and outputs refer to the earlier Informer and R images.

Validation date: 2026-12-06. Platform: **Linux ARM64, CPU**.
The historical Informer and R images were built, executed, exported, and reloaded successfully.
The validation directory contains historical build checks and package lists.
Only the Python workflows include runnable scripts and build instructions here.
The image archives are local validation artifacts, not downloads from this repository.
The preparation helper at the time was checked using both the verified local cache
and a fresh dependency download. Images rebuilt from these prepared GitHub
contexts had identical filesystem layers and runtime configurations to the images
used for the analyses (`validation/github_build_check.json`).

### Archived Informer run

One complete Python run recomputed the dimension scores, patient-based Integrated
Gradients (IG), candidate lists, supervised pseudotime, and four plots. The VAE
and Informer weights and original selection rules were unchanged. This was not
VAE retraining from expression data.

| Comparison | Selected dimensions | Candidate genes | Gene–dimension entries |
|---|---:|---:|---:|
| GTEx normal → TCGA normal | 7 | 1,048 | 1,246 |
| GTEx normal → Stage I | 7 | 1,028 | 1,253 |
| TCGA normal → Stage I | 5 | 754 | 883 |
| Stage I → Stage II | 3 | 506 | 533 |
| Stage II → Stage III | 4 | 641 | 715 |

All five dimension sets, all five gene sets, and all 4,630 gene–dimension
memberships matched the reference. The union contained 1,509 genes, with 92
shared by all five comparisons. The heatmap's ordered 25 genes and five dimensions
also matched. Relative to the macOS reference, maximum absolute differences were:

- Dimension importance: **1.1921 × 10⁻⁷**.
- Aggregated mean absolute IG: **2.7940 × 10⁻⁸**.
- Supervised pseudotime: **1.1102 × 10⁻¹⁶**.

See `validation/python_run_01_comparison.json` for the numerical and set checks.
The regenerated plots were rendered and visually inspected; they did not replace
the manuscript's archived figures.

### Archived R and DESeq2 run

This section reports historical results only. The R scripts and container build
files are maintained locally. This run used the stricter curation protocol. The main analysis
uses 1,129 matched records. The checks below cover the earlier R run only and
do not validate Table VII or Supplemental Table S7.

The analysis reconstructed the curated cohort of **1,123 samples from 1,017
donors**, with group sizes 89, 109, 157, 549, and 219. BRAID gene lists were used
for overlap annotation after DESeq2 fitting, not as the gene universe for fitting.

| Comparison | Source/target n | Tested genes | DEGs | BRAID DEGs / set |
|---|---:|---:|---:|---:|
| GTEx normal → TCGA normal | 89 / 109 | 15,834 | 12,750 | 801 / 1,048 |
| GTEx normal → Stage I | 89 / 157 | 16,033 | 13,710 | 871 / 1,028 |
| TCGA normal → Stage I | 109 / 157 | 16,018 | 12,928 | 587 / 754 |
| Stage I → Stage II | 157 / 549 | 16,486 | 2,191 | 84 / 506 |
| Stage II → Stage III | 549 / 219 | 16,232 | 1,928 | 87 / 641 |

All **80,603 gene–comparison records** were checked against the curated reference.
The sample crosswalk, exclusions, summary counts, DEG sets, and BRAID DEG sets
matched. Continuous statistics were not all bitwise identical across platforms:

| Statistic | Maximum absolute difference from macOS reference |
|---|---:|
| baseMean | 1.0477 × 10⁻⁹ |
| log2FoldChange | 1.9881 × 10⁻⁵ |
| lfcSE | 1.3035 × 10⁻⁵ |
| Wald statistic | 6.1589 × 10⁻⁴ |
| p-value | 7.4695 × 10⁻⁵ |
| BH-adjusted p-value | 1.3131 × 10⁻⁴ |

Some values did not meet `rtol=1e-6, atol=1e-8`; nevertheless, **no DEG or BRAID
DEG classification changed** at the specified adjusted-p threshold. Two independent
R runs within the same fixed Linux image produced identical numerical values and
uncompressed contents for all **29 compared output tables**.

See `validation/r_run_01_comparison.json`, `validation/r_core_checks.json`, and
`validation/r_container_repeat.json`.

### UMAP in the archived Informer run

The Linux UMAP coordinates differed from the macOS reference. Their pairwise
distance Spearman correlation was **0.9326**, normalized Procrustes disparity
**0.0867**, and mean 15-neighbor overlap **0.6535**. Procrustes was used only to
measure geometric differences; neither output was modified to improve agreement.

An independent fresh-process UMAP calculation within the fixed Linux image was
bitwise identical to the UMAP from the complete Python run. This is a repeated
UMAP check, not a second complete IG run. UMAP is visualization-only and does not
enter dimension or gene selection. These checks therefore reproduce the core
candidate selections without claiming identical coordinates or pixels across
operating systems. See `validation/umap_cross_platform.json` and the UMAP repeat
result in `validation/python_run_01_comparison.json`.

The verified scope is Linux ARM64 CPU execution from the stated saved inputs.
AMD64, GPU execution, complete VAE retraining, and renewed ToppGene or STRING
queries were not evaluated by these container runs.
