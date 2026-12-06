# Container validation

Validation date: 2026-12-06. Platform: **Linux ARM64, CPU**.
The two Docker images were built, executed, exported, and reloaded successfully.
The recipes and installed environments are recorded in `validation/`.
The image archives are local validation artifacts, not downloads from this repository.
The published preparation helper was checked using both the verified local cache
and a fresh dependency download. Images rebuilt from these prepared GitHub
contexts had identical filesystem layers and runtime configurations to the images
used for the analyses (`validation/github_build_check.json`).

## Python: saved representations and trained weights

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

## R: curated cohort and DESeq2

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

## UMAP and the scope of determinism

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
