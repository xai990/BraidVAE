# Reproduce the five gene lists and Supplemental Table S10

Use the repository root as the working directory. The gene-list workflow
starts from fixed VAE representations, alignment parameters, and five trained
VAE checkpoints. It fits the five 1-SE Ridge predictors and recomputes
Integrated Gradients (IG) on CPU.

## Inputs and installation

Running `python reproduce.py` downloads `braid_vae_ridge_inputs_v1.zip`
from [Zenodo v1.1.0](https://doi.org/10.5281/zenodo.25134210) without a login.
The expected SHA-256 is
`0eb1f96e2a72af89c326ffd4375d0ba0e0d3f676d3bd2e35fc8d3af12855aa6f`.
The script verifies the ZIP and individual manifest entries before loading
the weights. A download failure ends the run without falling back to other
local checkpoints. An empty output directory is required for each new run.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproducibility/ridge_1se/requirements.txt
python reproduce.py
```

For a ZIP downloaded from Zenodo, run the following command with its path.

```sh
python reproduce.py --assets-archive /path/to/braid_vae_ridge_inputs_v1.zip
```

The script also accepts an explicit trusted directory via `--assets PATH`.
The [offline Docker build](../docker/README.md) uses this option for its
prepackaged copy of the same inputs.

## Selection and checks

The 759 training and 379 validation samples retain their recorded split. For
each comparison, the predictor fits standardized five-neighbor training
centroids. Leave-one-out cross-validation uses only training sources. Ridge
uses the largest penalty whose mean error is within one standard error of the
minimum, with the standard error evaluated at that minimum. The fitted model
supplies the prediction-error term for dimension scoring. Decoder IG uses the
inverse alignment to map the aligned input into native coordinates.

For each comparison the script retains dimensions with scores above the mean
plus one population SD. It averages absolute IG within each group and then
across the five groups. Within each selected dimension it retains genes with
scores above the mean plus two population SDs. The reference gene lists are
used to check the selections after computation.

The default directory is `results/ridge_1se_reproduction`. Use `--outdir PATH`
to choose another directory.

| File | Contents |
| --- | --- |
| `ridge_fit.json` | Selected penalties and validation MSE for the five comparisons |
| `dimension_scores.csv` | All 160 scores, thresholds, and selections |
| `gene_lists.csv` | Five deduplicated gene lists |
| `gene_dimension_entries.csv` | Selected gene–dimension entries and attribution scores |
| `verification.json` | Comparison with reference gene lists, memberships, and mean absolute IG |

The script exits with an error if a gene list or gene–dimension membership
differs. The expected counts in manuscript order are 1,048, 1,028, 754, 506,
and 641 genes. The five lists contain 1,509 distinct genes and 4,630
gene–dimension entries.

## Supplemental Table S10

```sh
python fixed_vae_permutations.py
```

The fixed-VAE analysis uses the same Ridge inputs plus the sample design from
[Zenodo v1.0.0](https://zenodo.org/records/25076582). For a local copy of both archives, run

```sh
python fixed_vae_permutations.py \
  --assets-archive /path/to/braid_vae_ridge_inputs_v1.zip \
  --zenodo-zip /path/to/figure2_assets_v1.zip
```

The program verifies the original sample order and reconstructs donor blocks
locally. It keeps the VAE coordinates, weights, alignment, and sample-level
decoder attributions fixed. For each comparison it generates 1,000 restricted
label permutations. Donors with a single eligible label exchange labels with
donors having the same split composition. For donors with mixed labels, the
shuffle takes place within donor and split. The two tumor-stage comparisons
share the same three-stage permutations. Each draw uses a deterministic
stream number and draw index. No donor crosswalk is exported.

The statistic is the maximum standardized gene attribution across selected
dimensions. The joint test repeats dimension selection and attribution
regrouping. Two controls vary one component at a time. Empirical upper-tail
probabilities include an add-one correction. Benjamini–Hochberg adjustment
is applied separately over 4,098 genes per comparison and test. This
conditional analysis leaves upstream representation learning fixed.

The outputs under `results/fixed_vae_permutations` include the verified
observed run, `Supplemental_Table_S10_summary.csv` and
`Supplemental_Table_S10_gene_statistics.csv`. For the joint test, 352, 306,
163, 83, and 103 genes in the corresponding S1 lists have adjusted p < 0.05.
There are 655 distinct genes across these overlaps. Reduce `--jobs` from
four if needed. Runs with fewer than 1,000 permutations use a pilot filename.
