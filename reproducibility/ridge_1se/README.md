# Reproduce the paper gene lists with 1-SE Ridge

The [Docker instructions](../docker/README.md) run the same entry point by
default on Linux ARM64 CPU. For a local Python 3.10 environment, start with
a fresh clone and run the following commands.

```sh
git clone https://github.com/xai990/BraidVAE.git
cd BraidVAE
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproducibility/ridge_1se/requirements.txt
python reproduce.py
```

The entry point reuses the native and aligned VAE representations, the five VAE
checkpoints, the saved alignment matrices and scalers, and the 759/379 split in
[`reproducibility/mlp/`](../mlp/). Its manifest checksums cover the saved inputs
and the verification references. The workflow starts from those saved VAE
representations and trained decoders.

For each comparison, Ridge is fitted to standardized five-neighbor training
centroids. The penalty is the largest value whose mean leave-one-out error on
training sources is within one standard error of the minimum, with the standard
error measured at that minimum. The fitted models supply the prediction-error
term for latent-dimension scoring. Patient-based Integrated Gradients are then
recomputed through the decoders with inverse alignment. Dimensions and genes
are screened with the original mean-plus-one and mean-plus-two population SD
cutoffs, respectively.

The default output directory is `results/ridge_1se_reproduction`. Use
`--outdir PATH` for a separate empty output directory or `--assets PATH` for an
alternate directory containing the manifest and inputs.

| File | Contents |
| --- | --- |
| `ridge_fit.json` | Selected penalties and validation MSE for the five comparisons |
| `dimension_scores.csv` | All 160 scores, thresholds, and selected dimensions |
| `gene_lists.csv` | Five deduplicated gene lists |
| `gene_dimension_entries.csv` | All selected gene–dimension entries and attribution scores |
| `verification.json` | Gene-set, gene–dimension, and attribution agreement with the paper references |

The script checks the paper references after prediction and selection. It exits
with an error if any gene list or gene–dimension membership differs. The expected
gene counts are 1,048, 1,028, 754, 506, and 641 in manuscript order, with
4,630 gene–dimension entries in total.
