# Historical seed-0 MLP reproduction

For the current manuscript, use the [1-SE Ridge workflow](../ridge_1se/README.md).
The saved VAE inputs in this directory are shared by both workflows.

This CPU workflow uses the bundled native and aligned VAE representations, five
VAE checkpoints, saved rotations and scalers, and the historical 759/379 split.
The latent matrices use sequential sample IDs and preserve the original row order,
group labels, split assignments, and numeric values. `manifest.json` pins the
inputs and verification references by SHA-256.

```sh
git clone https://github.com/xai990/BraidVAE.git
cd BraidVAE
git checkout c5e0b937d5f42025348d4b0db75f653b1218f333
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproducibility/mlp/requirements.txt
python reproduce.py
```

The default output directory is `results/mlp_reproduction`. Use
`--outdir PATH` for a separate empty directory, or `--assets PATH`
to use a complete asset directory elsewhere.

Each transition MLP is initialized with seed 0 and trained for 1,000 full-batch
Adam epochs (learning rate 0.001, weight decay 0.0001) on standardized
five-neighbor training target centroids. The saved seed-0 checkpoints in the
reference directory serve as verification references. Seed 0 was selected retrospectively
from the three evaluated MLP runs to match the paper's gene lists.

The script scores dimensions with the trained MLP and the original single-nearest
target scoring rule. It then computes patient-based Integrated Gradients through
the VAE decoders with inverse alignment. Dimensions and genes use the original
strict mean plus one and mean plus two population standard deviation thresholds,
respectively.

`gene_lists.csv` contains the five deduplicated lists.
`gene_dimension_entries.csv` reports the selected transition–dimension–gene
entries and their attributions. `verification.json` compares the gene sets,
gene–dimension entries, MLP weights, and IG values with the local references.
The script exits with an error if any gene set or gene–dimension entry differs.
