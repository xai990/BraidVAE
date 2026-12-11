# Reproduce the BRAID-VAE gene lists with seed-0 MLPs

This CPU workflow uses archived native and aligned VAE representations, the
five VAE checkpoints, saved rotations, and the historical 759/379 split. The
five complete VAE checkpoints are in `inputs/`. Supply the local input bundle
containing the remaining matrices, scalers, ordered genes, verification
references, and checksums.

From the repository root:

```sh
unzip /path/to/mlp_local_inputs.zip -d .
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproducibility/mlp/requirements.txt
python reproduce.py
```

The local archive extracts alongside the published checkpoints under
`reproducibility/mlp/`. To use a complete asset directory elsewhere, pass
`--assets PATH`. The default output directory is `results/mlp_reproduction`.
Use `--outdir PATH` for a separate empty directory.

Each transition MLP is initialized with seed 0 and trained for 1,000 full-batch
Adam epochs (learning rate 0.001, weight decay 0.0001) on standardized
five-neighbor training target centroids. The saved seed-0 checkpoints in the
local bundle serve as verification references. Seed 0 was selected retrospectively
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
