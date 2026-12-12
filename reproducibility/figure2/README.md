# Figure 2 UMAP comparison

The Figure 2 script uses [Zenodo v1.0.0](https://zenodo.org/records/25076582).
It is the original Figure 2 script renamed to distinguish it from the
[gene-list entry point](../../reproduce.py). The two workflows use separate
Python environments. Run these commands from the repository root.

```sh
python3.10 -m venv .venv-figure2
source .venv-figure2/bin/activate
python -m pip install -r reproducibility/figure2/requirements.txt
python reproducibility/figure2/reproduce_figure2.py --zenodo-record 25076582
```

The script downloads and verifies `figure2_assets_v1.zip`. This version contains
the prepared expression matrix for 1,138 samples and 4,098 genes, the sample
manifest and split, six fitted encoders, saved latent matrices, and the
reference UMAP coordinates. The source expression resource is
[Wang, Gao, and Schultz, Figshare Data Record 3, version 2](https://doi.org/10.6084/m9.figshare.5330593.v2).

For an offline copy of the same ZIP, use the following command.

```sh
python reproducibility/figure2/reproduce_figure2.py --mode paper \
  --assets-archive figure2_assets_v1.zip \
  --assets-sha256 739c92dd94274de58fc38eca5e0d66a76dc829c524f4613f9e60d0ae0bc4da14
```

## Read the outputs

- `results/paper/Fig2_three_way_comparison.pdf` shows recomputed UMAPs. A starts
  with the archived expression matrix and PCA. B and C start with archived
  pooled and aligned group-specific VAE embeddings. The separate encoder and
  alignment checks are reported in `results/paper/verification.json`.
- `results/paper/Fig2_reference_redraw.pdf` renders all three panels from saved
  two-dimensional coordinates.
- `results/run.json` records the seeds and package versions. In a macOS ARM64
  replay with Python 3.10.19 and the pinned dependencies, Spearman correlations
  of pairwise distances with the references were 0.9937, 0.9949, and 1.0000.
  Only panel C matched the original raw coordinates exactly.

The optional `--mode both` also audits the Figshare files. Public expression
values differ from the prepared values in the archive. The exact historical
transformation remains unresolved. Neither path retrains the VAEs.
