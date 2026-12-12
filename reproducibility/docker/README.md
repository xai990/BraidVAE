# Reproduce the five gene lists with 1-SE Ridge

The default Python image runs [the repository entry point](../../reproduce.py).
It selects a Ridge penalty for each comparison using training-source
leave-one-out errors and the one-standard-error rule. It recomputes dimension
scores, patient-based Integrated Gradients (IG) and gene lists, then checks the
lists and gene–dimension memberships against the bundled paper references.

## Run from a fresh clone

The tested platform is **Linux ARM64 CPU**. Use Docker with BuildKit and
Python 3.10 or newer on the host. The preparation and launch helpers use only
the Python standard library. The initial checkout, locked wheels and base
image require network access or a populated cache. The model run is offline.

```bash
git clone https://github.com/xai990/BraidVAE.git
cd BraidVAE/reproducibility/docker
python3 prepare.py
docker build --platform linux/arm64 --network none -t braid-python:ridge-1se python
python3 run_container.py
```

`python3 run_container.py python` selects the same image. The helper supplies
a read-only root filesystem, temporary scratch space, no network and a writable
output mount. It uses the image's default command. The full IG calculation
takes time. To check progress, read `runs/python/run_01/container.log`.

For a second run, choose a new output directory.

```bash
python3 run_container.py --run-name run_02
```

The helper refuses to overwrite a nonempty run. From the same directory, the
equivalent direct command for a separate run is

```bash
mkdir direct-output
docker run --rm --platform linux/arm64 --network none --read-only \
  --tmpfs /tmp:rw,exec,size=1g --cap-drop ALL --security-opt no-new-privileges \
  -v "$PWD/direct-output:/outputs" braid-python:ridge-1se
```

The image writes to `/outputs/results` by default. This direct invocation puts
the files in `direct-output/results/`. Build the image locally using the commands
above. The tag identifies a local build.

## Inputs and build

`prepare.py` reads the shared [input manifest](../mlp/manifest.json), verifies
SHA-256 hashes and stages 18 input files and three reference files under
`python/ridge/` together with the checkout's `reproduce.py`. The directory name
`reproducibility/mlp/` reflects where these shared inputs were originally
published. The Ridge image excludes the MLP checkpoints and the archived
Informer package. No companion ZIP, expression matrix, submodule checkout
or R installation is needed for Ridge.

The inputs include the native and aligned latent matrices for 1,138 records,
the original 759/379 split, rotations, fitted scalers, VAE checkpoints and
the ordered list of 4,098 genes. The workflow uses the trained decoders and
[checks inverse alignment](ALIGNMENT.md). It fits Ridge and recomputes IG.
It does not retrain the VAEs, refit MNN/Procrustes, regenerate UMAP or run
downstream expression, enrichment or network analyses.

The [Dockerfile](python/Dockerfile) pins the base image by digest.
[Wheel URLs](python/wheel-downloads.lock.json) and
[dependency hashes](python/requirements.lock) cover the Linux ARM64 Python
environment. To prepare offline, supply a cache with `python/wheelhouse/`
and ensure Docker already has the pinned base image.

```bash
python3 prepare.py --offline --cache /path/to/cache
```

Repeat preparation and rebuild after updating the checkout. The image contains
the staged files at build time.

## Outputs and checks

For a default helper run, open `runs/python/run_01/results/`. The parent
directory holds the container log and `execution.json` with the image ID,
execution command, platform, elapsed time and exit status.

| Output | Contents |
|---|---|
| `ridge_fit.json` | Five fitted penalties, training cross-validation summaries and validation MSE |
| `dimension_scores.csv` | All 160 dimension scores, cutoffs and selections |
| `mean_abs_ig.npy` | Mean absolute IG matrix with 4,098 rows and 32 columns |
| `captum_checks.csv` | 25 sampled IG checks |
| `gene_dimension_entries.csv` | 4,630 selected gene–dimension memberships and attribution scores |
| `gene_lists.csv` | Five deduplicated gene lists |
| `verification.json` | Predictor, per-comparison counts and differences, IG comparison and environment |

The script fails if the selected gene sets or gene–dimension memberships
differ from the references. The expected counts in manuscript order are
**1,048, 1,028, 754, 506 and 641**. See the [validation record](VALIDATION.md)
for the comparison with the paper and the macOS calculations.

To check the saved CSVs again, run the optional comparison in this image.
It reads the staged references and writes `verification/python_run_01_comparison.json`.

```bash
mkdir -p verification
docker run --rm --network none --read-only \
  -v "$PWD:/work:ro" -v "$PWD/verification:/work/verification" -w /work \
  --entrypoint python braid-python:ridge-1se compare_results.py python --run-name run_01
```

## Separate archived workflows

These optional commands use historical companion files checked against
[assets.lock.json](assets.lock.json). Run them from `reproducibility/docker/`.
The default 1-SE Ridge run requires neither archive.

### Informer

To inspect the earlier predictor and UMAP reproduction, use its separate
Dockerfile and tag. The archived entry point is `python/package/reproduce.py`.

```bash
python3 prepare.py --latent-archive /path/to/BRAID_VAE_latent_reproduction.zip
docker build --platform linux/arm64 --network none \
  -f python/Dockerfile.informer -t braid-python:frozen-latent-20261206 python
python3 run_container.py informer --run-name historical_01
```

### R and DESeq2

The archived R container uses the stricter 1,123-sample curation protocol.
The main DESeq2 results in Table V and Supplemental Table S4 use 1,129 records.
The R checks documented here apply only to the archived analysis.
To repeat it, provide the original R archive and a count directory containing
`brcarsemcounttcga.txt`, `brcarsemcounttcgat.txt` and `breastrsemcountgtex.txt`.

```bash
python3 prepare.py --deseq-archive /path/to/DESeq2_sample_curation_and_reanalysis.zip
docker build --platform linux/arm64 --network none -t braid-deseq2:curated1123-20261206 r
python3 run_container.py r --run-name run_01 --counts /absolute/path/raw_counts
```

The helper checks the hashes of the RSEM expected-count files before mounting
the directory read-only. The count matrices remain external to the image.
`compare_r_repeats.py` compares two independent archived R runs.
