# Verified Docker reproduction

This directory contains the Docker recipes, complete dependency locks, preparation
and execution commands, and validation summaries for two verified workflows.
These Docker materials are maintained in this GitHub repository.

| Workflow | Starting inputs | Recomputed outputs |
|---|---|---|
| Python | Saved native/aligned latent matrices, alignment transformations, trained decoder and Informer weights | Dimension scores and selections, patient-based Integrated Gradients, candidate genes, supervised pseudotime, and plots |
| R | Original RSEM expected counts, sample crosswalk inputs, and fixed BRAID gene lists | Sample curation to 1,123 samples, five DESeq2 contrasts, full gene-level statistics, and BRAID overlaps |

The Python route starts from saved representations and trained weights. It does
not retrain VAEs from expression data. Neither route reruns ToppGene or STRING.
The numerical analysis entry points are unchanged from the verified companion
archives. The repository contains code and metadata; it does not redistribute
sample-level data, model weights, dependency binaries, or built image archives.

## Verified environment

- **Linux ARM64, CPU**. AMD64 and GPU execution have not been validated.
- Python **3.10.2**, PyTorch **2.10.0+cpu**, Scanpy **1.11.5**. All 45 downloaded
  wheels, including transitive dependencies and pip, have exact versions and
  hashes in `python/requirements.lock` and `python/wheel-downloads.lock.json`.
- R **4.3.3**, DESeq2 **1.42.1**, with 52 non-base packages fixed in
  `r/sources.lock.csv`. R base components and the OS packages are fixed by the base
  image digest. The additional curl development package is pinned separately.
- Both base images are referenced by immutable digests. Package installation
  during the image build is offline and checks SHA256 hashes.
- The Python entry point enforces fixed seeds, deterministic PyTorch algorithms,
  eight computation threads, one inter-operation thread, and one Numba/Scanpy job.
  R uses serial BiocParallel and single-thread numerical-library settings.

The complete verification results and their scope are described in
[VALIDATION.md](VALIDATION.md). Installed package manifests and machine-readable
comparisons are in [validation/](validation/).
The forward/inverse coordinate convention, its implementation inside decoder
differentiation, and the checks performed on each run are detailed in
[ALIGNMENT.md](ALIGNMENT.md).

## 1. Prepare the build contexts

Use Python 3.10 or newer for the preparation and execution helpers. These helpers
use only the standard library. Obtain the existing manuscript companion archives
`BRAID_VAE_latent_reproduction.zip` and
`DESeq2_sample_curation_and_reanalysis.zip`. Their verified archive and member
hashes are recorded in `assets.lock.json`; use those versions without modifying
their contents.

From this directory:

```bash
python3 prepare.py \
  --latent-archive /absolute/path/BRAID_VAE_latent_reproduction.zip \
  --deseq-archive /absolute/path/DESeq2_sample_curation_and_reanalysis.zip
```

Preparation verifies and extracts the required input/reference files, then
downloads the exact dependency archives from the locked official URLs. Existing
files are checked, not silently overwritten. The prepared inputs and downloaded
binaries are excluded from Git. An existing dependency cache can be reused with
`--cache /path/to/cache --offline`; the cache uses the same `python/wheelhouse`,
`r/sources`, and `r/system` directory layout.

Keep the prepared directory, lock files, and dependency archives if offline
rebuilding is required. Preparation needs network access unless the cache is
complete. Initial base-image retrieval also requires network access if those
images are not already available locally.

## 2. Build

Start Docker with Linux ARM64 support, then run:

```bash
docker build --platform linux/arm64 --network none \
  -t braid-python:frozen-latent-20261206 python
docker build --platform linux/arm64 --network none \
  -t braid-deseq2:curated1123-20261206 r
```

The Dockerfiles, analysis scripts, locked dependencies, and prepared inputs match
the validated image build contexts. Local image identifiers and environment
manifests from the validation are retained in `validation/`. Those identifiers
are provenance records, not claims that the images have been published to a
container registry.

## 3. Run

```bash
python3 run_container.py python --run-name run_01
python3 run_container.py r --run-name run_01 --counts /absolute/path/raw_counts
```

The R count directory must contain:

- `brcarsemcounttcga.txt`
- `brcarsemcounttcgat.txt`
- `breastrsemcountgtex.txt`

The helper checks these files against `r/package/required_raw_inputs.csv` before
launching the R analysis. These are expected counts, not the normalized/log-scale
expression used for BRAID representation learning. They are external inputs and
are not included in this repository or its Docker build contexts.

Both analysis containers run with networking disabled, a read-only root
filesystem, and a writable output directory. Raw counts are mounted read-only.
Results, logs, image identifiers, execution settings, and exit codes are recorded
under `runs/<workflow>/<run-name>/`. Choose a new run name for another execution;
the helper refuses to overwrite existing results.

## 4. Compare outputs

The reference outputs extracted during preparation are used only for checking
the newly calculated results. The comparison helper requires NumPy and pandas;
it can be run in the already built Python image:

```bash
mkdir -p verification
docker run --rm --network none --read-only \
  -v "$PWD:/work:ro" -v "$PWD/verification:/work/verification" -w /work \
  --entrypoint python braid-python:frozen-latent-20261206 \
  compare_results.py python --run-name run_01

docker run --rm --network none --read-only \
  -v "$PWD:/work:ro" -v "$PWD/verification:/work/verification" -w /work \
  --entrypoint python braid-python:frozen-latent-20261206 \
  compare_results.py r --run-name run_01
```

To repeat the R analysis independently, run it again with `--run-name run_02`.
`compare_r_repeats.py` compares these two R runs, including uncompressed table
contents. `check_umap.py` is the separate UMAP-only check used in validation; it
runs inside the Python image with `PYTHONHASHSEED=0` and a writable `/verification`
mount.

## Reproducibility boundary

The verified Linux run recovered all reported dimension and gene selections and
all DESeq2 classifications. Continuous values were not all bitwise identical to
the macOS reference. UMAP coordinates also differed between the two platforms;
independent UMAP calculations within the fixed Linux environment were identical.
UMAP is visualization-only and does not enter candidate selection. These results
do not establish universal bitwise equivalence across operating systems,
processors, or GPU implementations.
