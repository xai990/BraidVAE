#!/usr/bin/env python3
"""Fit 1-SE Ridge predictors and reproduce the five BRAID-VAE gene lists on CPU."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import csv
import hashlib
import json
import os
import platform
import shutil
import ssl
import sys
import time
import urllib.error
import urllib.request
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

RIDGE_ARCHIVE = "braid_vae_ridge_inputs_v1.zip"
RIDGE_URL = f"https://zenodo.org/records/25134210/files/{RIDGE_ARCHIVE}?download=1"
RIDGE_SHA256 = "0eb1f96e2a72af89c326ffd4375d0ba0e0d3f676d3bd2e35fc8d3af12855aa6f"
GROUPS = ("normal_GTEX", "normal_TCGA", "Stage_I", "Stage_II", "Stage_III")
NAMES = dict(zip(GROUPS, ("GTEx normal", "TCGA normal", "Stage I", "Stage II", "Stage III")))
PAIRS = (("normal_GTEX", "normal_TCGA"), ("normal_GTEX", "Stage_I"),
         ("normal_TCGA", "Stage_I"), ("Stage_I", "Stage_II"), ("Stage_II", "Stage_III"))
DIMENSIONS = [f"z{i}" for i in range(1, 33)]


def bootstrap() -> None:
    settings = {
        "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8", "VECLIB_MAXIMUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8", "OMP_DYNAMIC": "FALSE", "MKL_DYNAMIC": "FALSE",
    }
    if any(os.environ.get(key) != value for key, value in settings.items()):
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, **settings})


if __name__ == "__main__":
    bootstrap()

import numpy as np
import pandas as pd
import sklearn
import torch
from captum.attr import IntegratedGradients
from captum.attr._utils.approximation_methods import approximation_parameters
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge, RidgeCV
from torch import nn


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def scale(values: np.ndarray, mean: np.ndarray, std: np.ndarray, *, inverse: bool = False) -> np.ndarray:
    result = values.copy()
    if inverse:
        result *= std
        result += mean
    else:
        result -= mean
        result /= std
    return result


def fit_and_score(latent: pd.DataFrame, assets: Path, output: Path) -> tuple[pd.DataFrame, list[dict]]:
    grid = np.logspace(-3, 4, 57)
    model_rows, score_rows = [], []
    for source, target in PAIRS:
        name = f"{source}_to_{target}"
        with np.load(assets / "inputs" / f"scaler_{name}.npz") as saved:
            mean, std = saved["mean"], saved["scale"]
        def split_targets(split: str) -> tuple[np.ndarray, np.ndarray]:
            subset = latent.loc[latent["split"].eq(split)]
            xs, ys = [
                scale(subset.loc[subset["label"].eq(group), DIMENSIONS].to_numpy(), mean, std)
                .astype(np.float32).astype(np.float64)
                for group in (source, target)
            ]
            neighbors = np.argsort(cdist(xs, ys), axis=1, kind="stable")[:, :5]
            return xs, ys[neighbors]

        x_train, train_targets = split_targets("train")
        centroids = train_targets.mean(axis=1)
        cv = RidgeCV(alphas=grid, store_cv_results=True).fit(x_train, centroids)
        # Each left-out training source contributes its mean over 32 outputs.
        per_source = cv.cv_results_.mean(axis=1)
        mean_error = per_source.mean(axis=0)
        best = int(np.argmin(mean_error))
        standard_error = float(per_source[:, best].std(ddof=1) / np.sqrt(len(x_train)))
        upper_bound = mean_error[best] + standard_error
        alpha = float(grid[mean_error <= upper_bound][-1])
        model = Ridge(alpha=alpha, solver="svd").fit(x_train, centroids)

        x_val, val_targets = split_targets("test")
        validation_mse = float(np.square(model.predict(x_val)[:, None, :] - val_targets).mean())
        model_rows.append({
            "transition": name, "training_sources": len(x_train), "validation_sources": len(x_val),
            "loo_min_alpha": float(grid[best]), "loo_min_mse": float(mean_error[best]),
            "loo_standard_error": standard_error, "one_se_alpha": alpha,
            "validation_mse": validation_mse,
        })

        # Dimension scoring uses full-cohort means and the first at most 100
        # raw source rows, each matched to one raw nearest target.
        raw_src, raw_tgt = [
            latent.loc[latent["label"].eq(group), DIMENSIONS].to_numpy(np.float32)
            for group in (source, target)
        ]
        magnitude = np.abs(raw_tgt.mean(0) - raw_src.mean(0))
        query = raw_src[:100]
        targets = raw_tgt[[np.argmin(np.linalg.norm(raw_tgt - row, axis=1)) for row in query]]
        scaled = scale(query, mean, std)
        prediction = model.predict(scaled.astype(np.float64)).astype(np.float32)
        errors = np.square(scale(prediction, mean, std, inverse=True) - targets).mean(axis=0)
        importance = (magnitude / (magnitude.max() + 1e-8)) * (1 - 0.3 * (errors / (errors.max() + 1e-8)))
        cutoff = importance.mean() + importance.std(ddof=0)
        selected = importance > cutoff
        score_rows.extend({
            "transition": name, "dimension": dim, "magnitude": float(magnitude[j]),
            "prediction_error": float(errors[j]), "importance": float(importance[j]),
            "threshold": float(cutoff), "selected": bool(selected[j]),
        } for j, dim in enumerate(DIMENSIONS))

        print(f"Fitted {name} (1-SE alpha = {alpha:.6g}): {', '.join(np.array(DIMENSIONS)[selected])}", flush=True)
    scores = pd.DataFrame(score_rows)
    scores.to_csv(output / "dimension_scores.csv", index=False)
    return scores, model_rows


def load_decoder(checkpoint: Path) -> nn.Sequential:
    vae = torch.load(checkpoint, weights_only=True, map_location="cpu")
    widths = (32, 64, 256, 1024)
    layers = [nn.Sequential(nn.Linear(a, b), nn.BatchNorm1d(b), nn.LeakyReLU())
              for a, b in zip(widths, widths[1:])]
    layers.append(nn.Sequential(nn.Linear(1024, 4098), nn.Tanh()))
    model = nn.Sequential(*layers)
    model.load_state_dict({k.removeprefix("decoder."): v for k, v in vae.items() if k.startswith("decoder.")})
    return model.eval()


def patient_ig(
    latent: pd.DataFrame, assets: Path, output: Path, *,
    on_patient_ig: Callable[[str, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, list[dict]]:
    torch.set_num_threads(8)
    weights_fn, alphas_fn = approximation_parameters("gausslegendre")
    weights = torch.tensor(weights_fn(200), dtype=torch.float32)
    alphas = torch.tensor(alphas_fn(200), dtype=torch.float32)
    group_means, checks = [], []
    for group in GROUPS:
        model = load_decoder(assets / "inputs" / f"vae_{group}.pth")
        inverse = torch.tensor(np.load(assets / "inputs" / f"rotation_{group}.npy").T, dtype=torch.float32)
        samples = torch.tensor(latent.loc[latent["label"].eq(group), DIMENSIONS].to_numpy(np.float32))
        jacobian = torch.func.jacfwd(lambda u: model((u @ inverse).unsqueeze(0)).squeeze(0))

        def signed(u: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                chunks = (alphas[:, None] * u).split(25)
                grads = torch.cat([torch.vmap(jacobian)(chunk) for chunk in chunks])
                return (grads * weights[:, None, None]).sum(0) * u

        first = signed(samples[0])
        for gene in (0, 7, 100, 1000, 4097):
            independent = IntegratedGradients(lambda x: model(x @ inverse)[:, gene:gene + 1]).attribute(
                samples[:1], baselines=torch.zeros_like(samples[:1]), n_steps=200, method="gausslegendre"
            )[0].detach()
            torch.testing.assert_close(first[gene], independent, atol=2e-6, rtol=3e-4)
            checks.append({"group": group, "gene_index": gene,
                           "max_abs_error": float((first[gene] - independent).abs().max())})
        # Preserve the archived IG storage precision after path integration.
        patient = np.empty((len(samples), 4098, 32), dtype=np.float16)
        for i, sample in enumerate(samples):
            value = first if i == 0 else signed(sample)
            patient[i] = value.abs().numpy().astype(np.float16)
            if (i + 1) % 100 == 0 or i + 1 == len(samples):
                print(f"IG {group}: {i + 1}/{len(samples)}", flush=True)
        if not np.isfinite(patient).all():
            raise ValueError(f"Non-finite attributions in {group}")
        group_means.append(patient.astype(np.float32).mean(0))
        if on_patient_ig is not None:
            on_patient_ig(group, patient)
    ig = np.mean(group_means, axis=0)
    np.save(output / "mean_abs_ig.npy", ig)
    pd.DataFrame(checks).to_csv(output / "captum_checks.csv", index=False)
    return ig, checks


def select(scores: pd.DataFrame, ig: np.ndarray, genes: list[str], output: Path) -> tuple[pd.DataFrame, dict]:
    cutoff = ig.mean(0) + 2 * ig.std(0, ddof=0)
    entries, sets = [], {}
    for source, target in PAIRS:
        transition = f"{source}_to_{target}"
        display = f"{NAMES[source]} to {NAMES[target]}"
        selected = scores.loc[scores["transition"].eq(transition) & scores["selected"], "dimension"]
        names = set()
        for dim in selected:
            j = DIMENSIONS.index(dim)
            for index in np.flatnonzero(ig[:, j] > cutoff[j]):
                gene = genes[index]
                names.add(gene)
                entries.append({"transition": display, "dimension": dim, "gene": gene,
                                "IG_score": float(ig[index, j]), "threshold": float(cutoff[j])})
        sets[display] = sorted(names)
    frame = pd.DataFrame(entries)
    frame.to_csv(output / "gene_dimension_entries.csv", index=False)
    with (output / "gene_lists.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(sets)
        writer.writerows(zip_longest(*sets.values(), fillvalue=""))
    return frame, sets


def verify(assets: Path, entries: pd.DataFrame, sets: dict, ig: np.ndarray) -> dict:
    reference = assets / "reference"
    expected = pd.read_csv(reference / "paper_gene_entries.csv", keep_default_na=False)
    with (reference / "paper_gene_lists.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        paper = {col: set() for col in reader.fieldnames}
        for row in reader:
            for col, gene in row.items():
                if gene:
                    paper[col].add(gene)
    if set(paper) != set(sets):
        raise ValueError("Computed and paper gene lists do not have the same five transition names.")
    comparisons = []
    for name, genes in sets.items():
        actual, target = set(genes), paper[name]
        comparisons.append({
            "transition": name, "unique_genes": len(actual), "paper_genes": len(target),
            "jaccard": len(actual & target) / len(actual | target), "identical": actual == target,
            "added": sorted(actual - target), "removed": sorted(target - actual),
        })
    key = ["transition", "dimension", "gene"]
    computed = entries.set_index(key, verify_integrity=True).sort_index()
    truth = expected.set_index(key, verify_integrity=True).sort_index()
    exact_entries = computed.index.equals(truth.index) and len(computed) == 4630
    ref_ig = np.load(reference / "paper_mean_abs_ig.npy")
    return {
        "all_five_gene_lists_identical": all(row["identical"] for row in comparisons),
        "all_4630_gene_dimension_entries_identical": exact_entries,
        "mean_absolute_ig_bitwise_identical": bool(np.array_equal(ig, ref_ig)),
        "max_absolute_ig_difference": float(np.abs(ig - ref_ig).max()),
        "comparisons": comparisons, "union_genes": len(set.union(*(set(x) for x in sets.values()))),
    }


def reproduce(
    assets: Path, output: Path, *,
    on_patient_ig: Callable[[str, np.ndarray], None] | None = None,
) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads((assets / "manifest.json").read_text())
    for item in manifest:
        path = assets / item["file"]
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
    latent = pd.read_csv(assets / "inputs" / "latent_aligned.tsv", sep="\t", index_col=0)
    native = pd.read_csv(assets / "inputs" / "latent_native.tsv", sep="\t", index_col=0).loc[latent.index]
    genes = (assets / "inputs" / "genes.txt").read_text().splitlines()
    if (len(latent) != 1138 or not latent.index.is_unique or len(genes) != 4098 or len(set(genes)) != 4098
            or not latent[["label", "split"]].equals(native[["label", "split"]])):
        raise ValueError("Cohort, split or feature order is inconsistent with the paper inputs.")
    for group in GROUPS:
        rotation = np.load(assets / "inputs" / f"rotation_{group}.npy")
        group_mask = latent["label"].eq(group)
        restored = latent.loc[group_mask, DIMENSIONS].to_numpy() @ rotation.T
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(32), atol=1e-12, rtol=0)
        np.testing.assert_allclose(restored, native.loc[group_mask, DIMENSIONS].to_numpy(), atol=1e-10, rtol=0)
    scores, models = fit_and_score(latent, assets, output)
    write_json(output / "ridge_fit.json", {"models": models, "device": "cpu"})
    ig, _ = patient_ig(latent, assets, output, on_patient_ig=on_patient_ig)
    entries, sets = select(scores, ig, genes, output)
    verification = verify(assets, entries, sets, ig)
    verification.update({
        "predictor": "one-standard-error Ridge", "ridge_fit": models, "platform": platform.platform(),
        "torch": str(torch.__version__), "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "elapsed_seconds": time.monotonic() - start,
    })
    write_json(output / "verification.json", verification)
    if not (verification["all_five_gene_lists_identical"]
            and verification["all_4630_gene_dimension_entries_identical"]):
        raise SystemExit("Gene selections differ from the paper. See verification.json.")
    print(f"All five gene lists and all 4,630 gene–dimension entries match the paper. See {output}", flush=True)


def download(url: str, destination: Path) -> None:
    """Fetch a versioned public Zenodo file. Never use unverified local substitutes."""
    print(f"Downloading {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "BRAID-VAE-reproduction/1.1.0"})
    # Some macOS Python builds lack a system CA file. Keep TLS verification on.
    context = ssl.create_default_context()
    if not context.get_ca_certs():
        import certifi
        context.load_verify_locations(cafile=certifi.where())
    try:
        with urllib.request.urlopen(request, timeout=180, context=context) as response, \
                destination.open("xb") as file:
            shutil.copyfileobj(response, file, length=1024 * 1024)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise SystemExit(
            f"Could not download {destination.name} from Zenodo ({exc}). "
            "Check that the specified version is public and accessible, or provide the "
            "corresponding local ZIP (see --help)."
        ) from exc


def input_options(parser: argparse.ArgumentParser) -> None:
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--assets-archive", type=Path, help=f"Local copy of {RIDGE_ARCHIVE}")
    src.add_argument("--assets", type=Path, help="Trusted offline directory with manifest.json")


def ridge_assets(args: argparse.Namespace, work: Path) -> Path:
    if args.assets is not None:
        return args.assets.resolve()
    archive = args.assets_archive
    if archive is None:
        archive = work / RIDGE_ARCHIVE
        download(RIDGE_URL, archive)
    if sha256(archive) != RIDGE_SHA256:
        raise ValueError(f"SHA-256 mismatch for {archive.name}. Refusing to load VAE weights.")
    output = work / "ridge"
    # Extract only the pinned release, into a private temporary directory.
    with ZipFile(archive) as package:
        package.extractall(output)
    print(f"Verified {RIDGE_ARCHIVE} with SHA-256 {RIDGE_SHA256}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--outdir", type=Path, default=Path("results/ridge_1se_reproduction"))
    args = parser.parse_args()
    output = args.outdir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Choose an empty output directory.")
    with TemporaryDirectory(prefix="braid-ridge-") as temp:
        assets = ridge_assets(args, Path(temp))
        reproduce(assets, output)


if __name__ == "__main__":
    main()
