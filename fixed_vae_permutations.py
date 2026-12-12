#!/usr/bin/env python3
"""Reproduce Supplemental Table S10 with fixed VAE weights and fixed alignment."""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile

# Reproduce the baseline CPU settings. Keep each permutation worker single-threaded.
if __name__ == "__main__":
    import reproduce
    reproduce.bootstrap()
elif __name__ == "__mp_main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import false_discovery_control
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ZENODO = "https://zenodo.org/records/25076582/files/figure2_assets_v1.zip?download=1"
SHA256 = "739c92dd94274de58fc38eca5e0d66a76dc829c524f4613f9e60d0ae0bc4da14"
GROUPS = ("normal_GTEX", "normal_TCGA", "Stage_I", "Stage_II", "Stage_III")
PAIRS = ((0, 1), (0, 2), (1, 2), (2, 3), (3, 4))
# Seed stream -> comparison indices. The two tumor comparisons share one shuffle.
SCHEMES = {3: (0,), 4: (1,), 2: (2,), 1: (3, 4)}
GRID = np.logspace(-3, 4, 57)
TESTS = ("both_steps", "dimensions_only", "IG_regrouping_only")


def read_design(archive: Path, latent: pd.DataFrame):
    """Check the public version and row order. Return only local design arrays."""
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError("Expected the unmodified figure2_assets_v1.zip from Zenodo v1.0.0.")
    with ZipFile(archive) as z:
        manifest = pd.read_table(z.open("sample_manifest.tsv"), index_col=0)
        aligned = pd.read_table(z.open("paper_aligned.tsv"), index_col=0)
    if (not manifest.index.is_unique or not aligned.index.is_unique
            or not aligned.reset_index(drop=True).equals(latent.reset_index(drop=True))):
        raise ValueError("Incompatible alignment, split, or row order.")
    order = manifest.index.get_indexer(aligned.index)
    if (order < 0).any() or not manifest.iloc[order].equals(aligned[["label", "split"]]):
        raise ValueError("The Zenodo sample manifest does not match the alignment.")
    # Preserve the original donor sort order for seeded permutations. Never export IDs.
    donors = ["-".join(s.split("-")[:3 if s.startswith("TCGA-") else 2])
              for s in manifest.index]
    unique, blocks = np.unique(donors, return_inverse=True)
    if len(unique) != 1020:
        raise ValueError("Unexpected number of donor blocks.")
    labels = np.array([GROUPS.index(g) for g in manifest.label], dtype=np.int8)
    return labels, manifest.split.to_numpy(), blocks, order


def restricted_draws(labels, splits, donors, eligible, stream, n):
    """Exchange pure blocks by split signature. Shuffle mixed blocks internally."""
    blocks = {}
    for i in np.flatnonzero(np.isin(labels, eligible)):
        blocks.setdefault(donors[i], []).append(i)
    pure, mixed = {}, []
    for donor in sorted(blocks):
        rows = np.array(blocks[donor])
        if np.unique(labels[rows]).size == 1:
            signature = tuple(sorted(splits[rows]))
            pure.setdefault(signature, []).append(rows)
        else:
            for split in sorted(set(splits[rows])):
                mixed.append(rows[splits[rows] == split])
    pools = [np.stack(pure[sig]) for sig in sorted(pure)]
    for b in range(1, n + 1):
        rng = np.random.default_rng([stream, b])
        draw = labels.copy()
        for rows in mixed:
            draw[rows] = rng.permutation(labels[rows])
        for pool in pools:
            draw[pool] = labels[pool[rng.permutation(len(pool)), :1]]
        yield draw


def schedules(design, n):
    labels, splits, donors, order = design
    for stream, comparisons in SCHEMES.items():
        eligible = sorted({g for c in comparisons for g in PAIRS[c]})
        draws = np.stack(list(restricted_draws(labels, splits, donors, eligible, stream, n)))
        for split in ("train", "test"):
            mask = splits == split
            for g in eligible:
                if not np.all((draws[:, mask] == g).sum(1) == (labels[mask] == g).sum()):
                    raise ValueError("A permutation changed the split-specific group sizes.")
        yield comparisons, draws[:, order]


def selected_dimensions(x, train, labels, comparison):
    """Fit 1-SE Ridge and apply the paper's strict mean + 1 population SD rule."""
    s, t = PAIRS[comparison]
    scale = StandardScaler().fit(x[train & ((labels == s) | (labels == t))].astype(np.float32))
    mean, std = scale.mean_, scale.scale_
    a, b = [((x[train & (labels == j)] - mean) / std).astype(np.float32).astype(np.float64)
            for j in (s, t)]
    neighbors = np.argsort(cdist(a, b), axis=1, kind="stable")[:, :5]
    centroids = b[neighbors].mean(axis=1)
    errors = RidgeCV(alphas=GRID, store_cv_results=True).fit(a, centroids).cv_results_.mean(axis=1)
    loss = errors.mean(axis=0)
    best = loss.argmin()
    limit = loss[best] + errors[:, best].std(ddof=1) / np.sqrt(len(a))
    alpha = GRID[loss <= limit][-1]
    model = Ridge(alpha=alpha, solver="svd").fit(a, centroids)

    # Preserve column order, precision and the single-neighbor scoring rule in reproduce.py.
    source, target = [np.asfortranarray(x[labels == j], dtype=np.float32) for j in (s, t)]
    magnitude = np.abs(target.mean(0) - source.mean(0))
    query = source[:100]
    matched = target[[np.argmin(np.linalg.norm(target - row, axis=1)) for row in query]]
    u = query.copy()
    u -= mean
    u /= std
    pred = model.predict(u.astype(np.float64)).astype(np.float32)
    pred *= std
    pred += mean
    mse = np.square(pred - matched).mean(0)
    importance = (magnitude / (magnitude.max() + 1e-8)) * (1 - 0.3 * (mse / (mse.max() + 1e-8)))
    return importance > importance.mean() + importance.std(ddof=0)


def standardize(ig):
    values = ig.astype(np.float64)
    sd = values.std(0, ddof=0)
    if (sd == 0).any() or not np.isfinite(sd).all():
        raise ValueError("Cannot standardize a constant or non-finite IG column.")
    return (values - values.mean(0)) / sd


def statistic(z, selected):
    if not selected.any():
        return np.full(len(z), -np.inf, dtype=np.float32)
    return z[:, selected].max(axis=1).astype(np.float32)


def empirical(counts, n):
    p = (1 + counts.astype(float)) / (1 + n)
    return p, false_discovery_control(p, method="bh")


def process_batch(task):
    comparisons, draws = task
    x, train, original, patient, means, z0, selected, observed = _state
    counts = np.zeros((len(comparisons), len(TESTS), len(z0)), dtype=np.int32)
    for labels in draws:
        # Each IG stays with its original decoder. Only the group means change.
        regrouped = [means[g] if np.array_equal(labels == g, original == g)
                     else patient[labels == g].mean(0) for g in range(len(GROUPS))]
        z = standardize(np.mean(regrouped, axis=0))
        for j, c in enumerate(comparisons):
            keep = selected_dimensions(x, train, labels, c)
            counts[j, 0] += statistic(z, keep) >= observed[c]
            counts[j, 1] += statistic(z0, keep) >= observed[c]
            counts[j, 2] += statistic(z, selected[c]) >= observed[c]
    return comparisons, counts


def init_worker(x, train, original, patient_file, means, z0, selected, observed):
    global _state, _threads
    _threads = threadpool_limits(limits=1)
    _state = (x, train, original, np.load(patient_file, mmap_mode="r"), means, z0, selected, observed)


def evaluate(design, n, jobs, x, train, patient_file, selected, observed_ig):
    original = design[0][design[3]]
    patient = np.load(patient_file, mmap_mode="r")
    means = np.stack([patient[original == g].mean(0) for g in range(len(GROUPS))])
    np.testing.assert_array_equal(means.mean(0), observed_ig)
    z0 = standardize(observed_ig)
    observed = np.stack([statistic(z0, mask) for mask in selected])
    if not np.isfinite(observed).all():
        raise ValueError("At least one observed comparison has no selected dimension.")
    for c in range(len(PAIRS)):
        np.testing.assert_array_equal(selected_dimensions(x, train, original, c), selected[c])
    tasks = [(cs, arr[i:i + 25]) for cs, arr in schedules(design, n) for i in range(0, n, 25)]
    counts = np.zeros((len(PAIRS), len(TESTS), len(z0)), dtype=np.int32)
    inputs = (x, train, original, patient_file, means, z0, selected, observed)
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn"),
                             initializer=init_worker, initargs=inputs) as pool:
        for i, (cs, results) in enumerate(pool.map(process_batch, tasks), 1):
            counts[list(cs)] += results
            if i % 10 == 0 or i == len(tasks):
                print(f"Permutation batches {i}/{len(tasks)}", flush=True)
    return observed, counts


def write_results(output, n, genes, names, entries, observed, counts):
    summaries, tables = [], []
    unique = set()
    for c, name in enumerate(names):
        membership = entries[entries.transition == name].groupby("gene").dimension.apply(
            lambda values: ",".join(sorted(values, key=lambda v: int(v[1:]))))
        members = np.isin(genes, membership.index)
        np.testing.assert_array_equal(members, observed[c] > 2)
        row = dict(comparison=name, permutations=n, genes_tested=len(genes), S1_genes=members.sum())
        table = pd.DataFrame({
            "comparison": name, "gene": genes, "in_S1": members,
            "S1_dimensions": membership.reindex(genes, fill_value="").to_numpy(),
            "observed_score": observed[c].astype(float),
        })
        for test, exceed in zip(TESTS, counts[c]):
            p, q = empirical(exceed, n)
            hits = q < 0.05
            row[test + "_BH"] = hits.sum()
            row[test + "_overlap_S1"] = (hits & members).sum()
            if test == "both_steps":
                row["percent_S1"] = 100 * int((hits & members).sum()) / int(members.sum())
                unique.update(genes[hits & members])
            table[test + "_n_ge_observed"] = exceed
            table[test + "_p"] = p
            table[test + "_q_BH"] = q
        summaries.append(row)
        tables.append(table)
    prefix = "Supplemental_Table_S10" if n == 1000 else f"pilot_{n}"
    pd.DataFrame(summaries).to_csv(output / f"{prefix}_summary.csv", index=False)
    pd.concat(tables).to_csv(output / f"{prefix}_gene_statistics.csv", index=False)
    print(f"Distinct S1 genes with q < 0.05 in a matching comparison: {len(unique)}")


def run_analysis(baseline, output, latent, genes, design, patient_file, n, jobs):
    import reproduce
    names = [f"{reproduce.NAMES[src]} to {reproduce.NAMES[tgt]}" for src, tgt in reproduce.PAIRS]
    scores = pd.read_csv(baseline / "dimension_scores.csv")
    entries = pd.read_csv(baseline / "gene_dimension_entries.csv", keep_default_na=False)
    observed_ig = np.load(baseline / "mean_abs_ig.npy")
    selected = np.stack([scores.loc[scores.transition == f"{s}_to_{t}", "selected"].to_numpy()
                         for s, t in reproduce.PAIRS])
    observed, counts = evaluate(
        design, n, jobs, latent[reproduce.DIMENSIONS].to_numpy(), latent.split.eq("train").to_numpy(),
        patient_file, selected, observed_ig,
    )
    write_results(output, n, genes, names, entries, observed, counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("results/fixed_vae_permutations"))
    reproduce.input_options(parser)
    parser.add_argument("--zenodo-zip", type=Path, help="Offline copy of figure2_assets_v1.zip")
    parser.add_argument("--jobs", type=int, default=4, help="Number of permutation workers")
    parser.add_argument("--permutations", type=int, default=1000, help="Use 1000 for Table S10")
    args = parser.parse_args()
    if not 1 <= args.permutations <= 1000 or args.jobs < 1:
        parser.error("Choose 1 to 1000 permutations and a positive worker count.")
    output = args.outdir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Choose a new or empty output directory.")
    output.mkdir(parents=True, exist_ok=True)
    if args.permutations != 1000:
        print("Pilot only. These are not the manuscript permutation counts.", flush=True)
    with tempfile.TemporaryDirectory(prefix="braid-s10-") as temp:
        work = Path(temp)
        assets = reproduce.ridge_assets(args, work)
        archive = args.zenodo_zip
        if archive is None:
            archive = work / "figure2_assets_v1.zip"
            reproduce.download(ZENODO, archive)
        latent = pd.read_table(assets / "inputs/latent_aligned.tsv", index_col=0)
        genes = np.array((assets / "inputs/genes.txt").read_text().splitlines())
        design = read_design(archive, latent)
        patient_file = work / "individual.npy"
        patient = np.lib.format.open_memmap(
            patient_file, mode="w+", dtype=np.float32, shape=(len(latent), len(genes), 32))
        def store_group(group, values):
            patient[latent.label.eq(group).to_numpy()] = values

        baseline = output / "observed"
        reproduce.reproduce(assets, baseline, on_patient_ig=store_group)
        patient.flush()
        del patient
        run_analysis(baseline, output, latent, genes, design, patient_file, args.permutations, args.jobs)


if __name__ == "__main__":
    main()
