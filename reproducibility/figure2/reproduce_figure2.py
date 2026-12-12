#!/usr/bin/env python3
"""Download Figshare expression, audit it against the paper inputs, and reproduce Figure 2."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SOURCES = (
    ("brca-rsem-fpkm-tcga-t.txt.gz", 9150571, "f0c195f686a02cb6b757d9e553895ab4"),
    ("brca-rsem-fpkm-tcga.txt.gz", 9150574, "47c9715d28e8fce38f9bbc558a193dfe"),
    ("breast-rsem-fpkm-gtex.txt.gz", 9150577, "e2e7b608a21af5bfe8e187b0b8ddf5d1"),
)
GROUPS = {
    "normal_GTEX": ("GTEx normal", "#1f77b4", 89),
    "normal_TCGA": ("TCGA normal", "#ff7f0e", 110),
    "Stage_I": ("Stage I", "#2ca02c", 163),
    "Stage_II": ("Stage II", "#d62728", 557),
    "Stage_III": ("Stage III", "#9467bd", 219),
}
PANELS = {
    "original": "(A) Original expression (PCA + UMAP)",
    "single_vae": "(B) Single pooled VAE",
    "aligned": "(C) Aligned stage-specific VAEs",
}
Z_COLUMNS = [f"z{i}" for i in range(1, 33)]
ZENODO_ASSET = "figure2_assets_v1.zip"
ZENODO_ASSET_SHA256 = "739c92dd94274de58fc38eca5e0d66a76dc829c524f4613f9e60d0ae0bc4da14"
EXPRESSION_PCA_SEED = 0
ALIGNMENT_PCA_SEED = 42
NEIGHBOR_SEED = 0
UMAP_SEED = 42

# Set library options before importing numpy, Scanpy, or PyTorch.
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "braid-figure2-numba"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "braid-figure2-mpl"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd


def digest(path: Path, algorithm: str = "sha256") -> str:
    checksum = hashlib.new(algorithm)
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            checksum.update(chunk)
    return checksum.hexdigest()


def load_asset_release(location: str, sha256: str, cache: Path) -> Path:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise ValueError("--assets-sha256 must be the versioned archive's 64-digit SHA-256.")
    sha256 = sha256.lower()
    cache.mkdir(parents=True, exist_ok=True)
    url = urlparse(location)
    if url.scheme == "https":
        archive = cache / f"{sha256}.zip"
        if not archive.exists():
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as destination:
                partial = Path(destination.name)
                try:
                    with urlopen(location, timeout=120) as source:
                        shutil.copyfileobj(source, destination)
                    destination.flush()
                    if digest(partial) != sha256:
                        raise ValueError("The downloaded asset archive did not match the expected SHA-256.")
                    partial.replace(archive)
                finally:
                    partial.unlink(missing_ok=True)
    elif not url.scheme:
        archive = Path(location)
    else:
        raise ValueError("Pass an HTTPS file download URL or a local ZIP path.")
    if digest(archive) != sha256:
        raise ValueError(f"Incorrect SHA-256 for {archive}")
    names = {"sample_manifest.tsv", "model_genes.txt", "asset_provenance.json",
             "model_input_train.tsv.gz", "model_input_test.tsv.gz", "paper_native.tsv",
             "paper_aligned.tsv", "paper_single_vae.tsv", "encoder_pooled.pth"}
    names.update(f"figure2_{panel}_coordinates.tsv" for panel in PANELS)
    names.update(f"encoder_{group}.pth" for group in GROUPS)
    with ZipFile(archive) as zipped:
        if set(zipped.namelist()) != names or len(zipped.namelist()) != len(names):
            raise ValueError("Unexpected files in the Figure 2 asset archive.")
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            staged = Path(directory) / "payload"
            staged.mkdir()
            for name in sorted(names):
                with zipped.open(name) as source, (staged / name).open("wb") as output:
                    shutil.copyfileobj(source, output)
            # Reuse an extraction only if it matches the pinned archive.
            release = cache / sha256
            if release.is_dir():
                if any(digest(release / name) != digest(staged / name) for name in names):
                    raise ValueError(f"Existing extracted assets differ from the pinned archive: {release}")
            else:
                staged.rename(release)
    return release


def verified_downloads(directory: Path) -> list[dict]:
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for name, file_id, md5 in SOURCES:
        path = directory / name
        url = f"https://ndownloader.figshare.com/files/{file_id}"
        cached = path.is_file()
        if not cached:
            partial = path.with_suffix(".part")
            try:
                with urlopen(url, timeout=120) as source, partial.open("wb") as destination:
                    while chunk := source.read(1 << 20):
                        destination.write(chunk)
                if digest(partial, "md5") != md5:
                    raise ValueError(f"Download checksum mismatch for {name}")
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
        if digest(path, "md5") != md5:
            raise ValueError(f"Cached file checksum mismatch: {path}. Use a clean --raw-dir.")
        records.append({"file": name, "url": url, "bytes": path.stat().st_size,
                        "md5": md5, "sha256": digest(path), "cached": cached})
        print(f"Verified {name}", flush=True)
    return records


def paper_inputs(assets: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_csv(assets / "sample_manifest.tsv", sep="\t", index_col="sample_id")
    genes = (assets / "model_genes.txt").read_text().splitlines()
    if (not manifest.index.is_unique or len(genes) != 4098 or len(set(genes)) != 4098
            or manifest["label"].value_counts().to_dict() != {k: v[2] for k, v in GROUPS.items()}
            or manifest["split"].value_counts().to_dict() != {"train": 759, "test": 379}):
        raise ValueError("The assets do not contain the expected Figure 2 cohort, split, and genes.")
    parts = []
    for split in ("train", "test"):
        frame = pd.read_csv(assets / f"model_input_{split}.tsv.gz", sep="\t", index_col=0)
        if not frame.index.is_unique or set(frame.index) != set(manifest.index[manifest.split == split]):
            raise ValueError(f"Archived {split} samples do not match the manifest.")
        if list(frame.columns) != genes:
            raise ValueError(f"Archived {split} gene order differs from the manifest.")
        parts.append(frame)
    return manifest, pd.concat(parts).loc[manifest.index, genes]


def figshare_inputs(directory: Path, paper: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for name, _, _ in SOURCES:
        path = directory / name
        header = pd.read_csv(path, sep="\t", nrows=0).columns
        # pandas' duplicate-header suffixes preserve the historical full sample IDs.
        ids = paper.index.intersection(header, sort=False)
        frame = pd.read_csv(path, sep="\t", usecols=["Hugo_Symbol", *ids], float_precision="round_trip")
        frame = frame.set_index("Hugo_Symbol")
        if not frame.index.is_unique or not paper.columns.isin(frame.index).all():
            raise ValueError(f"Gene names from {name} cannot be matched uniquely.")
        parts.append(frame.loc[paper.columns, ids].T)
    combined = pd.concat(parts)
    if not combined.index.is_unique or set(combined.index) != set(paper.index):
        raise ValueError("Public samples do not map one-to-one to the frozen cohort.")
    public = combined.loc[paper.index, paper.columns]
    if not np.isfinite(public).all().all() or (public < 0).any().any():
        raise ValueError("Invalid values in the selected linear-scale public expression.")
    return public


def compare_inputs(public: pd.DataFrame, paper: pd.DataFrame, labels: pd.Series,
                   output: Path) -> pd.DataFrame:
    linear = public.to_numpy()
    history = paper.to_numpy()
    # Explicitly check the reported log, restoration, and log2(x+1) sequence.
    # log2(0) is -Inf; the inverse maps -Inf to zero before the final log.
    with np.errstate(divide="ignore"):
        restored = np.exp2(np.log2(linear))
    converted = np.log2(restored + 1)
    rows = []
    for group in ("All", *GROUPS):
        mask = np.ones(len(labels), dtype=bool) if group == "All" else (labels == group).to_numpy()
        values, observed, expected = linear[mask], history[mask], converted[mask]
        valid = np.isfinite(observed)
        differences = np.abs(expected[valid] - observed[valid])
        rows.append({
            "group": group, "samples": int(mask.sum()), "genes": paper.shape[1],
            "public_zeros": int((values == 0).sum()), "archived_missing": int((~valid).sum()),
            "public_zeros_at_archived_missing": int(((values == 0) & ~valid).sum()),
            "finite_pairs": int(valid.sum()), "matches_within_1e-7": int((differences <= 1e-7).sum()),
            "mean_absolute_difference": float(differences.mean()),
            "median_absolute_difference": float(np.median(differences)),
            "max_absolute_difference": float(differences.max()),
            "pearson": float(np.corrcoef(expected[valid], observed[valid])[0, 1]),
            "log_restore_vs_direct_max_absolute_difference": float(
                np.max(np.abs(expected - np.log2(1 + values)))),
        })
    pd.DataFrame(rows).to_csv(output / "expression_comparison.csv", index=False)
    overall = rows[0]
    print(f"Compared {overall['samples']} samples × {overall['genes']} genes. "
          f"Mean absolute difference: {overall['mean_absolute_difference']:.6f}; "
          f"{overall['matches_within_1e-7']}/{overall['finite_pairs']} finite entries agree within 1e-7.",
          flush=True)
    return pd.DataFrame(converted, index=public.index, columns=public.columns)


def encoder_input(frame: pd.DataFrame) -> np.ndarray:
    data = frame.to_numpy(dtype=np.float32)
    return np.log1p(np.exp(np.where(np.isnan(data), -np.inf, data).astype(np.float32)))


def encode(expression: np.ndarray, training_input: np.ndarray,
           checkpoint: Path, batch_size: int = 16) -> np.ndarray:
    import torch
    from torch import nn

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    layers = [nn.Identity()]  # Original input dropout is an identity in evaluation mode.
    for i, width in enumerate((1024, 256, 64), start=1):
        in_width = expression.shape[1] if i == 1 else (1024, 256)[i - 2]
        layers.append(nn.Sequential(nn.Linear(in_width, width), nn.BatchNorm1d(width), nn.LeakyReLU()))
    encoder = nn.Sequential(*layers).eval()
    mean = nn.Linear(64, 32).eval()
    encoder.load_state_dict({key.removeprefix("encoder.encoder."): value for key, value in state.items()
                             if key.startswith("encoder.encoder.")})
    mean.load_state_dict({key.removeprefix("fc_mu."): value for key, value in state.items()
                          if key.startswith("fc_mu.")})
    low, high = training_input.min(0), training_input.max(0)
    span = np.where(high - low < 1e-12, 1, high - low)
    scaled = ((expression - low) / span * 2 - 1).astype(np.float32)
    with torch.inference_mode():
        result = np.concatenate([mean(encoder(torch.from_numpy(scaled[i:i + batch_size]))).numpy()
                                 for i in range(0, len(scaled), batch_size)])
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite encoder output from {checkpoint.name}")
    return result


def align(expression: pd.DataFrame, latent: np.ndarray,
          labels: pd.Series) -> tuple[np.ndarray, dict[str, int]]:
    from scipy.linalg import orthogonal_procrustes
    from scipy.spatial.distance import cdist
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    values = np.log1p(np.maximum(np.nan_to_num(expression.to_numpy(), nan=0), 0))
    coords = PCA(n_components=20, random_state=ALIGNMENT_PCA_SEED).fit_transform(
        StandardScaler().fit_transform(values))
    reference = (labels == "normal_TCGA").to_numpy()
    aligned = latent.astype(np.float64, copy=True)
    anchors = {}
    for group in GROUPS:
        if group == "normal_TCGA":
            continue
        source = (labels == group).to_numpy()
        distances = cdist(coords[source], coords[reference])
        near_reference = np.argsort(distances, axis=1)[:, :5]
        near_source = np.argsort(distances.T, axis=1)[:, :5]
        pairs = [(i, j) for i, nearest in enumerate(near_reference)
                 for j in nearest if i in near_source[j]]
        anchors[group] = len(pairs)
        if len(pairs) < 2:
            raise ValueError(f"Too few MNN anchors for {group}: {len(pairs)}")
        i, j = np.array(pairs).T
        rotation = orthogonal_procrustes(latent[source][i], latent[reference][j])[0]
        aligned[source] = latent[source] @ rotation
    return aligned, anchors


def reference_latent(assets: Path, name: str, manifest: pd.DataFrame) -> pd.DataFrame:
    data = pd.read_csv(assets / f"{name}.tsv", sep="\t", index_col=0)
    if not data.index.is_unique or set(data.index) != set(manifest.index):
        raise ValueError(f"Unexpected sample IDs in {name}.tsv")
    if not data.label.equals(manifest.loc[data.index, "label"]):
        raise ValueError(f"Label mismatch in {name}.tsv")
    return data


def difference(candidate: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    absolute = np.abs(candidate - reference)
    return {"mae": float(absolute.mean()), "max_absolute_difference": float(absolute.max())}


def encode_and_align(data: pd.DataFrame, historical_data: pd.DataFrame, manifest: pd.DataFrame,
                     assets: Path) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    import torch
    torch.set_num_threads(4)
    features, historical_features = encoder_input(data), encoder_input(historical_data)
    train = (manifest.split == "train").to_numpy()
    pooled = encode(features, historical_features[train], assets / "encoder_pooled.pth")
    native = np.empty((len(manifest), 32), dtype=np.float32)
    for group in GROUPS:
        mask = (manifest.label == group).to_numpy()
        # Keep the paper's split-specific batch boundaries in the group-specific run.
        for block in (mask & train, mask & ~train):
            native[block] = encode(features[block], historical_features[mask & train],
                                   assets / f"encoder_{group}.pth")
    aligned, anchors = align(data, native.astype(np.float64), manifest.label)
    return {"single_vae": pooled, "native": native, "aligned": aligned}, anchors


def make_umap(values: np.ndarray, expression: bool) -> np.ndarray:
    import scanpy as sc

    sc.settings.n_jobs = 1
    adata = sc.AnnData(values)
    if expression:
        sc.tl.pca(adata, n_comps=50, random_state=EXPRESSION_PCA_SEED)
    sc.pp.neighbors(adata, n_neighbors=15, use_rep="X_pca" if expression else "X", random_state=NEIGHBOR_SEED)
    sc.tl.umap(adata, min_dist=0.5, random_state=UMAP_SEED)
    return adata.obsm["X_umap"]


def orient(xy: np.ndarray, labels: pd.Series) -> np.ndarray:
    normal = labels.isin(["normal_GTEX", "normal_TCGA"]).to_numpy()
    xy = xy.astype(np.float64)
    delta = xy[normal].mean(0) - xy[~normal].mean(0)
    angle = np.pi / 4 - np.arctan2(delta[1], delta[0])
    c, s = np.cos(angle), np.sin(angle)
    return (xy - xy.mean(0)) @ np.array([[c, s], [-s, c]])


def plot(coords: dict[str, np.ndarray], labels: pd.Series, output: Path,
         png_name: str = "Fig2_original_dataplot.png",
         pdf_name: str = "Fig2_three_way_comparison.pdf") -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5))
    for ax, (name, title) in zip(axes, PANELS.items()):
        xy = coords[name]
        for group, (_, color, _) in GROUPS.items():
            mask = (labels == group).to_numpy()
            ax.scatter(xy[mask, 0], xy[mask, 1], color=color, s=15, alpha=0.8)
        center = (xy.min(0) + xy.max(0)) / 2
        half = np.ptp(xy, axis=0).max() * 0.55
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_aspect("equal", adjustable="box")
        ax.set(xlabel="UMAP 1", ylabel="UMAP 2")
        ax.set_title(title, fontsize=12, pad=10)
        ax.tick_params(labelbottom=False, labelleft=False)
    fig.subplots_adjust(left=.03, right=.90, bottom=.075, top=.94, wspace=.10)
    handles = [Line2D([], [], marker="o", linestyle="", color=color, alpha=.8, markersize=5,
                      label=label) for label, color, _ in GROUPS.values()]
    axes[-1].legend(handles=handles, loc="center left", frameon=False, bbox_to_anchor=(1.025, .5),
                   borderaxespad=0, handletextpad=.5, labelspacing=.8)
    fig.canvas.draw()
    boxes = np.array([ax.get_window_extent().bounds for ax in axes])
    if max(np.ptp(boxes[:, axis]) for axis in (1, 2, 3)) > fig.dpi * 1.5 / 72:
        raise ValueError("Figure 2 plot areas do not align.")
    fig.savefig(output / png_name, dpi=300, bbox_inches="tight")
    fig.savefig(output / pdf_name, bbox_inches="tight")
    plt.close(fig)


def render(mode: str, data: pd.DataFrame, historical: pd.DataFrame, manifest: pd.DataFrame,
           assets: Path, destination: Path) -> None:
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr

    destination.mkdir(parents=True, exist_ok=True)
    print(f"Encoding and aligning {mode} data", flush=True)
    latents, anchors = encode_and_align(data, historical, manifest, assets)
    saved = {name: reference_latent(assets, f"paper_{name}", manifest)
             for name in ("single_vae", "native", "aligned")}
    display_ids = saved["aligned"].index
    labels = manifest.loc[display_ids, "label"]
    stats = {"mode": mode, "mnn_anchors": anchors, "embedding_differences_vs_paper": {}, "umap": {}}
    for name, values in latents.items():
        encoded = pd.DataFrame(values, index=manifest.index, columns=Z_COLUMNS)
        ref = saved[name].loc[manifest.index, Z_COLUMNS].to_numpy()
        stats["embedding_differences_vs_paper"][name] = difference(values, ref)
        encoded.to_csv(destination / f"{name}_latent.tsv", sep="\t", index_label="sample_id")

    matrix = {"original": encoder_input(data.loc[display_ids])}
    if mode == "paper":
        archived_native = saved["native"].loc[manifest.index, Z_COLUMNS].to_numpy()
        archived_aligned = saved["aligned"].loc[manifest.index, Z_COLUMNS].to_numpy()
        check, _ = align(data, archived_native, manifest.label)
        stats["alignment_from_archived_native_vs_paper"] = difference(check, archived_aligned)
    for name in ("single_vae", "aligned"):
        # Figure 2 itself used archived posterior means for B/C. CPU encoder replay
        # above is checked separately because encoder roundoff can change UMAP.
        archived = saved[name].loc[display_ids, Z_COLUMNS].to_numpy()
        matrix[name] = archived if mode == "paper" else latents[name][manifest.index.get_indexer(display_ids)]

    coords, saved_display = {}, {}
    for name, values in matrix.items():
        print(f"Recomputing {mode} UMAP: {name}", flush=True)
        xy = make_umap(values, expression=(name == "original"))
        coords[name] = orient(xy, labels)
        pd.DataFrame({"UMAP1": coords[name][:, 0], "UMAP2": coords[name][:, 1], "label": labels},
                     index=display_ids).to_csv(destination / f"{name}_coordinates.tsv",
                                                sep="\t", index_label="sample_id")
        reference = pd.read_csv(assets / f"figure2_{name}_coordinates.tsv", sep="\t", index_col="sample_id")
        reference = reference.loc[display_ids, ["UMAP1", "UMAP2"]].to_numpy()
        saved_display[name] = orient(reference, labels)
        reference = reference.astype(np.float32)
        stats["umap"][name] = {
            "distance_rank_spearman_vs_paper": float(spearmanr(pdist(xy), pdist(reference)).statistic),
            "raw_coordinates": difference(xy, reference),
            "raw_coordinates_bitwise_equal": bool(np.array_equal(xy, reference)),
        }
    plot(coords, labels, destination)
    if mode == "paper":
        plot(saved_display, labels, destination, "Fig2_reference_redraw.png", "Fig2_reference_redraw.pdf")
    (destination / "verification.json").write_text(json.dumps(stats, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source_options = parser.add_mutually_exclusive_group()
    source_options.add_argument("--assets", type=Path, default=ROOT / "assets")
    source_options.add_argument("--assets-archive", help="HTTPS download URL or local path to the versioned assets ZIP")
    source_options.add_argument("--zenodo-record", help="numeric version-specific Zenodo record ID hosting figure2_assets_v1.zip")
    parser.add_argument("--assets-sha256", help="expected SHA-256 when using --assets-archive")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "raw")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results")
    parser.add_argument("--mode", choices=("compare", "public", "paper", "both"),
                        help="defaults to paper with --zenodo-record and both otherwise")
    args = parser.parse_args()
    if bool(args.assets_archive) != bool(args.assets_sha256):
        parser.error("--assets-archive and --assets-sha256 must be supplied together")
    asset_archive, asset_sha256 = args.assets_archive, args.assets_sha256
    if args.zenodo_record:
        if not re.fullmatch(r"[1-9][0-9]*", args.zenodo_record):
            parser.error("--zenodo-record requires a numeric record ID")
        asset_archive = f"https://zenodo.org/records/{args.zenodo_record}/files/{ZENODO_ASSET}?download=1"
        asset_sha256 = ZENODO_ASSET_SHA256
    mode = args.mode or ("paper" if args.zenodo_record else "both")
    args.outdir.mkdir(parents=True, exist_ok=True)
    assets = (load_asset_release(asset_archive, asset_sha256, args.outdir / "asset_cache")
              if asset_archive else args.assets)
    manifest, archived = paper_inputs(assets)
    if mode != "paper":
        downloads = verified_downloads(args.raw_dir)
        source = figshare_inputs(args.raw_dir, archived)
        converted = compare_inputs(source, archived, manifest.label, args.outdir)
    else:
        downloads = []
    packages = ("numpy", "pandas", "torch", "scanpy", "scikit-learn", "matplotlib", "umap-learn")
    requirements = packages[:2] if mode == "compare" else packages
    (args.outdir / "run.json").write_text(json.dumps({
        "mode": mode, "dataset": "10.6084/m9.figshare.5330593.v2",
        "zenodo_record": args.zenodo_record, "asset_archive_sha256": asset_sha256,
        "seeds": {"expression_pca": EXPRESSION_PCA_SEED, "alignment_pca": ALIGNMENT_PCA_SEED,
                  "neighbors": NEIGHBOR_SEED, "umap": UMAP_SEED},
        "downloads": downloads, "python": platform.python_version(), "platform": platform.platform(),
        "versions": {name: importlib.metadata.version(name) for name in requirements},
    }, indent=2) + "\n")
    if mode in ("paper", "both"):
        render("paper", archived, archived, manifest, assets, args.outdir / "paper")
    if mode in ("public", "both"):
        render("public", converted, archived, manifest, assets, args.outdir / "public")


if __name__ == "__main__":
    main()
