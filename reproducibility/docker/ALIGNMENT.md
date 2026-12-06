# Alignment and decoder-coordinate verification

The current paper's patient-based IG results use inverse alignment within the
decoder differentiation. The supported entry point is
[`python/package/reproduce.py`](python/package/reproduce.py), also supplied in
the existing `BRAID_VAE_latent_reproduction.zip` companion archive. These two
copies were verified to be byte-identical when this documentation was prepared.
The repository-root `analyze_cascaded_genes_aligned.py` is a historical script;
its native-coordinate attribution must not be used to reproduce the current lists.

## Coordinate convention

Latent vectors are rows. For group s, the forward map is `U_s = Z_s @ R_s`,
and the inverse is `Z_s = U_s @ R_s.T`. The corrected decoder is therefore
`F_s(U_s) = D_s(U_s @ R_s.T)`. Each decoder is paired with its own saved rotation
and trained checkpoint. TCGA normal is the reference group and has the identity
rotation. The Procrustes map is orthogonal, without an added translation or scale.

The documented upstream matching uses 4,098 input genes, 20 expression-space
principal components, and k=5 mutual nearest neighbors in each direction, with
TCGA normal as the reference. The present reproduction route **loads the saved
alignment matrices and latents**; it does not recompute PCA, MNN anchors, or
Procrustes fitting. It verifies application of the saved transformation, not
independent recovery of the upstream fit or robustness to different parameters.

## Inverse mapping inside differentiation

The implementation constructs `rt` from the transpose of the saved rotation,
then evaluates the Jacobian of the entire composition:

```python
rt = torch.tensor(rotation.T, dtype=torch.float32)
jac = torch.func.jacfwd(lambda u: net((u @ rt).unsqueeze(0)).squeeze(0))
```

Thus the derivatives are with respect to aligned coordinates. The inverse is
not an external preprocessing operation followed by attribution to native axes.
The optional analytic backend implements the same composition and chain rule.
IG uses a zero baseline in aligned coordinates and 200 Gauss–Legendre steps.

## Checks on each normal execution

Run the documented command with ordinary Python; do not use `python -O`, which
disables Python assertions used by these checks.

1. Verify input SHA256 hashes, sample alignment, group labels, and gene counts.
2. For every group, check orthogonality with
   `np.allclose(R.T @ R, I, atol=1e-12)` (NumPy's default relative tolerance),
   and require the maximum difference between `U @ R.T` and the supplied native
   latent matrix to be below `1e-10`. Record this in `coordinate_checks.csv`.
3. Compare the first patient's signed IG in each group for five gene outputs
   (indices 0, 7, 100, 1000, 4097) against reverse-mode Captum IG of
   `net(x @ rt)`. Require `torch.allclose` with `atol=2e-6, rtol=3e-4` and record
   the 25 checks in `captum_checks.csv`. This is an implementation cross-check on
   sampled outputs, not an exhaustive check of every patient–gene pair.
4. Compare recomputed dimension and gene selections with the archived reference
   and recheck the input hashes at completion. Failed checks stop the normal run.

## Observed results

In the verified Linux ARM64 CPU run, the largest inverse-coordinate discrepancy
was **2.6645352591e-15** across all five groups. The largest sampled IG discrepancy
against Captum was **7.4505805969e-9**. The corresponding per-group and per-output
records are published in `validation/coordinate_checks.csv` and
`validation/captum_checks.csv`.

The run recovered all five dimension sets, all five candidate-gene sets, and all
4,630 gene–dimension memberships. These results were calculated with the inverse
map inside the decoder. They establish computational consistency and reproduction
from the saved inputs, not biological equivalence of MNN anchors, removal of cohort
effects, or robustness to upstream VAE retraining. See [VALIDATION.md](VALIDATION.md)
for the full numerical comparison and cross-platform limitations.
