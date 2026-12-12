# Alignment and decoder-coordinate verification

The default Docker image runs the repository-root [reproduce.py](../../reproduce.py).
It fits 1-SE Ridge and applies the inverse alignment inside the decoder
during patient-based attribution. The older Informer image uses
[its own entry point](python/package/reproduce.py). The historical
`analyze_cascaded_genes_aligned.py` uses native coordinates and should be
excluded from reproduction of the paper's selected genes.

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

The Ridge entry point differentiates the composite decoder with respect
to the aligned coordinates. In simplified form, the calculation is

```python
inverse = torch.tensor(rotation.T, dtype=torch.float32)
jacobian = torch.func.jacfwd(lambda u: model((u @ inverse).unsqueeze(0)).squeeze(0))
```

IG uses a zero baseline in aligned coordinates and 200 Gauss–Legendre steps.

## Checks during Ridge reproduction

1. Check the input hashes, sample order, group labels, split and number of genes.
2. Use absolute tolerances of `1e-12` for orthogonality and `1e-10` for the
   restored native latent matrix, both with zero relative tolerance.
3. For the first sample in each group, compare signed IG at five gene indices
   (0, 7, 100, 1000 and 4097) with Captum. The tolerances are `atol=2e-6` and
   `rtol=3e-4`. The 25 comparisons are recorded in `captum_checks.csv`.
4. Compare all five gene lists and 4,630 gene–dimension memberships with the
   paper references. See [the Ridge verification record](VALIDATION.md).

## Historical checks

The December 6 Informer run additionally wrote
[coordinate_checks.csv](validation/coordinate_checks.csv) and
[captum_checks.csv](validation/captum_checks.csv). Its largest coordinate
discrepancy was 2.6645352591e-15 and the largest sampled IG difference was
7.4505805969e-9. The current Ridge entry point checks the rotations in memory.
These checks establish computational consistency of the saved transformations.
Biological equivalence of the matched samples and robustness to upstream VAE
retraining require separate evaluation.
