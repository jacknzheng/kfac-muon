# K-FAC Muon with cooldown-ramped outer LM preconditioner (3,100 steps)

## Result

Eight runs trained on the 3,100-step schedule give mean validation loss **3.27847** at step 3,100 (−150 steps vs [PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323)); `(3.28 - mean) * sqrt(8) = 0.00433 >= 0.004`. Per-seed values are in [validation.tsv](validation.tsv).

## Optimizer and schedule

- **Inner K-FAC preconditioning:** Estimates input activation and output-gradient K-FAC factors for every hidden weight matrix on the ordinary training batch every 32 updates (EMA new-sample weight `0.05`, 96 refreshes total, no extra forward/backward pass). Applies inverse fourth roots (`p = 0.25`, `delta = 0`, numerical floor `1e-8`) to the raw gradient before Muon momentum accumulation and Newton-Schulz orthogonalization.
- **Outer cooldown-ramped LM preconditioner:** Reuses the same K-FAC eigenbases after the matrix sign to rescale each eigen-direction on each side by `(1 + c * lambda)^(-0.25)`, where `lambda` is the eigenvalue normalized by the factor's mean eigenvalue, then restores the update's original Frobenius norm. `c` is `0` during the first 30% flat-LR phase (930 updates) and ramps linearly to `1` over the 70% cooldown phase.
- **Hyperparameters & constraints:** Shared hidden-matrix peak LR `0.0275`, weight decay `0.05`; auxiliary AdamW groups, architecture, data, and batch size unchanged from [PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323).

**Theoretical note ($p = 0.5$ inner and outer):** In coordinates whitened by the K-FAC input-activation and output-gradient covariances $A = \mathbb{E}[aa^\top]$ and $S = \mathbb{E}[ss^\top]$, $\tilde{W} = S^{1/2} W A^{1/2}$, the curvature is uniform and running Muon (spectral-norm steepest descent) in whitened feature space yields the exact $p = 0.5$ inner and outer update:

$$
\Delta W = -\eta \, S^{-1/2} \, \operatorname{msign}\!\left(\operatorname{Momentum}\!\left(S^{-1/2} G A^{-1/2}\right)\right) A^{-1/2}
$$

This is a significant improvement over Newton-Muon ([PR #281](https://github.com/KellerJordan/modded-nanogpt/pull/281)) and extends many of the ideas of steepest descent in feature space bilaterally to both activations and output gradients. The theoretically exact $p = 0.5$ inner and outer version achieves very similar validation loss; unfortunately, we had already run many $p = 0.25$ seeds and ran out of compute credits before doing a full multi-seed run with $p = 0.5$ 😢.

## Reproduction

Hardware: `8×H100 80GB HBM3`; PyTorch `2.11.0+cu128` (CUDA 12.8). Script: `train_gpt.py` (SHA256 `ae9edb4d7053f461f64fc313da7bcbcd4ffb0e7d8171c34e70aab05ba73c7e8e`).

```bash
python data/cached_fineweb10B.py 20
for seed in 0 1 2 3 4 5 6; do
  mkdir -p "logs/kfac-muon/seed$seed"
  torchrun --standalone --nproc-per-node=8 \
    records/track_3_optimization/results/20261209_kfac_muon_3100/train_gpt.py \
    --seed "$seed" --name "kfac-muon-seed$seed" --out-dir "logs/kfac-muon/seed$seed"
done
```
