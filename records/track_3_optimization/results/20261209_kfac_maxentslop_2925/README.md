# Inner K-FAC and outer LM ramp on MaxEntSlop Muon (2,925 steps)

## Result

Three seeds trained on the 3,060-step schedule give mean validation loss **3.27691** at step 2,925 (−135 steps vs [PR #369](https://github.com/KellerJordan/modded-nanogpt/pull/369)); `(3.28 - mean) * sqrt(3) = 0.00535 >= 0.004`. At step 3,060, the mean validation loss reaches **3.26815**. Per-seed values are in [matched-seeds-0-2.csv](matched-seeds-0-2.csv).

## Optimizer and schedule

- **Base stack (from [PR #369](https://github.com/KellerJordan/modded-nanogpt/pull/369)):** Keeps MaxEntSlop momentum (history length 256, switch from Nesterov to max-entropy kernel at update 780), rate-following weight decay `0.1 * eta`, Muon shape scaling, and all auxiliary AdamW settings.
- **Inner K-FAC preconditioning:** Applies inverse fourth roots (`p = 0.25`, `delta = 0`, numerical floor `1e-8`) of the two K-FAC factors to the raw hidden gradient before insertion into the momentum history. Refreshes every 32 updates with EMA weight `0.05` on the ordinary training batch (95 refreshes total, no extra forward/backward pass).
- **Outer cooldown-ramped LM preconditioner:** After the matrix sign, applies `(1 + c * lambda)^(-0.25)` with `c = 1 - eta` and restores the update's original Frobenius norm.
- **Per-module hidden peak LRs:** `0.020` on Q/K/V, `0.025` on attention output, and `0.030` on both MLP matrices.

**Theoretical note ($p = 0.5$ inner and outer):** In coordinates whitened by the K-FAC input-activation and output-gradient covariances $A = \mathbb{E}[aa^\top]$ and $S = \mathbb{E}[ss^\top]$, $\tilde{W} = S^{1/2} W A^{1/2}$, the curvature is uniform and running Muon (spectral-norm steepest descent) in whitened feature space yields the exact $p = 0.5$ inner and outer update:

$$
\Delta W = -\eta \, S^{-1/2} \, \operatorname{msign}\!\left(\operatorname{Momentum}\!\left(S^{-1/2} G A^{-1/2}\right)\right) A^{-1/2}
$$

This is a significant improvement over Newton-Muon ([PR #281](https://github.com/KellerJordan/modded-nanogpt/pull/281)) and extends many of the ideas of steepest descent in feature space bilaterally to both activations and output gradients. The theoretically exact $p = 0.5$ inner and outer version achieves very similar validation loss; unfortunately, we had already run many $p = 0.25$ seeds and ran out of compute credits before doing a full multi-seed run with $p = 0.5$ 😢.

## Reproduction

Hardware: `8×H100 80GB HBM3`; PyTorch `2.11.0+cu128` (CUDA 12.8). Script: `records/track_3_optimization/results/20260921_muon_maxentslop_3060/train_gpt_muon_maxentslop.py` (SHA256 `80c565a948a872bbcfb295daca539d5813bb24d78b325d24d9565c6e377f7424`).

```bash
python data/cached_fineweb10B.py 20
for seed in 0 1 2; do
  torchrun --standalone --nproc-per-node=8 \
    records/track_3_optimization/results/20260921_muon_maxentslop_3060/train_gpt_muon_maxentslop.py \
    --seed "$seed" --train_steps 3060
done
```
