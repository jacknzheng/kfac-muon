# Inner K-FAC and outer LM ramp on MaxEntSlop Muon (2,925 steps)

## Result

Three seeds trained on the 3,060-step schedule give mean validation loss **3.27691** at step 2,925 (−135 steps vs [PR #369](https://github.com/KellerJordan/modded-nanogpt/pull/369)); `(3.28 - mean) * sqrt(3) = 0.00535 >= 0.004`. At step 3,060, the mean validation loss reaches **3.26815**. Per-seed values are in [matched-seeds-0-2.csv](matched-seeds-0-2.csv).

## Optimizer and schedule

- **Base stack (from [PR #369](https://github.com/KellerJordan/modded-nanogpt/pull/369)):** Keeps MaxEntSlop momentum (history length 256, switch from Nesterov to max-entropy kernel at update 780), rate-following weight decay `0.1 * eta`, Muon shape scaling, and all auxiliary AdamW settings.
- **Inner K-FAC preconditioning:** Applies inverse fourth roots (`p = 0.25`, `delta = 0`, numerical floor `1e-8`) of the two K-FAC factors to the raw hidden gradient before insertion into the momentum history. Refreshes every 32 updates with EMA weight `0.05` on the ordinary training batch (95 refreshes total, no extra forward/backward pass).
- **Outer cooldown-ramped LM preconditioner:** After the matrix sign, applies `(1 + c * lambda)^(-0.25)` with `c = 1 - eta` and restores the update's original Frobenius norm.
- **Per-module hidden peak LRs:** `0.020` on Q/K/V, `0.025` on attention output, and `0.030` on both MLP matrices.

## Reproduction

Hardware: `8×H100 80GB HBM3`; PyTorch `2.11.0+cu128` (CUDA 12.8). Script: `train_kfac_maxentslop.py` (SHA256 `aa9f42b2d40da6afd96b7bd1c732dcd56556d521dd51126417ffe1a411ffad9e`).

```bash
python data/cached_fineweb10B.py 20
for seed in 0 1 2; do
  torchrun --standalone --nproc-per-node=8 \
    records/track_3_optimization/results/20261209_kfac_maxentslop_2925/train_kfac_maxentslop.py \
    --seed "$seed" --train_steps 3060
done
```
