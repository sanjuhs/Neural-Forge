# Learning the existing D82 row coefficients

[Implementation](scale.py) · [Tests](test_scale.py) · [Original decoder](../fixed/README.md)

Each D82 matrix row already has one binary16 coefficient. In the original model the absolute mean or maximum of its latent weights determines that coefficient. Here each row gains its own gradient, while the inference image still stores one binary16 coefficient and the same number of low-bit symbols.

| Training variant | Learned values | D82 trainable scalars |
|---|---|---:|
| `rows` | Row coefficients and RMSNorm gains | 13,792 |
| `recode4` | Same plus 4-bit embedding, readout and attention symbol updates | 938,464 |
| `recode` | Same plus 2-bit feed-forward symbol updates | 3,590,624 |

## Method

Start from the original [D82 checkpoint](../results/overnight/primary/weights.pt). Compute its baseline symbols and coefficients once on CPU with `night_model.encode`. For each coefficient s, train a gain g from zero. The runtime coefficient is `half(s × clamp(1 + 8g, 0.25, 2))`. This parameterization lets a single learning rate make relative changes to both large and small coefficients.

For each adaptable weight, preserve its original symbol plus the residual in symbol units clipped to ±0.375. That moves near-boundary latent values at least ⅛ of a step inside their original bin. Add eight times a trainable displacement initialized at zero. At full quantization, round to the nearest signed 4-bit code in −7 to 7 or to the 2-bit levels −1.5, −0.5, 0.5, 1.5. The integer exporter doubles the latter codes and halves their coefficients. Hard rounding uses straight-through gradients. Frozen symbols stay fixed as their row gains change. Moving averages can be taken in the trainable coordinates before export.

Only the learned coefficients, symbols and normalization parameters survive packing. The optimizer, deltas, gain coordinates and original latent residuals remain on the training host. Use **`lab.scale.pack(model)`** for export. Recomputing heuristic scales would erase the learned coefficients. Decode the bytes with `night_model.unpack` and use the original fixed-point exporter for integer scoring. KV precision is configured separately. The matrix file does not describe whether four, six or eight bits were used for the cache.

## Checks

```sh
OMP_NUM_THREADS=1 python -m unittest -v lab.test_scale
```

The tests verify byte identity with the 1,157,568-byte published D82 matrix image at initialization and compare full logits against the original rolling attention path. Smaller synthetic models exercise gradients, AdamW steps, changes across symbol thresholds and saturation, checkpoint restoration, exact matrix recovery via `night_model.unpack`, and future-token perturbations spanning a cache overwrite at all three cache precisions. These checks establish format compatibility and causality. They do not predict improvement in held-out loss or establish fixed-point inference quality after training.
