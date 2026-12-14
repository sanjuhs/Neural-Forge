# Sparse discrete refinement of a packed D82 model

[Implementation](refine.py) · [Tests](test_refine.py) · [Learned scale baseline](SCALE.md)

Can a few changes to the discrete weights improve on a calibrated D82? Both variants keep the learned positive row coefficients and RMSNorm gains. Each optimization step also proposes a bounded set of edits to the **original** 2-bit and 4-bit codes. Edits can move to a different location or disappear over training. At export the code changes are folded into the original matrices.

| Variant | Maximum change per matrix row | Constraint |
|---|---|---|
| `sparse` | One symbol changes by one level | Choose the largest feasible absolute proposal |
| `swap` | Two symbols each change by one level | One increases and one decreases, preserving the unscaled row sum |

One level means moving to an adjacent value in the ordered quantizer. It can change more than one physical bit. For D82's 11,328 matrix rows, these limits allow at most 11,328 or 22,656 changed weights out of 3,576,832. The limits apply to every exported checkpoint relative to the same starting symbols. The coefficients can still change in every row.

## Choosing edits

For a row of n symbols c, let p be eight times a trainable vector initialized to zero. A row gain already handles movement parallel to c. Remove that component from p by subtracting `c × dot(c,p) / max(dot(c,c), 1e-8)`. For a balanced pair, center c and p first. The straight-through gradient uses this same projection. The forward pass uses the hard symbols at full quantization.

Use a row-dependent threshold

```text
r = sqrt(2 × ln(n) × mean(p²) + 0.05²)
```

The width term is motivated by maxima of random proposal scores. The constant floor suppresses edits early in training. This heuristic grants no statistical significance to a selected edit. Coordinates at the code limits cannot move outward. A single edit requires an absolute score above r. A pair requires both proposed directions to exceed r/2 and their combined score to exceed 2r. If the requirements fail, the row retains its original codes.

For a row with a common input offset, equal and opposite code changes cancel the direct offset contribution to the change in the unscaled dot product. This property can be useful in layers following a ReLU. It does not guarantee lower prediction error. Inputs vary, coefficients change, and there may be only one useful edit.

## Transfer and comparison

A `Branch(cfg, kv, variant)` can initialize from the published D82 state via `init_d82` or load a `lab.scale` checkpoint trained with `rows`. With the latter, keep the same model dimensions, window, cache precision and side predictor. The loader accepts an entire missing set of displacement parameters and initializes it to zero, including when nested under `System`. It rejects fractional source codes and incomplete displacement sets under strict loading. The comparison against continued `rows` training should use the same starting weights, seed, learning rate, crop length and update budget.

Use `refine.edits(model)` to count hard changes by precision and `refine.pack(model)` to export. The additional optimizer state and displacement coordinates are used only during training. No proposal scores, thresholds or edit indices go into inference ROM. The D82 matrix dimensions, data format, cache and schedule stay unchanged at identical configuration. As in the row baseline, the cache precision and any side predictor must be tracked separately. Validate a selected export with the integer decoder.

```sh
OMP_NUM_THREADS=1 python -m unittest -v lab.test_refine
```

The tests cover zero-edit image identity with published D82, warm starts including nonzero gains, bounded and balanced edits, saturation, checkpoint round trips, gradient projection, future-token perturbations and exact low-bit recovery through `night_model.unpack`.
