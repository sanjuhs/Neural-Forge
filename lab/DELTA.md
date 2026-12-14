# P6 · Gated delta memory

[Implementation](delta.py) · [Tests](test_delta.py) · [D82 baseline](../results/overnight/)

This family tests whether a small, continuously updated associative memory can replace some or all of D82's attention caches. It adapts the [gated delta rule](https://arxiv.org/abs/2412.06464) to D82's projection and storage budget. The layer layout, one-token shift and coefficient choices are specific to this experiment.

## How a token changes memory

For each of eight heads, maintain a matrix S with eight key channels and 16 value channels. Start with zeros at each story. Combine the current normalized residual with a learned per-channel multiple of the previous normalized residual. One 4-bit projection produces the query, key, value and two scalar gates per head. Apply SiLU and unit-length normalization to q and k. Let a = sigmoid(1.5 − forget) and b = sigmoid(write). Compute

```text
M   = a S
err = v − kᵀ M
S   = M + b k err
y   = qᵀ S
```

The write corrects the prediction already associated with the current key. Parallel heads concatenate their outputs, followed by RMS normalization, a 4-bit projection and a residual addition. The 2-bit feed-forward sublayer is shared in design with D82.

Training handles groups of 32 tokens together. The triangular dependence between writes inside a group is solved by five doubling steps. Only the affine state transitions at group boundaries run in sequence. The training workspace is off chip. The modeled chip performs the four recurrence steps above for one token at a time.

## Choices and screening costs

Layers are numbered 1 to 5 here. Non-replaced layers retain a rolling 144-token multi-query attention window with paged rotary phases. Both kinds of layer span an entire story at evaluation. Training crops can start partway through a story and initialize memory from zero.

| Variant | Delta layers | ROM bytes | SRAM bytes | Estimated clocks per token |
|---|---|---:|---:|---:|
| splice | 3 | 1,171,433 | 31,936 | 348,402 |
| hybrid | 1, 3, 5 | 1,169,449 | 30,656 | 320,060 |
| recurrent | All | 1,167,465 | 29,376 | 291,718 |

All three use 72 × 16 KiB ROM banks and eight × 4 KiB SRAM banks after rounding. Each replaced layer trades 5,184 bytes of cached keys and values for 4,096 bytes of 32-bit state and 448 bytes of previous 16-bit input. They share 6,144 bytes of workspace and reserve 512 bytes for tables and history. The 144-slot comparison leaves less than one bank of free SRAM even for the pure recurrent model. With shorter windows, ordinary attention can actually use fewer SRAM bytes per layer. Below 127 cached tokens the bank-independent byte count favors attention.

The ROM estimate counts packed matrices, 16-bit row scales, norm and shift coefficients, a 1 KiB activation table, D82's 12,489-byte decoder and the baseline descriptor, sampler, page and rotary tables. The pure recurrent screen keeps the unused rotary allocation. The cycle model starts from the four-engine [integer schedule](../fixed/cost.py) without suffix copying. It replaces the attention operations with the new projection shapes, 12 clocks per matrix cell for state traffic and arithmetic, separate gate, shift, normalization and control charges, and the [stall allowance](../night_freeze.py) for the resulting slabs and remaining attention tiles.

**Scope.** These are research estimates. Training and scoring quantize matrices at full strength when `q=1`. The recurrence, input activations and nonlinearities still use floating-point arithmetic. The estimates assume a 32-bit state and 16-bit operands, an SRAM port and a pipelined 32 × 18 multiplier. Overflow, state rounding, lookup errors, logic placement and timing need independent checks before an integer deployment claim. Report these scores separately from validated integer ROMs.

## Reproduction and checks

Use the published [D82 configuration](../results/overnight/primary/plan.json). For a warm start, call `model.init_d82(state_dict)` with the published PyTorch parameters. The initializer transfers the embeddings, norms, feed-forward matrices and remaining attention projections. New read projections start at 5% of their random scale so the corresponding residual begins close to the identity. A newly constructed model without this call starts from random weights.

```sh
OMP_NUM_THREADS=1 python -m unittest -v lab.test_delta
```

The tests compare the chunk solve and its gradients against the serial recurrence, perturb future tokens across a cache overwrite, check checkpoint structure and count parameter storage. The causality check holds tensor shapes constant. Varying padded length may change floating-point reduction order and subsequent eight-bit cache rounding.
