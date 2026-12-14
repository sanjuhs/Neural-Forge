# P5 · Learned finite-state predictors

Can a few discrete state transitions learn regularities that survive a cache eviction? These branches learn which tokens set, clear or preserve memory. They use the same 2,048-token byte-pair vocabulary as D82. Each input occupies one position, including BOS, and predicts the next token. A new story always starts from zero. No counter, position embedding or cache length constrains how long a written bit can persist.

## Transitions and readout

Every token ID addresses one row of commands. Each command has a write bit and a sign bit.

| Code | Stored state after this input | Sign for this input |
|---|---|---:|
| 00 | keep previous | −1 |
| 01 | keep previous | +1 |
| 10 | −1 | −1 |
| 11 | +1 | +1 |

Each lane has three realizable states, including a cold zero until the first write. BOS clears every lane before applying its own learned command. For token *x*, gate *w* and sign *v*, the update is **s′ = (1 − w)s + wv**. The lanes evolve independently. The bank readout can combine their states.

* **latch8** projects the eight updated states directly to a vector of additive logit corrections. It tests persistent, token-triggered flags. A hold command ignores the sign.
* **pair8** projects the eight products of the previous states and the current signs. This tests whether the current token agrees with a past event. A token can read an old association and then replace it. The first prediction after BOS has zero correction.
* **bank128** concatenates the 128 new states, 128 signs and 128 signed previous states. A learned 384 → 128 → 2,048 network with one ReLU turns the features into logits. This branch can operate alone given a sampler and token decoder. Its feature memory is discrete and its readout is neural.

The two small predictors use one signed Q9 coefficient per lane. Each candidate output token selects a multiplier from −3, −1, +1, +3 for each coefficient. The bank uses four-bit signed weights with a positive Q16 row scale and signed Q9 bias. It rounds the hidden activations to Q8 and its logits to Q9, saturating at signed 16-bit limits. The bank uses nearest-even rounding. All three branches add their corrections to the supplied Q9 logits with final signed saturation.

### How training works

[The PyTorch implementation](fsm.py) represents each lane update by an affine pair *(a,b)*, where *a = 1 − w* and *b = wv*. A later pair *(c,d)* after *(a,b)* yields *(ca, cb + d)*. Associative composition permits a parallel prefix scan in logarithmic depth. The scan consumes more temporary work than serial decoding. The [streaming C++ implementation](fsm.hpp) applies commands directly.

Each gate starts as a sigmoid and each sign as a hyperbolic tangent. The parameter `q` interpolates between a smooth forward pass and a discrete one. At `q=1` the forward pass uses the hard write decision and sign. Straight-through gradients still flow through the smooth functions. The output matrices undergo quantization-aware training. For reference scoring, use `model.eval()`, `model.q=1.` and FP32 parameters. The CPU reference uses exactly representable dots and wider postscaling. The packed C++ implementation uses integer arithmetic throughout the branch. Online adaptation updates states only. The commands and readout weights are learned offline.

## Incremental hardware estimates

| Variant | ROM bytes | State and scratch bytes | Added clocks per token |
|---|---:|---:|---:|
| latch8 | 8,224 | 256 | 27,136 |
| pair8 | 8,224 | 256 | 27,136 |
| bank128 | 229,904 | 2,048 | 125,440 |

These are estimates for the branch only. Add any backbone, the common logit buffer, sampling and token decoding, then round to whole ROM and SRAM banks. A standalone predictor still needs the common components. These figures describe an inference design and do not include training, host-side scoring or dataset encoding.

* Each small image uses 4,096 bytes of token commands, 4,096 bytes of output weights, 16 bytes of coefficients and a 16-byte header. The scratch allowance includes the eight states, scaled lane values, a packed row, an accumulator and control. The serial estimate allows 512 clocks for setup and state updates plus 13 per output ID. It assumes one packed row within a 32-bit word, ten clocks for ROM service, and three more for accumulation and the in-place logit update. It needs an eight-lane signed add/subtract datapath or equivalent.
* The bank image uses 65,536 bytes of token commands, 155,648 bytes of matrix codes, 8,704 bytes of scales and biases and a 16-byte header. Its scratch allowance includes 128 state bytes, 384 feature bytes, 256 hidden bytes and register and control headroom. The estimate allows 4,096 setup clocks, two clocks per x32 matrix word using striped ROM, and 20 per output row for scales, biases, rounding and control. This assumes eight dot-product lanes and a fixed-point scaling unit.
* With the D82w108 schedule, a small branch gives **1,178,473 ROM bytes, 24,752 SRAM bytes and 384,434 modeled clocks** before any other add-ons. It needs a seventh SRAM bank under this accounting. With the 144-token D82 schedule the same branch reaches 418,454 modeled clocks, exceeding the 400,000-clock cap. Separately charged logic, wiring and bank contention still require validation. No complete integrated timing, area or power result follows from these sums.

## Export and verify

From the repository root, use an existing PyTorch state dictionary and a new output path. Pass `--prefix branch.` if keys have that prefix.

```sh
python -m lab.fsm --variant latch8 --weights runs/latch8.pt --out runs/latch8.fsm
OMP_NUM_THREADS=1 python -m unittest -v lab.test_fsm
```

The tests cover causal prefixes, resets at BOS, 2,000-step serial parity, gradients, image sizes and a C++17 check that reconstructs all corrected logits, including saturation, on generated inputs. The C++ check needs `g++`. To use the header, keep a vector of ROM bytes alive while the decoder uses it. Initialize the logit buffer to zero for standalone use or to the backbone's pre-sampling Q9 logits for a residual. Require `machine.vocab()` to match the logit buffer length.

```cpp
nf::Fsm machine(rom);
machine.reset();
machine.apply(0, logits.data());  // BOS predicts the first text token
```

The NFS1 image starts with the four bytes NFS1 followed by six little-endian unsigned 16-bit values. They are variant index, vocabulary count, lane count, logit fractional bits (9), and two reserved zeros. Variant order is latch8, pair8, bank128. The two small images then carry the eight Q9 coefficients. The token command rows follow, packed low lane first in each byte. Small output fields use the four multipliers in ascending order. Bank matrix rows start with the Q16 scale and signed Q9 bias, then two offset-by-eight nibbles per byte, low column first.

## Controlled memory probes

Can training recover a simple dependency beyond its training horizon? The optional CPU experiment `python -m lab.test_fsm --probe` trains on synthetic 32-token sequences. Each starts at BOS followed by a random bit represented by token 1 or 2. The rest are unrelated filler tokens. After the last token the readout either recalls the original bit or predicts its XOR with a second random bit encoded by the last token. The loss considers only two output logits. Evaluation length is 128 tokens.

| Model | Recall correct out of 128 per seed | Recall accuracy | XOR correct out of 128 per seed | XOR accuracy |
|---|---|---:|---|---:|
| latch8 | 128, 128, 128, 63, 62 | 79.53% | 65, 104, 69, 58, 69 | 57.03% |
| pair8 | 128, 65, 128, 70, 55 | 69.69% | 66, 128, 128, 59, 72 | 70.78% |
| bank128 | 128, 128, 128, 128, 128 | 100% | 128, 128, 128, 128, 128 | 100% |

Training used 180 AdamW steps at 0.005 with batches of 16. Quantization ramps from step 40 to step 110. The five initialization seeds are 23, 47, 76, 91 and 123. Separate matched training and evaluation streams use those seeds plus 1,000 and 2,000 respectively. The largest branch solved both synthetic tasks consistently. Both small predictors sometimes failed to learn even this single dependency. The bank also has far more learned parameters. These probes say nothing directly about TinyStories BPC.
