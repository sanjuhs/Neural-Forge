# Replay fixed-point projection inputs against RTL

Build the [integer decoder](README.md), export the corresponding fixed ROM and install Icarus Verilog. Run these commands from the repository root. Change the trial, data and executable paths to match the export. Use a new file for the saved vectors.

```sh
OMP_NUM_THREADS=1 python -m fixed.vectors runs/B2s --data data/night \
  --rom runs/fixed/B2s.bin --exe runs/fixed/decoder --out runs/fixed/B2s.pt
OMP_NUM_THREADS=1 python rtl/image_check.py runs/B2s runs/fixed/sim \
  --all --vectors runs/fixed/B2s.pt
OMP_NUM_THREADS=1 python -m unittest fixed.test_vectors
```

The utility chooses the first development story long enough to overwrite the first KV ring slot and still provide a next-token target. Position zero is BOS. The label is used only for likelihood verification.

1. Rebuild the fixed-point coefficients, verify the ROM byte for byte and check the deployment screen.
2. Run the C++ streaming decoder through the first overwrite. Compare all KV writes, pre-temperature logits and probability numerators with the dense causal integer reference.
3. Reconstruct the last position from its embedding, integer RMSNorm, rotary phases and the most recent context of actual C++ cache writes. Check every reconstructed key, value and peak against the current write. Check the final logits against the streaming decoder.
4. Save a signed int16 input vector with ten fractional bits and a signed int32 raw row sum for each matrix, including the tied readout. The trace identifies the model, fixed ROM, executable, selected policy and development split by SHA-256.
5. The RTL checker verifies each saved sum against the original packed coefficients, then streams all x32 words and checks the projection engine's responses. Conversion of row scales to fixed point leaves the stored W2/W4 codes unchanged.

For B2s, development story 0 is nonempty validation record 6200. At input position 176, token 1241 overwrote slot zero. The first 177 inputs matched over 25,488 KV bytes, 362,496 logits and 531 probability numerators. Icarus passed all 7,552 row completions from 17 matrices in 282,631 testbench clocks.

The RTL test covers one input vector per matrix and the unscaled dot products only. It does not exercise the rest of the decoder in RTL. Testbench clocks include stimulus and pipeline handling and do not predict end-to-end token throughput.
