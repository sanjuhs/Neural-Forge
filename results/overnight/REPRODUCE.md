# Reproduce the frozen D82 experiments

Start at the repository root. All commands use local compute. None rent a GPU. Use a new directory for generated outputs. The published images can be used directly.

## Run the model without Python

Use a little-endian CPU and a C++20 compiler. To generate text, the decoder needs just one file containing the weights, quantization constants, sampling policy and token-to-byte table. The first integer is the random seed, the second is the token limit.

```sh
mkdir -p runs/replay
g++ -std=c++20 -O3 -march=native fixed/decoder.cpp -o runs/replay/decoder
for kind in primary economy; do
  trial=results/overnight/$kind
  runs/replay/decoder --sample "$trial/fixed.bin" 17 200 > "runs/replay/$kind.txt"
  cmp "runs/replay/$kind.txt" "$trial/seed17.txt"
done
```

Samples start from BOS. The sampler stops at token zero or the limit. Story-aligned training never scores a terminal marker, so reliable stopping is untrained. The unedited samples reach the token cap. A cutoff may split a sentence or even a UTF-8 code point.

## Verify the saved experiment offline

Use Python 3.12 with the packages in [requirements.txt](../../requirements.txt). The original runs used PyTorch 2.8.0, NumPy 2.3.5 and tokenizers 0.22.2.

```sh
python -m pip install -r requirements.txt
python night_verify.py
```

This recomputes the selection from development evidence, packs the CPU state dictionary, regenerates both fixed images and bank manifests, checks the archived projection metadata and recomputes the reported loss statistics and paired intervals. It does not execute the hardware simulator or score new tokens. The original [freeze commit](https://github.com/sanjuhs/Neural-Forge/commit/f4e63487db362560813befe972089b8a2986ae1a) anchors the evidence predating the holdouts.

## Score the model on the public text

The preparation step downloads a pinned training prefix and validation text from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). It fits the byte-level BPE on the first 8,192 eligible training stories. Compare the split and decoder hashes to the [prefix manifest](v2048/metadata.json) before comparing results. Use the published policies unchanged.

```sh
python night_data.py --data data/night
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for kind in primary economy; do
  trial=results/overnight/$kind
  for split in dev fresh canonical; do
    python -m fixed.study "$trial" --data data/night --exe runs/replay/decoder \
      --split "$split" --frozen "$trial/fixed.bin" --workers 2 \
      --out "runs/replay/$kind-$split.json"
  done
done
for split in fresh canonical; do
  python night_effect.py "runs/replay/primary-$split.json" \
    "runs/replay/economy-$split.json" --by-window
done
```

The training proxy, mixed-arithmetic screen and fixed-point score have different arithmetic and context rules. Compare with the `scores.selected` entry of the matching fixed report. A local executable can have a different SHA-256 under another compiler. The original four reports must all match the frozen executable and split hashes. Host timings also vary. For future searches, reserve new evaluation stories. These results are now public.

## Check the bank images and RTL

The measured input vector comes from the first cache overwrite on development story 0. Use Icarus Verilog 12 for the projection tests. The complete trace procedure is in [fixed/VECTORS.md](../../fixed/VECTORS.md).

```sh
for kind in primary economy; do
  trial=results/overnight/$kind
  out=runs/replay/$kind
  python -m fixed.banks "$trial/fixed.bin" --out "$out/banks" --hex --engines 3
  cmp "$out/banks/manifest.json" "$trial/banks.json"
  python -m fixed.banks --verify --out "$out/banks" --recover "$out/readback.bin"
  cmp "$out/readback.bin" "$trial/fixed.bin"
  python -m fixed.vectors "$trial" --data data/night --exe runs/replay/decoder \
    --rom "$trial/fixed.bin" --out "$out/trace.pt"
  python rtl/image_check.py "$trial" "$out/sim" --all --vectors "$out/trace.pt"
done
```

## Training lineage

The 10,000-step architecture trial D63 led to a longer restart, D63p. The following sequence recreates the three stages from that restart on an existing CUDA machine. Each stage starts a new AdamW optimizer. The original checkpoints used BF16 autocast on RTX 4090 GPUs. Exact learned codes may change with software, kernels and hardware. For identical inference use the committed fixed ROM.

```sh
python night_expand.py --data data/night --out data/full
cfg=$(python -c 'import json; print(json.dumps(json.load(open("results/overnight/primary/plan.json"))["config"]))')
python night_train.py --config "$cfg" --data data/full --stories --out runs/D63p \
  --seed 91 --steps 85000 --every 2500 --lr .0018 --burn .26 --ramp .40 --average 750
python night_train.py --config "$cfg" --data data/full --stories --out runs/D80 \
  --hard --seed 557 --steps 7500 --every 500 --lr .00013 --average 360 \
  --parent runs/D63pavg/best.pt
python night_train.py --config "$cfg" --data data/full --stories --out runs/D82 \
  --hard --seed 991 --steps 25000 --every 1000 --lr .00009 --average 600 \
  --parent runs/D80avg/best.pt
python night_select.py runs/D82 --mode paged --data data/night
python night_window.py runs/D82 --lengths 108 --data data/night --device cpu
```

The [full training manifest](v2048/full_metadata.json) records the source digest, training stream digest, exclusions and vocabulary. Sampling uses replacement. The original D82 checkpoint was chosen by the training proxy at step 1. Retain the original 25,000-step horizon when replicating the learning-rate schedule. To train a new branch directly, pass `--parent results/overnight/primary/weights.pt` and the same model configuration to `night_train.py`. The file contains model parameters only. It has no optimizer state. D82w108 reuses the learned weights, rebuilds the rotary table and fits its own copy coefficients on the reserved calibration slice.
