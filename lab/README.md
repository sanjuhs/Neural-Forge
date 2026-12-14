# Predictor diversity lab

Start with the [results](../results/diversity/README.md), [evaluation protocol](PROTOCOL.md) and [prior D82 baseline](../results/overnight/README.md). A lower BPC means fewer bits are required to predict each character. All denominators count original Unicode code points. Neural models predict tokens in a shared 2,048-symbol byte-pair vocabulary.

| Study | Implementation | What changes |
|---|---|---|
| P1 | [Integer control](../fixed/README.md), [cache](kv_cost.py), [row scales](SCALE.md), [code changes](REFINE.md) | Precision, context, coefficients and discrete low-bit weights |
| P2 | [Statistical context mixing](STAT.md) | Suffix lengths and a prior |
| P3 | [Prediction by partial matching](STAT.md) | Escape and backoff probabilities |
| P4 | [Counts](models.py) | Learned corrections from saturating per-story frequencies |
| P5 | [Learned automata](FSM.md), [slower writes](SLOW.md), [recency and copy](FASTSTATE.md), [learned transitions](MEMORY.md) | Standalone state machines, 8-lane adapters, lookup tables and keyed updates |
| P6 | [Gated delta memory](DELTA.md) | Replace one, three or five attention layers |
| P7 | [Symbolic experts](SYMBOLIC.md) and [learned role bindings](ROLE_NET.md) | Actors, partners, possessions and dialogue |
| P8 | [Phrase models](PHRASE.md) | Literal phrase completions and learned class templates |
| P9 | [Hyperdimensional memory](SYMBOLIC.md) | XOR binding and Hamming similarity |
| P10 | [Confidence mixtures](mix.py), [neural margin gates](GATE.md) and [lossless coding](CODEC.md) | Decide how to use another predictor before observing the next token |

## Reproduce the released study

Use a little-endian Linux host, Python 3.12, a C++20 compiler and the dependencies in the repository. Training used PyTorch 2.8.0 with CUDA 12.8, BF16 autocast and a separate RTX 4090 for each queue. All commands below run at the repository root. None rents hardware. Start with clean output directories.

### Offline checks

The audit replays the decision, checks training curves, validates the spend receipt, repacks weights and verifies paired comparisons. The check command verifies the source, development ranking, frozen choices and deployed images. The comparison command recomputes the paired bootstrap from per-story measurements. These checks run without downloading the dataset.

```sh
python -m pip install -r requirements.txt
R=results/diversity
W=runs/diversity
mkdir -p "$W"
python -m lab.audit
python -m lab.tradeoff
python -m lab.study check "$W"
python -m lab.study compare "$W"
python -m lab.restore "$R/primary"
python -m lab.layout "$R/primary" --export "$W/banks" --report "$W/layout.json"
python -m lab.dashboard "$R" --out "$W/dashboard.html"
```

The bank exporter writes the composite payload in round-robin x32 order. The [agecopy](rtl/), [counter](memrtl/) and [gate](gatertl/) RTL test benches have their own address mapping for the side table. Each layout has an independent readback test. The minimum matrix-bank reissue interval is ten clocks. Full-chip routing, power and timing are open.

### Sample from exactly the evaluated distribution

The hybrid decoder needs both images and the executable matching its KV precision. Running the original baseline executable on the backbone alone drops the extra memory and can use the wrong cache precision. The sampler uses a 62-bit integer CDF draw and writes raw bytes until BOS or the token cap. The cap can interrupt a multi-byte character.

```sh
bash lab/build.sh "$W/bin"
D="$R/primary"
K=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["kv"])' "$D/deployment.json")
"$W/bin/sample$K" "$D/fixed.bin" 17 200 "$D/side.bin"
```

### Reconstruct the data and rerun scores

The published dataset manifest includes SHA-256 checksums, counts and offsets. The prefix preparation downloads and tokenizes the original training prefix and validation file. Full training also requires the expanded stream. The 512 fit stories are for mixture training. The 256 tune stories provide a separate check of that procedure. Neither belongs to the two final test sets.

```sh
python night_data.py --data "$W/prefix"
python -m lab.data "$W/prefix" "$W/data"
cmp "$W/data/manifest.json" "$R/manifest.json"
python -m lab.pool_archive "$W" "$R"
python -m lab.error_profile "$W" "$R"
cp -r "$R" "$W/replay"
python -m lab.study score "$W" --out "$W/replay" --jobs 3
python -m lab.test_codec --report --rom "$D/fixed.bin" --fsm "$D/side.bin" \
  --codec "$W/bin/codec$K" --stories "$W/data/dev.jsonl" --out "$W/codec"
```

The score command evaluates all frozen models on both new splits. Executable hashes can depend on the compiler and CPU. Per-story losses are accumulated in double precision from the stored float32 log probabilities. The corpus loss comes directly from the integer CDF in double precision. Small last-digit differences are expected.

### Retrain the statistical experts

```sh
python night_expand.py --data "$W/prefix" --out "$W/full" --workers 4
"$W/bin/phrase_train" "$W/full/train.bin" "$W/data/prior.bin" "$W/phrase" 24000000
for part in dev fit tune; do
  python -m lab.streams "$part" "$W/data" "$W/$part" --exe "$W/bin/experts" --phrase "$W/phrase"
  "$W/bin/probe8" results/overnight/primary/fixed.bin "$W/$part/tokens.bin" "$W/$part/D82.bin"
  "$W/bin/probe8" results/overnight/economy/fixed.bin "$W/$part/tokens.bin" "$W/$part/D82w108.bin"
done
python -m lab.mix "$W" "$W/mix.json" D82 D82w108
```

The [archived 28-arm study](pool_archive.py) also includes neural and recurrent experts. It stores two natural logs per target per predictor, the observed symbol probability and the largest predicted probability. These suffice for the documented gates, constant-weight fits and hindsight diagnostics. They cannot reconstruct a generative mixture. The file contains no raw text.

### Reproduce a training plan

The [ledger](../results/diversity/ledger.jsonl) contains actual training configurations, step counts, best checkpoint provenance and hashes. Training used story-aligned crops with masked targets beyond the story. The evaluation cache rolls across the whole story. CUDA training and reduction order can vary. The published weight-to-ROM conversion is exact.

```sh
python - "$R" "$W" <<'PY'
import json, pathlib, sys
r, w = map(pathlib.Path, sys.argv[1:])
trials = {x['id']:x for x in map(json.loads,(r/'ledger.jsonl').read_text().splitlines())}
name = json.loads((r/'freeze.json').read_text())['choices']['primary']['name']
def produce(name):
    record = trials[name]
    if 'derived' in record:
        return produce(record['derived']['parent'])
    plan = record['plan'].copy()
    for key in ('source','parent'):
        if key in plan:
            produce(plan[key])
    if plan.get('alpha'):
        plan['teacher'] = str(r/'teacher')
    queue[name] = plan
queue = {}
produce(name)
(w/'queue.json').write_text(json.dumps(queue,indent=2))
PY
python -m lab.wave "$W/queue.json" --data "$W/full" --root "$W/archive" \
  --base results/overnight/primary/weights.pt
```

For cache variants run `python -m lab.derive ROOT PARENT --kv BITS --context LENGTH` after recording a `complete` file with the SHA-256 digests of the parent's files. The study keeps the packed matrices intact, rebuilds the rotary table and changes the side table's attention threshold. For any trained candidate with a supported integer backbone, run `python -m lab.replay TRIAL DEST DATA --exe PROBE`. Select the correct probe executable for the cache width. Raw standalone bank results are independently checked by [bank.cpp](bank.cpp).

### Verification suites

```sh
python -m unittest -q
python -m unittest -q rtl.variants.test_variants rtl.helpers.test_helpers
for test in stat symbolic phrase; do
  g++ -std=c++20 -O3 -Wall -Wextra "lab/test_$test.cpp" -o "$W/test_$test"
  "$W/test_$test"
done
```

The RTL stage additionally uses Icarus Verilog. See [FastState](FASTSTATE.md), [learned counters](memrtl/README.md) and [margin gates](gatertl/README.md) for development-story replay, mapping and timing commands.
