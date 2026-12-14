# P8 · Learned phrases and distributional templates

Can a small dictionary of recurring contexts improve prediction, and can a slot learned from neighboring words stand in for a particular token? The three predictors use the same 2,048-entry training vocabulary as D82. They start each story from BOS and give a probability to every possible next token before observing it. These are variable-order statistical predictors. Their hierarchies consist of phrases nested by suffix. They do not parse complete stories or track facts.

## Development experiment

The [trainer](phrase_train.cpp) used the first 24,000,000 text targets of the full training stream. It skipped BOS as a target and retained it as a context boundary. The common unigram prior comes from the separate training prefix in [data.py](data.py). The [runtime](phrase.hpp) reloaded each packed image and scored all 40,676 development targets in 192 stories, totaling 149,864 Unicode code points.

| Predictor | Phrase ROM | Contexts | Stored continuations | Development BPC |
|---|---:|---:|---:|---:|
| `phrase_tiny` | 5,120 B | 277 | 1,433 | 1.861806 |
| `phrase_full` | 1,146,880 B | 48,349 | 379,671 | **1.048629** |
| `phrase_class` | 1,146,880 B | 43,840 | 396,708 | 1.068432 |

The two larger variants have the same byte allowance. Substituting learned slots for older tokens cost 0.019804 BPC here. The larger number of possible continuations did not compensate for lost lexical identity. The pure phrase predictors trail D82's 0.544922 development BPC. Whether they add information beyond D82 requires a separate mixture test.

### What the slots learned

The classifier keeps BOS and the 63 most common tokens in their own slots. For every remaining token, it builds a histogram of the immediate left and right neighbor. Each side has bins for BOS, 127 common tokens and all remaining tokens together. It normalizes the square-root counts and runs eight rounds of cosine clustering into 192 groups. The centroid update weights each token by the square root of its observed neighbor count. The model stores just one byte of slot ID per token.

| Learned slot | Members, omitting the leading space on each BPE token |
|---|---|
| 89 | sad, sorry, angry, tired, curious, hungry, mad, worried, upset |
| 202 | red, blue, green, yellow, colorful, pink, white, black, round, orange, brown, purple |
| 228 | dad, mommy, parent, mum, mother, grandma, parents, owner |

The inclusion of “round” alongside colors illustrates what the classifier captures. Similar immediate contexts can group words with distinct meanings. At prediction time the latest token stays exact. Every older token becomes its learned slot. Thus two different earlier words can lead to exactly the same continuation model. The class map is fixed at training time and prediction never looks ahead.

## Fitting and prediction

1. Build contexts of up to eight preceding tokens in reverse order. Stable radix sorting groups identical suffixes together. Stop extending a context at BOS.
2. For a candidate with at least 16 occurrences, compare each continuation with the shorter suffix distribution. Retain candidates with at least three observations. The trainer ranks edges using an approximate log-likelihood saving under discounted counts and distributes the eight-byte row cost over the strongest edges. A cumulative byte allowance for each depth bounds growth. This heuristic makes no global optimality claim.
3. Refit the weight on the shorter suffix after pruning. Remove edges that no longer contribute a positive representable residual. Store an escape weight and positive, log-quantized residuals.
4. Start from the supplied positive unigram prior. Walk the longest stored suffix chain. At each level, mix the previous distribution with that row's sparse continuations. For token `x`, a row with escape mass `a` and sparse weights `b` gives `(a × P_short(x) + b[x]) / (a + sum(b))`. Unstored weights are zero. Positive escape keeps every token reachable. The implementation collapses all levels into one pass over the prior plus sparse additions.

## Storage and timing assumptions

The little-endian PHR1 image starts with four 32-bit values holding the magic, maximum depth, row count and edge count. Only the template variant uses an additional 2,048-byte slot map. Each sorted 64-bit row packs a 27-bit search key (16-bit suffix address and 11-bit preceding symbol), 20-bit edge offset, 8-bit edge count and 9-bit escape. Each edge packs an 11-bit token with a 5-bit half-octave mass code. Unused bytes at the end are charged to ROM.

The hardware estimate excludes the shared 4,096-byte unigram prior, 12,489-byte token decoder, final sampling and any mixture logic. Adding the tiny dictionary and prior to the existing D82w108 image leaves just 183 ROM bytes. The extra 256 bytes of state would cross its six-bank SRAM boundary. These sums alone cannot qualify a combined design.

| Component | Assumed clocks per token |
|---|---:|
| Eight binary searches of up to 16 two-word rows at 10 clocks per word | 2,560 |
| Eight mixture normalizations at 128 clocks each | 1,024 |
| Two sparse passes with 36 clocks per continuation across both passes | 9,216 tiny or 46,080 large |
| Stream 2,048 prior entries, compare eight sorted cursors in parallel | 20,480 |
| Control and margin | 768 |
| Optional slot map read | 10 |

This gives 34,048 modeled clocks for tiny, 70,912 for full and 70,922 for the template variant. The fanout cap is 32 or 160 edges per row. The estimated 256-byte workspace allows 16 bytes of history, eight 24-byte row cursors with their coefficients and 48 bytes of shared scratch. It assumes streaming the prior, a pipelined multiplier and divider, and merging sorted edges without buffering a full score vector. The measured software scores use double precision on the host with quantized image fields. The hardware path, coefficient precision, rounding, area, timing and energy remain unverified.

## Reproduce

Run from the repository root after preparing the [training prefix and expanded stream](../results/overnight/REPRODUCE.md). The development check can also run against prebuilt phrase images.

```sh
mkdir -p runs/p8
python -m lab.data data/night runs/p8/data
g++ -O3 -ffp-contract=off -std=c++20 lab/phrase_train.cpp -o runs/p8/train
g++ -O3 -std=c++20 lab/test_phrase.cpp -o runs/p8/test
runs/p8/train data/full/train.bin runs/p8/data/prior.bin runs/p8/models
python -c 'import json
rows = list(map(json.loads, open("runs/p8/data/dev.jsonl")))
print(sum(r["chars"] for r in rows))
for row in rows: print(*row["ids"])' | runs/p8/test runs/p8/models runs/p8/data/prior.bin
sha256sum runs/p8/models/*.bin
```

Running `runs/p8/test` without arguments exercises hand-constructed images, exact interpolation, slot substitution, BOS reset, invalid inputs and malformed tables. A second local fit reproduced all three images byte for byte. The single-threaded fit peaked at 876,020 KiB of host memory. The image hashes below refer to that build.

```text
aeac7767d769b6f8cc9fd11b62e016399979dab483ae83a77973a52ab1201428  phrase_class.bin
baf03dd9f6dbe4a8207e4c1423ef181366ed02663fd56b95fd17b9d40643ddbd  phrase_full.bin
42cd15bdd5b0fdd02b974ac8de21d3ab90c900ea98552c7ecf49b543a9216136  phrase_tiny.bin
```
