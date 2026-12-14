# P7 and P9 memory predictors

[The C++ predictors](symbolic.hpp) consume the same 2,048 BPE IDs as D82. Each returns a normalized distribution over all IDs. An expert starts with an empty memory at BOS. After processing the current input it assigns a share of probability to retrieved successors and the rest to the training-only unigram prior. No state crosses story boundaries. All confidence levels and cue rules are fixed before scoring. The neural component of a P7 hybrid comes from the lab's external mixture with the backbone. The symbolic expert itself uses rules.

## P7 · Entity and role memory

- `entity` keeps 16 recent capitalized name candidates, using the decoded spelling to exclude frequent opening words. An alias maps a bare name such as `Lily` to its leading-space form. Each candidate can remember three trailing subword IDs. At a boundary or an appropriate cue it distributes votes across the recent names. During a recognized name it can propose the next suffix ID.
- `roles` adds partner, owner and color retrieval. A name following a cue such as “girl named” or “boy named” can become a pronoun referent. A coordination such as “Lily and Tom” links both partners. A short sequence such as “Lily had a red ball” links the token for the ball to its owner and color. The object of “gave the ball to Tom” can switch owners when the recipient arrives. After an article, possession cue or color, the predictor scores up to 24 recent object candidates. It favors matching colors and the current actor's possessions. The companion experiment `entity` never uses these relations for a prediction.

This is a finite, heuristic parser. One initial BPE ID identifies a name and one noun-like ID identifies an object. Names sharing a prefix can collide. Gender cues are incomplete and a distribution over pronoun referents would be a better extension. Negation, quotation scope, long-range transfers and objects described by many pieces can invalidate relations. The tests check explicit examples of transfer, color lookup, name continuation and partner recall. These checks establish rule behavior only.

## P9 · Binary associative memory

`hdc128` and `hdc256` generate 128- and 256-bit token fingerprints from unsigned xorshift and addition operations. For the four most recent tokens, let A denote the current fingerprint. B, C and D are the preceding fingerprints with lane-local rotations by 7, 13 and 19 bits. Each group of four 32-bit output lanes uses A, majority(A,B,C), majority(A,B,D) and majority(A,B,C XOR D), respectively. This bundling retains a direct identity signal and approximate matches to immediate context.

A ring remembers context keys paired with their **observed** next IDs. When a token arrives, the previous query key is bound to that token before building the new query. Search uses XOR and population count. The four smallest Hamming distances contribute votes, with recency breaking ties. Each increase of approximately 1/32 of the key width above the closest match halves a neighbor's weight. A coarse confidence rule fades to the unigram distribution at high distance. Short binary vectors favor a small chip footprint and can cause accidental matches. Neither variant uses a learned semantic embedding.

## Incremental resource screen

All figures are analytic estimates relative to the shared decoder, uint16 prior (4,096 B) and streamed output path. The C++ host uses doubles for evaluation. ROM and SRAM estimates specify a proposed packed implementation. They exclude common hardware charged by the lab. There is no RTL timing or power result for these experts.

| Variant | Added ROM | Added SRAM | Ring or records | Estimated clocks per token |
|---|---:|---:|---|---:|
| entity, roles | 2,560 B | 1,024 B | 16 names and 24 objects | 24,000 |
| hdc128 | 128 B | 4,864 B | 224 keys and successors | 24,000 |
| hdc256 | 128 B | 6,016 B | 144 keys and successors | 24,000 |

P7 ROM pays for 2,048 precomputed one-byte cue tags, 96 alias pairs of two 16-bit IDs and 128 B of rule constants. P7 SRAM fits 16 name records at 12 B, 24 object records at 8 B, 96 temporary votes at 4 B and 256 B for counters and parser state. The entity-only resource estimate conservatively includes the same records. P9 stores keys and 16-bit values in separate arrays to avoid alignment padding. They use 4,032 or 4,896 B. Remaining space covers four history vectors, the current query, four nearest neighbors, vote scratch and counters. The fingerprint generator uses logic and a small constants table.

The 24,000-clock allowance is a proposed serial schedule. It reserves 12,288 clocks for six operations per vocabulary item to stream and normalize the prior, 2,048 for sparse additions and reciprocal setup, and 9,664 for retrieval and control. This assumes a shared output accumulator with random-access sparse corrections, a pipelined scale unit and interleaved ROM. P7 needs at most 16 scans of 96 aliases for output, one 96-entry input scan and bounded record moves. P9 needs at most 1,152 key words, 224 value fetches and four comparator slots per candidate, assuming one x32 XOR/popcount per clock. Packing, arbitration, finite-precision normalization and integration with the backbone still need verification.

## Run the synthetic tests

From the repository root on a C++20 host, use a fresh output path.

```sh
mkdir -p runs
g++ -std=c++20 -O3 -Wall -Wextra -Werror lab/test_symbolic.cpp -o runs/test_symbolic
runs/test_symbolic
```
