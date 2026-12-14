# GAT1 · Neural confidence and finite-state recall

A candidate that appeared earlier in a story might already be the neural model's first choice. Giving every repeat the same boost could count the same evidence twice. The two GAT1 predictors let training adjust each [agecopy](FASTSTATE.md) correction according to the candidate's raw neural score, before normalization or sampling. All learned weights start at zero.

## What the gate reads

Each input updates a 384-token ring. The most recent 382 occurrences contribute age and predecessor-match evidence, with the remaining two positions available as predecessors. The highest agecopy state for each candidate is retained. An unseen candidate has state zero. BOS clears the ring.

The gate also scans the **unmodified** neural logits for this prediction. Each raw logit is a signed Q9 value. For candidate `i`, the deficit is the highest logit minus logit `i`. Deficits range from 0 to 65,535 in Q9 units, so computing them requires a wider intermediate than a signed 16-bit logit. The bins have inclusive upper endpoints of 0, 0.5, 1, 2, 3.5, 5.5 and 8 logit units, plus a final bin above 8. All candidates tied for the lead have deficit zero.

* **margin** uses a correction indexed by candidate band, agecopy state and deficit bin. At vocabulary size 2,048 the eight token bands start at IDs 0, 64, 128, 256, 512, 768, 1024 and 1536.
* **clearance** also checks whether the leader beats the runner-up by at least one logit. This selects one of two banks for the whole prediction. A tie selects the low-confidence bank. Each bank has six bands starting at 0, 64, 256, 512, 1024 and 1536.

Each band spans whole agecopy groups. For smaller test vocabularies these boundaries scale with vocabulary size. Both models preserve the 32-group base table and the two token-specific terms.

```text
residual = bias[i] + (state != 0) × reuse[i] + offset[group, state]
           + gate[bank, band, state, deficit_bin]
```

The [Python branch](gate.py) returns this residual. The caller adds it to the original logits. The hard binning path rounds each raw score to Q9 independently and detaches the resulting indices. The backbone still receives gradients through its additive connection. Training expands a temporary table and gathers one correction per output. The [integer decoder](gate.hpp) applies both terms in place, saturating once at the end. Setting the learned gate to zero reproduces agecopy at the same base weights.

## Controlled test

Two possible answers always have equal raw scores. Exactly one appeared earlier. The correct choice alternates between the repeat and the unseen token, balanced independently of the visible token. Only two additional raw logits reveal which decision to take.

* The **peak-gap cue** moves both extra scores from zero to two. The leaders remain tied, but the two possible answers fall farther behind.
* The **runner-up cue** keeps the leader at three. The runner-up moves between 2.5 and one. Both possible answers always trail by three.

Each model trains for 100 AdamW updates at learning rate 0.02 and seed 997, with 16 balanced sequences of length 96 per update. Evaluation uses length 256 and a 64-token attention threshold. The loss is measured over just the two possible answers.

| Predictor | Peak-gap cue, bits per decision | Runner-up cue, bits per decision |
|---|---:|---:|
| agecopy | 1.000 | 1.000 |
| margin | 0.104 | 1.000 |
| clearance | 0.104 | 0.104 |

The toy problem shows which information each predictor can use. These numbers do not measure language BPC.

## Deployment estimate

The GAT1 header starts with the four ASCII bytes `GAT1`. Six unsigned little-endian 16-bit fields store variant index (0 margin, 1 clearance), vocabulary, ring length, context threshold, group count and fractional bits. The next 5,120 bytes at full vocabulary use the FST1 layout of Q6 bias and Q5 reuse pairs, followed by 32 groups of 16 signed Q9 offsets. Each extra gate entry is a signed Q5 byte. Gate bytes are stored in bank, band, state and deficit-bin order, with bin varying fastest.

| Resource at 2,048 tokens | margin | clearance |
|---|---:|---:|
| Base ROM including header | 5,136 B | 5,136 B |
| Gate ROM | 1,024 B | 1,536 B |
| **Total branch ROM** | **6,160 B** | **6,672 B** |
| **Total branch SRAM** | **2,048 B** | **2,048 B** |
| Base schedule | 17,920 | 17,920 |
| Peak scan clocks | 1,024 | 1,024 |
| Gate reads | 2,560 | 1,920 |
| **Total extra clocks per token** | **21,504** | **20,864** |

One x32 SRAM read per clock supplies two raw logits to the peak scan. Only the selected bank is fetched. Each band costs 32 x32 ROM words at ten clocks per word. A 128-byte gate row and the base 32-byte group table fit together in the existing 256-byte staging and control allowance. The ring uses 768 bytes, and the evidence nibbles use 1,024. This schedule assumes the peak comparisons can sustain a pair per clock and the bin comparisons, lookups and final additions fit within each paired token read interval. RTL area, memory arbitration and critical paths remain unverified.

| Four-engine D82 configuration | margin clocks including stalls | clearance clocks including stalls |
|---|---:|---:|
| KV8, 140 slots | 381,843 | 381,203 |
| KV6, 159 slots | 399,928 | 399,288 |
| KV6, 160 slots | 400,753 | 400,113 |
| KV4, 164 slots | 399,603 | 398,963 |

Both KV6 variants at 160 slots exceed the 400,000-clock limit. The 159-slot margin estimate has just 72 clocks of slack.

## Reproduce

```sh
OMP_NUM_THREADS=1 python -m unittest -v lab.test_gate
OMP_NUM_THREADS=1 python -m lab.test_gate --probe
```

The first command checks the Q9 bin boundaries, peak ties, causality, reset behavior, gradient flow, zero-gate equivalence and storage estimates. With g++ installed it compares 6,612,480 signed logits against C++ across two vocabulary sizes, ring wraps and saturation cases. The second command runs the controlled tests.
