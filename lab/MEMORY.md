# MEM1 · Learned transitions for a finite token memory

The [agecopy](FASTSTATE.md) predictor asks whether a token has occurred and how well its earlier context matches the present one. It treats every occurrence as evidence under the same rule. Here each past occurrence can add **zero, one, two or three counts** to a candidate's finite state. Training decides which event should matter. A separate trainable table determines how those counts affect the output.

## Two hypotheses

- **writecount** learns what to store. Each possible predecessor token has four two-bit actions. The next observed token selects one action by its vocabulary quarter. The state machine stores that increment with the token. This could let an introduction such as “named” mark the next token as important.
- **keycount** learns what to retrieve. Each token supplies a four-bit key for the following occurrence and a four-bit query for the current prediction. Reading an occurrence adds the population count of the bitwise AND of its stored key and the current query. The counter saturates at three. For example, different cues can select different members of a set after all have fallen outside ordinary attention.

These are learned associations from next-token loss. The model has no hand-coded rules for names or grammar.

## State and arithmetic

The decoder stores 352 recent non-BOS tokens and their actions in 16-bit words. A scan covers the newest 350 occurrences. The two extra positions give the oldest occurrence its predecessor and second predecessor. BOS clears the ring and initializes the predecessor action from the BOS row. An input with no leading BOS has the same initial action.

For each possible output token, start a four-bit evidence code and a two-bit counter at zero. For every occurrence, keep the maximum [age and suffix score](FASTSTATE.md) observed for that token. In parallel, update the counter with `min(3, counter + increment)`. Each new prediction rebuilds these states from a bounded ring so expired events have no effect. The write and query actions are learned discrete inputs to the transition. The saturating sum and maximum are fixed.

The [parallel implementation](memory.py) trains all time steps together. Nonnegative increments allow saturation after a parallel sum. A causal mask excludes future positions, expired events, BOS and previous stories. Training uses a straight-through gradient for the discrete actions. The four write actions are rounded values of a bounded sigmoid. The key and query bits use a zero threshold. The [streaming decoder](memory.hpp) has no sigmoid or gradient computation. It only reads packed action bits.

Each output correction is

```text
bias + seen × reuse + offset[group, evidence]
     + (count − seen) × gain[group, evidence]
```

The seen flag equals one when the evidence code is nonzero. The output vocabulary is partitioned into 32 contiguous groups. For the hard path all four terms become exact integers in Q9 units using shifts, addition and a small signed multiple. The result is added to the backbone's Q9 logit with signed 16-bit saturation before temperature and sampling.

## Controlled learning test

Can a readout learn to distinguish distant candidates if the transition table remains frozen? Each sequence contains the pairs `4 → A` and `5 → B`, with A and B assigned randomly to tokens 2 and 3. Both candidates occur once, outside the 48-token attention window, with identical age and suffix codes. The last input is 6 or 7. In the fixed task the desired output is always A. In the conditional task 6 asks for A and 7 asks for B. All combinations are balanced. Filler tokens never match the cues or candidates.

The initial actions always add one. We train the readout either alone or together with the transition parameters. Each run uses 160 AdamW steps, learning rate 0.02, seed 811, 16 sequences of length 80 per step, followed by a length-256 evaluation batch. Loss uses only the two possible answers. Chance is one bit.

| Learned updates | Fixed task, bits | Conditional task, bits |
|---|---:|---:|
| Readout only, either variant | 1.0000 | 1.0000 |
| Readout and writecount actions | 0.0201 | 1.0000 |
| Readout and keycount actions | 0.0532 | **0.1064** |

Only keycount solved the conditional test. Its trained key and query table changed five bits from initialization for that task. This isolates a mechanism. The toy losses are bits per binary decision and cannot be compared to language BPC.

## Deployment estimate

| Added resource at 2,048 tokens | Bytes |
|---|---:|
| Header | 16 |
| Q6 bias and Q5 reuse per token | 4,096 |
| One action byte per token | 2,048 |
| 32 × 16 pairs of Q5 offsets and Q6 gains | 1,024 |
| **ROM total** | **7,184** |
| 352 two-byte ring entries | 704 |
| Four-bit evidence and two-bit counts | 1,536 |
| Control and staging allowance | 256 |
| **SRAM total** | **2,496** |

The header contains ASCII `MEM1`, followed by six little-endian unsigned 16-bit fields. These encode variant (0 writecount, 1 keycount), vocabulary size, ring length, backbone window, group count and output fractional bits. Token rows are interleaved signed bias and reuse bytes. The next section stores four two-bit increments in increasing group order from the low bits, or a low key nibble and high query nibble. The final table is group-major, then state, with signed offset and gain bytes in each entry.

The estimate adds **18,954 clocks per token**. It allows 512 clocks for initialization and control, 10 for one action lookup, 16 per ring position, five per output token for paired x32 row reads and 80 per group for a 32-byte staged table. This requires the two small state updates to fit the scan slots and two logit updates to fit each ten-clock ROM service interval. The model reuses the existing token decoder, logit storage and sampler. These are analytical allowances. SRAM arbitration, RTL timing, logic area and energy still need verification.

| D82 configuration with MEM1 | ROM bytes | SRAM bytes | Clocks with modeled stalls |
|---|---:|---:|---:|
| 140 slots, 8-bit keys and values | 1,178,457 | 32,752 | 379,293 |
| 160 slots, 6-bit keys and values | 1,179,097 | 29,952 | 398,203 |
| 164 slots, 4-bit keys and values | 1,179,225 | 23,952 | 397,053 |

These figures use four engines and the existing D82 policy. At 8-bit precision only 16 bytes remain in eight SRAM banks. The 6-bit choice leaves 1,797 modeled clocks before the 400,000 limit.

## Reproduce

```sh
OMP_NUM_THREADS=1 python -m unittest -v lab.test_memory
OMP_NUM_THREADS=1 python -m lab.test_memory --probe
```

The first command checks causal prefixes, reset boundaries, oldest surviving matches, write and query semantics, signed saturation, ROM sizes and gradients. With g++ available, it compares 6,138,880 logits from the packed C++ stream and hardened Python model, including two ring wraps at vocabulary size 2,048. The second command runs the balanced learning probes.
