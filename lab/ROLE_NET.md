# P7 · Learned responses to role bindings

[RoleNet](role_net.py) gives a neural language model a small symbolic memory. The parser turns each observed token into a record with a participant, a relation and a token ID. The module learns how these records should adjust the next-token logits. Both branches start with zero corrections. They share the same costs and number of trainable parameters.

## What the two branches retain

**cast** keeps the most recently mentioned actor. Capitalized name candidates, common character types and a few animal names can establish an actor. For each observed token, the branch writes a relation to the actor that was active immediately before it. A name after a coordination or linking cue can be a partner. A noun-like token or descriptor after an article, possessive, transfer verb or descriptor can be an associated object. For instance, “Lily had a ball” associates the ball with Lily. A subsequent mention of Lily makes that binding available even after the attention window has moved on.

**dialog** keeps a speaker hypothesis. Each quoted span inherits the most recent name or character outside quotation marks. Inside the span the hypothesis stays fixed. A candidate name in speech is a possible addressee. For example, after ‘Lily said “Ben and Sue.”’ the model can relate Sue to the speaker Lily independently of Ben's intervening name.

The tags are fixed heuristics compiled from the BPE token dictionary. Single subword IDs can collide, capitalized common words can look like names and punctuation does not reliably identify turn boundaries. A speaker who is introduced after the quote cannot retroactively change earlier predictions. These mechanisms learn the value of proposed bindings. They do not train a semantic parser or establish the truth of story facts.

## Causal update and learning

At each step, first observe the current input and then predict the next ID. BOS clears the 320-entry ring and all registers. A record stores an 11-bit token ID, an 11-bit actor ID and a three-bit relation in one 32-bit word. A register holds the active actor even if its original mention has left the ring. For each candidate, take the maximum applicable code across the ring. Age one is the current token.

| Code | cast | dialog |
|---|---|---|
| 0 | Unseen in ring | Unseen in ring |
| 1 | Seen | Seen |
| 2 | Seen within the attention window | Seen within the attention window |
| 3 | Seen in the last 24 tokens | Seen in the last 24 tokens |
| 4 | Related content, action or person under the current actor | Mention in quoted speech |
| 5 | Current actor | Mention in speech attributed to the current speaker |
| 6 | Object associated with the current actor | Current speaker |
| 7 | Partner associated with the current actor | Possible addressee of the current speaker |

The cast query uses the current token's lexical class. The dialog query crosses eight cue types with a quote-parity flag. Each query selects a learned 8 × 16 table indexed by the candidate's evidence code and lexical class. An independent bias is learned for every candidate. Both terms receive gradients from next-token cross-entropy with straight-through rounding. The GPU implementation computes actor indices by causal prefix maxima and quotation flags by segmented cumulative parity. A maximum reduction builds all candidate codes in parallel. GPU training workspace is separate from decoder SRAM.

## Image and cost

For training, place the published [2,048-entry decoder dictionary](../results/overnight/v2048/decoder.bin) at its original path or set `NF_ROLE_DECODER` to that file. The loader also tries `data/decoder.bin` and `full/decoder.bin`. It verifies the dictionary digest. The deployed [C++ implementation](role_net.hpp) reads the compiled tags directly from the ROL1 side image.

| Extra storage | Bytes |
|---|---:|
| ROL1 header | 16 |
| Token tags and signed Q6 biases | 4,096 |
| 16 × 8 × 16 signed Q5 table | 2,048 |
| **Total ROM** | **6,160** |
| 320 binding records | 1,280 |
| Two candidate codes per byte | 1,024 |
| Selected table row, registers and control allowance | 384 |
| **Total SRAM** | **2,688** |

The image begins with ASCII ROL1 and six unsigned little-endian 16-bit fields. In order they encode variant (0 for cast or 1 for dialog), vocabulary size, ring length, context threshold, class count and output fractional bits. Each token has one tag byte followed by its bias. The low tag nibble stores the lexical class and the high nibble stores a three-bit dialogue cue. The final signed byte table has axes query, role and candidate class. The stream adds eight times the bias code and sixteen times the table code to the signed Q9 logit, saturating before the backbone's sampler. The caller owns the image and maintains the original logit buffer.

The incremental cost model reserves 1,024 clocks for control and initialization, 12 per ring slot, 10 per output token ID and 10 per x32 word of the 128-byte selected table. This gives **25,664 clocks per token**. It assumes one ROM word per token pair and arithmetic in the remaining allowance, including scratch access, shifts and saturated updates. ROM access arbitration and physical logic remain to be verified.

| Backbone, four engines | Total ROM bytes | Total SRAM bytes | Estimated clocks with stalls |
|---|---:|---:|---:|
| 136-token KV8 | 1,177,305 | 32,224 | 382,223 |
| 136-token KV6 | 1,177,305 | 26,784 | 382,233 |
| 144-token KV6 | 1,177,561 | 27,904 | 389,793 |

These calculations use the D82 configuration, including the suffix-copy sampler. The 144-token KV8 version needs 33,664 bytes and exceeds the SRAM limit.

## Controlled checks

```sh
OMP_NUM_THREADS=1 python -m unittest -v lab.test_role_net
python -m lab.test_role_net --probe
```

The unit tests cover reset behavior, causality, gradients, actor and speaker bindings, ring wrap, image integrity and bit-exact streaming output through saturated Q9 additions. Each variant compares 3,338,240 outputs over two sequences of 815 inputs. A C++17 compiler is required for the streaming test.

The optional probes give each of two participants one of two objects or addressees. A distractor name occurs in each quoted turn. The query specifies which participant to recall. All four assignments of order and query are balanced. Each branch learns from 80 AdamW updates at learning rate 0.04 with 144 filler tokens. The same assignments are then scored after 220 filler tokens. Scores are bits per binary choice, with one bit corresponding to chance.

| Task | cast | dialog |
|---|---:|---:|
| Associated object | 0.04565 | 1.00000 |
| Addressee after a distractor | 1.00000 | 0.04565 |

These small tests isolate two different storage mechanisms. They reuse the names and templates from training. Language-model quality must be judged separately on held-out stories.
