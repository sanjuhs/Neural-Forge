# What changed the predictions?

All numbers on this page are exploratory **development** results on the same 192 TinyStoriesV2-GPT4 stories. They contain 40,676 next-token targets and 149,864 Unicode code points. See the [frozen comparison](README.md) for held-out performance and [protocol](../../lab/PROTOCOL.md) for selection rules. The [architecture ledger](ledger.jsonl) holds the plans, best checkpoints and resource estimates. A last-digit difference here is weak evidence with one seed and this much searching.

## The cheap memory earned its space

A finite memory can specialize in repeated objects and names after they fall out of attention. For example, if a character has already picked up a red kite, a later mention of “the red” provides both a suffix match and a clue about how recently “kite” appeared. The circuit examines only the visible prefix. It cannot see the word to be predicted.

The basic [agecopy branch](../../lab/FASTSTATE.md) stores 384 token IDs. Each candidate receives four bits of evidence from recency and the strongest suffix match. A learned table converts those bits into a score correction before temperature scaling. With the original backbone frozen at 140 slots, adding that branch improved integer development BPC from 0.545075 to 0.536650. Counting repetitions instead of matching suffixes scored 0.536957.

We also trained separate matched models with and without agecopy. These pairs share the D82 starting point, six-bit KV cache, 160 slots, training crops, sampling seed, backbone learning rate, quantization, steps and selection procedure. The phase table and sampler are held constant within each pair. The two columns use their own best training checkpoints.

| Update rule | Steps | Plain | With memory | Change |
|---|---:|---:|---:|---:|
| Row gains · dm1 / ds0 | 8,500 | 0.536886 | 0.531193 | −0.005693 |
| Also edit 4-bit symbols · dm0 / ds4 | 8,500 | 0.532885 | 0.526172 | −0.006714 |
| Edit 2- and 4-bit symbols · [dm2](controls/dm2/) / [fr0](controls/fr0/) | 14,000 | 0.527796 | 0.522277 | −0.005519 |
| Higher learning rate · dm3 / fr1 | 18,000 | 0.531464 | 0.524204 | −0.007260 |

Disabling the branch in an already jointly trained model is a different experiment. For fr0, removing the branch raised BPC to 0.552650, much worse than the separately trained dm2. Joint training let the backbone depend on memory. Using that removal as the gain from adding memory would overstate its value.

## When does the extra state help?

The [margin gate](../../lab/GATE.md) looks at the difference between the leading neural score and each candidate's score. A small table conditions the correction on that difference. The clearance variant also checks how far the runner-up trails. All three models below share the same plan apart from this mechanism. No test-set calibration was used.

| KV6, 158 slots, 16,000 steps | Integer dev BPC | Extra ROM | Extra modeled clocks |
|---|---:|---:|---:|
| [cg0 · unconditioned agecopy](controls/cg0/) | 0.523555 | 5,136 B | 17,920 |
| [cg1 · margin](controls/cg1/) | 0.521443 | 6,160 B | 21,504 |
| cg2 · clearance | 0.522016 | 6,672 B | 20,864 |

The [learned counter](../../lab/MEMORY.md) adds two bits of state per candidate to the suffix evidence. Writecount learns how much each occurrence increments a counter. Keycount binds a four-bit key to each event and queries it with a learned four-bit cue. Both use signed, quantized readouts. In the matched 12,500-step KV6 pair, writecount scored 0.521944 and keycount 0.521690. At KV8 with 140 slots they scored 0.522751 and 0.522094. None of these runs establishes that the small ordering will hold with new seeds.

Three [interventions](../../lab/intervene.py) kept all other weights fixed. The numbers show BPC lost relative to the learned writes. The last column rotates the actions among input IDs by one place, preserving their histogram.

| Writecount model | One write per occurrence | Ignore count term | Rotate actions |
|---|---:|---:|---:|
| [fr3 · KV6](controls/fr3/interventions.json) | +0.000632 | +0.000993 | +0.001489 |
| [gr3 · KV8](controls/gr3/interventions.json) | +0.000751 | +0.001091 | +0.001758 |

## Other hypotheses

| Branch | Development BPC | Reading |
|---|---:|---|
| [Standalone 128-lane bank](bank/) | 1.083990 | Clearing state at every input costs 0.528 BPC. Making writes less frequent lengthened retention and slightly worsened loss. |
| [Eight-lane machines](../../lab/FSM.md) | 0.540142 / 0.540181 | Latch and pair with frozen D82. The matched slow-write variants scored 0.540369 / 0.540327. |
| [Count-only adjustment](../../lab/models.py) | 0.534053 | dj4 uses row gains with a 160-slot KV6 cache. The original 144-slot KV8 count designs exceeded SRAM. |
| [Role bindings](../../lab/ROLE_NET.md) | 0.534389 / 0.533835 | Actor–object and dialogue memories with row gains and 152-slot KV6. These tests use hand-assigned lexical tags. |
| [Sparse code changes](../../lab/REFINE.md) | 0.530880 / 0.531150 | Sparse edits and balanced swaps, against 0.531134 for continued row gains from the same parent. |
| Fresh student h0 | 0.550053 | Training 90,000 updates from scratch failed to beat D82. Extra optimization alone is insufficient evidence of improvement. |

The [gated delta experiments](../../lab/DELTA.md) remained training simulations. The best pure recurrence scored 0.581424, replacing three attention layers scored 0.572141, and replacing only layer three scored 0.555739. These scores use hardened low-bit matrices but floating-point states and normalization. They did not qualify for the integer leaderboard. Their different errors were useful when the hardware budget was lifted.

## A software comparison for the 0.40 target

The [statistical study](mix.json) fits a 64-entry confidence gate on 512 separate stories. With D82 as anchor, the 384-token PPM arm alone scored 1.996468 and the pair scored 0.544150. The standalone phrase trie scored 1.048629. Its pair reached 0.544778. The 128-token hyperdimensional memory and role rules scored 2.057605 and 2.184554 alone, then 0.544360 and 0.544272 as gated pairs. D82 lacks room for the second score vector under this implementation. The smaller 108-slot control plus PPM passes the analytical size and cycle check at 0.548657. Its gate still uses a host simulation.

The [expanded pool](pool.json) has 28 predictors. It includes multiple complete neural backbones and uses floating-point probability arithmetic. Even the first two D82-sized images alone exceed the total ROM. The constant mixture weights were fitted only on the 512 fit stories. The adaptive version updates a posterior after each observed token and resets each story.

| Selector | Development | Separate 256-story tune split |
|---|---:|---:|
| Fixed fitted weights | 0.509949 | 0.526158 |
| Adaptive posterior | 0.513588 | 0.529833 |
| Hindsight maximum, invalid for prediction | 0.349250 | 0.361820 |

The hindsight maximum picks whichever expert assigned the most probability to the answer **after the answer is known**. The resulting per-symbol maxima need not sum to one. This score cannot be encoded as claimed and is neither an achievable bound nor evidence that a causal 0.40 model exists. The 0.509949 mixture is a valid prediction experiment, with a much larger memory footprint than the allowed hardware.

A useful next test is to distill a recurrent and a local-attention predictor together. The standalone recurrent a0 trails the best hybrid, yet its fitted pair with fr3 scores 0.514835. That is a stronger signal of complementary errors than simply adding another copy of D82. Any future claim needs an equally trained single-teacher control and another untouched evaluation split.
