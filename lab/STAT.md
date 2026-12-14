# Statistical predictors

[stat.hpp](stat.hpp) takes a 2,048-token unigram prior fitted on training text. Each predictor sees BOS and then one observed token at a time. The predicted distribution uses only previously observed IDs. The implementation renormalizes the supplied positive prior after applying a numerical floor of 1e−12. Token zero retains its probability mass. We clear the history and restore all initial weights on BOS. An ordinary observation updates the mixer only after the token has been revealed. Querying a prediction multiple times has no effect on learning.

## P2 · Adaptive context mixture

The seven experts count followers of different context matches within the ring. Expert 0 uses all known tokens. Experts 1–3 require exact matches on the most recent one through three tokens. Experts 4 and 5 match only the second and third most recent tokens, respectively. Expert 6 matches the first and third, allowing the intervening token to vary.

For counts `n_k(i)`, total `N_k` and prior `u`, expert k assigns `p_k(i) = (n_k(i) + alpha_k u(i)) / (N_k + alpha_k)`. A context with zero support gives the unigram prior. The mixer predicts the weighted average. When token i arrives, compute posterior weights proportional to `w_k p_k(i)` and update each weight with `(15 w_k + 16 posterior_k + initial_k) / 32`. This combines adaptation to the current story with a fixed share for each expert. Numerical constants in the header are design choices.

## P3 · Interpolated prediction by partial matching

Use exact suffixes of lengths 0 through 6, starting with the same unigram prior. For each suffix length k, recursively replace p with `(n_k + escape_k p) / (N_k + escape_k)`, where `escape_k = alpha_k + 0.625 N_k`. This is an interpolation variant without exclusion. A sparse scan collapses the products of escape probabilities and adds each observed follower's contribution to the correct output entry. The recurrence is tested against an independent two-order calculation.

## Resource estimate

The numeric suffix on each variant specifies the history capacity W. Both models have constant memory per stream. The cost excludes the shared unigram table, byte decoder and output accumulator. Count those separately in each complete deployment. Each position reserves one x32 word for a 16-bit token and a seven-bit context mask. Masks are indexed by recency in the host reference. On chip they can be written alongside the corresponding ring word while scanning. The design reserves 768 additional bytes for working state, including coefficients, totals, match counts, weights, wrap indices and temporary registers. The 128-byte constant budget covers seven initial weights, seven prior strengths and control scalars.

| Variant | Extra SRAM bytes | Extra clocks per token |
|---|---:|---:|
| mix128 | 1,280 | 24,576 |
| mix384 | 2,304 | 36,864 |
| ppm128 | 1,280 | 22,528 |
| ppm384 | 2,304 | 30,720 |

The analytical schedule assumes one serial SRAM port, seven parallel match counters, a pipelined multiply-add and a shared divider. The 18,432 fixed clocks include 10,240 for 1,024 x32 prior reads spaced ten clocks apart, 4,096 for multiplying and writing 2,048 outputs, and 4,096 for coefficient arithmetic, control and synchronization. The ring scan charges 16 clocks per position for the context window, counts and mask write. The next pass charges another 16 for merging up to seven sparse contributions and updating the corresponding output word. P2 adds 16 per position to count expert hits on the revealed token. These are architectural assumptions. The host computes probabilities in double precision. Internal rounding, integrated logic area and timing still require validation.

Run the synthetic tests from the repository root.

```sh
mkdir -p runs
g++ -std=c++20 -O3 -Wall -Wextra -Werror lab/test_stat.cpp -o runs/test_stat
runs/test_stat
```
