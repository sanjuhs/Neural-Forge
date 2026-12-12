# Review notes and experiments

These notes record the two Neon reviews of the byte pilot and the follow-up hardware ideas. Estimates and proposed gains are hypotheses until a matched run or measurement supports them.

## Changes with direct tests

- **Residual drift and fake crop history.** The original delay mixer could add a positive mean at each layer. The corrected version uses a signed output projection, adds a readout bias, trains with a warmup and decay schedule and supplies actual preceding bytes to initialize each crop. [DelayNet comparisons](DELAY.md) include fixed seed controls and a tied variant. Several factors changed together. Depth alone could not isolate drift.
- **Training coverage.** The subword branch uses a 2,048-entry training-only vocabulary and all 597,745,405 training tokens after verifying the full V2-GPT4 source. The story-aligned arm trains on BOS examples and masks missing interior history. A smaller vocabulary is a separate experiment and would require a new tokenizer, weights and timing comparisons per decoded byte.
- **Useful bits.** The 2-bit projection format uses all four codes with levels proportional to −3, −1, +1 and +3. Five base-three digits per byte would give 25% more ternary weights in a fixed payload, before overhead. That packing needs a ternary model. It cannot losslessly encode four levels.
- **Physical cost.** Whole ROM and SRAM banks, integer conversion traffic and the number of engines enter the promotion rule. The [pinless floorplan](physical/README.md) tests a custom ROM outline and a vendor single-port SRAM outline. Different memories require fresh measurements. Integrated logic and routes still have to fit.
- **Two meanings of precision.** The byte pilot has bit-exact integer logits. The subword students use exact packed weights with host arithmetic for some functions. [Integer verification](rtl/README.md) checks projection sums and the effect of rounding SRAM values. No complete integer chip is claimed.
- **Provider API.** The live Pod v2 specification and successful requests supersede the audit's suggested v1 endpoint change. No credentials belong in this repository.

## Search hypotheses

| Question | Test or decision |
|---|---|
| Does state need a long delay ring? | Compare a signed shift recurrence, a hybrid with occasional attention and a multi-query attention control. Account for both the recurrent state and all cached keys and values. |
| Can simpler local context help? | Compare tied byte tables and causal n-gram lookups. Charge entries × width × physical bits plus scales. A 4,096 × 64 int4 table alone uses 128 KiB. |
| Can the model copy rare names? | Calibrate a same-story suffix cache on independent records. Explore a 32 × 32 delta-rule state only if the extra update bandwidth and gate accuracy justify it. A 2 KiB capacity calculation alone cannot predict a BPC gain. |
| Does distillation reduce loss at identical inference cost? | Use a training-only floating teacher with a matched plain control. Charge teacher training and forward passes to the experiment. Never charge teacher weights to the deployed student. |
| Is a cheaper temporal hierarchy better? | Compare shorter caches, mixed precision, and attention placement. Word-boundary clocks and quantized input-dependent forget gates remain follow-up ideas. Even 7/8 retention leaves less than 0.0002 of a state after 64 steps, so include retention much closer to 1 for long memory. |

## Macro development priorities

Keep the official user region at **10 mm²**. A 10 × 10 mm die would be 100 mm². Test denser wide-word ROMs, near-memory dot products, bit-serial arithmetic and sequential state updates with the same workload and ports. More stored bits also increase the cost of scanning weights. Evaluate bank cooldown, data movement, fan-out and voltage drop before exchanging nominal area savings for model width.

A MacroGen result needs matching capacity, width, clock, load, supply, PVT corners and measured periphery. A small benchmark cell can inform a new experiment. It does not establish the density of a full-size memory. Treat hypothetical area changes separately from the fixed-budget leaderboard.
