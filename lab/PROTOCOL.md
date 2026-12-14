# Predictor diversity study

## Question

Can a learned finite-state machine, statistical predictor, symbolic memory or recurrent replacement improve cold-start TinyStories compression at the original SKY130 limits? The development objective is 0.40 bits per Unicode code point. For generalization, compare the new decoder to the original D82 on exactly the same unseen stories.

## Evaluation order

1. Use the [pinned tokenizer and ranges](../results/diversity/manifest.json) on TinyStoriesV2-GPT4. [Preparation](../night_expand.py) drops exact validation matches from training. Text is stripped identically to the original study. The held-out splits occupy previously unused nonempty story offsets 16,000–17,999 and 18,000–18,999. The old canonical and fresh sets never enter selection here.
2. Train on the full training stream or a prefix. Compare predictors on the original 192 development stories, cold-starting each story. Score every target after BOS, including the first. Accumulate negative log probabilities in bits and divide by the total number of original characters. Do not divide by token count or average story BPC. Training checkpoint choice, schedule and architecture are adaptive. Report the 192-story numbers as exploratory.
3. Probability gates may fit only on offsets 6,600–7,111. Evaluate them on development and sanity-check them on 7,200–7,455. A selector that knows the true next symbol is a diagnostic only. The integer readout uses D82's original policy calibrated on 6,500–6,595.
4. Admit to final selection only complete fixed-point images that pass the measured-byte and modeled-cycle checks. At most 72 × 16 KiB ROM, 8 × 4 KiB SRAM, 5.65 mm² memory outlines inside 10 mm², four projection engines and 400,000 clocks per token with stalls at an assumed 40 MHz. Count the decoder, tables and any learned corrections. Exclude the host arithmetic codec from the chip. Secondary simulations and floating-point mixtures cannot win this comparison.
5. Rank by integer development BPC, breaking exact ties by trial ID. Include D82 as a fallback. Freeze the top image, its configuration, the complete ledger and the D82 control in Git before computing either new test score. Also freeze a smaller alternative if a different design saves at least one memory bank without losing more than 0.003 development BPC. Choose fewest SRAM banks in that band, then lowest BPC, then ID. If none qualifies, omit it. This is a secondary comparison.
6. Evaluate all frozen choices unchanged on both held-out splits. Report each separately. For the primary comparison, estimate paired BPC changes with 10,000 whole-story bootstrap draws and seed 731. Keep all selected outcomes even if a runner-up wins on unseen text. No tuning on these scores.
7. For the winner, check independent arithmetic encoding and decoding on development text, including recovered tokens and UTF-8 bytes. Report ideal BPC, padded payload and framed file measurements separately. They assume a pre-shared model.

The area and throughput figures are screens. Full-chip timing, integrated power, memory port conflicts, macro pin access and tape-out feasibility remain open.
