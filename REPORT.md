# Offline SKY130 comparison

From the repository root, generate a single HTML file and open it in a browser with JavaScript enabled.

```sh
python night_report.py --root results/overnight --out runs/sky130.html
python -m unittest test_report
```

The generator checks the integer results in [the ledger](results/overnight/ledger.jsonl) against [the CSV](results/overnight/dev.csv). It uses the Python standard library. The dashboard needs no network, dataset, model files or server.

- Switch the chart between SRAM, ROM, cycles per token and projection engines. The frontier compares BPC and the displayed cost within the filters. Use arrow keys and Enter on the chart, or select a trial in the table.
- The default schedule uses the fewest engines that meet the modeled 400,000-cycle limit. A fixed engine count filters out designs that miss that limit. Cycle estimates assume 40 MHz and exclude unplanned stalls and physical implementation.
- The development score is the integer decoder's selected BPC. The table omits trials without a verified integer score. BPC measures bits per Unicode code point. Lower is better.
- After freezing a trial, add `--winner ID` with `--canonical FILE` and/or `--fresh FILE` for the corresponding [fixed-point evaluation reports](fixed/README.md). Only matching study identities and complete split counts are accepted. The results appear separately and never affect ranking. Add `--spend USD` to display the verified campaign spend.
