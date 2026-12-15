# List of experiments run

This is the static Neural Forge research archive. It includes twelve illustrated guides, one page for each of 432 records and a guide to the held-out results. A second edition bundles everything into one downloadable HTML file. The site uses local copies of Inter and IBM Plex Mono with their licenses.

## Build and check

Use Python 3.9 or newer from the repository root. No packages, data downloads, training or cloud credentials are needed.

```sh
python3 site/check.py
python3 -m http.server 3000 --directory site/dist
```

Open http://localhost:3000/ for the index, /runs/ for the searchable archive and /findings/ for the evaluation guide. The footer downloads the offline edition. The ordinary web pages work without JavaScript. Interactive filtering, pagination and the single-file edition require JavaScript.

The root vercel.json runs `python3 site/build.py` and publishes only `site/dist`. The repository root is the build context because the builder reads the published ledgers. The generated site contains no training images, weights, raw stories or account files.

## Sources and updates

* `content/` holds the guide text, and `art.py` draws the vector plates. The landscape and diagrams are illustrations. Training plots and memory bars use the recorded measurements and estimates.
* `prior.py` reads the six [CPU trials](../results/cpu-pilot/trials.jsonl) and 198 [architecture search records](../results/overnight/ledger.jsonl). The quick checks reset memory at chunk boundaries.
* `diversity.py` reads 203 [predictor lab records](../results/diversity/ledger.jsonl), 24 [two-expert comparisons](../results/diversity/mix.json) and the [28-way mixture](../results/diversity/pool.json). Reported BPC comes from the stated scorer. Training plots use simulated checkpoints.
* `build.py` generates the routes and narrative pages. Each run URL includes a family ID so the two D82 records stay distinct. A run inherits its family's illustration and gets its own evidence in the form of a curve, resource chart or numerical comparison.
* `check.py` rebuilds the site, verifies record coverage, checks every internal anchor, route, source file and asset path and parses the SVGs. If the study grows, update the count assertions together with the archive description and verify new copy against the sources.
