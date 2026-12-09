# Weight-space proxy models: paper companion

Can a frontier LLM write the weights of a logistic-regression (LR) proxy for a semantic filter from
20 labelled rows? This repository reproduces the experiment and the cost/F1 figure for the SemBench
filter `cars__q1__01_filter` (19,657 car complaints; predicate: "the car was in a crash").

```bash
uv run reproduce.py
```

This downloads the data (~440 MB, public S3, pinned versions and SHA-256 checked) into `data/`,
replays the recorded LLM answers in `results/responses.jsonl`, evaluates every LR on all rows
against the SemBench ground truth, and writes `results/per_run.csv` and `results/cost_f1.pdf`.
No API key is needed. `uv run plot.py` redraws the figure from the CSV.

| Experiment | Rows labelled by `gpt-6.2-sol` | Proxy |
|---|---|---|
| `lr_1000` | 1,000 random | classical LR |
| `all_negative_wsp` | 20 random (here: no positives) | LLM writes LR weights |
| `balanced_wsp` | 10 positive + 10 negative | LLM writes LR weights |
| `lr_plus_wsp_fixup` | 5 + 5, then 5 + 5 more | classical LR, repaired by the LLM |
| `wsp_plus_lr_fixup` | 5 + 5, then 5 + 5 more | LLM writes LR weights, refined classically |

Weights are written by `gpt-6.2-sol` and `gpt-6.2-astra` at reasoning effort low and xhigh.
Costs count every input token at the full list price.

To query the models again, set `OPENAI_API_KEY` (or `AZURE_OPENAI_ENDPOINT` and
`AZURE_OPENAI_API_KEY`) and run with a new salt and output directory. A full run costs about
$11 at list prices ($0.38 for labelling, the rest for writing weights):

```bash
uv run reproduce.py --live --salt fresh --out results-fresh
```
