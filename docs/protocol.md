# One-step scoring protocol

The scoring is the pipeline in `skaters` (`benchmarks/run_arm.py` and `summarize_canonical.py`). Nothing here uses a separate scorer.

* **What is forecast.** The next change of a series, from the history before it. For each series the last 64 steps are scored, each
  forecast made with only the data before it.
* **What a forecast is.** A predictive distribution. Models that output quantiles are turned into a density by one fixed
  reconstruction, so they are compared on the same footing as the baseline.
* **Metrics.** Log score and CRPS, both per step.
* **Pairing.** Models are compared on identical series. For each pair of models and each series: a win, draw or loss from a
  Diebold-Mariano test, the difference in log score, and the ratio of CRPS. Means across series are not used, because a few nearly
  constant series dominate them. The median difference and the win/draw/loss counts are the figures to read.
* **Repeat-heavy series.** Where a series repeats its previous value much of the time, a model that collapses its quantiles scores very
  high log scores through the reconstruction's tiny bandwidth floor. Results are therefore also read by repeat share.
* **Splits.** Series are split by family (a curve of maturities, an FX panel, a release's components), so train and validation never
  share a family. The split is a CRC of the family key, so it needs no file.
* **Official GIFT-Eval.** Separately, the official 97-config GIFT-Eval protocol is run on CPU. Canonical one-step results are not
  GIFT-Eval metrics, and the two are never mixed.
