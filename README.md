# kequalsone

Forecast the next data point: horizon k = 1.

Most benchmarks average over many horizons and many kinds of series. This project isolates the one-step case: given the history so
far, how good is the predictive distribution for the very next value? It contains

* **a Python package** (`pip install kequalsone`): one-step views of a series, repeat handling for sticky series, and a forecaster
  that returns quantiles of the next change from a Timestral-family model;
* **a fine-tune of Timestral-28M** for the one-step task, with the full training code;
* **everything needed to reproduce and re-score it**: the scoring pipeline's patch, pins, the GIFT-Eval harness scripts, training
  and evaluation logs, and the paired summaries the numbers come from.

```python
from kequalsone import forecast_next

fc = forecast_next(changes, "mistralai/Timestral-28M")   # or the path of a fine-tuned checkpoint
fc.levels, fc.quantiles                                   # 21 quantiles of the next change
fc.quantile(0.5), fc.cdf(0.0)                             # with the repeat mixture for sticky series
```

The forecaster needs the optional model dependencies (`pip install kequalsone[model]`). The views and the repeat mixture need only numpy.

## Results, briefly

| | released Timestral-28M | this fine-tune |
|---|---|---|
| Official GIFT-Eval, MASE / CRPS (geometric mean vs Seasonal Naive, 97 configs) | 0.6780 / 0.4610 | 0.6782 / 0.4610 |
| Weekly FRED, 1,522 held-out series, one step | baseline | better on 552, worse on 36, rest draws; median CRPS ratio 0.966 |

On GIFT-Eval it is a tie with the released model, not an improvement. The weekly gain is real on this corpus but comes with caveats
(one seed, no error bars, series also used while designing the pipeline). Read [docs/model.md](docs/model.md) before relying on it.

## Layout

| Path | Contents |
|---|---|
| `src/kequalsone/` | the package: `views`, `repeat`, `forecast` |
| `tests/` | package tests (no model needed) |
| `training/` | fine-tuning scripts (FRED, FRED + GIFT windows, fractional-view augmentation), warp, seed runs, GIFT window prep |
| `gift/` | scripts for the official GIFT-Eval protocol and its aggregation |
| `scoring/` | canonical scoring scripts, the skaters patch and new files (`skaters_overlay/`), `apply_overlay.sh`, Timestral lock file |
| `release/` | the Hugging Face package builder, model-card template, release checklist |
| `results/` | training and evaluation logs, canonical paired summaries |
| `docs/` | [model](docs/model.md), [protocol](docs/protocol.md), [reproduce](docs/reproduce.md), [roadmap](docs/roadmap.md) |

## Related

* [skaters](https://github.com/microprediction/skaters): the stdlib-only forecasting library and benchmark pipeline the scoring runs on
* [foundationalprediction](https://github.com/microprediction/foundationalprediction): paired one-step leaderboards for foundation models
* [Timestral](https://huggingface.co/mistralai/Timestral-28M) (Mistral AI): the base model. This project is an independent
  derivative and is not released, endorsed or supported by Mistral AI.

## Licence

The code in this repository is MIT (see `LICENSE`). Model weights derived from Timestral carry Mistral's modified MIT licence, with
its attribution notice and its revenue restriction on derivatives; that is separate from this repository's licence. No weights are
in this repository.
