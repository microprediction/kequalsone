---
license: other
license_name: modified-mit-mistral
license_link: LICENSE
base_model: mistralai/Timestral-28M
library_name: timestral
pipeline_tag: time-series-forecasting
tags:
  - time-series
  - forecasting
  - fine-tuned
---

# ts28-fred-gift (DRAFT, not published)

A fine-tune of [mistralai/Timestral-28M](https://huggingface.co/mistralai/Timestral-28M). Same architecture and format; all weights
were updated. Load it as you would the base model: `TimestralForecaster.from_pretrained(<this folder>)`.

**This is a derivative of Mistral AI's model and carries its license (modified MIT, see `LICENSE`).** The attribution notice must
stay with copies, and the license's revenue restriction applies to derivatives such as this one. Read it before use.

## Attribution notice

Attribution notice: 2026 - Mistral AI. This model is derived from Timestral-28M, released by Mistral AI under the Modified MIT
License reproduced in `LICENSE`. That notice and permission notice must be included in all copies or substantial portions.

## What was changed

Fine-tuned for 6,000 steps (AdamW, lr 2e-5, batch 64, cosine schedule), each batch half and half:

* **Economic series:** one-step-ahead windows from a corpus of FRED weekly series (skaters benchmark corpus, train families only),
  pinball loss plus a small likelihood term.
* **GIFT-Eval pretraining windows:** 10,173 series from 65 datasets of `Salesforce/GiftEvalPretrain` (built to have no overlap
  with the benchmark's test windows), 32-step block pinball loss plus an L1 pull toward the released model's quantiles.

No GIFT-Eval benchmark test data was used.

## Results (measured; see caveats)

Official GIFT-Eval protocol, all 97 configs, geometric mean of metric / Seasonal Naive, lower is better:

| model | MASE | CRPS |
|---|---|---|
| mistralai/Timestral-28M (published) | 0.6780 | 0.4610 |
| this model | 0.6782 | 0.4610 |

This is a tie with the released model, not an improvement (better on 40 of 97 configs for MASE, 44 of 97 for CRPS). One training
run, one seed, no error bars.

Skaters canonical scoring, one-step changes, 1,522 weekly FRED series (valid families), versus the released model: better on 552
series, worse on 36, the rest draws (median CRPS ratio 0.966, i.e. about 3.5% lower). Monthly FRED (2,000 series): essentially a
tie (about 90% draws).

## Caveats

* The weekly series were also the ones used while designing the surrounding pipeline; they are not fresh data.
* The one-step canonical scoring is not the GIFT-Eval metric. Only the table above uses the official protocol.
* Whether Timestral's own pretraining overlapped with any of these corpora is unknown.
* Gains are on economic weekly series only. A FRED-only fine-tune of the same model scored slightly worse than the released one
  on GIFT-Eval (MASE 0.6835), which is why GIFT windows were mixed in.
* Not a "foundation model" in its own right: it is a small fine-tune of one.
