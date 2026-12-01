# The model

A fine-tune of [Timestral-28M](https://huggingface.co/mistralai/Timestral-28M) (Mistral AI). Same architecture; all weights updated.
It is a small fine-tune of one model, not a new foundation model.

## Training

6,000 steps (AdamW, learning rate 2e-5, batch 64, cosine schedule). Each batch is half and half:

* **Economic series.** One-step windows from FRED weekly series, train families only. Pinball loss plus a small likelihood term.
* **GIFT-Eval pretraining windows.** 10,173 series from 65 datasets of `Salesforce/GiftEvalPretrain`, built to have no overlap with the
  benchmark's test windows. A 32-step block pinball loss plus an L1 pull toward the released model's quantiles, so the model keeps
  what it already does well.

No GIFT-Eval test data was used.

## What was measured

| | released Timestral-28M | this model |
|---|---|---|
| Official GIFT-Eval, 97 configs, MASE (geometric mean vs Seasonal Naive) | 0.6780 | 0.6782 |
| Official GIFT-Eval, CRPS | 0.4610 | 0.4610 |
| Weekly FRED, 1,522 held-out series, one step | baseline | better on 552, worse on 36, rest draws; median CRPS ratio 0.966 |
| Monthly FRED, about 2,000 series | baseline | essentially a tie (about 90% draws) |
| Hourly (M4), one step | baseline | a tie |

On GIFT-Eval this is a tie with the released model, not an improvement. The gain is on weekly economic series.

## What this does not show

* One training run, one seed, no error bars; a second seed has not been checked.
* The weekly series were also used while designing the surrounding pipeline, so they are not fresh data. A fresh set is needed before
  claiming the weekly gain.
* The canonical one-step scoring is not the GIFT-Eval metric.
* Whether Timestral's own pretraining overlapped with these corpora is unknown, and M4 hourly may overlap GIFT's pretraining.
* A model fine-tuned on the economic series alone scored slightly worse than the released one on GIFT-Eval (MASE 0.6835), which is
  why the GIFT windows were mixed in.

## Release

Not released. Weights, if published, would go to a private Hugging Face repository first and carry Mistral's licence and attribution
notice. See `docs/roadmap.md` for what must happen before that.
