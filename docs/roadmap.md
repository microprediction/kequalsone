# Roadmap and what did not work

## Before any release

* Two more training seeds, reported all together and not just the best.
* A fresh weekly set, not used in design, scored with the same paired protocol.
* A trademark and licence check on the name, the base model's terms, and the training data's terms.
* Hold any claim beyond "ties the released model on GIFT-Eval" until those are done.

## Being tried

* **Symmetry across views.** A series can be given to a model as levels, as changes, or as a fractional difference of order d in
  between. These are different views of the same information and the forecasts should agree. They do not: the level view (d = 0)
  gives intervals 40-60% wider than the change view and is about 33% worse in CRPS, while views from d = 0.5 to 1.5 already agree
  closely. The goal is a model whose forecast does not depend on the view. The same idea applies to other monotone and
  shift-type transformations. Next steps are a scaler test (anchoring the level input before the model's normalisation) and
  averaging forecasts over a set of views.
* **A gradient-boosted tree baseline** on scaled lags of the changes, for the one-step benchmark and as an extra expert in a
  learned mixture.
* **A learned mixture of experts** (laplace, an orbit-augmented laplace, the fine-tuned model with a repeat wrapper), which
  is the most promising component so far.

## Tried and found not to help

* Augmenting training with randomly chosen fractional-difference views plus a consistency loss: every view improved by only 1-2%,
  and the gap between the level view and the change view did not move.
* A fixed grid of eight views each step: the same, apart from slightly narrower width gaps.

## Open design problem

Multi-step forecasts. Quantiles of a sum are not the sum of quantiles, so transporting between views is exact at one step and only
approximate afterwards. A sound treatment needs the forecaster to produce path distributions, not only per-horizon marginals,
with scoring that sees dependence across steps.
