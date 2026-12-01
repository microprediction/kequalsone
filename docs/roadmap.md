# Roadmap and what did not work

## Before any release

* Two more training seeds, reported all together and not just the best.
* A fresh weekly set, not used in design, scored with the same paired protocol.
* A trademark and licence check on the name, the base model's terms, and the training data's terms.
* Hold any claim beyond "ties the released model on GIFT-Eval" until those are done.

## Being tried

* **Symmetry across views.** A series can be given to a model as levels, as changes, or as a fractional difference of order d in
  between. These are different views of the same information and the forecasts should agree. Measured with the actual file
  levels on 400 weekly series, Timestral-28M nearly does: fed the level (d = 0) it is within 0.5% CRPS of being fed the changes
  (44 wins, 279 draws, 77 losses; median location gap 6% of the interval width, width ratio 1.02), d = 0.5 the same, while
  over-differencing (d = 1.5) costs 7%. An earlier version of this measurement built the "level" from a 64-term window of
  changes, so it was a lag-64 difference; the large penalty it showed was an artifact and is withdrawn. The same idea applies
  to other monotone and shift-type transformations; the chain sweep found that the linear filters commute exactly, so order
  only matters for scale and coordinate stages.
* **A palindromic network built from skaters' transforms.** Forward stages A, B, C (a gated bank of commuting linear filters,
  a scale stage, a monotone coordinate stage) around a central predictor, then the exact inverses C⁻¹, B⁻¹, A⁻¹ with tied
  parameters; the target is transformed on the way in so each depth has its own loss. Laplace's own pool weights on weekly
  changes motivate the stage types: scale and coordinate stages carry about 59% of its weight, the linear filters 41%.
* **A gradient-boosted tree baseline** on scaled lags of the changes, for the one-step benchmark and as an extra expert in a
  learned mixture.
* **A learned mixture of experts** (laplace, an orbit-augmented laplace, the fine-tuned model with a repeat wrapper), which
  is the most promising component so far.

## Tried and found not to help

* Augmenting training with fractional-difference views plus a consistency loss (random views, and a fixed grid of eight): every
  view improved by only 1-2% over zero-shot. These runs used the windowed "level" described above, so they say nothing about
  the true level view.
* A learned head over four frozen views of the released model, and the plain average of the views: neither beat the change view
  alone on the canonical pairing (the average was 4% worse in CRPS; also measured with the windowed level).
* Hand-set chains of skaters transforms around the frozen model (100 chains of depth one and two): none beat the change view;
  seasonal differencing at period 52 is much worse.

## Open design problem

Multi-step forecasts. Quantiles of a sum are not the sum of quantiles, so transporting between views is exact at one step and only
approximate afterwards. A sound treatment needs the forecaster to produce path distributions, not only per-horizon marginals,
with scoring that sees dependence across steps.
