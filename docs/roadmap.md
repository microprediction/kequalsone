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
* **A palindromic network built from skaters' transforms** (`src/kequalsone/palindrome.py`, `training/palindrome_train.py`).
  Forward stages A, B, C (a gated bank of commuting linear filters, a standardize stage, a Yeo-Johnson coordinate stage) around a
  central predictor, then the exact inverses C⁻¹, B⁻¹, A⁻¹ with tied parameters; the target is transformed on the way in so each
  depth has its own loss. Laplace's own pool weights on weekly changes motivate the stage types (scale and coordinate stages carry
  about 59% of its weight, the linear filters 41%). First results, small from-scratch centre (104k parameters, 3,000 steps) against
  an equal-size control fed RMS-scaled changes, on 400 weekly series: not better. With all depths weighted equally the palindrome
  is a wash or worse than its control (CRPS ratio 1.002 at a shared learning rate; 1.075 when the stage parameters learn faster,
  although its innermost loss fell by 40%). With the inner losses switched off and the stage parameters free, the network sets
  every filter gate to zero and λ to 1 and keeps only the standardize (rate 0.083): that reduced network BEATS its control on the
  canonical pairing, 90 wins / 273 draws / 37 losses, median +0.075 nats log score, CRPS 1.2% lower, even though the dev
  mean pinball had it 2% worse (a mean over windows is dominated by a few high-variance ones; the per-series paired medians are
  the reading to trust, and the trainer's dev metric should be changed accordingly). So a learned fast scale stage helps a small
  centre; the linear filters and the coordinate stage were switched off by the network itself. Both small networks remain far
  below Timestral-28M (CRPS 5-13% worse). Against laplace the reduced network is 4% better on CRPS but 0.107 nats behind on log
  score, and that gap decomposes into things the network has no mechanism for rather than learning: the repeat wrapper (point
  mass on exact repeats, laplace's lattice) recovers 0.05 nats, and widening the fixed-bandwidth density reconstruction from 0.5 to
  1.0 recovers most of the rest (to 0.014 nats behind, CRPS unchanged), which says the remaining deficit was density shape between
  and beyond the quantile knots, where laplace splices fitted tails. The bandwidth was chosen after seeing these series, so that
  last number is a diagnosis, not a result; the principled fix is for the network to emit its own tails. Still open: the frozen
  foundation model as the centre inside a learned scale stage, running self-evaluation channels (see below), and hourly data.
* **Self-evaluation** (`src/kequalsone/online.py`). The network forecasts at every position of its window, scores its own past
  forecasts (PIT, standardised error) and feeds running summaries of those scores, the analogue of laplace's running log-evidence
  and residual variance, to a zero-initialised corrector of the final forecast. Measured on the same 400 weekly series: it is the
  largest single gain found for the small networks. Around the reduced palindrome it takes the log-score gap to laplace from 0.107
  to 0.055 nats (0.015 with the repeat wrapper) and CRPS from 0.957 to 0.934 of laplace's, which is Timestral-28M's level (0.936);
  around the control it recovers 0.15 nats. The self-evaluating palindrome still beats the self-evaluating control on log score
  (55 wins / 300 draws / 45 losses, +0.036 nats; 96 / 24 with the repeat wrapper) and ties it on CRPS. Against Timestral-28M it is
  2.5% worse on CRPS and 0.08-0.12 nats behind. Off the design series the picture is weaker (results/night_2026-12-01.md): on
  1,122 fresh weekly series the self-evaluating palindrome is behind its control on log score without the repeat wrapper
  (110 / 670 / 342, −0.083 nats) and level with it with the wrapper (262 / 610 / 250, +0.023); both small nets match laplace on
  CRPS (0.94) and sit at its log score only with repeats handled; on monthly series, which they never saw, both are 0.15-0.19
  nats behind laplace. The scale stage's edge over the control did not survive the fresh set.
* **Self-evaluation around the frozen foundation model** (`SelfEvalFM`, cached forecasts, 1,026-parameter corrector): no gain.
  Timestral-28M is already calibrated (central-90% coverage 0.894, median PIT 0.494), so the corrector only trades log score for
  CRPS by narrowing (fresh weekly, vs Timestral + repeat wrapper: 41 / 738 / 343, −0.013 nats, CRPS 0.992 for the pinball-trained
  corrector; 45 / 811 / 266, −0.003, 0.998 for the one trained on the reconstruction's log density). Monthly, hourly and the
  fine-tuned checkpoint as centre: ties. Two seeds agree. Self-evaluation helps in proportion to how miscalibrated the base is.
* **When the input coordinate is wrong, the stack earns its place.** Fed the levels of a positive multiplicative series (exp of
  a standardised level built from the corpus), the palindrome beats the equal-size control by about 35% (0.230 vs 0.353 dev
  pinball, better on 81% of windows) in either stage order. Neither order found the log coordinate: filters-first differenced
  the series (EMA and difference gates open), coordinate-first switched every filter off and used a fast running standardize
  (rate 0.35) with λ drifting above 1. A fast running scale is a cheap substitute for the log, which is also what laplace's
  pool weights say. The initialisation check on raw changes (gates started at 0.5, λ at 0.6 or 1.4) converged to the same
  filters-off, λ = 1 solution as the near-zero start, so switching the stack off there is not an artefact of initialisation.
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
