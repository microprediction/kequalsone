# Release checklist for hf_release/ts28-fred-gift (the release candidate; nothing here is done unless ticked; nothing uploaded)

Evidence
- [ ] Two more seeds of the release candidate; report weekly W/L and GIFT for each, not the best one.
- [x] Fresh weekly series: done 2026-12-01 on the 1,122 validation-family series after the first 400 (never examined before; same
      corpus vintage, not a new fetch). Fine-tuned vs released Timestral-28M: 457 W / 638 D / 27 L, median +0.045 nats, CRPS 0.961;
      vs laplace +0.031 nats, CRPS 0.861 (with the repeat wrapper 605 / 412 / 105, +0.077, 0.877). See ../results/night_2026-12-01.md.
      A genuinely new FRED pull would still be the stronger check (needs a fetch: ask first).
- [ ] Decide what the headline claim is. Currently only: ties released model on GIFT-Eval; better on weekly econ (see caveats).

Licence and wording
- [ ] Re-read Mistral's licence for naming / endorsement / revenue terms; confirm the card matches.
- [ ] Check the terms of Salesforce/GiftEvalPretrain and of FRED series data; state both on the card.
- [ ] Name must read as a derivative, not an official Mistral release.

Mechanics
- [ ] Load test from a clean directory containing only the package (TimestralForecaster.from_pretrained).
- [ ] Push to a PRIVATE repo first; check card rendering and the download-and-run path; then decide on public.
- [ ] Choose the namespace (user's decision).
- [ ] Commit and tag the skaters / tsfm-finetune code the card points to (needs explicit go-ahead to commit or push).

Not in scope for this release: manager, orbit laplace, GBT, symmetry experiments (no gain from sym_s0 / symgrid_s0).

Where it is published from (agreed in discussion; none of it done)
- Weights: private Hugging Face model repo under the foundationalprediction namespace (confirm it exists and is ours); name TBD, must read as a derivative.
- Code: github.com/microprediction/kequalsone (done: training, scoring overlay, docs, results; pinned to skaters study/nn-orbit df7eecc, to move to main when PR 422 merges).
- Site: add a leaderboard row and short page on foundationalprediction ONLY after a fresh-series score. Disclose that the same owner publishes the model. Show the derived licence and revenue restriction.
- Positioning: tuned for the next data point, strongest on weekly econ. No claim beyond "ties the base model on GIFT-Eval" until the evidence items above are done.
