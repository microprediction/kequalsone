# Release checklist for hf_release/ts28-fred-gift (the release candidate; nothing here is done unless ticked; nothing uploaded)

Evidence
- [ ] Two more seeds of the release candidate; report weekly W/L and GIFT for each, not the best one.
- [ ] Fresh weekly FRED series (not used in design); rerun the paired comparison there. (Needs a FRED fetch: ask first.)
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
- Code: this repo (tsfm-finetune) as its own GitHub repo, pinned to a skaters commit. Needs a first commit, runs/ ignored, planning notes trimmed or dropped.
- Site: add a leaderboard row and short page on foundationalprediction ONLY after a fresh-series score. Disclose that the same owner publishes the model. Show the derived licence and revenue restriction.
- Positioning: tuned for the next data point, strongest on weekly econ. No claim beyond "ties the base model on GIFT-Eval" until the evidence items above are done.
