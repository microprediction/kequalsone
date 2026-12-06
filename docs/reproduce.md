# Reproducing everything

Everything below was run on one Apple-silicon Mac (training on MPS, scoring and GIFT-Eval on CPU). Nothing here needs a GPU.
Large artifacts are not in this repository: the FRED corpus, the GIFT-Eval data and harness checkout, the checkpoints and the
raw prediction stores. Each is rebuilt by a step below.

## Pins

| What | Pin |
|---|---|
| skaters (scoring pipeline) | `df7eeccbf99e0d35c9701a21a6ca2c3fef8c0516` (tip of `study/nn-orbit`, `df7eecc`; the overlay also applies at its earlier base `6210304`), plus `scoring/skaters_overlay` (tracked in [skaters#421](https://github.com/microprediction/skaters/issues/421)) |
| Timestral package | `a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff`, versions in `scoring/timestral_requirements.lock` |
| Timestral-28M weights | `mistralai/Timestral-28M` at `180698bbf5a50dda3516aa6419798437fb03a430` |
| GIFT-Eval harness | `SalesforceAIResearch/gift-eval` at `1b520f911c24e3f45d990a6dc966fadab2ba475b` |
| Python | 3.12 |

## 0. Environment and the skaters side

```bash
git clone https://github.com/microprediction/skaters ~/skaters && cd ~/skaters
git fetch origin study/nn-orbit && git checkout --detach df7eeccbf99e0d35c9701a21a6ca2c3fef8c0516
~/kequalsone/scoring/apply_overlay.sh                  # SKATERS=~/skaters; applies the patch and adds the new files
uv venv .venv-timestral --python 3.12 && uv pip install -r benchmarks/timestral_requirements.lock --python .venv-timestral/bin/python
python3 -m pytest tests/test_frac_view.py tests/test_manager_arm.py tests/test_warp_arm.py     # 12 pass
```

The overlay was checked to apply cleanly to a fresh checkout of the pin; the 12 overlay tests and the skaters `test_pool_transforms.py` (26 tests in all) pass there, and the orbit arm runs in an environment with no scipy.

## 1. The corpus (FRED)

A FRED API key is needed (`FRED_API_KEY`). The series are not redistributed here.

```bash
FRED_API_KEY=... benchmarks/keep_building_corpus.sh      # resumable; fills benchmarks/data and, after each pass, benchmarks/preds/_corpus_<arm>.jsonl
```

The train/validation split is by FRED family (`benchmarks/learned_split.py`, a CRC of the family key), so it is the same on every
machine; the validation half has 1,522 weekly series. The corpus will drift as FRED revises and extends series, so counts and
numbers may differ slightly from the ones in `results/`.

## 2. GIFT-Eval pretraining windows

Training data only; nothing from the benchmark's test windows.

```bash
# download Salesforce/GiftEvalPretrain to training/runs/gift_pretrain, then:
python training/gift_prep.py 300 700      # 300 series per dataset, last 700 values -> training/runs/gift_pretrain_corpus.npz
```

## 3. Train the fine-tune

The released recipe: full fine-tune, FRED and GIFT windows half and half, distillation toward the released model on the GIFT part.

```bash
export SKATERS=~/skaters PY=~/skaters/.venv-timestral/bin/python
cd training
TS_ARM=weekly TS_TRAIN=full TS_LOSS=mix TS_LR=2e-5 TS_STEPS=6000 TS_BATCH=64 TS_SEED=0 \
  MIX_GIFT_FRAC=0.5 MIX_DISTILL=1.0 TS_OUT=runs/ft_s0 $PY finetune_mix.py       # about 0.3 s/step on MPS
```

Other scripts: `finetune.py` (FRED only), `finetune_sym.py` (the fractional-view augmentation runs, which did not help),
`run_seeds.sh` (seed variance of the FRED-only recipe), `warp.py` (the warp of laplace's coordinates). Training logs of the
reported runs are in `results/logs/`.

## 4. Score through skaters' canonical pipeline

```bash
cd ~/kequalsone/scoring
SKATERS=~/skaters CORPUS=weekly ARM_MAX=0 FT="28M:ft=../training/runs/ft_s0" REP=1 ./score_canonical.sh
cd ~/skaters && CANON_SUFFIX=_ft CANON_PREDS=benchmarks/preds python3 benchmarks/summarize_canonical.py
```

`score_canonical.sh` scores laplace, zero-shot Timestral and the fine-tuned checkpoint on the validation families through
`run_arm.py`. `summarize_canonical.py` produces the paired win/draw/loss, log-score difference and CRPS ratio. The protocol is in
[protocol.md](protocol.md). The summaries that the reported numbers came from are in `results/canonical/`.

## 5. Official GIFT-Eval

```bash
git clone https://github.com/SalesforceAIResearch/gift-eval gift/gift-eval && git -C gift/gift-eval checkout 1b520f911c24e3f45d990a6dc966fadab2ba475b
# set up the gift-eval environment per its README (uv sync), download the benchmark data to $GIFT_EVAL
GIFT_EVAL=/path/to/gift_data GIFT_CKPT=training/runs/ft_s0 GIFT_NAME=ft_s0 python gift/run_gift_cfg.py   # all 97 configs (GIFT_ONLY=a,b to select)
python gift/agg.py outputs/ft_s0                                                                           # geometric means vs Seasonal Naive
```

CPU only. The logs of the reported runs are in `results/logs/` (`gift_official_*.log`).

## 6. The remaining experiments

* `skaters/benchmarks/manager_train.py` trains the learned mixture over experts; `manager_arm.py` is the arm. The trained heads
  are in the overlay under `benchmarks/mgr_heads/`.
* `skaters/benchmarks/gbt_train.py` trains the gradient-boosted baseline (scikit-learn). Not yet scored.
* The partition-tree / forest PIT warp (skaters#423): `partition_warp.py` (model), `warp_pt_train.py` (step 1, laplace-state
  features, weekly), `warp_pt_r2.py` (step 2, adds Timestral's 21 quantiles; held-out tables split continuous/sticky ×
  design/fresh). `scoring/pt_freq_driver.sh` runs tapes → Timestral features → fixed-bin ladder → partition fits for monthly
  (first 3,000 series, `W_MAXSERIES`) and M4 hourly. Fitted heads for all three are in the overlay under `benchmarks/warp_heads/`
  (`*_PT2.pkl` / `*_PF2.pkl` are the Timestral-feature fits, canonical rungs `Warp-PT2` / `Warp-PF2`; `Warp-PT` / `Warp-PF`
  use the laplace-feature `*_PT.pkl` / `*_PF.pkl`). Logs in `results/logs/` (`warp_pt_r2_weekly.log`, `pt_monthly_*`,
  `pt_m4-hourly_*`); summary in `results/warp_2026-12-06.md`.
* Atoms (skaters#423 follow-up). `warp_train.py atoms` builds the atom intervals; `W_ATOM=rand W_HEADTAG=_ar warp_train.py
  ladder` fits the heads on atom-randomised PITs; `warp_atoms_eval.py` fits `PT2_ar` / `PF2_ar` and scores point / proper /
  repeat-event on the tapes. In the canonical arms, `WARP_ATOM_SCORE=avg` scores atom rows by P\*(atom)/P(atom), `Warp-I`
  is laplace through the same machinery, and an `_ar` suffix selects the randomised heads. `scoring/rescore_all.sh` re-scores
  the Warp rows after the two arm fixes; `scoring/atoms_driver.sh` runs the atom pipeline; `scoring/mix_driver.sh` runs
  `warp_atom_mix.py` (an explicit atom at the repeat). `scoring/mix2_driver.sh` fits the π heads (saved as
  `warp_heads/warp_<arm>_h1000_atom.pkl`), scores the mixtures on the tape, and runs them as canonical arms
  (`Warp-I_atom`, `Warp-R2a_ar_atom`, `Warp-R2a_ar_atomfb`; `WARP_MIX_SIDECAR` writes π and the masses per row);
  `benchmarks/compare_mix.py` puts tape and canonical side by side (`results/logs/compare_mix.log`). The draft correction for skaters#423 is
  `results/issue423_correction_draft.md` (not posted).
* The fractional-view arms are `Timestral-28M-fd<d>(q21)` in the registry, and the package's `kequalsone.views` is the same
  construction.

## What has not been verified end to end

This repository was assembled from a working tree, and the full pipeline has not been rerun from a clean clone. The overlay and the
package tests were checked from clean checkouts; the training, FRED and GIFT-Eval steps above are the commands that were used,
run in the same layout, but with paths adjusted for this repository's structure. If a path does not resolve, the scripts read their
locations from the environment variables named in their headers.
