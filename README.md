# kequalsone

Forecasting the next data point: horizon k = 1.

Most forecasting benchmarks average over many horizons and many kinds of series. This project isolates the one-step case and asks
a single question: given the history so far, how good is the predictive distribution for the very next value?

**Status: early. Nothing is released yet.** The PyPI package is a placeholder that reserves the name, and the model weights are
not published. This repository holds the plan and the documentation while the evidence is being gathered.

* [docs/model.md](docs/model.md): the model (a fine-tune of Timestral-28M), how it was trained, what it measured, and what it did not
* [docs/protocol.md](docs/protocol.md): how one-step forecasts are scored, and how to read the numbers
* [docs/roadmap.md](docs/roadmap.md): what is being tried next and what is known not to work

## Related work

* [skaters](https://github.com/microprediction/skaters): the stdlib-only forecasting library and the benchmark pipeline the scoring runs on
* [foundationalprediction](https://github.com/microprediction/foundationalprediction): paired one-step leaderboards for foundation models
* [Timestral](https://huggingface.co/mistralai/Timestral-28M) (Mistral AI): the base model. This project is an independent derivative and is not released, endorsed or supported by Mistral AI.

## Licence

The code in this repository is MIT (see `LICENSE`). Any model weights derived from Timestral will carry Mistral's modified MIT
licence, including its attribution notice and its revenue restriction on derivatives, which is separate from this repository's licence.
