# stt_pipeline

A speech-to-text pipeline built from scratch in PyTorch: log-Mel features → Conv1d ×2 (4× time downsampling) → bidirectional GRU → CTC loss → greedy decoding. It uses no pre-trained weights and no STT libraries. The **overfit test** trains the model on 15 LibriSpeech dev-clean clips until it transcribes all of them exactly (15/15, CER = WER = 0%, ~260 epochs). That proves the padding, the length bookkeeping and the CTC setup are correct. Built as a take-home assignment for the Web3Task technical evaluation.

- **Notebook (main deliverable, outputs saved):** [`notebooks/stt_overfit.ipynb`](notebooks/stt_overfit.ipynb)
- **Design doc:** [`docs/DESIGN.md`](docs/DESIGN.md)

## Setup
Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 and the dependencies, including the CUDA 13.0 PyTorch build. The code falls back to CPU automatically if no GPU is available.

```bash
uv sync
```

The 15 clips and `transcripts.csv` are committed in `data/samples/`, so nothing needs to be downloaded. To regenerate them from the full dev-clean set (~337 MB download): `uv run python scripts/prepare_data.py`.

## Run
```bash
uv run jupyter notebook notebooks/stt_overfit.ipynb   # open and run all cells
uv run python -m stt.train                            # same training run from the command line
uv run pytest                                         # 30 tests
```

## Repository map
```
data/samples/          15 FLAC clips + transcripts.csv
scripts/prepare_data.py   download dev-clean, select the 15 clips (seeded rule)
src/stt/
  tokenizer.py   characters <-> ids (0 = CTC blank, 29 classes)
  features.py    FLAC -> normalized log-Mel [T, 80]
  data.py        Dataset + collate (padding, lengths, flattened targets)
  model.py       Conv1d x2 -> packed BiGRU -> Linear; output lengths derived from the convs
  decode.py      greedy CTC decoder
  metrics.py     edit distance, CER, WER
  train.py       training loop, pre-flight feasibility check, stopping rule
tests/           pytest: tokenizer, padding, length formula, feasibility, decoder, training
notebooks/       end-to-end overfit notebook
docs/DESIGN.md   architecture and downsampling rationale
```
