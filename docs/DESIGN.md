# Design: from-scratch CTC speech-to-text (overfit test)

**Goal:** show the pipeline is mathematically sound by memorizing 15 LibriSpeech dev-clean clips (2.15–5.73 s, 5 speakers) until greedy decoding reproduces every transcript exactly. No pre-trained weights and no STT libraries were used.

## 1. Architecture (2.25M parameters)

| layer | output shape | role |
|---|---|---|
| log-Mel features | `[B, T, 80]` | 100 frames/s |
| Conv1d 80→256, k3 s2 p1 + ReLU | `[B, ⌈T/2⌉, 256]` | local patterns, halves time |
| Conv1d 256→256, k3 s2 p1 + ReLU | `[B, T', 256]`, T' ≈ T/4 | halves again: 25 steps/s (40 ms) |
| BiGRU, 2 layers, 256/direction, packed | `[B, T', 512]` | context from both directions |
| Linear 512→29 | `[B, T', 29]` | per-step scores: blank, space, `'`, a–z |

Each layer has one job. The GRU (Gated Recurrent Unit) has fewer parameters than an LSTM (Long Short-Term Memory), which suits small, on-device models. I used no attention or positional encodings, so there are no masks to get wrong.

## 2. Features
The audio is 16 kHz mono FLAC, loaded with `soundfile`. The Mel spectrogram uses a 25 ms window (`n_fft=400`), a 10 ms hop (`hop_length=160`) and 80 bands, then `log(mel + 1e-6)`. Each clip is then normalized per Mel band to mean 0 and std 1, **before padding**, so pad zeros don't distort the statistics. Frame count: `T = samples // 160 + 1`.

## 3. Downsampling and the lengths CTC expects
Each conv layer gives `L_out = ⌊(L_in + 2p − d(k−1) − 1)/s⌋ + 1`, which is ⌈L/2⌉ for k=3, s=2, p=1. Example: 574 → 287 → 144. `SpeechModel.output_lengths` derives this **from the layers themselves** instead of hard-coding it. A test checks it against the real output shape for odd lengths too (1, 3, 301, …). These downsampled lengths serve as both the GRU packing lengths and CTC's `input_lengths`.

CTC needs **T' ≥ L + R** per clip. L is the number of characters and R is the number of adjacent repeats; each "ll" needs a blank between the two copies. Otherwise no alignment exists and the loss is infinite. Read English speech runs at about 12–16 characters/s. **4× downsampling gives 25 steps/s, so every clip satisfies T' ≥ L + R with margin. 8× (12.5 steps/s) would not.** 2× would also work but doubles the recurrent work. A pre-flight check asserts the rule before training; the tightest clip has T'/(L+R) = 1.48.

## 4. CTC mechanics
- `log_softmax` over the class axis. CTC sums over alignments in log space; multiplying raw probabilities would underflow.
- Transpose `[B, T', C] → [T', B, C]` right before `nn.CTCLoss`, which expects time first. The wrong order trains silently on garbage.
- Targets are **flattened**: all transcripts concatenated into one 1D `long` tensor (852 ids), passed with `target_lengths`.
- `CTCLoss(blank=0, reduction="mean", zero_infinity=False)`. Blank is index 0 in the tokenizer, the loss and the decoder. `zero_infinity=False` lets an impossible alignment show up as `inf` instead of hiding it.
- Decoding is greedy: argmax at each step → merge repeats → drop blanks. Each clip is decoded only up to its own T', so padded steps are ignored.

## 5. Padding, packing, no BatchNorm
The collate function zero-pads to the longest clip and records the true lengths. The BiGRU uses `pack_padded_sequence(enforce_sorted=False)` with the downsampled lengths. Without packing, the **backward** direction would read a short clip's trailing padding first and corrupt its state before it reaches real audio. I used no BatchNorm, because its batch statistics would include the pad zeros. I also used no dropout or augmentation, since the goal is memorization.

## 6. Training and results
I trained on the full batch (15 clips per step) with Adam at lr 1e-3, gradient-norm clipping at 1.0 and seed 0. Training stops when **loss < 0.05 and all 15 clips decode exactly**. On an RTX 4050 the loss went 4.70 → 0.0058 and the stop came at **epoch 261 (~13 s)**: **15/15 exact, CER 0%, WER 0%**, with no inf or nan. The loss crossed 0.05 around epoch 138, but the last mistakes, mostly collapsed double letters such as "fod" for "food", took until epoch 261. That is why the stopping rule checks the decoded text and not only the loss.

## 7. What I'd do at scale
- **Data:** much more data, length bucketing (less padding), SpecAugment and dropout to generalize.
- **Model:** a Conv2d front-end (time × frequency patterns), BatchNorm or LayerNorm with masking.
- **Decoding:** beam search with a language model.
- **On-device:** a unidirectional or chunked model for streaming, then quantization.
