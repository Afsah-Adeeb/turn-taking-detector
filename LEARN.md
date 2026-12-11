# LEARN — the whole project in simple words

Read top to bottom with the code open (about 3 hours). Numbers here are the real results (see `README.md`).

---

## 0. Say this in 30 seconds

> "Voice bots must know when the caller has finished talking. A silence timer is either slow or cuts people off.
> I built a tiny audio model, 93k parameters and 1.6 ms on one CPU core, that listens to the last second of speech
> and predicts 'finished' or 'just pausing'. My first dataset, audiobooks, had no usable signal; I proved that with a pitch
> analysis and switched to Pipecat's conversational turn data. My model gets AUC 0.83. Combined with a timer, it cuts
> the reply delay by 12% at the same interruption rate. Pipecat's 8M-parameter model, a pretrained Whisper encoder
> on 30× more data, reaches AUC 0.97 and halves the delay. That showed me how directly turn-model quality turns into latency."

---

## 1. Read the files in this order

| # | File | What it does |
|---|---|---|
| 1 | `vad.py` | Finds speech vs silence by loudness → pauses |
| 2 | `features.py` | Audio → log-mel "image" (64 × 98 for 1 s) |
| 3 | `prepare_libritts.py` | Attempt 1 (failed): labels from audiobooks |
| 4 | `prepare_smartturn.py` | Attempt 2 (used): Pipecat turn data, cut 100 ms after speech |
| 5 | `model.py` | Tiny CNN + attention pooling |
| 6 | `train.py` | Training loop, augmentation, best-epoch saving |
| 7 | `ablation.py` | Which input length works best (0.5 / 1 / 2 / 4 s) |
| 8 | `compare_smartturn.py` | Runs Pipecat's production model on the same clips |
| 9 | `evaluate.py` | Scores, model + timer trade-off, attention, mistakes |
| 10 | `bench.py` | Speed: PyTorch vs ONNX vs INT8 |
| 11 | `demo_file.py` | Runs on any wav, prints the decision at every pause |

---

## 2. Audio basics (`features.py`)

- **16 kHz** = 16,000 numbers per second. Speech information is mostly below 8 kHz, and you can capture up to half the
  sampling rate (**Nyquist**).
- **Frames:** speech looks steady over ~20–30 ms, so cut it into **25 ms frames every 10 ms** (they overlap). 1 s → 98 frames.
- **Hann window:** smooths each frame's edges to zero. Otherwise the sharp cut adds fake frequencies (spectral leakage).
- **FFT:** splits a frame into frequencies. Squared magnitude = **power**. n_fft 512 → 257 frequency bins.
- **Mel scale:** the ear separates low pitches finely and high pitches coarsely. 64 triangle filters, narrow at low Hz and
  wide at high Hz, add up the power → 64 numbers per frame. mel = 2595·log10(1 + f/700).
- **Log:** we hear loudness on a log scale, and it squeezes huge ranges into small numbers for the network.
- Result: a **64 × 98 image** (frequency × time). That's why a **CNN** works on audio.

---

## 3. VAD — where is speech? (`vad.py`)

- Loudness per frame in dB = 10·log10(mean of the squared samples).
- **Speech** = within **20 dB** of the loud part of the clip (its 95th percentile).
- Silences under 200 ms are not pauses (e.g. the tiny gap inside "p", "t"), so they're joined. Bits under 60 ms are dropped (clicks).
- **How I picked 20 dB:** on 400 audiobook sentences, the number of detected pauses should match the number of commas.
  At 20 dB the Spearman correlation was 0.72. At 35 dB it was 0.54, because breaths inside pauses counted as speech.
- Limitation: loudness-based VAD fails in noise. Production uses learned VADs (Silero, WebRTC).

---

## 4. The data — two attempts

### Attempt 1: audiobooks (LibriTTS) — failed, and why that's useful
- LibriTTS = free audiobook speech, already split at sentence ends.
- Labels I made myself: speech before a **sentence end** = DONE, speech before a **pause inside a sentence** = STILL.
- 19.5k examples, 79 speakers, **split by speaker** (test voices never seen in training, to avoid leakage).
- Result: **AUC 0.56** (0.5 = guessing), for both the CNN and a logistic regression.
- **Was it a bug?** No. The model could memorise 512 examples perfectly, so training worked.
- **Diagnosis:** a pitch tracker showed the pitch falls the **same** way at commas and full stops (AUC 0.46–0.50).
  Readers make commas sound final, so *read* speech has no turn-taking signal.
- What I kept: **real pause lengths** (median 430 ms, 90% under 730 ms), used for the timer comparison.
- **Lesson:** check that the signal exists in the data before tuning the model.

### Attempt 2: Pipecat Smart Turn data — used
- Open dataset (CC-BY-4.0) used to train Pipecat's production turn model. Each clip is a person talking, cut where they
  stopped, labelled **complete** (DONE) or **incomplete** (STILL, e.g. "I want to order, umm…").
- 23 languages (incl. Hindi, Bengali, Marathi). 18% human recordings, 82% high-quality TTS.
- I used 3 of 83 training shards (8,816 train / 979 val, random split) and 1 test shard (3,153 clips).
- **Leakage fix:** a model could judge by *how much silence* comes after the speech. So I cut every clip
  **100 ms after the speech stops**, for every model. (In real use the bot asks at ~200 ms, so this audio exists.)
- **Padding:** clips shorter than the window get zeros at the front. Almost no clip is under 1 s, and even for 4 s windows
  the share is equal in both classes (14% vs 14%), so padding is no shortcut.

---

## 5. The model (`model.py`, 93,378 parameters)

```
log-mel 64 × 98
→ normalise each mel band (mean/std of the training set, stored inside the model)
→ 3 × [Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2]   channels 32 → 64 → 128      (98 → 49 → 24 → 12 time steps)
→ average over frequency                 → 12 time steps × 128 features
→ attention pooling over time            → 128 numbers
→ dropout 0.3 → Linear → 1 logit → sigmoid = P(done)
```
- **Conv 3×3:** a small sliding filter learning local patterns ("pitch going down", "energy fading", "a filler sound").
- **BatchNorm:** rescales each channel to mean 0 / std 1 over the batch, so training is faster and more stable.
  At inference it uses the running averages from training (that's why `model.eval()` matters).
- **ReLU:** max(0, x). Without a non-linearity, stacked layers collapse into one linear map.
- **MaxPool 2×2:** keeps the strongest value in each 2×2 block, so the size halves and small shifts are tolerated.
- **Attention pooling:** a Linear layer scores each of the 12 time steps; **softmax** turns the scores into weights that
  sum to 1; the output is the weighted average. The model **learns where to listen**. My plot shows it listens most
  to the **last ~200 ms**. (Self-attention in Transformers is more general: every step attends to every other step using Q, K, V.)
- **Dropout:** randomly zeroes 30% of features during training, so the model doesn't depend on any single one.

---

## 6. Training (`train.py`)

- **Loss = BCE with logits:** loss = −[y·log σ(z) + (1−y)·log(1−σ(z))], with σ = sigmoid and z = logit.
  "With logits" does it in one numerically stable step.
- **pos_weight** = #STILL / #DONE, to balance the classes (here they're almost equal anyway).
- **AdamW** (lr 1e-3, weight decay 1e-4), **cosine** learning-rate decay, batch 128, 30 epochs, GTX 1650, ~2.5 min.
  - Adam = per-weight step sizes from running averages of the gradient (momentum) and the squared gradient.
  - AdamW = weight decay applied directly to the weights (decoupled), not through the gradient.
- **Augmentation:** random volume ±6 dB (in log-mel that's just adding a constant) and **SpecAugment** (hide a few
  mel bands and a short time slice). Never hide the last 0.2 s, because that's where the answer is.
- **Early stopping:** keep the epoch with the best validation AUC (epoch 18). After that, train loss kept falling
  but validation didn't (overfitting).
- **Input length (`ablation.py`):** 0.5 s / **1 s** / 2 s / 4 s gave validation AUC 0.826 / **0.828** / 0.781 / 0.724.
  The cue is at the very end; with little data, more input = more noise to overfit. **Chosen on validation, not test.**

---

## 7. Metrics (`evaluate.py`)

| Metric | Meaning | My CNN (test) |
|---|---|---|
| Accuracy | % correct at threshold 0.5 | 75.9% |
| Precision (DONE) | when it said DONE, how often right? low = **interrupts** | 73.4% |
| Recall (DONE) | of the real ends, how many caught? low = **slow** | 81.8% |
| F1 | 2PR/(P+R) | 77.3% |
| ROC-AUC | chance a random DONE scores higher than a random STILL; threshold-free; 0.5 = guessing | 0.832 |

- Logistic-regression baseline on hand-made features (energy trend etc.): 68.4%, AUC 0.741 → the CNN learned more than "it got quieter".
- Human voices are harder (67.3%) than TTS voices (77.8%). In production, human is what matters.

---

## 8. The live-bot trade-off (the most important result)

**Design:** after 200 ms of silence, ask the model. If P(done) ≥ threshold, reply now; else fall back to a timer of T ms.
- Cut-in chance at a pause = (model wrongly says DONE) + (otherwise, the pause is longer than T).
- Average delay = 200 ms × (share of ends the model catches) + T × (the rest).
- Try every (threshold, T) pair and keep the best → the **orange curve**. A plain timer is the **blue** curve.

How to read `results/tradeoff.png`: lower-left is better.
- At ≤ 10% cut-ins: timer **750 ms**, my CNN + timer **661 ms**, Smart Turn + timer **311 ms**.
- At a 500 ms delay: timer cuts in at **34%** of pauses, mine **17%**, Smart Turn **3.7%**.
- **Insight:** pauses are frequent, so even small false-DONE rates add up. You need a *very* good model (AUC ~0.95+)
  to get big latency wins.
- Caveat: model error rates come from conversation clips, and pause lengths from audiobooks, so this is an estimate.

---

## 9. Speed (`bench.py`) — 1 CPU thread, batch 1

| Stage | ms |
|---|---|
| log-mel (numpy) | 0.52 |
| PyTorch FP32 | 4.26 |
| ONNX Runtime FP32 | 1.06 |
| ONNX Runtime INT8 | 0.99 (but accuracy 75.9% → 70.8%) |

- **Profile each stage first**, then optimise the slow one.
- **ONNX:** a standard file format for the model's graph. **ONNX Runtime** runs it with fused, optimised kernels
  and no PyTorch → 4× faster here, with identical outputs (max difference 3e-6).
- **INT8 quantization:** store numbers as 8-bit integers. q = round(x / scale) + zero_point; x ≈ (q − zero_point)·scale.
  - **Per-channel:** each conv filter gets its own scale.
  - **Static:** activation ranges are measured once on 300 real clips (**calibration**). Dynamic = measured at run time.
  - Result: 3.3× smaller, but almost no speed gain and −5 points of accuracy. A tiny model is dominated by overhead,
    and 8-bit rounding hurts small layers. **I'd ship FP32 ONNX.** For big memory-bound models (LLMs), quantization pays off a lot more.
- One core does ~630 decisions/s. Smart Turn takes ~101 ms per decision on the same core (60× slower) but is far more accurate.

---

## 10. Why Smart Turn is so much better

- **Pretrained encoder:** Whisper-tiny's encoder was trained on hundreds of thousands of hours of speech, so it already
  "understands" sounds and even words. Mine starts from zero.
- **Data:** ~271k clips vs my 8.8k.
- **Context:** 8 s vs my 1 s. A big model can use the meaning of the last words ("…and then" = not finished).
- **Cost:** 8M params, 8.7 MB, ~100 ms per decision on 1 thread (fine on a server, heavy on cheap devices).
- **My next step would be the same idea:** fine-tune a small pretrained encoder (transfer learning).

---

## 11. LLM latency (final round) — same thinking, bigger model

The delay a caller *feels* = end-of-turn detection + ASR + LLM first token + TTS first audio.
1. **Measure each stage** (time to first token, tokens/s) and attack the biggest.
2. **Stream everything:** speak the first sentence while the LLM is still writing.
3. **Better end-of-turn detection** (this project): don't waste ~750 ms waiting for silence.
4. **KV cache:** store the keys/values of past tokens, so each new token doesn't recompute the whole prompt.
5. **Quantization** (INT8/INT4, AWQ, GPTQ): decoding is memory-bound, so smaller weights = faster.
6. **Smaller / distilled models** for easy turns, routing hard ones to a big model.
7. **Speculative decoding:** a small model drafts tokens; the big one verifies several in one pass.
8. **Continuous batching** (vLLM) for throughput; **PagedAttention** wastes less KV memory.
9. **FlashAttention:** attention computed in fast on-chip memory blocks (fewer slow memory trips).
10. **Prompt/prefix caching:** reuse the computed system prompt across calls.
11. **Shorter prompts / outputs**, and a cap on max tokens.
12. **Speculative replies:** start preparing an answer during the pause; throw it away if the user continues.
13. Run close to the user; keep connections warm.

---

## 12. Round 1 refresher — k-means from scratch

```python
import numpy as np

def kmeans(X, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), k, replace=False)]           # start: k random points
    for _ in range(iters):
        dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)   # (n, k) squared distances
        labels = dist.argmin(axis=1)                             # 1) assign each point to the nearest center
        new = centers.copy()
        for j in range(k):                                       # 2) move each center to its points' mean
            if np.any(labels == j):
                new[j] = X[labels == j].mean(axis=0)
        if np.allclose(new, centers):                            # stop when nothing moves
            break
        centers = new
    return centers, labels
```
- Minimises the sum of squared distances to the centers (inertia). It always converges, but maybe to a local minimum
  → several restarts, or **k-means++** initialisation.
- Choose k with the elbow plot or the silhouette score. Cost O(n·k·d) per iteration. **Scale features first.**
- Assumes round, similar-size clusters. Otherwise use DBSCAN or a GMM.

---

## 13. Interview questions about this project (short answers)

1. **Why this project?** Commotion's product depends on natural turn-taking. I wanted to measure the real trade-off
   between interrupting and replying fast, and build the piece that decides "has the user finished?".
2. **Why did attempt 1 fail?** No signal in the data: readers' pitch falls equally at commas and full stops
   (pitch-feature AUC ~0.5). The training code was fine (it could memorise 512 examples).
3. **Why log-mel and not raw audio?** It's compact, matches hearing, and works with little data. Raw-waveform
   models (like wav2vec 2.0) need huge pretraining.
4. **Why only 1 second?** I tested 0.5–4 s. 1 s was best on validation; the cue is at the end, and longer inputs overfit with 8.8k clips.
5. **How did you avoid leakage and shortcuts?** Cut every clip 100 ms after the speech stops (no silence-length cue);
   checked padding is equal across classes; chose everything on validation; tested on the official held-out test shard;
   in attempt 1, split by speaker.
6. **What does attention pooling show?** The model focuses on the last ~200 ms: the end of speech and how it fades or stops.
7. **Why AUC and not only accuracy?** AUC is threshold-free and measures ranking. The live bot picks its own threshold.
8. **How do you choose the threshold?** It's a product decision: pick the interruption rate you accept, then read the
   delay off the trade-off curve (mine: threshold 0.875 + 800 ms timer → 661 ms at ≤10% cut-ins).
9. **Why didn't INT8 help?** The model is tiny: overhead dominates, and 8-bit rounding hurt accuracy (−5 points).
   Big matmul-heavy or memory-bound models gain much more.
10. **How does ONNX make it faster?** Graph optimisations (fused ops), an efficient runtime, and no Python overhead.
11. **Why is Smart Turn so much better?** A pretrained Whisper encoder, 30× more data, 8 s context. Next step for me: fine-tune a pretrained encoder.
12. **How would you deploy it?** A streaming VAD every 10–20 ms; when silence starts, wait 200 ms, run the model on the
    last 1 s, and reply if confident, else keep the timer. It runs on a CPU at ~630 decisions/s per core.
13. **How would it fit Commotion's speech-to-speech model?** As a small turn-taking head on the model's own audio
    encoder, trained with the same labels, so there's no extra model or latency.
14. **Hinglish / Indian languages?** My test had only 76–132 clips per Indian language (AUC 0.73–0.77). I'd collect
    more human code-switched data and report results per language.
15. **Noise and phone audio (8 kHz)?** Train with added noise and phone-band filtering; use a learned VAD.
16. **What about meaning?** "I want to order a…" is unfinished in meaning. Add a text model on the live ASR transcript
    and fuse the scores. Production systems do this.
17. **Biggest lesson?** Check the data for signal first, and remember that turn-model quality turns directly into
    latency (AUC 0.83 saves ~90 ms; AUC 0.97 saves ~440 ms).
