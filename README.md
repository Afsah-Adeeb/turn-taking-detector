# Turn Detector: "has the speaker finished?"

A tiny audio model (**93k parameters, 1.6 ms per decision on one CPU core**) that decides, a moment into a pause,
whether a caller has **finished their turn** or is **just pausing**. A voice bot can then reply fast
without cutting people off.
I benchmarked it against Pipecat's production model (**Smart Turn v3.2**) and a plain **silence timer**.
Built in one day (29–30 Nov 2026) to explore the turn-taking problem behind voice AI like Commotion's.

## Results at a glance

Test set: 3,153 clips from Pipecat's official test set (23 languages, 578 human voices), never used in training.

| | Accuracy | ROC-AUC | Size | Time / decision (1 CPU thread) |
|---|---|---|---|---|
| Logistic regression on hand-made features | 68.4% | 0.741 | – | – |
| **My CNN (1 s of audio, ONNX FP32)** | **75.9%** | **0.832** | **367 KB** | **1.6 ms** |
| My CNN, INT8-quantized | 70.8% | 0.810 | 110 KB | 1.5 ms |
| Pipecat Smart Turn v3.2 (same input cut) | 90.0% | 0.967 | 8.7 MB | 101 ms |

**What it means for a live bot**, if the bot may cut in at no more than 10% of a caller's pauses:

| Turn-taking method | Average reply delay |
|---|---|
| Silence timer only | 750 ms |
| My CNN + timer | **661 ms** (12% faster) |
| Smart Turn + timer | **311 ms** (59% faster) |

Or fix the reply delay at **500 ms** (Commotion's ballpark) and count interruptions:
timer **34%** of pauses → my CNN + timer **17%** → Smart Turn + timer **3.7%**.
Fast replies without cutting people off **need a good turn model**, and model quality turns straight into speed.

![trade-off](results/tradeoff.png)

---

## The problem

A voice bot has to decide **when to talk**. Most use a silence timer ("reply after X ms of silence").
A short timer cuts people off mid-thought ("I want to book a… [bot talks]"). A long one feels slow.
Humans switch turns in ~200–300 ms because we *hear* that someone is done: falling pitch, a stretched last word,
or the opposite signs, like a filler ("umm…") or a voice that stays "up".

**Design:** after **200 ms** of silence, ask the model. If it is confident the turn is over, reply now.
Otherwise fall back to the normal timer. The model only ever makes the bot *faster*. It never removes the safety net.

```
mic → VAD (speech / silence) → 200 ms of silence? → last 1 s of audio → log-mel (64×98) → CNN → P(done)
                                                         P(done) ≥ threshold → reply now; else wait for the timer
```

## Data

### Attempt 1: audiobooks (did not work, and why)
I first made labels myself from **LibriTTS** (audiobooks, one sentence per file):
the speech before a **sentence end** = DONE, the speech before a **pause inside a sentence** = STILL.
- I tuned the VAD so detected pauses matched the commas in the text (Spearman 0.71).
- 19.5k examples, 79 speakers, split by speaker.
- **Result: no signal.** Validation AUC 0.56 for the CNN, 0.56 for a logistic regression.
- I checked why with a pitch tracker: **the pitch falls the same way at commas as at full stops** (AUC 0.46–0.50).
  Audiobook readers end commas and full stops alike, so *read* speech can't teach turn-taking.
- What I kept: the **real human pause lengths** (median 430 ms, 90% under 730 ms), which power the timer comparison above.

### Attempt 2: real turn-taking data (used)
**Pipecat's open Smart Turn dataset v3.2** (CC-BY-4.0): clips of people talking, each labelled *complete* or
*incomplete* turn. 23 languages (incl. Hindi, Bengali, Marathi), 18% human recordings, the rest high-quality TTS.
- Train/val: 3 of 83 shards of the official train set → 8,816 / 979 clips (balanced).
- Test: 1 shard of the official test set → 3,153 clips.
- **Leakage check:** a model could "cheat" by measuring how much silence follows the speech instead of listening.
  So every clip is cut **100 ms after the speech stops** (found by my VAD) for every model, including Smart Turn.
  This cost Smart Turn only 1.5 points (91.5% → 90.0%), so silence length wasn't a big shortcut here.

## Model and training

- **Features:** 25 ms frames every 10 ms → FFT → 64 mel bands → log. 1 s → a 64 × 98 "image".
- **Model (93k params):** per-band normalisation → 3 × [Conv 3×3 → BatchNorm → ReLU → MaxPool] (32/64/128 channels)
  → average over frequency → **attention pooling** over time → dropout → linear → P(done).
- **Training:** BCE-with-logits, AdamW (lr 1e-3, wd 1e-4), cosine schedule, batch 128, 30 epochs on a GTX 1650 (~2.5 min).
  Augmentation: random volume ±6 dB + SpecAugment (masks never cover the last 0.2 s). Best epoch by validation AUC (18).

## More results

**How much audio does the model need?** (same model, same clips, only the input length changes)

| Last … of audio | 0.5 s | **1 s** | 2 s | 4 s |
|---|---|---|---|---|
| Validation AUC | 0.826 | **0.828** | 0.781 | 0.724 |
| Test AUC | 0.794 | **0.830** | 0.757 | 0.705 |

The cue is at the very end. With only 8.8k clips, longer inputs just add noise the small model overfits to.
1 s was chosen on **validation** (not test).

**By group (test):** English 70.3% (AUC 0.79), Hindi 74.2% (0.77), Bengali 70.4% (0.73), Marathi 69.7% (0.73);
human voices 67.3% (0.76) vs TTS voices 77.8% (0.84). **Human speech is harder**, and that's what matters in production.

**Where the model listens** (attention weights): mostly the **last ~200 ms**, i.e. the end of speech plus the moment after,
especially for "still talking" clips (fillers, sudden stops).

![attention](results/attention.png)

**Speed** (i5-10300H, 1 thread, batch 1, median of 300 runs):

| Stage | ms |
|---|---|
| Audio → log-mel (numpy) | 0.52 |
| CNN in PyTorch (eager) | 4.26 |
| CNN in ONNX Runtime FP32 | 1.06 (same outputs, max logit diff 3e-6) |
| CNN in ONNX Runtime INT8 (static, per-channel, 300 calibration clips) | 0.99 |

ONNX Runtime gave a **4× speed-up** for free. **INT8 was not worth it here:** 3.3× smaller, but barely faster and
**−5 points of accuracy**. A model this tiny is dominated by overhead, not maths. I'd ship FP32 ONNX.
One core handles ~630 decisions per second.

**Demo** (`python demo_file.py samples/english_pausing.wav`, a 16 s human clip where the speaker is **not** finished):
```
   2.47 s      pause 350 ms  P(done) = 0.45  still talking -> keep listening
   4.57 s      pause 580 ms  P(done) = 0.94  DONE -> reply now          <- wrong: would interrupt
  ...
  13.34 s      pause 710 ms  P(done) = 0.39  still talking -> keep listening
  14.98 s     final silence  P(done) = 0.18  still talking -> keep listening   <- correct at the real cut
```
In long monologues, each finished *sentence* sounds "done". That's why the live design uses a high threshold (0.875)
plus the timer, and why production systems also look at the **words**.
`results/mistakes/` has the worst errors on human voices as wav files, to listen to.

## What I learned

1. **Check the data has the signal before tuning models.** Attempt 1 failed because of the data, not the model.
   A 1-hour pitch check proved it.
2. **Watch for shortcuts** (silence length, padding, speakers in both splits) and design the cut to remove them.
3. **Model quality turns directly into latency.** The gap from AUC 0.83 to 0.97 is the gap from saving 90 ms to saving 440 ms.
4. **Pretraining + data win.** Smart Turn = a pretrained Whisper-tiny encoder fine-tuned on ~271k clips. Mine = from scratch, 8.8k clips.
5. **Measure each stage before optimising.** ONNX helped 4×; INT8 didn't. For LLMs (memory-bound) quantization pays off much more.

## Limitations and next steps
- Small training set (3/83 shards). Next: more data, and **fine-tune a pretrained speech encoder** (Whisper-tiny / wav2vec2).
- Audio only. Add the **ASR transcript** (is the sentence complete?) and fuse the two scores.
- The live-bot numbers combine model error rates (conversational clips) with pause lengths from read speech
  (LibriTTS), so they're an estimate. Next: measure pauses in real call audio.
- Indian languages need more human data (only 76–132 test clips each here). Also test noisy 8 kHz phone audio.
- Streaming: run on a rolling buffer every 20 ms instead of per pause.

## How to run
```bash
pip install -r requirements.txt         # numpy scipy pandas scikit-learn matplotlib torch onnx onnxruntime pyarrow soundfile transformers
python prepare_smartturn.py             # needs data/raw/smartturn/*.parquet (HuggingFace: pipecat-ai/smart-turn-data-v3.2-*)
python ablation.py                      # optional: 0.5 / 1 / 2 / 4 s comparison
python train.py                         # -> models/best.pt
python compare_smartturn.py             # needs models/smartturn/smart-turn-v3.2-cpu.onnx (HuggingFace: pipecat-ai/smart-turn-v3)
python evaluate.py                      # -> results/metrics.json, tradeoff.png, attention.png, mistakes/
python bench.py                         # -> models/*.onnx, results/bench.json
python demo_file.py samples/english_pausing.wav
python prepare_libritts.py              # attempt 1 (needs LibriTTS dev-clean + test-clean); evaluate.py uses its pause lengths
```

## Resume line
*End-of-turn detector for voice AI (PyTorch, ONNX):* trained a 93k-param CNN + attention model on 13k multilingual
conversational clips (AUC 0.83, 1.6 ms/decision on 1 CPU core, 60× faster than Pipecat Smart Turn). Showed that combining
it with a silence timer cuts the average reply delay 12% at a 10% interruption rate. Diagnosed a failed first dataset
(no prosodic signal in read speech) and removed a silence-length shortcut.
